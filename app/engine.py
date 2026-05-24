"""Core orchestration: detect items -> estimate weight -> calculate nutrition -> annotate image."""
import time
from typing import Dict, List, Optional

import numpy as np
from loguru import logger

from app.annotation import create_annotated_image, encode_image_to_base64
from app.config import settings
from app.depth_estimator import DepthEstimator
from app.detector import FoodDetector
from app.nutrition import NutritionDB
from app.schemas import WeightMethod
from app.weight_estimator import WeightEstimator


class BefitFoodVisionEngine:
    def __init__(self):
        self.detector = FoodDetector()
        self.nutrition_db = NutritionDB(settings.nutrition_mapping_path)
        self.weight_estimator = WeightEstimator()
        self.depth_estimator: Optional[DepthEstimator] = None
        if settings.enable_depth:
            self.depth_estimator = DepthEstimator(settings.depth_model_name)
        else:
            logger.info("Depth model disabled by ENABLE_DEPTH=false")

    def model_status(self) -> Dict[str, bool]:
        return {
            "yolo_segmentation": bool(self.detector.loaded),
            "weight_estimator": bool(self.weight_estimator.loaded),
            "nutrition_mapping": bool(self.nutrition_db.loaded),
            "depth_estimator": bool(self.depth_estimator and self.depth_estimator.loaded),
        }

    def missing_files(self) -> List[str]:
        missing = []
        if not settings.yolo_path.exists():
            missing.append(str(settings.yolo_path))
        if not settings.weight_model_path.exists():
            missing.append(str(settings.weight_model_path))
        if not settings.nutrition_path.exists():
            missing.append(str(settings.nutrition_path))
        return missing

    def analyze_image(
        self,
        image: np.ndarray,
        user_id: str,
        user_daily_target_calories: Optional[int] = None,
        calories_consumed_today: Optional[int] = None,
    ) -> dict:
        start = time.time()
        warnings: List[str] = []
        response_status = "success"

        if not self.detector.loaded:
            warnings.append("YOLO segmentation model is missing. No food items can be detected yet.")
            response_status = "degraded"

        raw_detections = self.detector.detect(image)
        if not raw_detections:
            annotated = encode_image_to_base64(image)
            if not warnings:
                warnings.append("No food items detected. Try a clearer top-down image with visible ingredients.")
            return self._empty_response(
                status=response_status if warnings else "degraded",
                user_id=user_id,
                processing_time_ms=(time.time() - start) * 1000,
                annotated_image_base64=annotated,
                warnings=warnings,
                user_daily_target_calories=user_daily_target_calories,
                calories_consumed_today=calories_consumed_today,
            )

        depth_map = None
        if self.depth_estimator and self.depth_estimator.loaded:
            depth_map = self.depth_estimator.predict_depth(image)
        elif settings.enable_depth:
            warnings.append("Depth estimator failed to load; using geometry-only weight estimation.")
            response_status = "degraded"

        enriched_for_annotation: List[dict] = []
        response_items: List[dict] = []
        totals = {"calories": 0.0, "protein_g": 0.0, "carbs_g": 0.0, "fat_g": 0.0}

        for det in raw_detections:
            item_name = det["name"]
            try:
                nutrition_preview = self.nutrition_db.get_item(item_name)[0]
            except KeyError:
                warnings.append(f"No nutrition mapping for '{item_name}'. Item skipped.")
                response_status = "degraded"
                continue

            depth_features = (
                self.depth_estimator.extract_depth_features(depth_map, det.get("mask"))
                if self.depth_estimator
                else self._default_depth_features()
            )
            features = self.weight_estimator.build_geometry_features(
                image_shape=image.shape[:2],
                bbox=det["bbox"],
                mask=det.get("mask"),
                depth_features=depth_features,
                density_g_cm3=float(nutrition_preview.get("density_g_cm3", 1.0)),
            )
            weight_g, weight_method = self.weight_estimator.estimate(features)
            if weight_method == WeightMethod.HEURISTIC:
                response_status = "degraded"

            nutrition = self.nutrition_db.calculate(item_name, weight_g)
            item = {
                "name": nutrition["resolved_name"],
                "confidence": round(float(det["confidence"]), 4),
                "estimated_weight_g": round(float(weight_g), 2),
                "calories": nutrition["calories"],
                "protein_g": nutrition["protein_g"],
                "carbs_g": nutrition["carbs_g"],
                "fat_g": nutrition["fat_g"],
                "bbox": [int(v) for v in det["bbox"]],
                "weight_method": weight_method.value,
            }

            response_items.append(item)
            annotated_item = dict(item)
            annotated_item["mask"] = det.get("mask")
            enriched_for_annotation.append(annotated_item)
            totals["calories"] += item["calories"]
            totals["protein_g"] += item["protein_g"]
            totals["carbs_g"] += item["carbs_g"]
            totals["fat_g"] += item["fat_g"]

        if not response_items:
            warnings.append("Detected objects were not in nutrition mapping. Add labels/nutrition_mapping.json entries.")
            response_status = "degraded"

        annotated_image = create_annotated_image(image, enriched_for_annotation) if response_items else encode_image_to_base64(image)
        total_calories = round(totals["calories"], 2)

        return {
            "status": response_status,
            "feature_name": "befit food vision",
            "user_id": user_id,
            "processing_time_ms": round((time.time() - start) * 1000, 2),
            "total_calories": total_calories,
            "macros": {
                "protein_g": round(totals["protein_g"], 2),
                "carbs_g": round(totals["carbs_g"], 2),
                "fat_g": round(totals["fat_g"], 2),
            },
            "daily_budget": self._daily_budget(user_daily_target_calories, calories_consumed_today, total_calories),
            "ingredients_detected": response_items,
            "annotated_image_base64": annotated_image,
            "warnings": warnings,
        }

    @staticmethod
    def _default_depth_features() -> dict:
        return {
            "depth_mean": 0.5,
            "depth_median": 0.5,
            "depth_std": 0.0,
            "depth_min": 0.5,
            "depth_max": 0.5,
            "depth_p10": 0.5,
            "depth_p25": 0.5,
            "depth_p75": 0.5,
            "depth_p90": 0.5,
        }

    @staticmethod
    def _daily_budget(target: Optional[int], consumed: Optional[int], meal_calories: float) -> Optional[dict]:
        if target is None and consumed is None:
            return None
        consumed_value = consumed or 0
        remaining = target - consumed_value - meal_calories if target is not None else None
        return {
            "target_calories": target,
            "consumed_before_this_meal": consumed,
            "this_meal_calories": meal_calories,
            "remaining_after_this_meal": round(remaining, 2) if remaining is not None else None,
        }

    def _empty_response(
        self,
        status: str,
        user_id: str,
        processing_time_ms: float,
        annotated_image_base64: str,
        warnings: List[str],
        user_daily_target_calories: Optional[int],
        calories_consumed_today: Optional[int],
    ) -> dict:
        return {
            "status": status,
            "feature_name": "befit food vision",
            "user_id": user_id,
            "processing_time_ms": round(processing_time_ms, 2),
            "total_calories": 0.0,
            "macros": {"protein_g": 0.0, "carbs_g": 0.0, "fat_g": 0.0},
            "daily_budget": self._daily_budget(user_daily_target_calories, calories_consumed_today, 0.0),
            "ingredients_detected": [],
            "annotated_image_base64": annotated_image_base64,
            "warnings": warnings,
        }
