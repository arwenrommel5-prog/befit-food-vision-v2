"""Weight estimation using trained regression model with safe heuristic fallback."""
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
from loguru import logger

from app.config import settings
from app.schemas import WeightMethod


FEATURE_COLUMNS = [
    "bbox_area_ratio",
    "bbox_width_ratio",
    "bbox_height_ratio",
    "mask_area_ratio",
    "depth_mean",
    "depth_median",
    "depth_std",
    "depth_min",
    "depth_max",
    "depth_p10",
    "depth_p25",
    "depth_p75",
    "depth_p90",
    "density_g_cm3",
]


class WeightEstimator:
    def __init__(self, model_path: Optional[str] = None):
        self.model_path = Path(model_path or settings.weight_estimator_path)
        self.model = None
        self.loaded = False
        self.feature_columns = FEATURE_COLUMNS
        self._load()

    def _load(self) -> None:
        if not self.model_path.exists():
            logger.warning(f"Weight estimator not found: {self.model_path}")
            return
        try:
            import joblib

            payload = joblib.load(self.model_path)
            if isinstance(payload, dict) and "model" in payload:
                self.model = payload["model"]
                self.feature_columns = payload.get("feature_columns", FEATURE_COLUMNS)
            else:
                self.model = payload
            self.loaded = True
            logger.info(f"✓ Weight estimator loaded: {self.model_path}")
        except Exception as exc:
            logger.exception(f"Failed to load weight estimator: {exc}")

    @staticmethod
    def build_geometry_features(
        image_shape: Tuple[int, int],
        bbox: list[int],
        mask: Optional[np.ndarray],
        depth_features: Dict[str, float],
        density_g_cm3: float,
    ) -> Dict[str, float]:
        h, w = image_shape[:2]
        img_area = max(float(h * w), 1.0)
        x1, y1, x2, y2 = [float(v) for v in bbox]
        box_w = max(x2 - x1, 1.0)
        box_h = max(y2 - y1, 1.0)
        bbox_area = box_w * box_h
        if mask is not None and mask.shape[:2] == (h, w):
            mask_area = float((mask > 0).sum())
        else:
            mask_area = bbox_area
        features = {
            "bbox_area_ratio": bbox_area / img_area,
            "bbox_width_ratio": box_w / max(float(w), 1.0),
            "bbox_height_ratio": box_h / max(float(h), 1.0),
            "mask_area_ratio": mask_area / img_area,
            "density_g_cm3": float(density_g_cm3 or 1.0),
        }
        features.update(depth_features)
        return features

    def estimate(self, features: Dict[str, float]) -> tuple[float, WeightMethod]:
        if self.loaded and self.model is not None:
            try:
                x = np.array([[features.get(col, 0.0) for col in self.feature_columns]], dtype=np.float32)
                prediction = float(np.ravel(self.model.predict(x))[0])
                return float(np.clip(prediction, 5.0, 1500.0)), WeightMethod.LEARNED_REGRESSION
            except Exception as exc:
                logger.warning(f"Weight regression failed, using heuristic: {exc}")

        return self._heuristic_estimate(features), WeightMethod.HEURISTIC

    @staticmethod
    def _heuristic_estimate(features: Dict[str, float]) -> float:
        # This is intentionally conservative. It is only a fallback until a real weight model is trained.
        area_signal = max(features.get("mask_area_ratio", 0.0), features.get("bbox_area_ratio", 0.0))
        depth_signal = max(features.get("depth_mean", 0.5), 0.15)
        density = max(features.get("density_g_cm3", 1.0), 0.1)

        # sqrt(area) gives more stable behavior across close/far photos than raw area.
        grams = 520.0 * np.sqrt(max(area_signal, 0.0001)) * (0.70 + 0.60 * depth_signal) * density
        return float(np.clip(grams, 8.0, 900.0))
