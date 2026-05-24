"""Depth estimation module.

Depth is optional in production because downloading/loading foundation models can be heavy.
When ENABLE_DEPTH=false, the engine still works using image geometry + heuristic/regression features.
"""
from typing import Dict, Optional

import cv2
import numpy as np
import torch
from loguru import logger
from PIL import Image

from app.config import settings


class DepthEstimator:
    def __init__(self, model_name: Optional[str] = None):
        self.model_name = model_name or settings.depth_model_name
        self.feature_extractor = None
        self.model = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.loaded = False
        self._load_model()

    def _resolve_model_id(self) -> str:
        name = self.model_name.lower()
        if "depth-anything" in name:
            # Public HF checkpoint id can be changed from env if needed later.
            return "LiheYoung/depth-anything-small-hf" if "small" in name else "LiheYoung/depth-anything-large-hf"
        return "Intel/dpt-large" if "large" in name else "Intel/dpt-hybrid-midas"

    def _load_model(self) -> None:
        try:
            from transformers import AutoImageProcessor, AutoModelForDepthEstimation

            model_id = self._resolve_model_id()
            logger.info(f"Loading depth model: {model_id}")
            self.feature_extractor = AutoImageProcessor.from_pretrained(model_id)
            self.model = AutoModelForDepthEstimation.from_pretrained(model_id)
            self.model.to(self.device)
            self.model.eval()
            self.loaded = True
            logger.info("✓ Depth model loaded")
        except Exception as exc:
            logger.warning(f"Depth model disabled because it failed to load: {exc}")
            self.loaded = False

    def predict_depth(self, image: np.ndarray) -> Optional[np.ndarray]:
        if not self.loaded or self.model is None or self.feature_extractor is None:
            return None
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(image_rgb)
        inputs = self.feature_extractor(images=pil_image, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = self.model(**inputs)
            predicted_depth = outputs.predicted_depth
        prediction = torch.nn.functional.interpolate(
            predicted_depth.unsqueeze(1),
            size=image.shape[:2],
            mode="bicubic",
            align_corners=False,
        )
        depth_map = prediction.squeeze().cpu().numpy()
        depth_min, depth_max = float(depth_map.min()), float(depth_map.max())
        if depth_max > depth_min:
            normalized = 1.0 - (depth_map - depth_min) / (depth_max - depth_min)
        else:
            normalized = np.ones_like(depth_map) * 0.5
        return normalized.astype(np.float32)

    def extract_depth_features(self, depth_map: Optional[np.ndarray], mask: Optional[np.ndarray]) -> Dict[str, float]:
        if depth_map is None:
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
        if mask is not None and mask.shape[:2] == depth_map.shape[:2]:
            masked_depth = depth_map[mask > 0]
        else:
            masked_depth = depth_map.flatten()
        if len(masked_depth) == 0:
            masked_depth = depth_map.flatten()
        return {
            "depth_mean": float(np.mean(masked_depth)),
            "depth_median": float(np.median(masked_depth)),
            "depth_std": float(np.std(masked_depth)),
            "depth_min": float(np.min(masked_depth)),
            "depth_max": float(np.max(masked_depth)),
            "depth_p10": float(np.percentile(masked_depth, 10)),
            "depth_p25": float(np.percentile(masked_depth, 25)),
            "depth_p75": float(np.percentile(masked_depth, 75)),
            "depth_p90": float(np.percentile(masked_depth, 90)),
        }

    def save_debug_depth(self, depth_map: np.ndarray, output_path: str) -> None:
        depth_vis = (depth_map * 255).astype(np.uint8)
        depth_colored = cv2.applyColorMap(depth_vis, cv2.COLORMAP_INFERNO)
        cv2.imwrite(output_path, depth_colored)
        logger.debug(f"Depth debug saved: {output_path}")
