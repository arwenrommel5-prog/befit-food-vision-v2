"""
app/weight_estimator.py
========================
BeFit Food Vision V2 — Weight Estimator Inference Module.

Handles loading and inference for BOTH artifact formats:
  - Legacy: plain sklearn model (joblib-serialised)
  - V2    : dict artifact with {model, feature_cols, label_encoder, …}

Provides safe fallbacks:
  1. Learned regression (v2 feature-rich model)
  2. Class median fallback (from artifact stats)
  3. Heuristic (mask-area × fixed density)

Author : BeFit AI Team
Version: 2.0.0
"""

from __future__ import annotations

import logging
import math
import warnings
from pathlib import Path
from typing import Any

import numpy as np

log = logging.getLogger("befit.weight_estimator")

# ── Numeric feature order (must match train script) ──────────────────────────
_NUMERIC_COLS = [
    "image_width", "image_height", "image_area",
    "mask_area_px", "mask_area_ratio",
    "bbox_width", "bbox_height", "bbox_area", "bbox_area_ratio", "bbox_aspect_ratio",
    "perimeter", "circularity",
    "depth_mean", "depth_median", "depth_std", "depth_min", "depth_max",
    "depth_p10", "depth_p25", "depth_p75", "depth_p90", "depth_range",
    "ring_depth_mean", "ring_depth_median", "ring_depth_std",
    "height_proxy_signed", "height_proxy_abs",
    "volume_proxy_1", "volume_proxy_2", "volume_proxy_3", "volume_proxy_4", "volume_proxy_5",
    "kcal_per_100g", "density_g_cm3",
    "class_median_weight", "class_mean_weight", "class_sample_count",
]

# Safe numeric defaults for missing features at inference time
_FEATURE_DEFAULTS: dict[str, float] = {
    "image_width":         640.0,
    "image_height":        480.0,
    "image_area":          307200.0,
    "mask_area_px":        10000.0,
    "mask_area_ratio":     0.03,
    "bbox_width":          150.0,
    "bbox_height":         100.0,
    "bbox_area":           15000.0,
    "bbox_area_ratio":     0.05,
    "bbox_aspect_ratio":   1.5,
    "perimeter":           500.0,
    "circularity":         0.6,
    "depth_mean":          0.5,
    "depth_median":        0.5,
    "depth_std":           0.05,
    "depth_min":           0.3,
    "depth_max":           0.7,
    "depth_p10":           0.4,
    "depth_p25":           0.45,
    "depth_p75":           0.55,
    "depth_p90":           0.6,
    "depth_range":         0.4,
    "ring_depth_mean":     0.45,
    "ring_depth_median":   0.45,
    "ring_depth_std":      0.04,
    "height_proxy_signed": 0.05,
    "height_proxy_abs":    0.05,
    "volume_proxy_1":      500.0,
    "volume_proxy_2":      750.0,
    "volume_proxy_3":      0.002,
    "volume_proxy_4":      4000.0,
    "volume_proxy_5":      0.02,
    "kcal_per_100g":       150.0,
    "density_g_cm3":       0.80,
    "class_median_weight": 100.0,
    "class_mean_weight":   100.0,
    "class_sample_count":  10.0,
}

# Plate-size assumption for area-based heuristic
_PLATE_DIAMETER_M  = 0.26
_PLATE_FRACTION    = 0.70
_DEFAULT_FOOD_H_M  = 0.02      # 2 cm height assumption
_DEFAULT_DENSITY   = 0.80      # g/cm³


class WeightEstimator:
    """
    Unified weight-estimation interface that wraps any model format.

    Parameters
    ----------
    artifact : any
        Either:
        - A plain sklearn model (legacy format)
        - A dict artifact from train_weight_estimator_v2.py (V2 format)
    """

    def __init__(self, artifact: Any) -> None:
        self._is_v2 = isinstance(artifact, dict) and "model" in artifact

        if self._is_v2:
            self._model              = artifact["model"]
            self._le                 = artifact.get("label_encoder")
            self._class_medians: dict[str, float] = artifact.get("class_median_weights", {})
            self._class_means:   dict[str, float] = artifact.get("class_mean_weights",   {})
            self._class_counts:  dict[str, int]   = artifact.get("class_sample_counts",  {})
            self._version = artifact.get("version", "2.x")
            log.info(
                "WeightEstimator loaded V2 artifact — model=%s  version=%s  classes=%d",
                artifact.get("model_name", "unknown"),
                self._version,
                len(self._class_medians),
            )
        else:
            # Legacy plain model
            self._model       = artifact
            self._le          = None
            self._class_medians = {}
            self._class_means   = {}
            self._class_counts  = {}
            self._version = "1.x"
            log.info("WeightEstimator loaded legacy (v1) artifact.")

    # ──────────────────────────────────────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────────────────────────────────────

    def predict(
        self,
        class_name:   str,
        mask:         np.ndarray,
        img_shape:    tuple[int, int],
        depth:        np.ndarray | None = None,
        nutrition_info: dict | None     = None,
    ) -> dict[str, Any]:
        """
        Estimate the weight of a single food instance.

        Parameters
        ----------
        class_name     : str          food class name (normalised)
        mask           : H×W bool     binary instance mask
        img_shape      : (H, W)       original image dimensions
        depth          : H×W float32  normalised depth map, or None
        nutrition_info : dict         optional {kcal_per_100g, density_g_cm3}

        Returns
        -------
        dict
            weight_g       : float
            weight_method  : str   "learned_regression_v2" | "class_median_fallback" | "heuristic"
            confidence     : str   "high" | "medium" | "low"
            warning        : str | None
        """
        if self._is_v2 and self._le is not None:
            return self._predict_v2(class_name, mask, img_shape, depth, nutrition_info)
        else:
            return self._predict_legacy(class_name, mask, img_shape)

    # ──────────────────────────────────────────────────────────────────────────
    # V2 inference
    # ──────────────────────────────────────────────────────────────────────────

    def _predict_v2(
        self,
        class_name:   str,
        mask:         np.ndarray,
        img_shape:    tuple[int, int],
        depth:        np.ndarray | None,
        nutrition_info: dict | None,
    ) -> dict[str, Any]:
        """Full V2 feature-rich prediction with fallback chain."""
        img_h, img_w = img_shape
        nutrition_info = nutrition_info or {}

        # ── Build feature vector ───────────────────────────────────────────────
        feats = dict(_FEATURE_DEFAULTS)  # start from safe defaults

        # A) Basic mask/bbox features
        area_px = int(mask.sum())
        ys, xs  = np.where(mask)
        if area_px > 0 and len(xs) > 0:
            x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
            bbox_w = max(x2 - x1, 1)
            bbox_h = max(y2 - y1, 1)
        else:
            x1, y1, x2, y2 = 0, 0, img_w, img_h
            bbox_w, bbox_h  = img_w, img_h

        img_area  = img_w * img_h
        bbox_area = bbox_w * bbox_h

        # Perimeter / circularity
        contours, _ = __import__("cv2").findContours(
            mask.astype(np.uint8), __import__("cv2").RETR_EXTERNAL, __import__("cv2").CHAIN_APPROX_SIMPLE
        )
        perimeter   = float(__import__("cv2").arcLength(contours[0], True)) if contours else 0.0
        circularity = min(4 * math.pi * area_px / perimeter ** 2, 1.0) if perimeter > 0 else 0.0

        feats.update({
            "image_width":      img_w,
            "image_height":     img_h,
            "image_area":       img_area,
            "mask_area_px":     area_px,
            "mask_area_ratio":  area_px / max(img_area, 1),
            "bbox_width":       bbox_w,
            "bbox_height":      bbox_h,
            "bbox_area":        bbox_area,
            "bbox_area_ratio":  bbox_area / max(img_area, 1),
            "bbox_aspect_ratio": bbox_w / max(bbox_h, 1),
            "perimeter":        perimeter,
            "circularity":      circularity,
        })

        # B) Depth features
        if depth is not None:
            if depth.shape != (img_h, img_w):
                import cv2
                depth = cv2.resize(depth, (img_w, img_h), interpolation=cv2.INTER_LINEAR)

            food_vals = depth[mask]
            food_vals = food_vals[np.isfinite(food_vals)]

            if food_vals.size > 0:
                feats.update({
                    "depth_mean":   float(np.mean(food_vals)),
                    "depth_median": float(np.median(food_vals)),
                    "depth_std":    float(np.std(food_vals)),
                    "depth_min":    float(np.min(food_vals)),
                    "depth_max":    float(np.max(food_vals)),
                    "depth_p10":    float(np.percentile(food_vals, 10)),
                    "depth_p25":    float(np.percentile(food_vals, 25)),
                    "depth_p75":    float(np.percentile(food_vals, 75)),
                    "depth_p90":    float(np.percentile(food_vals, 90)),
                    "depth_range":  float(np.max(food_vals) - np.min(food_vals)),
                })

                # Ring stats
                import cv2
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41))
                dilated = cv2.dilate(mask.astype(np.uint8), kernel) > 0
                ring    = dilated & ~mask & np.isfinite(depth)
                ring_vals = depth[ring]
                ring_vals = ring_vals[np.isfinite(ring_vals)]
                if ring_vals.size > 0:
                    feats["ring_depth_mean"]   = float(np.mean(ring_vals))
                    feats["ring_depth_median"] = float(np.median(ring_vals))
                    feats["ring_depth_std"]    = float(np.std(ring_vals))

                # Height/volume proxies
                h_signed = feats["ring_depth_median"] - feats["depth_median"]
                h_abs    = abs(h_signed)
                feats["height_proxy_signed"] = h_signed
                feats["height_proxy_abs"]    = h_abs
                feats["volume_proxy_1"]      = area_px    * h_abs
                feats["volume_proxy_2"]      = bbox_area  * h_abs
                feats["volume_proxy_3"]      = feats["mask_area_ratio"] * h_abs
                feats["volume_proxy_4"]      = area_px    * feats["depth_range"]
                feats["volume_proxy_5"]      = feats["bbox_area_ratio"] * feats["depth_range"]

        # E) Nutrition / class stats
        feats["kcal_per_100g"]   = float(nutrition_info.get("kcal_per_100g",   150.0))
        feats["density_g_cm3"]   = float(nutrition_info.get("density_g_cm3",   0.80))
        feats["class_median_weight"] = float(self._class_medians.get(class_name, 100.0))
        feats["class_mean_weight"]   = float(self._class_means.get(class_name,   100.0))
        feats["class_sample_count"]  = float(self._class_counts.get(class_name,   1))

        # ── Assemble feature matrix ────────────────────────────────────────────
        x_num = np.array([feats.get(c, _FEATURE_DEFAULTS.get(c, 0.0)) for c in _NUMERIC_COLS], dtype=np.float32)

        known_classes = set(self._le.classes_) if self._le else set()
        safe_cls      = class_name if class_name in known_classes else (self._le.classes_[0] if self._le else "unknown")
        cls_enc       = int(self._le.transform([safe_cls])[0]) if self._le else 0

        X = np.append(x_num, cls_enc).reshape(1, -1)

        # ── Run model ──────────────────────────────────────────────────────────
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                log_pred = self._model.predict(X)[0]
            pred_g = float(np.expm1(log_pred))

            if not np.isfinite(pred_g) or pred_g <= 0 or pred_g > 5000:
                raise ValueError(f"Out-of-range prediction: {pred_g}")

            return {
                "weight_g":      round(pred_g, 1),
                "weight_method": "learned_regression_v2",
                "confidence":    "high" if feats["class_sample_count"] >= 10 else "medium",
                "warning":       None,
            }

        except Exception as exc:
            log.warning("V2 model prediction failed for %s: %s — using fallback.", class_name, exc)

        # ── Class median fallback ──────────────────────────────────────────────
        if class_name in self._class_medians:
            return {
                "weight_g":      round(self._class_medians[class_name], 1),
                "weight_method": "class_median_fallback",
                "confidence":    "low",
                "warning":       f"Model failed; using class median for '{class_name}'.",
            }

        # ── Area heuristic (last resort) ───────────────────────────────────────
        return self._heuristic(class_name, area_px, img_w, nutrition_info)

    # ──────────────────────────────────────────────────────────────────────────
    # Legacy inference
    # ──────────────────────────────────────────────────────────────────────────

    def _predict_legacy(
        self,
        class_name: str,
        mask:       np.ndarray,
        img_shape:  tuple[int, int],
    ) -> dict[str, Any]:
        """Minimal feature set compatible with the original v1 model."""
        img_h, img_w = img_shape
        area_px      = int(mask.sum())
        img_area     = img_w * img_h

        try:
            X = np.array([[area_px, area_px / max(img_area, 1), img_w, img_h]], dtype=np.float32)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                pred_g = float(self._model.predict(X)[0])

            if not np.isfinite(pred_g) or pred_g <= 0:
                raise ValueError(f"Bad legacy prediction: {pred_g}")

            return {
                "weight_g":      round(pred_g, 1),
                "weight_method": "learned_regression_v1",
                "confidence":    "medium",
                "warning":       "Using legacy v1 model — upgrade to v2 for better accuracy.",
            }

        except Exception as exc:
            log.warning("Legacy model failed for %s: %s — using heuristic.", class_name, exc)
            return self._heuristic(class_name, area_px, img_w, {})

    # ──────────────────────────────────────────────────────────────────────────
    # Heuristic fallback
    # ──────────────────────────────────────────────────────────────────────────

    def _heuristic(
        self,
        class_name: str,
        area_px:    int,
        img_w:      int,
        nutrition_info: dict,
    ) -> dict[str, Any]:
        """
        Rough mass estimate: M = pixel_area_m² × height_m × density × 1e6 (cm³ → g).
        """
        px_m      = (_PLATE_DIAMETER_M / max(img_w, 1)) / _PLATE_FRACTION
        area_m2   = area_px * px_m ** 2
        density   = float(nutrition_info.get("density_g_cm3", _DEFAULT_DENSITY))
        mass_g    = area_m2 * _DEFAULT_FOOD_H_M * density * 1e6
        mass_g    = max(5.0, min(mass_g, 1500.0))

        return {
            "weight_g":      round(mass_g, 1),
            "weight_method": "heuristic",
            "confidence":    "low",
            "warning":       f"All model paths failed for '{class_name}'. Using area heuristic.",
        }

    # ──────────────────────────────────────────────────────────────────────────
    # Class info helpers
    # ──────────────────────────────────────────────────────────────────────────

    @property
    def version(self) -> str:
        return self._version

    def class_median(self, class_name: str) -> float | None:
        return self._class_medians.get(class_name)

    def known_classes(self) -> list[str]:
        return list(self._class_medians.keys())


# ──────────────────────────────────────────────────────────────────────────────
# Factory
# ──────────────────────────────────────────────────────────────────────────────

def load_weight_estimator(model_path: str | Path) -> WeightEstimator:
    """
    Load the weight estimator from disk, handling both V1 and V2 formats.

    Parameters
    ----------
    model_path : str | Path
        Path to the .pkl file (either legacy model or V2 dict artifact).

    Returns
    -------
    WeightEstimator
    """
    import joblib
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Weight estimator not found: {path}")

    artifact = joblib.load(path)
    return WeightEstimator(artifact)
