"""
scripts/train_weight_estimator_v2.py
=====================================
BeFit Food Vision V2 — Improved Weight Estimator Training Script.

This script builds a richer feature table from Nutrition5k RGB-D data and
YOLO segmentation labels (already generated), then trains and compares multiple
regression models to improve weight estimation.

NO YOLO RETRAINING is performed.

Usage (Colab):
    python scripts/train_weight_estimator_v2.py \\
        --root /content/befit_food_vision_v2_full \\
        --baseline-mae 24.25 \\
        --baseline-mape 63.642 \\
        --baseline-r2 0.59

Author : BeFit AI Team
Version: 2.0.0
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
import shutil
import sys
import warnings
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score
from sklearn.preprocessing import LabelEncoder
from tqdm import tqdm

warnings.filterwarnings("ignore", category=UserWarning)

# ──────────────────────────────────────────────────────────────────────────────
# Logging
# ──────────────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("befit.weight_v2")


# ──────────────────────────────────────────────────────────────────────────────
# SECTION 1 — CLI
# ──────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Train BeFit Weight Estimator V2",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--root",
        type=Path,
        default=Path("/content/befit_food_vision_v2_full"),
        help="Project root directory.",
    )
    p.add_argument("--baseline-mae",  type=float, default=24.25,  help="Old MAE baseline (grams).")
    p.add_argument("--baseline-mape", type=float, default=63.642, help="Old MAPE baseline (%%).")
    p.add_argument("--baseline-r2",   type=float, default=0.59,   help="Old R² baseline.")
    p.add_argument("--cv-folds",      type=int,   default=5,      help="Cross-validation folds.")
    p.add_argument("--n-jobs",        type=int,   default=-1,     help="Parallel jobs for sklearn.")
    p.add_argument("--seed",          type=int,   default=42,     help="Random seed.")
    p.add_argument(
        "--depth-clip-min", type=float, default=1.0,
        help="Minimum valid raw depth value (mm, pre-normalisation).",
    )
    p.add_argument(
        "--depth-clip-max", type=float, default=1200.0,
        help="Maximum valid raw depth value (mm, pre-normalisation).",
    )
    return p.parse_args()


# ──────────────────────────────────────────────────────────────────────────────
# SECTION 2 — Metadata parser
# ──────────────────────────────────────────────────────────────────────────────

def _normalise_name(raw: str) -> str:
    return raw.strip().lower().replace(" ", "_").replace("/", "_")


def load_nutrition5k_metadata(metadata_dir: Path) -> dict[str, dict]:
    """
    Parse all dish_metadata_*.csv files in *metadata_dir*.

    Returns
    -------
    dict  {dish_id: {"ingredients": [...], "total_calories": float, ...}}
    """
    dishes: dict[str, dict] = {}
    csv_files = sorted(metadata_dir.glob("dish_metadata_*.csv"))
    if not csv_files:
        log.warning("No dish_metadata_*.csv files found in %s", metadata_dir)
        return dishes

    for csv_path in csv_files:
        with csv_path.open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                dish_id = row.get("dish_id", "").strip()
                if not dish_id:
                    continue
                ingredients: list[dict] = []
                i = 1
                while True:
                    name_key  = f"ingr_{i}_name"
                    grams_key = f"ingr_{i}_grams"
                    if name_key not in row or not row.get(name_key, "").strip():
                        break
                    raw_name = row[name_key]
                    grams    = float(row.get(grams_key, 0) or 0)
                    ingredients.append({"name": _normalise_name(raw_name), "grams": grams})
                    i += 1
                dishes[dish_id] = {
                    "ingredients":    ingredients,
                    "total_calories": float(row.get("total_calories", 0) or 0),
                    "total_mass_g":   float(row.get("total_mass",    0) or 0),
                }
    log.info("Loaded metadata for %d dishes.", len(dishes))
    return dishes


# ──────────────────────────────────────────────────────────────────────────────
# SECTION 3 — Depth utilities
# ──────────────────────────────────────────────────────────────────────────────

def load_depth_map(depth_path: Path, clip_min: float, clip_max: float) -> np.ndarray | None:
    """
    Load a 16-bit depth PNG (Nutrition5k realsense_overhead depth_raw.png).

    Returns a float32 array normalised to [0, 1], or None on failure.
    Invalid/zero pixels are set to NaN before normalisation.
    """
    if not depth_path.exists():
        return None
    raw = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
    if raw is None or raw.ndim != 2:
        return None

    depth = raw.astype(np.float32)
    depth[depth <= 0] = np.nan
    depth = np.clip(depth, clip_min, clip_max)

    d_min = np.nanmin(depth)
    d_max = np.nanmax(depth)
    if d_max - d_min < 1.0:
        return None

    # Invert: closer objects → higher values.
    normed = 1.0 - (depth - d_min) / (d_max - d_min)
    return normed.astype(np.float32)


def depth_stats_in_mask(
    depth: np.ndarray, mask: np.ndarray
) -> dict[str, float]:
    """Extract depth statistics for pixels inside *mask*."""
    vals = depth[mask]
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return {k: np.nan for k in [
            "depth_mean", "depth_median", "depth_std", "depth_min", "depth_max",
            "depth_p10", "depth_p25", "depth_p75", "depth_p90", "depth_range",
        ]}
    return {
        "depth_mean":   float(np.mean(vals)),
        "depth_median": float(np.median(vals)),
        "depth_std":    float(np.std(vals)),
        "depth_min":    float(np.min(vals)),
        "depth_max":    float(np.max(vals)),
        "depth_p10":    float(np.percentile(vals, 10)),
        "depth_p25":    float(np.percentile(vals, 25)),
        "depth_p75":    float(np.percentile(vals, 75)),
        "depth_p90":    float(np.percentile(vals, 90)),
        "depth_range":  float(np.max(vals) - np.min(vals)),
    }


def depth_stats_ring(
    depth: np.ndarray,
    mask: np.ndarray,
    dilation_px: int = 20,
) -> dict[str, float]:
    """
    Compute depth statistics in a ring region around the food mask.
    The ring = dilated mask  minus  original mask  minus  NaN pixels.
    """
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (dilation_px * 2 + 1, dilation_px * 2 + 1)
    )
    dilated = cv2.dilate(mask.astype(np.uint8), kernel) > 0
    ring    = dilated & ~mask & np.isfinite(depth)

    vals = depth[ring]
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return {"ring_depth_mean": np.nan, "ring_depth_median": np.nan, "ring_depth_std": np.nan}
    return {
        "ring_depth_mean":   float(np.mean(vals)),
        "ring_depth_median": float(np.median(vals)),
        "ring_depth_std":    float(np.std(vals)),
    }


# ──────────────────────────────────────────────────────────────────────────────
# SECTION 4 — YOLO label parser
# ──────────────────────────────────────────────────────────────────────────────

def parse_yolo_seg_label(
    label_path: Path, img_w: int, img_h: int
) -> list[dict]:
    """
    Parse a YOLO segmentation label file (one polygon per line).

    Returns list of {class_id, mask, bbox, perimeter, circularity}.
    """
    if not label_path.exists():
        return []

    results = []
    for line in label_path.read_text().splitlines():
        parts = line.strip().split()
        if len(parts) < 7:
            continue
        cls_id  = int(parts[0])
        coords  = list(map(float, parts[1:]))
        if len(coords) % 2 != 0:
            continue

        xs = np.array(coords[0::2]) * img_w
        ys = np.array(coords[1::2]) * img_h
        pts = np.stack([xs, ys], axis=1).astype(np.float32)

        # Rasterise polygon → binary mask
        mask = np.zeros((img_h, img_w), dtype=np.uint8)
        cv2.fillPoly(mask, [pts.astype(np.int32)], 1)
        bool_mask = mask.astype(bool)

        # Geometry
        x1, y1 = int(xs.min()), int(ys.min())
        x2, y2 = int(xs.max()), int(ys.max())
        area_px = int(bool_mask.sum())
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        perimeter   = float(cv2.arcLength(contours[0], True)) if contours else 0.0
        circularity = (
            4 * math.pi * area_px / (perimeter ** 2)
            if perimeter > 0 else 0.0
        )

        results.append({
            "class_id":    cls_id,
            "mask":        bool_mask,
            "bbox":        (x1, y1, x2, y2),
            "area_px":     area_px,
            "perimeter":   perimeter,
            "circularity": min(circularity, 1.0),
        })
    return results


# ──────────────────────────────────────────────────────────────────────────────
# SECTION 5 — Feature extraction
# ──────────────────────────────────────────────────────────────────────────────

def extract_features(
    dish_id:       str,
    img_path:      Path,
    label_path:    Path,
    depth_path:    Path,
    metadata:      dict,
    nutrition_map: dict,
    class_names:   list[str],
    depth_clip_min: float,
    depth_clip_max: float,
    skip_counters: dict[str, int],
) -> list[dict]:
    """
    Build one feature row per food-item instance detected in the dish.

    For V2, each Nutrition5k dish has a single predominant ingredient
    (from bootstrap single-ingredient YOLO labels), so typically 1 row.
    """
    # ── Load image ─────────────────────────────────────────────────────────────
    img = cv2.imread(str(img_path))
    if img is None:
        skip_counters["missing_image"] += 1
        return []
    img_h, img_w = img.shape[:2]

    # ── Load YOLO labels ───────────────────────────────────────────────────────
    instances = parse_yolo_seg_label(label_path, img_w, img_h)
    if not instances:
        skip_counters["missing_label"] += 1
        return []

    # ── Load depth map ─────────────────────────────────────────────────────────
    depth = load_depth_map(depth_path, depth_clip_min, depth_clip_max)
    has_depth = depth is not None

    # ── Check metadata ─────────────────────────────────────────────────────────
    if dish_id not in metadata:
        skip_counters["missing_metadata"] += 1
        return []
    dish_meta  = metadata[dish_id]
    ingredients = dish_meta.get("ingredients", [])
    if not ingredients:
        skip_counters["missing_metadata"] += 1
        return []

    rows: list[dict] = []

    for inst_idx, inst in enumerate(instances):
        cls_id   = inst["class_id"]
        cls_name = class_names[cls_id] if cls_id < len(class_names) else f"cls_{cls_id}"
        mask     = inst["mask"]
        area_px  = inst["area_px"]
        x1, y1, x2, y2 = inst["bbox"]

        if area_px < 10:
            skip_counters["invalid_mask"] += 1
            continue

        # ── Target weight ──────────────────────────────────────────────────────
        # Match instance to ingredient by index; fall back to first ingredient.
        if inst_idx < len(ingredients):
            target_w = ingredients[inst_idx]["grams"]
        else:
            target_w = ingredients[0]["grams"]

        if target_w <= 0 or target_w > 2000:
            skip_counters["invalid_target"] += 1
            continue

        # ── A) Basic image/mask features ───────────────────────────────────────
        img_area    = img_w * img_h
        bbox_w      = max(x2 - x1, 1)
        bbox_h      = max(y2 - y1, 1)
        bbox_area   = bbox_w * bbox_h
        feat: dict[str, Any] = {
            "dish_id":          dish_id,
            "class_id":         cls_id,
            "class_name":       cls_name,
            "image_width":      img_w,
            "image_height":     img_h,
            "image_area":       img_area,
            "mask_area_px":     area_px,
            "mask_area_ratio":  area_px / img_area,
            "bbox_width":       bbox_w,
            "bbox_height":      bbox_h,
            "bbox_area":        bbox_area,
            "bbox_area_ratio":  bbox_area / img_area,
            "bbox_aspect_ratio": bbox_w / bbox_h,
            "perimeter":        inst["perimeter"],
            "circularity":      inst["circularity"],
        }

        # ── B) Depth features ──────────────────────────────────────────────────
        if has_depth:
            # Resize depth to match image if needed
            if depth.shape != (img_h, img_w):
                depth_resized = cv2.resize(
                    depth, (img_w, img_h), interpolation=cv2.INTER_LINEAR
                )
            else:
                depth_resized = depth

            food_stats = depth_stats_in_mask(depth_resized, mask)
            ring_stats = depth_stats_ring(depth_resized, mask)
        else:
            food_stats = {k: np.nan for k in [
                "depth_mean", "depth_median", "depth_std", "depth_min", "depth_max",
                "depth_p10", "depth_p25", "depth_p75", "depth_p90", "depth_range",
            ]}
            ring_stats = {"ring_depth_mean": np.nan, "ring_depth_median": np.nan, "ring_depth_std": np.nan}

        feat.update(food_stats)
        feat.update(ring_stats)

        # ── D) Height / volume proxy features ─────────────────────────────────
        food_med   = feat["depth_median"]
        ring_med   = feat["ring_depth_median"]
        d_range    = feat["depth_range"]
        h_signed   = (ring_med - food_med) if (np.isfinite(ring_med) and np.isfinite(food_med)) else np.nan
        h_abs      = abs(h_signed) if np.isfinite(h_signed) else np.nan

        feat["height_proxy_signed"] = h_signed if np.isfinite(h_signed) else 0.0
        feat["height_proxy_abs"]    = h_abs    if np.isfinite(h_abs)    else 0.0
        feat["volume_proxy_1"]      = area_px    * feat["height_proxy_abs"]
        feat["volume_proxy_2"]      = bbox_area  * feat["height_proxy_abs"]
        feat["volume_proxy_3"]      = feat["mask_area_ratio"] * feat["height_proxy_abs"]
        feat["volume_proxy_4"]      = area_px    * (d_range if np.isfinite(d_range) else 0.0)
        feat["volume_proxy_5"]      = feat["bbox_area_ratio"] * (d_range if np.isfinite(d_range) else 0.0)

        # ── E) Class / nutrition features ──────────────────────────────────────
        nm = nutrition_map.get(cls_name, {})
        feat["kcal_per_100g"]   = float(nm.get("kcal_per_100g",  150.0))
        feat["density_g_cm3"]   = float(nm.get("density_g_cm3",  0.80))

        # Placeholder; filled after aggregation
        feat["class_median_weight"] = np.nan
        feat["class_mean_weight"]   = np.nan
        feat["class_sample_count"]  = np.nan

        # ── Target ─────────────────────────────────────────────────────────────
        feat["target_weight_g"] = target_w

        rows.append(feat)

    return rows


# ──────────────────────────────────────────────────────────────────────────────
# SECTION 6 — Dataset builder
# ──────────────────────────────────────────────────────────────────────────────

def build_feature_table(
    root:          Path,
    metadata:      dict,
    nutrition_map: dict,
    class_names:   list[str],
    depth_clip_min: float,
    depth_clip_max: float,
) -> pd.DataFrame:
    """
    Iterate over all YOLO-labelled images (train + val) and build the feature table.
    """
    yolo_root  = root / "data" / "yolo_items_nutrition5k"
    depth_root = root / "data" / "nutrition5k_raw" / "imagery" / "realsense_overhead"

    skip_counters: dict[str, int] = defaultdict(int)
    all_rows: list[dict] = []

    for split in ("train", "val"):
        img_dir   = yolo_root / "images" / split
        label_dir = yolo_root / "labels" / split

        if not img_dir.exists():
            log.warning("Image directory not found: %s", img_dir)
            continue

        img_paths = sorted(img_dir.glob("*.jpg")) + sorted(img_dir.glob("*.png"))
        log.info("Processing %s split — %d images …", split, len(img_paths))

        for img_path in tqdm(img_paths, desc=f"  {split}", unit="img"):
            dish_id    = img_path.stem
            label_path = label_dir / (dish_id + ".txt")
            depth_path = depth_root / dish_id / "depth_raw.png"

            rows = extract_features(
                dish_id       = dish_id,
                img_path      = img_path,
                label_path    = label_path,
                depth_path    = depth_path,
                metadata      = metadata,
                nutrition_map = nutrition_map,
                class_names   = class_names,
                depth_clip_min = depth_clip_min,
                depth_clip_max = depth_clip_max,
                skip_counters = skip_counters,
            )
            all_rows.extend(rows)

    log.info("Skip counters: %s", dict(skip_counters))
    log.info("Total valid rows collected: %d", len(all_rows))

    if not all_rows:
        raise RuntimeError("Feature table is empty — check data paths and metadata.")

    df = pd.DataFrame(all_rows)

    # ── Fill class-level stats ──────────────────────────────────────────────────
    class_stats = (
        df.groupby("class_name")["target_weight_g"]
        .agg(["median", "mean", "count"])
        .rename(columns={"median": "class_median_weight", "mean": "class_mean_weight", "count": "class_sample_count"})
    )
    df = df.drop(columns=["class_median_weight", "class_mean_weight", "class_sample_count"])
    df = df.merge(class_stats, on="class_name", how="left")

    return df


# ──────────────────────────────────────────────────────────────────────────────
# SECTION 7 — Metrics
# ──────────────────────────────────────────────────────────────────────────────

def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute comprehensive regression metrics."""
    y_true = np.array(y_true, dtype=np.float64)
    y_pred = np.clip(np.array(y_pred, dtype=np.float64), 0, None)

    abs_err = np.abs(y_true - y_pred)
    mae     = float(np.mean(abs_err))
    rmse    = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2      = float(r2_score(y_true, y_pred))
    med_ae  = float(np.median(abs_err))
    p90_ae  = float(np.percentile(abs_err, 90))

    # MAPE (skip zero-target rows)
    nonzero   = y_true > 0
    mape      = float(np.mean(abs_err[nonzero] / y_true[nonzero]) * 100) if nonzero.sum() else np.nan

    # SMAPE
    denom     = (np.abs(y_true) + np.abs(y_pred)) / 2
    smape_arr = np.where(denom > 0, abs_err / denom, 0.0)
    smape     = float(np.mean(smape_arr) * 100)

    # WMAPE
    wmape = float(np.sum(abs_err) / np.sum(np.abs(y_true)) * 100) if np.sum(np.abs(y_true)) > 0 else np.nan

    return {
        "mae_g":         round(mae,    3),
        "rmse_g":        round(rmse,   3),
        "mape_pct":      round(mape,   3),
        "smape_pct":     round(smape,  3),
        "wmape_pct":     round(wmape,  3),
        "r2":            round(r2,     4),
        "median_ae_g":   round(med_ae, 3),
        "p90_ae_g":      round(p90_ae, 3),
        "n_samples":     int(len(y_true)),
    }


def compute_per_class_metrics(
    df: pd.DataFrame, y_pred: np.ndarray
) -> pd.DataFrame:
    """Compute per-class metrics."""
    records = []
    df = df.copy()
    df["_pred"] = y_pred

    for cls_name, grp in df.groupby("class_name"):
        y_t = grp["target_weight_g"].values
        y_p = grp["_pred"].values
        abs_err = np.abs(y_t - y_p)
        mae  = float(np.mean(abs_err))
        mape = float(np.mean(abs_err[y_t > 0] / y_t[y_t > 0]) * 100) if (y_t > 0).sum() else np.nan
        r2_c = float(r2_score(y_t, y_p)) if len(y_t) > 1 else np.nan
        records.append({
            "class_name":          cls_name,
            "sample_count":        len(grp),
            "mae_g":               round(mae,  2),
            "mape_percent":        round(mape, 2),
            "r2":                  round(r2_c, 4) if np.isfinite(r2_c) else None,
            "median_target_weight": round(float(np.median(y_t)), 2),
            "median_pred_weight":   round(float(np.median(y_p)), 2),
        })

    return pd.DataFrame(records).sort_values("mae_g", ascending=True)


# ──────────────────────────────────────────────────────────────────────────────
# SECTION 8 — Model training
# ──────────────────────────────────────────────────────────────────────────────

CANDIDATE_MODELS: dict[str, Any] = {
    "ExtraTreesRegressor": ExtraTreesRegressor(
        n_estimators=400, min_samples_leaf=2, max_features="sqrt",
        random_state=42, n_jobs=-1,
    ),
    "RandomForestRegressor": RandomForestRegressor(
        n_estimators=400, min_samples_leaf=2, max_features="sqrt",
        random_state=42, n_jobs=-1,
    ),
    "GradientBoostingRegressor": GradientBoostingRegressor(
        n_estimators=300, learning_rate=0.05, max_depth=5,
        subsample=0.8, random_state=42,
    ),
    "HistGradientBoostingRegressor": HistGradientBoostingRegressor(
        max_iter=400, learning_rate=0.05, max_depth=6,
        min_samples_leaf=10, random_state=42,
    ),
}

# Feature columns used for training (subset of all df columns)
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
_CATEGORICAL_COLS = ["class_id"]


def prepare_X(df: pd.DataFrame, le: LabelEncoder | None) -> tuple[np.ndarray, LabelEncoder]:
    """Build the numeric feature matrix. NaN filled with column medians."""
    X_num = df[_NUMERIC_COLS].copy()
    X_num = X_num.fillna(X_num.median())

    if le is None:
        le = LabelEncoder()
        cls_encoded = le.fit_transform(df["class_name"].astype(str))
    else:
        cls_encoded = le.transform(df["class_name"].astype(str))

    X = np.hstack([X_num.values, cls_encoded.reshape(-1, 1)]).astype(np.float32)
    return X, le


def train_and_evaluate(
    df:        pd.DataFrame,
    cv_folds:  int,
    n_jobs:    int,
    seed:      int,
) -> tuple[Any, str, dict, LabelEncoder]:
    """
    Train all candidate models with cross-validation on log1p(target).
    Returns the best model, its name, its metrics, and the fitted LabelEncoder.
    """
    y_log = np.log1p(df["target_weight_g"].values.astype(np.float64))

    # Fit LabelEncoder on all classes
    le = LabelEncoder()
    le.fit(df["class_name"].astype(str))
    X, le = prepare_X(df, le)

    kf = KFold(n_splits=cv_folds, shuffle=True, random_state=seed)

    results: list[dict] = []
    fitted_models: dict[str, Any] = {}

    for name, model in CANDIDATE_MODELS.items():
        log.info("  Training %s …", name)
        # Cross-validate
        cv_maes: list[float] = []
        for fold_idx, (tr_idx, val_idx) in enumerate(kf.split(X)):
            X_tr, X_val = X[tr_idx], X[val_idx]
            y_tr, y_val = y_log[tr_idx], y_log[val_idx]
            model.fit(X_tr, y_tr)
            preds = np.expm1(model.predict(X_val))
            true  = np.expm1(y_val)
            cv_maes.append(mean_absolute_error(true, preds))

        # Refit on full data
        model.fit(X, y_log)
        full_preds = np.expm1(model.predict(X))
        metrics = compute_metrics(np.expm1(y_log), full_preds)
        metrics["cv_mae_mean"] = round(float(np.mean(cv_maes)), 3)
        metrics["cv_mae_std"]  = round(float(np.std(cv_maes)),  3)

        log.info(
            "    %s — MAE=%.2fg  MAPE=%.2f%%  R²=%.4f  CV-MAE=%.2f±%.2f",
            name, metrics["mae_g"], metrics["mape_pct"], metrics["r2"],
            metrics["cv_mae_mean"], metrics["cv_mae_std"],
        )

        results.append({"name": name, "metrics": metrics})
        fitted_models[name] = model

    # ── Select best model ──────────────────────────────────────────────────────
    # Primary: lowest CV-MAE; secondary: lowest WMAPE; tertiary: highest R².
    results.sort(
        key=lambda r: (
            r["metrics"]["cv_mae_mean"],
            r["metrics"]["wmape_pct"],
            -r["metrics"]["r2"],
        )
    )
    best_name    = results[0]["name"]
    best_metrics = results[0]["metrics"]
    best_model   = fitted_models[best_name]

    log.info("✅  Best model: %s", best_name)
    return best_model, best_name, best_metrics, le


# ──────────────────────────────────────────────────────────────────────────────
# SECTION 9 — Main
# ──────────────────────────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()
    root = args.root

    log.info("=" * 60)
    log.info("BeFit Weight Estimator V2 — Training")
    log.info("Root: %s", root)
    log.info("=" * 60)

    # ── Resolve paths ──────────────────────────────────────────────────────────
    metadata_dir   = root / "data" / "nutrition5k_raw" / "metadata"
    nutrition_map_path = root / "labels" / "nutrition_mapping.json"
    outputs_dir    = root / "outputs"
    models_dir     = root / "models"
    outputs_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    # ── Load nutrition mapping ─────────────────────────────────────────────────
    nutrition_map: dict = {}
    if nutrition_map_path.exists():
        nutrition_map = json.loads(nutrition_map_path.read_text())
        log.info("Loaded nutrition_mapping.json (%d entries).", len(nutrition_map))
    else:
        log.warning("nutrition_mapping.json not found — density/kcal features will use defaults.")

    # ── Load class names ───────────────────────────────────────────────────────
    class_names: list[str] = []
    class_index_path = root / "labels" / "class_index.json"
    if class_index_path.exists():
        ci = json.loads(class_index_path.read_text())
        class_names = ci.get("idx_to_class", ci.get("names", []))
        log.info("Loaded %d class names.", len(class_names))
    else:
        log.warning("class_index.json not found — class names will be idx-based.")

    # ── Load metadata ──────────────────────────────────────────────────────────
    metadata = load_nutrition5k_metadata(metadata_dir)

    # ── Build feature table ────────────────────────────────────────────────────
    log.info("Building feature table …")
    df = build_feature_table(
        root           = root,
        metadata       = metadata,
        nutrition_map  = nutrition_map,
        class_names    = class_names,
        depth_clip_min = args.depth_clip_min,
        depth_clip_max = args.depth_clip_max,
    )

    # ── Final data cleaning ────────────────────────────────────────────────────
    before = len(df)
    df = df.dropna(subset=["target_weight_g"])
    df = df[df["target_weight_g"].between(1, 2000, inclusive="both")]
    df = df[np.isfinite(df[_NUMERIC_COLS].values).all(axis=1)]
    log.info("Rows after final cleaning: %d / %d", len(df), before)

    if len(df) < 50:
        log.error("Too few samples (%d) — aborting.", len(df))
        sys.exit(1)

    # ── Save feature table ─────────────────────────────────────────────────────
    feat_table_path = outputs_dir / "weight_feature_table_v2.csv"
    df.drop(columns=["dish_id"], errors="ignore").to_csv(feat_table_path, index=False)
    log.info("Feature table saved → %s", feat_table_path)

    # ── Train models ───────────────────────────────────────────────────────────
    log.info("Training candidate models …")
    best_model, best_name, best_metrics, le = train_and_evaluate(
        df       = df,
        cv_folds = args.cv_folds,
        n_jobs   = args.n_jobs,
        seed     = args.seed,
    )

    # ── Final predictions on full set ─────────────────────────────────────────
    X_full, _ = prepare_X(df, le)
    y_pred_full = np.expm1(best_model.predict(X_full))
    y_pred_full = np.clip(y_pred_full, 0, 3000)

    # ── Per-class metrics ──────────────────────────────────────────────────────
    class_metrics_df = compute_per_class_metrics(df, y_pred_full)

    # ── Class-level fallback stats ─────────────────────────────────────────────
    class_median_weights = df.groupby("class_name")["target_weight_g"].median().to_dict()
    class_mean_weights   = df.groupby("class_name")["target_weight_g"].mean().to_dict()
    class_sample_counts  = df.groupby("class_name")["target_weight_g"].count().to_dict()

    # ── Compare with baseline ──────────────────────────────────────────────────
    beats_baseline = (
        best_metrics["mae_g"]   < args.baseline_mae
        and best_metrics["mape_pct"] < args.baseline_mape
        and best_metrics["r2"]       > args.baseline_r2
    )
    log.info("Baseline → MAE=%.2fg  MAPE=%.2f%%  R²=%.4f", args.baseline_mae, args.baseline_mape, args.baseline_r2)
    log.info("New model → MAE=%.2fg  MAPE=%.2f%%  R²=%.4f", best_metrics["mae_g"], best_metrics["mape_pct"], best_metrics["r2"])
    log.info("Beats baseline: %s", beats_baseline)

    # ── Build artifact ────────────────────────────────────────────────────────
    artifact = {
        "model":                best_model,
        "feature_cols":         _NUMERIC_COLS + ["class_name"],
        "categorical_cols":     _CATEGORICAL_COLS,
        "numeric_cols":         _NUMERIC_COLS,
        "target_transform":     "log1p/expm1",
        "label_encoder":        le,
        "metrics":              best_metrics,
        "class_median_weights": class_median_weights,
        "class_mean_weights":   class_mean_weights,
        "class_sample_counts":  {k: int(v) for k, v in class_sample_counts.items()},
        "version":              "2.0.0",
        "created_at":           datetime.now(timezone.utc).isoformat(),
        "model_name":           best_name,
        "notes":                (
            "Trained on Nutrition5k single-ingredient bootstrap dishes. "
            "Depth features from realsense_overhead depth_raw.png. "
            "Log1p target transform. "
            f"Beats baseline: {beats_baseline}."
        ),
    }

    v2_path = models_dir / "weight_estimator_v2.pkl"
    joblib.dump(artifact, v2_path)
    log.info("Artifact saved → %s", v2_path)

    if beats_baseline:
        prod_path = models_dir / "weight_estimator.pkl"
        shutil.copy2(v2_path, prod_path)
        log.info("✅  New model is better — also saved to %s", prod_path)
    else:
        log.warning("⚠️  New model did not beat baseline — NOT overwriting weight_estimator.pkl")

    # ── Save reports ───────────────────────────────────────────────────────────
    report = {
        "version":         "2.0.0",
        "best_model_name": best_name,
        "beats_baseline":  beats_baseline,
        "baseline":        {"mae_g": args.baseline_mae, "mape_pct": args.baseline_mape, "r2": args.baseline_r2},
        "new_model":       best_metrics,
        "target_thresholds": {"mae_g": 20.0, "mape_pct": 45.0, "r2": 0.70},
        "created_at":      artifact["created_at"],
    }
    report_path = outputs_dir / "weight_estimator_v2_report.json"
    report_path.write_text(json.dumps(report, indent=2))
    log.info("Report saved → %s", report_path)

    class_metrics_path = outputs_dir / "weight_estimator_v2_class_metrics.csv"
    class_metrics_df.to_csv(class_metrics_path, index=False)
    log.info("Class metrics saved → %s", class_metrics_path)

    preds_df = df[["dish_id", "class_name", "target_weight_g"]].copy()
    preds_df["predicted_weight_g"] = np.round(y_pred_full, 2)
    preds_df["abs_error_g"]        = np.abs(preds_df["target_weight_g"] - preds_df["predicted_weight_g"]).round(2)
    preds_path = outputs_dir / "weight_estimator_v2_predictions.csv"
    preds_df.to_csv(preds_path, index=False)
    log.info("Predictions saved → %s", preds_path)

    log.info("=" * 60)
    log.info("Done. Summary:")
    log.info("  MAE         : %.2f g  (target < 20 g)", best_metrics["mae_g"])
    log.info("  MAPE        : %.2f %%  (target < 45 %%)", best_metrics["mape_pct"])
    log.info("  R²          : %.4f  (target > 0.70)", best_metrics["r2"])
    log.info("  WMAPE       : %.2f %%", best_metrics["wmape_pct"])
    log.info("  Median AE   : %.2f g", best_metrics["median_ae_g"])
    log.info("  p90 AE      : %.2f g", best_metrics["p90_ae_g"])
    log.info("  Beats baseline : %s", beats_baseline)
    log.info("=" * 60)


if __name__ == "__main__":
    main()
