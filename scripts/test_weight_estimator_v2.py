"""
scripts/test_weight_estimator_v2.py
=====================================
BeFit Food Vision V2 — Weight Estimator Validation Script.

Loads the saved weight_estimator_v2.pkl artifact, runs predictions on the
saved feature/predictions CSV, and prints a concise metrics + sample report.

Usage:
    python scripts/test_weight_estimator_v2.py \\
        --root /content/befit_food_vision_v2_full

Author : BeFit AI Team
Version: 2.0.0
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("befit.test_weight_v2")

# Must match train script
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


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Test BeFit Weight Estimator V2",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--root", type=Path, default=Path("/content/befit_food_vision_v2_full"))
    p.add_argument("--n-samples", type=int, default=10, help="Sample predictions to display.")
    return p.parse_args()


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    abs_err = np.abs(y_true - y_pred)
    nonzero = y_true > 0
    mape    = float(np.mean(abs_err[nonzero] / y_true[nonzero]) * 100) if nonzero.sum() else float("nan")
    wmape   = float(np.sum(abs_err) / np.sum(np.abs(y_true)) * 100)
    denom   = (np.abs(y_true) + np.abs(y_pred)) / 2
    smape   = float(np.mean(np.where(denom > 0, abs_err / denom, 0)) * 100)
    return {
        "n_samples":   len(y_true),
        "mae_g":       round(float(np.mean(abs_err)), 3),
        "rmse_g":      round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 3),
        "mape_pct":    round(mape, 3),
        "smape_pct":   round(smape, 3),
        "wmape_pct":   round(wmape, 3),
        "r2":          round(float(r2_score(y_true, y_pred)), 4),
        "median_ae_g": round(float(np.median(abs_err)), 3),
        "p90_ae_g":    round(float(np.percentile(abs_err, 90)), 3),
    }


def main() -> None:
    args = parse_args()
    root = args.root

    # ── Load artifact ──────────────────────────────────────────────────────────
    model_path = root / "models" / "weight_estimator_v2.pkl"
    if not model_path.exists():
        log.error("Model not found: %s", model_path)
        raise SystemExit(1)

    artifact = joblib.load(model_path)
    log.info("Loaded artifact version=%s  model=%s", artifact.get("version"), artifact.get("model_name"))
    log.info("Created at: %s", artifact.get("created_at"))
    log.info("Notes: %s", artifact.get("notes"))

    model = artifact["model"]
    le    = artifact["label_encoder"]

    # ── Load feature table ─────────────────────────────────────────────────────
    feat_path = root / "outputs" / "weight_feature_table_v2.csv"
    pred_path = root / "outputs" / "weight_estimator_v2_predictions.csv"

    if feat_path.exists():
        df = pd.read_csv(feat_path)
        log.info("Loaded feature table: %d rows, %d cols", len(df), len(df.columns))

        # Re-run inference
        missing_num = [c for c in _NUMERIC_COLS if c not in df.columns]
        if missing_num:
            log.warning("Missing numeric cols: %s — filling with 0", missing_num)
            for c in missing_num:
                df[c] = 0.0

        X_num = df[_NUMERIC_COLS].fillna(df[_NUMERIC_COLS].median())

        known_classes = set(le.classes_)
        cls_col = df["class_name"].astype(str).apply(
            lambda x: x if x in known_classes else le.classes_[0]
        )
        cls_enc = le.transform(cls_col).reshape(-1, 1)
        X = np.hstack([X_num.values, cls_enc]).astype(np.float32)

        y_pred = np.clip(np.expm1(model.predict(X)), 0, 3000)
        y_true = df["target_weight_g"].values

        metrics = compute_metrics(y_true, y_pred)

    elif pred_path.exists():
        log.info("Feature table not found — loading predictions CSV instead.")
        df = pd.read_csv(pred_path)
        y_true = df["target_weight_g"].values
        y_pred = df["predicted_weight_g"].values
        metrics = compute_metrics(y_true, y_pred)
        df["_pred"] = y_pred
    else:
        log.error("Neither feature table nor predictions CSV found.")
        raise SystemExit(1)

    # ── Print metrics ──────────────────────────────────────────────────────────
    print("\n" + "=" * 55)
    print("  BeFit Weight Estimator V2 — Validation Results")
    print("=" * 55)
    print(f"  Samples       : {metrics['n_samples']}")
    print(f"  MAE           : {metrics['mae_g']:.2f} g")
    print(f"  RMSE          : {metrics['rmse_g']:.2f} g")
    print(f"  MAPE          : {metrics['mape_pct']:.2f} %")
    print(f"  SMAPE         : {metrics['smape_pct']:.2f} %")
    print(f"  WMAPE         : {metrics['wmape_pct']:.2f} %")
    print(f"  R²            : {metrics['r2']:.4f}")
    print(f"  Median AE     : {metrics['median_ae_g']:.2f} g")
    print(f"  p90 AE        : {metrics['p90_ae_g']:.2f} g")
    print("=" * 55)

    # Targets
    met_mae  = metrics["mae_g"]   < 20.0
    met_mape = metrics["mape_pct"] < 45.0
    met_r2   = metrics["r2"]       > 0.70
    print(f"  Target MAE  < 20g   : {'✅' if met_mae  else '❌'}  ({metrics['mae_g']:.2f}g)")
    print(f"  Target MAPE < 45%   : {'✅' if met_mape else '❌'}  ({metrics['mape_pct']:.2f}%)")
    print(f"  Target R²   > 0.70  : {'✅' if met_r2   else '❌'}  ({metrics['r2']:.4f})")
    print("=" * 55)

    # ── Sample predictions ─────────────────────────────────────────────────────
    print(f"\n  Sample predictions (first {args.n_samples}):\n")
    col_w = 20
    header = (
        f"  {'dish_id':<18} {'class_name':<{col_w}} "
        f"{'true_g':>8} {'pred_g':>8} {'abs_err':>8}"
    )
    print(header)
    print("  " + "-" * (len(header) - 2))

    sample_df = df.head(args.n_samples)
    for _, row in sample_df.iterrows():
        dish_id  = str(row.get("dish_id", "—"))[:18]
        cls_name = str(row.get("class_name", "—"))[:col_w]
        true_w   = float(row.get("target_weight_g", 0))
        pred_w   = float(row.get("predicted_weight_g", y_pred[_] if "predicted_weight_g" not in row else row["predicted_weight_g"]))
        abs_e    = abs(true_w - pred_w)
        print(
            f"  {dish_id:<18} {cls_name:<{col_w}} "
            f"{true_w:>8.1f} {pred_w:>8.1f} {abs_e:>8.1f}"
        )

    print()


if __name__ == "__main__":
    main()
