import argparse
import json
from pathlib import Path
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor, HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except Exception:
    HAS_XGB = False


BASELINE_V2 = {
    "mae_g": 19.78,
    "mape_percent": 26.97,
    "r2": 0.6887,
    "median_ae_g": 12.21,
    "p90_ae_g": 38.08,
}


def calc_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    abs_err = np.abs(y_true - y_pred)

    valid = y_true > 1e-6
    mape = np.mean(abs_err[valid] / y_true[valid]) * 100 if valid.any() else np.nan
    smape = np.mean(abs_err[valid] / ((np.abs(y_true[valid]) + np.abs(y_pred[valid])) / 2)) * 100 if valid.any() else np.nan
    wmape = np.sum(abs_err) / max(np.sum(np.abs(y_true)), 1e-6) * 100

    return {
        "samples": int(len(y_true)),
        "mae_g": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "rmse_g": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 4),
        "mape_percent": round(float(mape), 4),
        "smape_percent": round(float(smape), 4),
        "wmape_percent": round(float(wmape), 4),
        "r2": round(float(r2_score(y_true, y_pred)), 4) if len(y_true) >= 2 else None,
        "median_ae_g": round(float(np.median(abs_err)), 4),
        "p90_ae_g": round(float(np.percentile(abs_err, 90)), 4),
    }


def clean_table(df):
    df = df.copy()
    df = df.replace([np.inf, -np.inf], np.nan)

    if "target_weight_g" not in df.columns:
        raise RuntimeError("target_weight_g column not found")

    df = df.dropna(subset=["target_weight_g"])
    df = df[(df["target_weight_g"] > 0) & (df["target_weight_g"] <= 2000)]

    if "split" not in df.columns:
        df["split"] = "train"

    if "class_name" not in df.columns:
        df["class_name"] = "unknown"

    drop_cols = {
        "target_weight_g",
        "scene_id",
        "object_key",
        "model_label",
        "rgb_zip_path",
        "depth_zip_path",
        "mask_zip_path",
    }

    categorical_cols = [
        "class_name",
        "dataset_source",
    ]
    categorical_cols = [c for c in categorical_cols if c in df.columns]

    numeric_cols = []
    for c in df.columns:
        if c in drop_cols or c in categorical_cols or c == "split":
            continue
        if pd.api.types.is_numeric_dtype(df[c]):
            numeric_cols.append(c)

    for c in numeric_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    medians = df[numeric_cols].median(numeric_only=True).fillna(0.0)
    df[numeric_cols] = df[numeric_cols].fillna(medians).fillna(0.0)

    for c in categorical_cols:
        df[c] = df[c].astype(str).fillna("unknown")

    # class stats from train only will be added later
    return df, numeric_cols, categorical_cols, medians.to_dict()



def add_class_stats(train_df, other_df):
    stat_cols = ["class_median_weight", "class_mean_weight", "class_sample_count"]

    # Avoid duplicate columns if this function is called more than once.
    train_base = train_df.drop(columns=[c for c in stat_cols if c in train_df.columns], errors="ignore").copy()
    other_base = other_df.drop(columns=[c for c in stat_cols if c in other_df.columns], errors="ignore").copy()

    stats = train_base.groupby("class_name")["target_weight_g"].agg(["median", "mean", "count"]).reset_index()
    stats = stats.rename(columns={
        "median": "class_median_weight",
        "mean": "class_mean_weight",
        "count": "class_sample_count",
    })

    global_median = float(train_base["target_weight_g"].median())
    global_mean = float(train_base["target_weight_g"].mean())

    def merge_stats(df):
        out = df.drop(columns=[c for c in stat_cols if c in df.columns], errors="ignore").copy()
        out = out.merge(stats, on="class_name", how="left")
        out["class_median_weight"] = out["class_median_weight"].fillna(global_median)
        out["class_mean_weight"] = out["class_mean_weight"].fillna(global_mean)
        out["class_sample_count"] = out["class_sample_count"].fillna(0)
        return out

    return merge_stats(train_base), merge_stats(other_base), stats


def encode(train_df, val_df, test_df, numeric_cols, categorical_cols):
    # class stats columns added after cleaning
    for c in ["class_median_weight", "class_mean_weight", "class_sample_count"]:
        if c not in numeric_cols and c in train_df.columns:
            numeric_cols.append(c)

    feature_cols_raw = numeric_cols + categorical_cols

    all_x = pd.concat([
        train_df[feature_cols_raw],
        val_df[feature_cols_raw],
        test_df[feature_cols_raw],
    ], ignore_index=True)

    all_enc = pd.get_dummies(all_x, columns=categorical_cols, dummy_na=False)

    n_train = len(train_df)
    n_val = len(val_df)

    x_train = all_enc.iloc[:n_train].astype(float)
    x_val = all_enc.iloc[n_train:n_train+n_val].astype(float)
    x_test = all_enc.iloc[n_train+n_val:].astype(float)

    return x_train, x_val, x_test, list(all_enc.columns), numeric_cols, categorical_cols


def train_one(name, model, x_train, y_train, x_val, y_val):
    y_train_log = np.log1p(y_train)
    model.fit(x_train, y_train_log)

    pred = np.expm1(model.predict(x_val))
    pred = np.clip(pred, 1, 2000)

    m = calc_metrics(y_val, pred)
    m["model"] = name
    return model, pred, m


def per_class_metrics(df, pred_col):
    rows = []
    for cls, g in df.groupby("class_name"):
        if len(g) < 2:
            continue
        m = calc_metrics(g["target_weight_g"].values, g[pred_col].values)
        m["class_name"] = cls
        rows.append(m)
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values("mae_g")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--use-gpu", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    root = Path(args.root)
    models_dir = root / "models"
    outputs_dir = root / "outputs"
    models_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("BeFit Depth Weight Estimator V3 — NutritionVerse")
    print("CSV:", args.csv)
    print("Root:", root)
    print("=" * 70)

    df = pd.read_csv(args.csv)
    print("Loaded:", df.shape)

    df, numeric_cols, categorical_cols, medians = clean_table(df)

    train_df = df[df["split"].astype(str).str.lower().eq("train")].copy()
    val_df = df[df["split"].astype(str).str.lower().eq("val")].copy()
    test_df = df[df["split"].astype(str).str.lower().eq("test")].copy()

    if len(train_df) < 50 or len(val_df) < 20:
        raise RuntimeError("Too few train/val rows. Need a larger feature table.")

    train_df, val_df, class_stats = add_class_stats(train_df, val_df)
    _, test_df, _ = add_class_stats(train_df, test_df)

    x_train, x_val, x_test, encoded_cols, numeric_cols, categorical_cols = encode(
        train_df, val_df, test_df, numeric_cols, categorical_cols
    )

    y_train = train_df["target_weight_g"].astype(float).values
    y_val = val_df["target_weight_g"].astype(float).values
    y_test = test_df["target_weight_g"].astype(float).values if len(test_df) else np.array([])

    print("Train:", x_train.shape, "Val:", x_val.shape, "Test:", x_test.shape)
    print("Classes:", df["class_name"].nunique())
    print("Splits:")
    print(df["split"].value_counts())

    candidates = {
        "ExtraTrees": ExtraTreesRegressor(
            n_estimators=700,
            max_depth=None,
            min_samples_leaf=2,
            random_state=args.seed,
            n_jobs=-1,
        ),
        "RandomForest": RandomForestRegressor(
            n_estimators=600,
            max_depth=26,
            min_samples_leaf=2,
            random_state=args.seed,
            n_jobs=-1,
        ),
        "GradientBoosting": GradientBoostingRegressor(
            n_estimators=700,
            learning_rate=0.035,
            max_depth=4,
            random_state=args.seed,
        ),
        "HistGradientBoosting": HistGradientBoostingRegressor(
            max_iter=800,
            learning_rate=0.035,
            max_leaf_nodes=31,
            l2_regularization=0.01,
            random_state=args.seed,
        ),
    }

    if HAS_XGB:
        params = dict(
            n_estimators=1400,
            max_depth=7,
            learning_rate=0.025,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="reg:squarederror",
            random_state=args.seed,
            n_jobs=-1,
            eval_metric="rmse",
            tree_method="hist",
        )
        if args.use_gpu:
            params["device"] = "cuda"
        candidates["XGBoost_GPU" if args.use_gpu else "XGBoost_CPU"] = XGBRegressor(**params)

    results = []
    trained = {}
    val_preds = {}

    for name, model in candidates.items():
        print(f"\nTraining {name} ...")
        try:
            fitted, pred, m = train_one(name, model, x_train, y_train, x_val, y_val)
            print(m)
            trained[name] = fitted
            val_preds[name] = pred
            results.append(m)
        except Exception as e:
            print("FAILED:", name, e)

    if not results:
        raise RuntimeError("No model trained successfully.")

    results_df = pd.DataFrame(results).sort_values(
        ["mae_g", "mape_percent", "r2"],
        ascending=[True, True, False]
    )

    best = results_df.iloc[0].to_dict()
    best_name = best["model"]
    best_model = trained[best_name]

    val_df = val_df.copy()
    val_df["predicted_weight_g"] = val_preds[best_name]
    val_df["abs_error_g"] = (val_df["target_weight_g"] - val_df["predicted_weight_g"]).abs()
    val_df["ape_percent"] = val_df["abs_error_g"] / val_df["target_weight_g"].clip(lower=1) * 100

    test_metrics = None
    test_pred = None
    if len(test_df):
        test_pred = np.expm1(best_model.predict(x_test))
        test_pred = np.clip(test_pred, 1, 2000)
        test_metrics = calc_metrics(y_test, test_pred)
        test_metrics["model"] = best_name

    class_metrics = per_class_metrics(val_df, "predicted_weight_g")

    beats_v2 = (
        best["mae_g"] < BASELINE_V2["mae_g"]
        and best["mape_percent"] < BASELINE_V2["mape_percent"]
        and best["r2"] > BASELINE_V2["r2"]
        and best["median_ae_g"] < BASELINE_V2["median_ae_g"]
    )

    artifact = {
        "version": "3.0.0-nutritionverse-depth",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model": best_model,
        "model_name": best_name,
        "metrics_val": best,
        "metrics_test": test_metrics,
        "all_results": results,
        "feature_cols": encoded_cols,
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols,
        "numeric_medians": medians,
        "target_transform": "log1p",
        "class_stats": class_stats.to_dict(orient="records"),
        "baseline_v2": BASELINE_V2,
        "beats_v2_on_val": beats_v2,
        "notes": "Depth Weight Estimator V3 trained on NutritionVerse RGB+depth+amodal masks. Synthetic dataset; validate on real Nutrition5k before production replacement.",
    }

    model_path = models_dir / "weight_estimator_depth_v3.pkl"
    report_path = outputs_dir / "weight_estimator_depth_v3_report.json"
    results_path = outputs_dir / "weight_estimator_depth_v3_results.csv"
    pred_path = outputs_dir / "weight_estimator_depth_v3_predictions.csv"
    class_path = outputs_dir / "weight_estimator_depth_v3_class_metrics.csv"

    joblib.dump(artifact, model_path)
    results_df.to_csv(results_path, index=False)
    val_df.to_csv(pred_path, index=False)
    class_metrics.to_csv(class_path, index=False)

    report = {k: v for k, v in artifact.items() if k != "model"}
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n" + "=" * 70)
    print("DONE ✅")
    print("Best model:", best_name)
    print("Validation metrics:", best)
    print("Test metrics:", test_metrics)
    print("Beats V2 baseline on validation:", beats_v2)
    print("Saved model:", model_path)
    print("Saved report:", report_path)
    print("Saved predictions:", pred_path)
    print("=" * 70)


if __name__ == "__main__":
    main()
