# BeFit Food Vision V2 — Weight Estimator V2

## What This Is

`scripts/train_weight_estimator_v2.py` is a standalone training script that
improves food weight estimation **without retraining YOLO**.

It reads the already-generated Nutrition5k YOLO dataset, extracts a rich
feature table from RGB masks + depth maps, and trains several ensemble
regressors, selecting the best by cross-validated MAE.

---

## Architecture

```
Nutrition5k metadata CSV
       │
       ├─── dish_id → ingredients → target_weight_g
       │
YOLO label files (.txt)
       │
       ├─── class_id, polygon → binary mask → geometry features
       │
Depth maps (depth_raw.png)
       │
       ├─── food-mask depth stats  (A/B groups)
       ├─── ring-region depth stats (C group)
       └─── height & volume proxies (D group)
       │
nutrition_mapping.json
       │
       └─── kcal_per_100g, density_g_cm3 (E group)
       │
       ▼
Feature table (40+ columns)  →  log1p(weight) regression
       │
       ├─── ExtraTreesRegressor
       ├─── RandomForestRegressor
       ├─── GradientBoostingRegressor
       └─── HistGradientBoostingRegressor
       │
       ▼
Best model (lowest CV-MAE)  →  weight_estimator_v2.pkl
```

---

## How to Run in Colab

### 1. Clone the repository

```bash
git clone https://github.com/arwenrommel5-prog/befit-food-vision-v2.git
cd befit-food-vision-v2
git checkout feature/weight-estimator-v2
```

### 2. Install requirements

```bash
pip install -r requirements.txt
```

### 3. Run training

```bash
python scripts/train_weight_estimator_v2.py \
  --root /content/befit_food_vision_v2_full \
  --baseline-mae 24.25 \
  --baseline-mape 63.642 \
  --baseline-r2 0.59 \
  --cv-folds 5 \
  --n-jobs -1
```

### 4. Test the new model

```bash
python scripts/test_weight_estimator_v2.py \
  --root /content/befit_food_vision_v2_full \
  --n-samples 20
```

### 5. Copy artifact if better (automatic)

The training script already copies `weight_estimator_v2.pkl` →
`weight_estimator.pkl` when the new model beats all three baseline thresholds.
To force-copy manually:

```bash
cp /content/befit_food_vision_v2_full/models/weight_estimator_v2.pkl \
   /content/befit_food_vision_v2_full/models/weight_estimator.pkl
```

---

## Expected Inputs

| Path | Description |
|------|-------------|
| `data/nutrition5k_raw/metadata/dish_metadata_*.csv` | Ground-truth ingredient weights |
| `data/nutrition5k_raw/imagery/realsense_overhead/<dish_id>/depth_raw.png` | 16-bit depth images |
| `data/yolo_items_nutrition5k/images/train|val/*.jpg` | RGB images |
| `data/yolo_items_nutrition5k/labels/train|val/*.txt` | YOLO seg labels |
| `labels/nutrition_mapping.json` | kcal/density per class |
| `labels/class_index.json` | class index |

---

## Expected Outputs

| Path | Description |
|------|-------------|
| `models/weight_estimator_v2.pkl` | New model artifact (dict format) |
| `models/weight_estimator.pkl` | Overwritten if new model is better |
| `outputs/weight_estimator_v2_report.json` | Global metrics report |
| `outputs/weight_estimator_v2_class_metrics.csv` | Per-class MAE/MAPE/R² |
| `outputs/weight_estimator_v2_predictions.csv` | Per-sample predictions |
| `outputs/weight_feature_table_v2.csv` | Full feature table |

---

## Metrics Explanation

| Metric | Description |
|--------|-------------|
| **MAE** | Mean Absolute Error in grams. Primary selection criterion. |
| **RMSE** | Root Mean Squared Error — penalises large errors more. |
| **MAPE** | Mean Absolute Percentage Error. Sensitive to small targets. |
| **SMAPE** | Symmetric MAPE — less sensitive to near-zero targets. |
| **WMAPE** | Weighted MAPE = total\_abs\_error / total\_weight. Best for skewed distributions. |
| **R²** | Coefficient of determination. 1.0 = perfect fit. |
| **Median AE** | Robust central tendency — not affected by outliers. |
| **p90 AE** | 90th percentile absolute error — characterises worst-case performance. |

---

## Model Selection Logic

1. Rank by **lowest cross-validated MAE** (primary)
2. Then by **lowest WMAPE** (secondary)
3. Then by **highest R²** (tertiary)

Target thresholds (improvement over baseline):

| Metric | Baseline | Target |
|--------|----------|--------|
| MAE    | 24.25 g  | < 20 g |
| MAPE   | 63.6 %   | < 45 % |
| R²     | 0.59     | > 0.70 |

---

## Artifact Format

The saved `.pkl` is a Python `dict` with:

```python
{
  "model":                sklearn estimator,
  "feature_cols":         list of 40+ feature column names,
  "categorical_cols":     ["class_id"],
  "numeric_cols":         list of numeric feature names,
  "target_transform":     "log1p/expm1",
  "label_encoder":        sklearn LabelEncoder,
  "metrics":              {...},
  "class_median_weights": {class_name: float},
  "class_mean_weights":   {class_name: float},
  "class_sample_counts":  {class_name: int},
  "version":              "2.0.0",
  "created_at":           ISO datetime string,
  "model_name":           "ExtraTreesRegressor" | ...,
  "notes":                str,
}
```

The `app/weight_estimator.py` module handles both this dict format and the
legacy plain-model format transparently.

---

## Inference Flow

```
predict(class_name, mask, img_shape, depth, nutrition_info)
   │
   ├─ Build 40-feature vector (with safe defaults for missing inputs)
   │
   ├─ Run model.predict() → expm1() → weight_g
   │
   ├─ If model fails → class_median_fallback
   │
   └─ If class unknown → area_heuristic (M = A × h × ρ)

Returns:
  {
    weight_g:      float,
    weight_method: "learned_regression_v2" | "class_median_fallback" | "heuristic",
    confidence:    "high" | "medium" | "low",
    warning:       str | None
  }
```

---

## Known Limitations

1. **Single-ingredient training data** — V2 models were trained on bootstrap
   single-ingredient dishes. Mixed-plate accuracy will degrade.

2. **Depth calibration** — Depth is normalised per-image (relative), not
   metric. Volume estimates are proportional, not absolute. Accuracy improves
   when a known reference (plate) is visible.

3. **Small items** — Olives, nuts, almonds, berries have very small mask areas.
   The model still struggles because the signal-to-noise ratio in depth is low
   for items < 30 g. Class median fallback helps prevent egregious errors.

4. **Class imbalance** — Rare classes have few training samples; their per-class
   R² can be low.

---

## Next Steps

### Mixed Plates
- Collect or generate multi-ingredient Nutrition5k dishes with individual
  ingredient polygon masks (via SAM or manual annotation).
- Re-run `train_weight_estimator_v2.py` with the expanded dataset.

### Better Depth Calibration
- Detect plate edge → compute pixel-to-mm scale → convert height_proxy to metric.
- Replace normalised depth with absolute depth in mm for the volume proxies.

### Small-item Specialist
- Train a separate lightweight model on classes with median weight < 40 g.
- Route inference to the specialist when `class_median_weight < 40`.

### YOLO Mask Quality
- Use SAM 2 to refine YOLO masks post-inference for better area/perimeter features.
