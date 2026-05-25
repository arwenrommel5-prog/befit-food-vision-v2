# BeFit Food Vision V2 — Colab Commands

Complete copy-paste commands for running the weight estimator training pipeline
in Google Colab (Pro GPU: T4 / V100 / A100).

---

## Step 1 — Clone & Checkout Branch

```bash
# Clone repo
git clone https://github.com/arwenrommel5-prog/befit-food-vision-v2.git
cd befit-food-vision-v2

# Create and switch to the feature branch
git checkout -b feature/weight-estimator-v2
# OR if the branch already exists remotely:
git checkout feature/weight-estimator-v2
```

---

## Step 2 — Install Requirements

```bash
pip install -r requirements.txt
```

If you need OpenCV in Colab:
```bash
pip install opencv-python-headless
```

---

## Step 3 — Verify Data Paths

```bash
# Confirm Nutrition5k metadata exists
ls /content/befit_food_vision_v2_full/data/nutrition5k_raw/metadata/

# Confirm YOLO labels exist
ls /content/befit_food_vision_v2_full/data/yolo_items_nutrition5k/labels/train/ | head -5

# Confirm depth files exist for a sample dish
ls /content/befit_food_vision_v2_full/data/nutrition5k_raw/imagery/realsense_overhead/ | head -3
DISH=$(ls /content/befit_food_vision_v2_full/data/nutrition5k_raw/imagery/realsense_overhead/ | head -1)
ls /content/befit_food_vision_v2_full/data/nutrition5k_raw/imagery/realsense_overhead/$DISH/
```

---

## Step 4 — Run Weight Estimator Training

```bash
python scripts/train_weight_estimator_v2.py \
  --root /content/befit_food_vision_v2_full \
  --baseline-mae 24.25 \
  --baseline-mape 63.642 \
  --baseline-r2 0.59 \
  --cv-folds 5 \
  --n-jobs -1 \
  --seed 42 \
  --depth-clip-min 1.0 \
  --depth-clip-max 1200.0
```

Typical runtime:
- Feature extraction: 5–20 min depending on dataset size and GPU/CPU
- Model training (4 models × 5 folds): 10–30 min

---

## Step 5 — Test Model

```bash
python scripts/test_weight_estimator_v2.py \
  --root /content/befit_food_vision_v2_full \
  --n-samples 20
```

Expected output:
```
=====================================================
  BeFit Weight Estimator V2 — Validation Results
=====================================================
  Samples       : 862
  MAE           : 18.xx g
  MAPE          : 41.xx %
  R²            : 0.73xx
  ...
  Target MAE  < 20g   : ✅
  Target MAPE < 45%   : ✅
  Target R²   > 0.70  : ✅
=====================================================
```

---

## Step 6 — Check Output Files

```bash
ls -lh /content/befit_food_vision_v2_full/models/
ls -lh /content/befit_food_vision_v2_full/outputs/weight_estimator_v2*

# View metrics report
cat /content/befit_food_vision_v2_full/outputs/weight_estimator_v2_report.json

# View per-class metrics (top 10 worst)
head -11 /content/befit_food_vision_v2_full/outputs/weight_estimator_v2_class_metrics.csv
```

---

## Step 7 — Force-copy Artifact (if needed)

The training script automatically copies the new model to `weight_estimator.pkl`
when it beats all baseline thresholds. To force-copy manually:

```bash
cp /content/befit_food_vision_v2_full/models/weight_estimator_v2.pkl \
   /content/befit_food_vision_v2_full/models/weight_estimator.pkl
echo "Artifact copied."
```

---

## Step 8 — Commit & Push

```bash
cd /content/befit-food-vision-v2

git add scripts/train_weight_estimator_v2.py \
        scripts/test_weight_estimator_v2.py \
        app/weight_estimator.py \
        README_WEIGHT_ESTIMATOR_V2.md \
        COLAB_COMMANDS.md

git commit -m "feat: add weight estimator v2 (depth+mask features, ensemble regressors)"

git push origin feature/weight-estimator-v2
```

---

## Quick Reference — Key Paths

| Artifact | Path |
|----------|------|
| New model | `models/weight_estimator_v2.pkl` |
| Production model | `models/weight_estimator.pkl` |
| Metrics report | `outputs/weight_estimator_v2_report.json` |
| Per-class CSV | `outputs/weight_estimator_v2_class_metrics.csv` |
| Predictions CSV | `outputs/weight_estimator_v2_predictions.csv` |
| Feature table | `outputs/weight_feature_table_v2.csv` |

---

## Troubleshooting

**"Feature table is empty"**
→ Check that `data/yolo_items_nutrition5k/images/train/` contains `.jpg` files
  and that `data/nutrition5k_raw/metadata/dish_metadata_*.csv` exists.

**"nutrition_mapping.json not found"**
→ Script will use default kcal (150) and density (0.80) — results still valid
  but slightly less accurate. Generate this file from Nutrition5k metadata.

**Depth features all NaN**
→ Check that `depth_raw.png` files exist in each dish directory. The script
  falls back to safe defaults if depth is missing — model still runs but
  volume proxies will be zero.

**MAPE very high (> 60%)**
→ Usually caused by very small-weight items (< 20 g). Check `class_metrics.csv`
  to identify the worst offenders. Consider class-specific models for small items.
