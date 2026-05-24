# BeFit Food Vision V2 — Colab Nutrition5k Training

This is the training path for the real V2 goal:

**plate image/depth → item segmentation → depth features → estimated weight → calories/macros → annotated response**.

## Important reality check

Nutrition5k has RGB-D images and per-ingredient mass/macros, but it does **not** provide clean per-ingredient segmentation masks for every item. The training script therefore starts with a bootstrap approach:

1. Use Nutrition5k metadata and RGB-D overhead images.
2. Select single-ingredient dishes where the ingredient label is reliable.
3. Generate a first-pass food mask from the overhead image.
4. Fine-tune YOLOv8-seg as a helper localization/segmentation model.
5. Train a tabular weight estimator from mask geometry + real depth stats + ingredient grams.
6. Export artifacts used by the API.

For strong accuracy on mixed plates, add a human-reviewed segmentation stage later using CVAT/Roboflow/SAM-assisted labeling.

---

## Runtime

Recommended for paid Colab test:

- **T4 GPU** for medium bootstrap.
- **L4/A100** if you use larger `--max-classes`, `--max-per-class`, or YOLO `m/l`.
- High-RAM only if the notebook crashes due to memory.

---

## Clone the repo

```bash
!git clone https://github.com/arwenrommel5-prog/befit-food-vision-v2.git /content/befit-food-vision-v2
%cd /content/befit-food-vision-v2
```

## Install dependencies

```bash
!pip install -q -r requirements.txt
!pip install -q ultralytics opencv-python-headless pandas pyyaml scikit-learn joblib
```

## Run a realistic bootstrap training

```bash
!python scripts/nutrition5k_colab_pipeline.py \
  --root /content/befit-food-vision-v2 \
  --max-classes 30 \
  --max-per-class 80 \
  --min-samples 5 \
  --epochs 80 \
  --batch 16 \
  --imgsz 640 \
  --model-size s \
  --device 0
```

## Faster smoke test

```bash
!python scripts/nutrition5k_colab_pipeline.py \
  --root /content/befit-food-vision-v2 \
  --max-classes 8 \
  --max-per-class 20 \
  --epochs 15 \
  --batch 8 \
  --imgsz 640 \
  --model-size n \
  --device 0
```

## Expected outputs

```text
models/yolo_food_items_seg.pt
models/weight_estimator.pkl
labels/nutrition_mapping.json
labels/item_taxonomy.json
outputs/training_report.json
outputs/prediction_test/
```

## Download the trained artifacts from Colab

```python
from google.colab import files
files.download('/content/befit-food-vision-v2/models/yolo_food_items_seg.pt')
files.download('/content/befit-food-vision-v2/models/weight_estimator.pkl')
files.download('/content/befit-food-vision-v2/labels/nutrition_mapping.json')
files.download('/content/befit-food-vision-v2/outputs/training_report.json')
```

## Push only code changes to GitHub

Model files are large. Do not push `.pt` or `.pkl` to GitHub unless you explicitly use Git LFS.

```bash
!git status
```

If you only changed scripts/docs:

```bash
!git add scripts/nutrition5k_colab_pipeline.py COLAB_FULL_TRAINING.md app/annotation.py requirements.txt
!git commit -m "Add Nutrition5k Colab training pipeline"
!git push origin main
```
