# BeFit Food Vision V2

Clean organized starter package for the BeFit/Befit Food Vision V2 feature.

## Goal

The feature is **item-based food analysis**, not meal classification:

1. Detect individual food items/ingredients using YOLO segmentation.
2. Estimate each detected item's weight in grams using a trained regression model when available.
3. Fall back to a conservative heuristic only when the regression model is missing.
4. Calculate calories and macros from `labels/nutrition_mapping.json`.
5. Return an annotated image and a clean API response.

## Project structure

```text
befit_food_vision_v2_clean/
├── app/
│   ├── main.py              # FastAPI routes
│   ├── config.py            # environment settings
│   ├── engine.py            # detect -> weight -> nutrition -> annotation
│   ├── detector.py          # YOLOv8 segmentation wrapper
│   ├── depth_estimator.py   # optional depth model wrapper
│   ├── weight_estimator.py  # ML regression + heuristic fallback
│   ├── nutrition.py         # nutrition mapping lookup
│   ├── annotation.py        # annotated image utilities
│   └── schemas.py           # Pydantic response schemas
├── labels/
│   ├── nutrition_mapping.json
│   └── taxonomy.txt
├── models/                  # put trained .pt and .pkl files here
├── scripts/
│   ├── trainer.py           # training pipeline skeleton
│   └── quick_api_test.py
├── notebooks/
│   └── befit_food_vision_v2_training.ipynb
├── tests/
├── Dockerfile
├── railway.toml
├── start.sh
├── requirements.txt
└── .env.example
```

## Required model artifacts

Put these files in `models/` before production deployment:

```text
models/yolo_food_items_seg.pt
models/weight_estimator.pkl
labels/nutrition_mapping.json
```

Without YOLO weights, `/health` will be degraded/unhealthy and the API cannot detect items. Without `weight_estimator.pkl`, the API still runs but returns `weight_method=heuristic` and status may be `degraded`.

## Local run

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
uvicorn app.main:app --reload
```

Open:

```text
http://127.0.0.1:8000/docs
http://127.0.0.1:8000/health
```

## API

`POST /api/v1/befit-vision`

Form-data:

```text
image: JPEG/PNG file
user_id: string
user_daily_target_calories: optional int
calories_consumed_today: optional int
```

Response includes:

```json
{
  "status": "success|degraded|error",
  "feature_name": "befit food vision",
  "total_calories": 0,
  "macros": {"protein_g": 0, "carbs_g": 0, "fat_g": 0},
  "ingredients_detected": [],
  "annotated_image_base64": "data:image/jpeg;base64,...",
  "warnings": []
}
```

## Training flow

Prepare folders:

```bash
python scripts/trainer.py prepare --base-dir .
```

Train YOLO segmentation after adding `data/data.yaml`:

```bash
python scripts/trainer.py train-yolo --base-dir . --data-yaml data/data.yaml --epochs 50 --imgsz 640
```

Train weight regression after preparing `data/weight_features.csv`:

```bash
python scripts/trainer.py train-weight --base-dir . --feature-csv data/weight_features.csv
```

Validate deploy artifacts:

```bash
python scripts/trainer.py validate --base-dir .
```

## Deployment on Railway

1. Push this folder to GitHub.
2. Create a Railway service from the repo.
3. Add environment variables from `.env.example`.
4. Make sure model files are available in the deployment image or mounted volume.
5. Railway healthcheck path is `/health`.

## Important notes

- This package intentionally blocks meal-level names like `breakfast`, `lunch`, `dinner`, `dish`, `meal`, and `plate` in the final response schema.
- Depth is optional by default because it can slow deployment and requires model download. Set `ENABLE_DEPTH=true` when you are ready.
- `nutrition_mapping.json` currently includes starter items only. Expand it to match every YOLO class before production.
