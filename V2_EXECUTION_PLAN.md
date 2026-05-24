# BeFit Food Vision V2 - Execution Plan

## Current status

The organized package is ready as an API skeleton. It can run locally, expose Swagger docs, return health status, and process requests once model artifacts are added.

## What was completed in this cleaned version

- Organized all scattered snippets into a clean FastAPI project.
- Added missing `config.py`.
- Added missing `engine.py` orchestration layer.
- Added missing YOLO detector wrapper.
- Added missing nutrition lookup module.
- Added missing weight estimator module with ML regression support and heuristic fallback.
- Fixed the Pydantic schema issue where `ingredients_detected` validation was placed inside the wrong model.
- Replaced unsupported Pydantic `const=True` usage with `Literal`.
- Added Dockerfile, Railway config, start script, README, basic tests, and quick API test script.
- Kept the approach item-based only, not meal-classification-based.

## Still needed before real production accuracy

1. Train or add `models/yolo_food_items_seg.pt`.
2. Train or add `models/weight_estimator.pkl`.
3. Expand `labels/nutrition_mapping.json` until it covers all YOLO classes.
4. Build a real validation set with known item weights and nutrition labels.
5. Run API tests using real food photos.
6. Decide whether to enable depth in production after testing speed and memory.

## Recommended next task

Start with the training notebook/Colab and create these artifacts:

```text
models/yolo_food_items_seg.pt
models/weight_estimator.pkl
labels/nutrition_mapping.json
```

Then run:

```bash
uvicorn app.main:app --reload
```

and test from Swagger `/docs`.
