#!/bin/bash
set -e

echo "🚀 Starting BeFit Food Vision V2"
mkdir -p logs models labels

MISSING_MODELS=()
if [ ! -f "${YOLO_WEIGHTS_PATH:-/app/models/yolo_food_items_seg.pt}" ]; then
    MISSING_MODELS+=("YOLO weights: ${YOLO_WEIGHTS_PATH:-/app/models/yolo_food_items_seg.pt}")
fi
if [ ! -f "${WEIGHT_ESTIMATOR_PATH:-/app/models/weight_estimator.pkl}" ]; then
    MISSING_MODELS+=("Weight estimator: ${WEIGHT_ESTIMATOR_PATH:-/app/models/weight_estimator.pkl}")
fi
if [ ! -f "${NUTRITION_MAPPING_PATH:-/app/labels/nutrition_mapping.json}" ]; then
    MISSING_MODELS+=("Nutrition mapping: ${NUTRITION_MAPPING_PATH:-/app/labels/nutrition_mapping.json}")
fi

if [ ${#MISSING_MODELS[@]} -ne 0 ]; then
    echo "⚠️  Warning: Missing model/data files:"
    printf '  - %s\n' "${MISSING_MODELS[@]}"
    echo "💡 Service will run in degraded mode if possible. Mount model files or set env vars."
fi

echo "🔌 Starting Uvicorn on port ${PORT:-8000}"
exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1
