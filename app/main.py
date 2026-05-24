"""FastAPI application entry point for BeFit Food Vision V2."""
import io
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from loguru import logger
from PIL import Image

from app.config import settings
from app.engine import BefitFoodVisionEngine
from app.schemas import HealthResponse, VisionResponse

Path("logs").mkdir(parents=True, exist_ok=True)
logger.remove()
logger.add(
    "logs/befit_vision.log",
    level=settings.log_level,
    rotation="10 MB",
    format="{time:YYYY-MM-DD HH:mm:ss} | {level} | {message}",
)
logger.add(lambda msg: print(msg, end=""), level=settings.log_level)

app = FastAPI(
    title="BeFit Food Vision",
    description="Item-based food analysis: detect food items -> estimate weight -> calculate nutrition",
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)
_engine: Optional[BefitFoodVisionEngine] = None


def get_engine() -> BefitFoodVisionEngine:
    global _engine
    if _engine is None:
        _engine = BefitFoodVisionEngine()
    return _engine


@app.get("/health", response_model=HealthResponse)
async def health_check():
    engine = get_engine()
    models_loaded = engine.model_status()
    missing = engine.missing_files()
    required = [models_loaded["yolo_segmentation"], models_loaded["nutrition_mapping"]]
    status = "healthy" if all(required) else "degraded" if any(models_loaded.values()) else "unhealthy"
    return HealthResponse(
        status=status,
        version="2.0.0",
        models_loaded=models_loaded,
        missing_files=missing,
        timestamp=time.time(),
    )


@app.post("/api/v1/befit-vision", response_model=VisionResponse)
async def analyze_food(
    image: UploadFile = File(...),
    user_id: str = Form(...),
    user_daily_target_calories: Optional[int] = Form(default=None),
    calories_consumed_today: Optional[int] = Form(default=None),
):
    if image.content_type not in {"image/jpeg", "image/jpg", "image/png"}:
        raise HTTPException(status_code=400, detail="Unsupported image format. Use JPEG or PNG.")

    contents = await image.read()
    max_bytes = settings.max_image_size_mb * 1024 * 1024
    if len(contents) > max_bytes:
        raise HTTPException(status_code=400, detail=f"Image too large. Max {settings.max_image_size_mb}MB.")

    try:
        pil_img = Image.open(io.BytesIO(contents)).convert("RGB")
        image_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to decode image: {exc}") from exc

    engine = get_engine()
    result = engine.analyze_image(
        image=image_bgr,
        user_id=user_id,
        user_daily_target_calories=user_daily_target_calories,
        calories_consumed_today=calories_consumed_today,
    )
    logger.info(
        "Analyzed image | user={} | items={} | calories={} | status={}",
        user_id,
        len(result["ingredients_detected"]),
        result["total_calories"],
        result["status"],
    )
    if result["status"] == "error":
        return JSONResponse(status_code=500, content=result)
    return result


@app.get("/")
async def root():
    return {
        "service": "BeFit Food Vision V2",
        "version": "2.0.0",
        "feature": "item-based food analysis",
        "docs": "/docs",
        "health": "/health",
    }


@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    logger.exception(f"Unhandled exception: {exc}")
    return JSONResponse(
        status_code=500,
        content={
            "status": "error",
            "feature_name": "befit food vision",
            "error": "Internal server error",
            "warnings": ["Check server logs for details."],
        },
    )
