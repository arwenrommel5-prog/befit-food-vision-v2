"""Image annotation utilities for visualization."""
import base64
from typing import List, Optional, Tuple

import cv2
import numpy as np
from loguru import logger


def _safe_bbox(bbox: List[int], width: int, height: int) -> List[int]:
    x1, y1, x2, y2 = [int(v) for v in bbox]
    x1 = max(0, min(x1, width - 1))
    y1 = max(0, min(y1, height - 1))
    x2 = max(x1 + 1, min(x2, width - 1))
    y2 = max(y1 + 1, min(y2, height - 1))
    return [x1, y1, x2, y2]


def draw_ingredient_annotation(
    image: np.ndarray,
    name: str,
    confidence: float,
    weight_g: float,
    calories: float,
    bbox: List[int],
    mask: Optional[np.ndarray] = None,
    color: Optional[Tuple[int, int, int]] = None,
) -> np.ndarray:
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)

    h, w = image.shape[:2]
    bbox = _safe_bbox(bbox, w, h)
    x1, y1, x2, y2 = bbox

    if color is None:
        color = (0, 220, 0) if confidence >= 0.70 else (0, 210, 255) if confidence >= 0.40 else (0, 140, 255)

    if mask is not None and mask.shape[:2] == image.shape[:2]:
        clean_mask = (mask > 0).astype(np.uint8)
        overlay = image.copy()
        overlay[clean_mask > 0] = color
        image[:] = cv2.addWeighted(overlay, 0.35, image, 0.65, 0)
        contours, _ = cv2.findContours(clean_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            cv2.drawContours(image, contours, -1, color, 2)
    else:
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)

    label = f"{name} | {weight_g:.0f}g | {calories:.0f} kcal"
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale, thickness = 0.55, 1
    (text_w, text_h), baseline = cv2.getTextSize(label, font, font_scale, thickness)

    label_x = max(2, min(x1, w - text_w - 6))
    label_y = max(text_h + baseline + 6, y1 - 8)
    if label_y + baseline + 4 > h:
        label_y = h - baseline - 4

    cv2.rectangle(
        image,
        (label_x - 2, label_y - text_h - baseline - 4),
        (label_x + text_w + 4, label_y + baseline + 4),
        color,
        cv2.FILLED,
    )
    cv2.putText(image, label, (label_x, label_y), font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)
    conf_radius = int(4 + confidence * 5)
    cv2.circle(image, (x1 + 7, y1 + 7), conf_radius, color, -1)
    return image


def encode_image_to_base64(image: np.ndarray, quality: int = 85) -> str:
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    success, buffer = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not success:
        logger.error("Failed to encode image to JPEG")
        raise ValueError("Image encoding failed")
    encoded = base64.b64encode(buffer).decode("utf-8")
    return f"data:image/jpeg;base64,{encoded}"


def create_annotated_image(original_image: np.ndarray, detections: List[dict]) -> str:
    annotated = original_image.copy()
    sorted_detections = sorted(detections, key=lambda x: x.get("confidence", 0), reverse=True)
    for det in sorted_detections:
        annotated = draw_ingredient_annotation(
            image=annotated,
            name=det["name"],
            confidence=det["confidence"],
            weight_g=det["estimated_weight_g"],
            calories=det["calories"],
            bbox=det["bbox"],
            mask=det.get("mask"),
            color=det.get("color"),
        )
    return encode_image_to_base64(annotated)
