"""Image annotation utilities for BeFit Food Vision V2.

The API returns a base64 annotated image. This module draws masks/bboxes and external callout
cards with item name, estimated weight, calories and confidence, matching the V2 product concept.
"""

from __future__ import annotations

import base64
from typing import List, Optional, Tuple

import cv2
import numpy as np
from loguru import logger


def _safe_bbox(bbox, w: int, h: int) -> Tuple[int, int, int, int]:
    if not bbox or len(bbox) != 4:
        return 0, 0, max(1, w - 1), max(1, h - 1)
    x1, y1, x2, y2 = map(int, bbox)
    x1, x2 = sorted([max(0, min(w - 1, x1)), max(0, min(w - 1, x2))])
    y1, y2 = sorted([max(0, min(h - 1, y1)), max(0, min(h - 1, y2))])
    return x1, y1, max(x1 + 1, x2), max(y1 + 1, y2)


def _color_for_confidence(confidence: float) -> Tuple[int, int, int]:
    if confidence >= 0.70:
        return (0, 190, 80)
    if confidence >= 0.40:
        return (0, 180, 220)
    return (0, 120, 255)


def _draw_multiline_text(img: np.ndarray, lines: List[str], origin: Tuple[int, int], color=(30, 30, 30)) -> None:
    x, y = origin
    font = cv2.FONT_HERSHEY_SIMPLEX
    for i, line in enumerate(lines):
        scale = 0.52 if i == 0 else 0.45
        thickness = 2 if i == 0 else 1
        cv2.putText(img, line, (x, y + i * 20), font, scale, color, thickness, cv2.LINE_AA)


def draw_ingredient_annotation(
    image: np.ndarray,
    name: str,
    confidence: float,
    weight_g: float,
    calories: float,
    bbox: List[int],
    mask: Optional[np.ndarray] = None,
    color: Tuple[int, int, int] = None,
) -> np.ndarray:
    """Draw a direct mask/bbox overlay on the existing image."""
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    h, w = image.shape[:2]
    x1, y1, x2, y2 = _safe_bbox(bbox, w, h)
    color = color or _color_for_confidence(float(confidence))

    if mask is not None:
        if mask.shape[:2] != (h, w):
            mask = cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
        overlay = image.copy()
        overlay[mask > 0] = color
        cv2.addWeighted(overlay, 0.28, image, 0.72, 0, image)
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            cv2.drawContours(image, contours, -1, color, 2)
    else:
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)

    label = f"{name} | {weight_g:.0f}g | {calories:.0f} kcal"
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), base = cv2.getTextSize(label, font, 0.5, 1)
    ly = max(y1 - 8, th + 8)
    cv2.rectangle(image, (x1, ly - th - base - 5), (min(w - 1, x1 + tw + 8), ly + base + 4), color, cv2.FILLED)
    cv2.putText(image, label, (x1 + 4, ly), font, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return image


def create_callout_annotated_image(original_image: np.ndarray, detections: List[dict]) -> np.ndarray:
    """Create a wider canvas with callout cards around the plate.

    The cards are deliberately outside the image to keep the food visible.
    """
    if original_image.dtype != np.uint8:
        original_image = np.clip(original_image, 0, 255).astype(np.uint8)
    img = original_image.copy()
    h, w = img.shape[:2]
    detections = sorted(detections, key=lambda d: float(d.get("confidence", 0)), reverse=True)

    # First draw masks/bboxes on the original image.
    for det in detections:
        img = draw_ingredient_annotation(
            image=img,
            name=str(det.get("name", "item")),
            confidence=float(det.get("confidence", 0)),
            weight_g=float(det.get("estimated_weight_g", det.get("weight_g", 0))),
            calories=float(det.get("calories", 0)),
            bbox=det.get("bbox", [0, 0, w - 1, h - 1]),
            mask=det.get("mask"),
            color=det.get("color"),
        )

    side = max(260, int(w * 0.35))
    pad = 30
    canvas = np.full((h + pad * 2, w + side * 2 + pad * 2, 3), 248, dtype=np.uint8)
    xoff, yoff = side + pad, pad
    canvas[yoff:yoff + h, xoff:xoff + w] = img

    # Plate/image border.
    cv2.rectangle(canvas, (xoff, yoff), (xoff + w, yoff + h), (210, 210, 210), 2)

    left_slots = []
    right_slots = []
    card_w, card_h = side - 35, 88
    n = max(1, len(detections))
    for i in range((n + 1) // 2):
        yy = pad + 18 + i * (card_h + 18)
        left_slots.append((pad, yy))
    for i in range(n // 2 + 1):
        yy = pad + 18 + i * (card_h + 18)
        right_slots.append((xoff + w + 25, yy))

    for idx, det in enumerate(detections[:10]):
        color = det.get("color") or _color_for_confidence(float(det.get("confidence", 0)))
        slot = left_slots[idx // 2] if idx % 2 == 0 else right_slots[idx // 2]
        cx, cy = slot
        x1, y1, x2, y2 = _safe_bbox(det.get("bbox"), w, h)
        item_center = (xoff + (x1 + x2) // 2, yoff + (y1 + y2) // 2)
        card_center = (cx + card_w // 2, cy + card_h // 2)

        # shadow + card
        cv2.rectangle(canvas, (cx + 4, cy + 4), (cx + card_w + 4, cy + card_h + 4), (225, 225, 225), cv2.FILLED)
        cv2.rectangle(canvas, (cx, cy), (cx + card_w, cy + card_h), (255, 255, 255), cv2.FILLED)
        cv2.rectangle(canvas, (cx, cy), (cx + card_w, cy + card_h), color, 2)
        cv2.line(canvas, item_center, card_center, color, 2, cv2.LINE_AA)
        cv2.circle(canvas, item_center, 5, color, -1)

        lines = [
            str(det.get("name", "item"))[:26],
            f"Weight: {float(det.get('estimated_weight_g', 0)):.1f} g",
            f"Calories: {float(det.get('calories', 0)):.1f} kcal",
            f"Conf: {float(det.get('confidence', 0)):.2f} | {det.get('weight_method', 'unknown')}",
        ]
        _draw_multiline_text(canvas, lines, (cx + 12, cy + 24))

    return canvas


def encode_image_to_base64(image: np.ndarray, quality: int = 85) -> str:
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    success, buffer = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not success:
        logger.error("Failed to encode image to JPEG")
        raise ValueError("Image encoding failed")
    encoded = base64.b64encode(buffer).decode("utf-8")
    return f"data:image/jpeg;base64,{encoded}"


def create_annotated_image(original_image: np.ndarray, detections: List[dict]) -> str:
    annotated = create_callout_annotated_image(original_image, detections)
    return encode_image_to_base64(annotated)
