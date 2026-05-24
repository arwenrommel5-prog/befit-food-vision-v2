"""YOLO food item segmentation wrapper."""
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np
from loguru import logger

from app.config import settings


class FoodDetector:
    def __init__(self, weights_path: Optional[str] = None, confidence: Optional[float] = None):
        self.weights_path = Path(weights_path or settings.yolo_weights_path)
        self.confidence = confidence if confidence is not None else settings.min_detection_confidence
        self.model = None
        self.loaded = False
        self.class_names = {}
        self._load()

    def _load(self) -> None:
        if not self.weights_path.exists():
            logger.warning(f"YOLO weights not found: {self.weights_path}")
            return
        try:
            from ultralytics import YOLO

            self.model = YOLO(str(self.weights_path))
            self.class_names = getattr(self.model, "names", {}) or {}
            self.loaded = True
            logger.info(f"✓ YOLO model loaded: {self.weights_path}")
        except Exception as exc:
            logger.exception(f"Failed to load YOLO model: {exc}")

    def detect(self, image: np.ndarray) -> List[dict]:
        if not self.loaded or self.model is None:
            return []

        results = self.model.predict(image, conf=self.confidence, verbose=False)
        if not results:
            return []

        result = results[0]
        detections: List[dict] = []
        boxes = result.boxes
        masks = result.masks
        if boxes is None or len(boxes) == 0:
            return []

        mask_arrays = None
        if masks is not None and masks.data is not None:
            mask_arrays = masks.data.cpu().numpy()

        image_h, image_w = image.shape[:2]
        for idx, box in enumerate(boxes):
            cls_id = int(box.cls[0].item())
            confidence = float(box.conf[0].item())
            x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].cpu().numpy().tolist()]
            name = self.class_names.get(cls_id, str(cls_id)) if isinstance(self.class_names, dict) else str(cls_id)

            mask = None
            if mask_arrays is not None and idx < len(mask_arrays):
                mask = mask_arrays[idx]
                mask = cv2.resize(mask, (image_w, image_h), interpolation=cv2.INTER_NEAREST)
                mask = (mask > 0.5).astype(np.uint8)

            detections.append({
                "name": str(name),
                "class_id": cls_id,
                "confidence": confidence,
                "bbox": [x1, y1, x2, y2],
                "mask": mask,
            })

        detections.sort(key=lambda x: x["confidence"], reverse=True)
        return detections[: settings.max_items_per_image]
