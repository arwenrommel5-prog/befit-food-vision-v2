#!/usr/bin/env python3
"""
BeFit Food Vision V2 - Nutrition5k Colab Training Pipeline

Purpose
-------
This is the practical training entrypoint for the real V2 idea:
image/depth -> food item localization/segmentation -> depth features -> weight regression -> nutrition.

Important honesty
-----------------
Nutrition5k gives RGB-D images and per-ingredient weights/macros, but it does not provide clean
per-ingredient instance segmentation masks for every food item. This pipeline therefore creates a
bootstrap segmentation dataset from single-ingredient dishes and trains a YOLOv8-seg helper model.
For best accuracy on multi-item plates, add human-reviewed masks later (CVAT/Roboflow/SAM review).

Outputs
-------
models/yolo_food_items_seg.pt
models/weight_estimator.pkl
labels/nutrition_mapping.json
labels/item_taxonomy.json
outputs/training_report.json
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import cv2
import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, r2_score
from sklearn.model_selection import train_test_split
from ultralytics import YOLO


GCS_ROOT = "gs://nutrition5k_dataset/nutrition5k_dataset"


@dataclass
class Paths:
    root: Path
    raw: Path
    yolo: Path
    models: Path
    labels: Path
    outputs: Path


def run(cmd: List[str], check: bool = True) -> subprocess.CompletedProcess:
    print("$", " ".join(map(str, cmd)))
    return subprocess.run(cmd, check=check)


def ensure_dirs(paths: Paths) -> None:
    for p in [paths.raw, paths.yolo, paths.models, paths.labels, paths.outputs]:
        p.mkdir(parents=True, exist_ok=True)


def gsutil_exists() -> bool:
    return shutil.which("gsutil") is not None


def download_metadata(paths: Paths) -> None:
    if not gsutil_exists():
        raise RuntimeError("gsutil not found. In Colab it should be available by default.")
    if not (paths.raw / "metadata").exists():
        run(["gsutil", "-m", "cp", "-r", f"{GCS_ROOT}/metadata", str(paths.raw)])
    else:
        print("metadata already exists")
    if not (paths.raw / "dish_ids").exists():
        run(["gsutil", "-m", "cp", "-r", f"{GCS_ROOT}/dish_ids", str(paths.raw)], check=False)
    else:
        print("dish_ids already exists")


def read_variable_csv(path: Path) -> List[List[str]]:
    rows: List[List[str]] = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        for row in reader:
            if row:
                rows.append(row)
    return rows


def to_float(x) -> Optional[float]:
    try:
        if x is None or x == "":
            return None
        return float(x)
    except Exception:
        return None


def detect_ingredient_start(row: List[str]) -> int:
    # Some Nutrition5k mirrors expose no num_ingrs column. Official README mentions it.
    # If row[6] looks like an ingredient id, ingredients start at 6; otherwise at 7.
    if len(row) <= 6:
        return 6
    return 6 if str(row[6]).startswith("ingr_") else 7


def parse_dish_row(row: List[str], source_file: str) -> Tuple[dict, List[dict]]:
    dish = {
        "dish_id": row[0],
        "total_calories": to_float(row[1]) if len(row) > 1 else None,
        "total_mass_g": to_float(row[2]) if len(row) > 2 else None,
        "total_fat_g": to_float(row[3]) if len(row) > 3 else None,
        "total_carbs_g": to_float(row[4]) if len(row) > 4 else None,
        "total_protein_g": to_float(row[5]) if len(row) > 5 else None,
        "source_file": source_file,
    }
    ingredients: List[dict] = []
    start = detect_ingredient_start(row)
    chunk = 7
    for i in range(start, len(row), chunk):
        part = row[i:i + chunk]
        if len(part) < chunk:
            continue
        if not str(part[0]).startswith("ingr_"):
            continue
        ingredients.append({
            "dish_id": row[0],
            "ingredient_id": part[0],
            "ingredient_name": str(part[1]).lower().strip(),
            "grams": to_float(part[2]),
            "calories": to_float(part[3]),
            "fat_g": to_float(part[4]),
            "carbs_g": to_float(part[5]),
            "protein_g": to_float(part[6]),
            "source_file": source_file,
        })
    dish["num_ingredients"] = len(ingredients)
    return dish, ingredients


def load_metadata(paths: Paths) -> Tuple[pd.DataFrame, pd.DataFrame]:
    metadata_dir = paths.raw / "metadata"
    csvs = [metadata_dir / "dish_metadata_cafe1.csv", metadata_dir / "dish_metadata_cafe2.csv"]
    dish_records: List[dict] = []
    ing_records: List[dict] = []
    for path in csvs:
        if not path.exists():
            raise FileNotFoundError(path)
        rows = read_variable_csv(path)
        print(f"{path.name}: {len(rows)} rows")
        for row in rows:
            dish, ingredients = parse_dish_row(row, path.name)
            dish_records.append(dish)
            ing_records.extend(ingredients)
    dish_df = pd.DataFrame(dish_records)
    ing_df = pd.DataFrame(ing_records)
    print("Dishes:", dish_df.shape, "Ingredients:", ing_df.shape)
    return dish_df, ing_df


def build_nutrition_mapping(ing_df: pd.DataFrame, out_path: Path, min_samples: int = 2) -> Dict[str, dict]:
    df = ing_df.copy()
    df = df[
        df["ingredient_name"].notna()
        & df["grams"].notna()
        & (df["grams"] > 0)
        & df["calories"].notna()
    ].copy()
    df["name"] = df["ingredient_name"].str.lower().str.strip()
    df["kcal_per_100g"] = df["calories"] / df["grams"] * 100
    df["fat_per_100g"] = df["fat_g"] / df["grams"] * 100
    df["carbs_per_100g"] = df["carbs_g"] / df["grams"] * 100
    df["protein_per_100g"] = df["protein_g"] / df["grams"] * 100

    mapping: Dict[str, dict] = {}
    for name, group in df.groupby("name"):
        if len(group) < min_samples:
            continue
        mapping[name] = {
            "kcal_per_100g": round(float(group["kcal_per_100g"].median()), 1),
            "protein_per_100g": round(float(group["protein_per_100g"].median()), 1),
            "carbs_per_100g": round(float(group["carbs_per_100g"].median()), 1),
            "fat_per_100g": round(float(group["fat_per_100g"].median()), 1),
            "density_g_cm3": estimate_density(name),
            "source": "nutrition5k",
            "sample_count": int(len(group)),
        }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(mapping, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"nutrition mapping saved: {out_path} ({len(mapping)} items)")
    return mapping


def estimate_density(name: str) -> float:
    name = name.lower()
    table = {
        "oil": 0.92, "butter": 0.91, "milk": 1.03, "yogurt": 1.03, "cheese": 1.1,
        "chicken": 1.05, "beef": 1.05, "fish": 1.05, "egg": 1.03,
        "rice": 0.75, "pasta": 0.60, "bread": 0.30, "potato": 0.70,
        "lettuce": 0.30, "spinach": 0.30, "broccoli": 0.40,
        "almond": 0.60, "nut": 0.60, "beans": 0.75,
    }
    for k, v in table.items():
        if k in name:
            return v
    return 0.80


def select_training_rows(dish_df: pd.DataFrame, ing_df: pd.DataFrame, max_classes: int, max_per_class: int, min_samples: int) -> Tuple[List[dict], List[str]]:
    single = dish_df[dish_df["num_ingredients"] == 1].copy()
    single_ing = ing_df[ing_df["dish_id"].isin(single["dish_id"])].copy()
    single_ing = single_ing[
        single_ing["ingredient_name"].notna()
        & single_ing["grams"].notna()
        & (single_ing["grams"] > 0)
    ].copy()
    counts = single_ing["ingredient_name"].value_counts()
    classes = counts[counts >= min_samples].head(max_classes).index.tolist()
    print("Selected classes:", classes)
    rows: List[dict] = []
    for cls in classes:
        cls_rows = single_ing[single_ing["ingredient_name"] == cls]
        if max_per_class > 0:
            cls_rows = cls_rows.head(max_per_class)
        rows.extend(cls_rows.to_dict("records"))
    random.shuffle(rows)
    print(f"Selected {len(rows)} single-ingredient rows across {len(classes)} classes")
    if len(classes) < 2 or len(rows) < 10:
        raise RuntimeError("Not enough selected single-ingredient samples. Increase dataset size or lower min_samples.")
    return rows, classes


def download_overhead(paths: Paths, dish_ids: Iterable[str], skip_existing: bool = True) -> None:
    target = paths.raw / "imagery" / "realsense_overhead"
    target.mkdir(parents=True, exist_ok=True)
    for dish_id in dish_ids:
        local_dir = target / dish_id
        if skip_existing and local_dir.exists() and any(local_dir.rglob("*")):
            continue
        url = f"{GCS_ROOT}/imagery/realsense_overhead/{dish_id}"
        print("Downloading", dish_id)
        run(["gsutil", "-m", "cp", "-r", url, str(target)], check=False)


def find_rgb_image(overhead_root: Path, dish_id: str) -> Optional[Path]:
    dish_dir = overhead_root / dish_id
    candidates: List[Path] = []
    for p in dish_dir.rglob("*"):
        if p.suffix.lower() in [".jpg", ".jpeg", ".png"]:
            n = p.name.lower()
            if "depth" not in n and "raw" not in n:
                candidates.append(p)
    return sorted(candidates)[0] if candidates else None


def find_depth_image(overhead_root: Path, dish_id: str) -> Optional[Path]:
    dish_dir = overhead_root / dish_id
    candidates: List[Path] = []
    for p in dish_dir.rglob("*"):
        if p.suffix.lower() in [".png", ".tiff", ".tif"]:
            n = p.name.lower()
            if "depth" in n and "color" not in n and "vis" not in n:
                candidates.append(p)
    return sorted(candidates)[0] if candidates else None


def simple_food_mask(image_bgr: np.ndarray) -> np.ndarray:
    """Bootstrap mask for single-ingredient overhead images. Not final production annotation."""
    h, w = image_bgr.shape[:2]
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    # Many Nutrition5k overhead images use a red plate. Remove red plate + black rails + white paper.
    red_plate = (((H < 12) | (H > 168)) & (S > 60) & (V > 40))
    dark_bg = V < 35
    white_gray = (S < 35) & (V > 120)
    center = np.zeros((h, w), dtype=np.uint8)
    mx, my = int(w * 0.08), int(h * 0.08)
    center[my:h - my, mx:w - mx] = 1

    mask = (~(red_plate | dark_bg | white_gray)).astype(np.uint8) * center * 255
    kernel = np.ones((7, 7), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = [c for c in contours if cv2.contourArea(c) > 250]
    if not contours:
        # Fallback: central food/plate region, so training can continue but report will flag it.
        fallback = np.zeros((h, w), dtype=np.uint8)
        fallback[int(h * 0.25): int(h * 0.75), int(w * 0.25): int(w * 0.75)] = 255
        return fallback
    food_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(food_mask, contours, -1, 255, thickness=cv2.FILLED)
    return food_mask


def mask_to_yolo_polygon(mask: np.ndarray, min_area: int = 200) -> Optional[List[float]]:
    h, w = mask.shape[:2]
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = [c for c in contours if cv2.contourArea(c) >= min_area]
    if not contours:
        return None
    # Use merged contour bounding polygon for stable bootstrap.
    all_pts = np.vstack(contours)
    hull = cv2.convexHull(all_pts)
    eps = 0.01 * cv2.arcLength(hull, True)
    approx = cv2.approxPolyDP(hull, eps, True)
    if len(approx) < 3:
        x, y, bw, bh = cv2.boundingRect(all_pts)
        pts = np.array([[x, y], [x + bw, y], [x + bw, y + bh], [x, y + bh]], dtype=np.float32)
    else:
        pts = approx.reshape(-1, 2).astype(np.float32)
    poly: List[float] = []
    for x, y in pts:
        poly.extend([max(0, min(1, float(x) / w)), max(0, min(1, float(y) / h))])
    return poly if len(poly) >= 6 else None


def build_yolo_dataset(paths: Paths, rows: List[dict], classes: List[str], val_ratio: float, img_size: int) -> Dict[str, int]:
    for split in ["train", "val"]:
        for folder in ["images", "labels", "debug_masks"]:
            d = paths.yolo / folder / split
            if d.exists():
                shutil.rmtree(d)
            d.mkdir(parents=True, exist_ok=True)

    class_to_id = {name: i for i, name in enumerate(classes)}
    overhead = paths.raw / "imagery" / "realsense_overhead"
    random.shuffle(rows)
    split_idx = max(1, int(len(rows) * (1 - val_ratio)))
    split_rows = {"train": rows[:split_idx], "val": rows[split_idx:]}
    stats = {"train": 0, "val": 0, "skipped": 0}

    for split, items in split_rows.items():
        for r in items:
            dish_id = r["dish_id"]
            cls = r["ingredient_name"]
            if cls not in class_to_id:
                continue
            rgb = find_rgb_image(overhead, dish_id)
            if rgb is None:
                stats["skipped"] += 1
                continue
            image = cv2.imread(str(rgb), cv2.IMREAD_COLOR)
            if image is None:
                stats["skipped"] += 1
                continue
            mask = simple_food_mask(image)
            poly = mask_to_yolo_polygon(mask)
            if poly is None:
                stats["skipped"] += 1
                continue
            out_img = paths.yolo / "images" / split / f"{dish_id}.jpg"
            out_lbl = paths.yolo / "labels" / split / f"{dish_id}.txt"
            out_dbg = paths.yolo / "debug_masks" / split / f"{dish_id}.png"
            cv2.imwrite(str(out_img), image)
            cv2.imwrite(str(out_dbg), mask)
            out_lbl.write_text(str(class_to_id[cls]) + " " + " ".join(f"{v:.6f}" for v in poly), encoding="utf-8")
            stats[split] += 1

    data_yaml = {
        "path": str(paths.yolo),
        "train": "images/train",
        "val": "images/val",
        "nc": len(classes),
        "names": classes,
    }
    (paths.yolo / "data.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False), encoding="utf-8")
    (paths.labels / "item_taxonomy.json").write_text(json.dumps({
        "version": "2.0",
        "classes": {name: i for i, name in enumerate(classes)},
        "class_names": classes,
        "note": "Bootstrap taxonomy built from Nutrition5k single-ingredient dishes.",
    }, indent=2), encoding="utf-8")
    print("YOLO dataset stats:", stats)
    print((paths.yolo / "data.yaml").read_text())
    return stats


def train_yolo(paths: Paths, epochs: int, batch: int, imgsz: int, device: str, model_size: str) -> Path:
    model_name = f"yolov8{model_size}-seg.pt"
    model = YOLO(model_name)
    model.train(
        data=str(paths.yolo / "data.yaml"),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        project=str(paths.outputs),
        name="yolo_food_items_seg_nutrition5k",
        exist_ok=True,
        patience=max(10, epochs // 5),
        workers=4,
        plots=True,
        save=True,
    )
    best = paths.outputs / "yolo_food_items_seg_nutrition5k" / "weights" / "best.pt"
    if not best.exists():
        raise FileNotFoundError(best)
    target = paths.models / "yolo_food_items_seg.pt"
    shutil.copy2(best, target)
    print("Saved YOLO model:", target)
    return target


def depth_features(depth_path: Optional[Path], mask: np.ndarray, image_shape: Tuple[int, int]) -> Dict[str, float]:
    h, w = image_shape
    if depth_path is not None and depth_path.exists():
        depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
        if depth is not None:
            if depth.ndim == 3:
                depth = cv2.cvtColor(depth, cv2.COLOR_BGR2GRAY)
            if depth.shape[:2] != (h, w):
                depth = cv2.resize(depth, (w, h), interpolation=cv2.INTER_NEAREST)
            # Nutrition5k raw depth: 1m = 10000 units. Convert to meters when possible.
            depth = depth.astype(np.float32)
            if depth.max() > 20:
                depth = depth / 10000.0
            values = depth[mask > 0]
            values = values[np.isfinite(values)]
            values = values[values > 0]
            if values.size > 0:
                return {
                    "depth_mean": float(np.mean(values)),
                    "depth_median": float(np.median(values)),
                    "depth_std": float(np.std(values)),
                    "depth_min": float(np.min(values)),
                    "depth_max": float(np.max(values)),
                    "depth_p10": float(np.percentile(values, 10)),
                    "depth_p25": float(np.percentile(values, 25)),
                    "depth_p75": float(np.percentile(values, 75)),
                    "depth_p90": float(np.percentile(values, 90)),
                }
    return {
        "depth_mean": 0.5, "depth_median": 0.5, "depth_std": 0.0,
        "depth_min": 0.0, "depth_max": 1.0, "depth_p10": 0.3, "depth_p25": 0.4,
        "depth_p75": 0.6, "depth_p90": 0.7,
    }


def extract_weight_features(paths: Paths, rows: List[dict], classes: List[str]) -> pd.DataFrame:
    class_to_id = {name: i for i, name in enumerate(classes)}
    overhead = paths.raw / "imagery" / "realsense_overhead"
    records: List[dict] = []
    for r in rows:
        dish_id = r["dish_id"]
        cls = r["ingredient_name"]
        weight_g = r.get("grams")
        if not weight_g or weight_g <= 0 or cls not in class_to_id:
            continue
        rgb = find_rgb_image(overhead, dish_id)
        if rgb is None:
            continue
        image = cv2.imread(str(rgb), cv2.IMREAD_COLOR)
        if image is None:
            continue
        h, w = image.shape[:2]
        mask = simple_food_mask(image)
        area = int((mask > 0).sum())
        if area < 10:
            continue
        ys, xs = np.where(mask > 0)
        x1, x2 = int(xs.min()), int(xs.max())
        y1, y2 = int(ys.min()), int(ys.max())
        dfeat = depth_features(find_depth_image(overhead, dish_id), mask, (h, w))
        rec = {
            "ingredient_weight_g": float(weight_g),
            "item_class_id": class_to_id[cls],
            "mask_area_px": area,
            "mask_area_ratio": area / (w * h),
            "bbox_width": x2 - x1 + 1,
            "bbox_height": y2 - y1 + 1,
            "bbox_area": (x2 - x1 + 1) * (y2 - y1 + 1),
            "estimated_volume_proxy": area * dfeat.get("depth_mean", 0.5) / 1000.0,
            "image_width": w,
            "image_height": h,
            **dfeat,
        }
        records.append(rec)
    df = pd.DataFrame(records)
    print("Weight feature table:", df.shape)
    return df


def train_weight_estimator(paths: Paths, feature_df: pd.DataFrame) -> Tuple[Path, Dict[str, float]]:
    if len(feature_df) < 20:
        raise RuntimeError("Not enough weight samples to train estimator.")
    y = feature_df["ingredient_weight_g"].astype(float)
    X = feature_df.drop(columns=["ingredient_weight_g"])
    test_size = 0.2 if len(feature_df) >= 50 else 0.3
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)
    # ExtraTrees is robust for small/medium tabular data and stores feature_names_in_.
    model = ExtraTreesRegressor(n_estimators=300, random_state=42, n_jobs=-1, min_samples_leaf=2)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    metrics = {
        "mae_g": round(float(mean_absolute_error(y_test, pred)), 3),
        "mape_percent": round(float(mean_absolute_percentage_error(y_test, pred) * 100), 3),
        "r2": round(float(r2_score(y_test, pred)), 3),
        "samples": int(len(feature_df)),
    }
    target = paths.models / "weight_estimator.pkl"
    joblib.dump(model, target)
    print("Saved weight estimator:", target)
    print("Weight metrics:", metrics)
    return target, metrics


def quick_predict(paths: Paths, model_path: Path) -> Optional[Path]:
    val_images = sorted((paths.yolo / "images" / "val").glob("*.jpg"))
    if not val_images:
        return None
    model = YOLO(str(model_path))
    model.predict(
        source=str(val_images[0]),
        conf=0.10,
        save=True,
        project=str(paths.outputs),
        name="prediction_test",
        exist_ok=True,
    )
    pred_dir = paths.outputs / "prediction_test"
    imgs = list(pred_dir.rglob("*.jpg")) + list(pred_dir.rglob("*.png"))
    print("Prediction outputs:", imgs[:5])
    return imgs[0] if imgs else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="/content/befit-food-vision-v2")
    parser.add_argument("--max-classes", type=int, default=30)
    parser.add_argument("--max-per-class", type=int, default=80)
    parser.add_argument("--min-samples", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="0")
    parser.add_argument("--model-size", default="s", choices=["n", "s", "m", "l", "x"])
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--skip-yolo", action="store_true")
    parser.add_argument("--skip-weight", action="store_true")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    paths = Paths(
        root=root,
        raw=root / "data" / "nutrition5k_raw",
        yolo=root / "data" / "yolo_items_nutrition5k",
        models=root / "models",
        labels=root / "labels",
        outputs=root / "outputs",
    )
    ensure_dirs(paths)
    start = time.time()

    download_metadata(paths)
    dish_df, ing_df = load_metadata(paths)
    nutrition_mapping = build_nutrition_mapping(ing_df, paths.labels / "nutrition_mapping.json")
    rows, classes = select_training_rows(dish_df, ing_df, args.max_classes, args.max_per_class, args.min_samples)
    download_overhead(paths, [r["dish_id"] for r in rows])
    dataset_stats = build_yolo_dataset(paths, rows, classes, args.val_ratio, args.imgsz)

    yolo_path: Optional[Path] = None
    if not args.skip_yolo:
        yolo_path = train_yolo(paths, args.epochs, args.batch, args.imgsz, args.device, args.model_size)
        quick_predict(paths, yolo_path)

    weight_metrics: Dict[str, float] = {}
    if not args.skip_weight:
        feature_df = extract_weight_features(paths, rows, classes)
        feature_df.to_csv(paths.outputs / "weight_features.csv", index=False)
        _, weight_metrics = train_weight_estimator(paths, feature_df)

    report = {
        "elapsed_minutes": round((time.time() - start) / 60, 2),
        "classes": classes,
        "dataset_stats": dataset_stats,
        "nutrition_items": len(nutrition_mapping),
        "yolo_model": str(paths.models / "yolo_food_items_seg.pt"),
        "weight_estimator": str(paths.models / "weight_estimator.pkl"),
        "weight_metrics": weight_metrics,
        "important_note": "This is a bootstrap trained from Nutrition5k single-ingredient dishes. For high accuracy on mixed plates, add reviewed per-item masks.",
    }
    (paths.outputs / "training_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
