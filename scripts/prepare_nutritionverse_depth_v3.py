import argparse
import ast
import io
import json
import re
import zipfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm


def parse_weight_g(model_label: str):
    if not model_label or model_label in {"UNLABELLED", "plate"}:
        return None
    # Take the last number before "g", e.g. id_39_x_1_27g -> 27
    matches = re.findall(r"_(\d+(?:\.\d+)?)g(?:_|$)", model_label)
    if not matches:
        return None
    return float(matches[-1])


def split_from_scene(scene_num: int):
    # Scene-level split to avoid leakage across viewports of same scene
    m = scene_num % 10
    if m < 8:
        return "train"
    if m == 8:
        return "val"
    return "test"


def read_json_from_zip(zf, name):
    with zf.open(name) as f:
        return json.loads(f.read().decode("utf-8"))


def read_rgb_from_zip(zf, name):
    with zf.open(name) as f:
        return Image.open(io.BytesIO(f.read())).convert("RGB")


def read_depth_from_zip(zf, name):
    with zf.open(name) as f:
        data = f.read()
    return np.load(io.BytesIO(data))


def read_mask_from_zip(zf, name):
    with zf.open(name) as f:
        return np.array(Image.open(io.BytesIO(f.read())).convert("RGB"))


def parse_color_key(s):
    # "(58, 0, 255)" -> (58, 0, 255)
    return tuple(ast.literal_eval(s))


def binary_mask_from_rgb(mask_rgb, color_map, target_instance_id):
    target_colors = []
    for color_str, mapped_id in color_map.items():
        try:
            if int(mapped_id) == int(target_instance_id):
                target_colors.append(parse_color_key(color_str))
        except Exception:
            continue

    if not target_colors:
        return None

    out = np.zeros(mask_rgb.shape[:2], dtype=bool)
    for color in target_colors:
        c = np.array(color, dtype=np.uint8)
        out |= np.all(mask_rgb == c, axis=-1)

    return out


def safe_stats(arr, prefix):
    arr = np.asarray(arr, dtype=np.float32)
    arr = arr[np.isfinite(arr)]
    arr = arr[arr > 0]

    if arr.size == 0:
        return {
            f"{prefix}_mean": np.nan,
            f"{prefix}_median": np.nan,
            f"{prefix}_std": np.nan,
            f"{prefix}_min": np.nan,
            f"{prefix}_max": np.nan,
            f"{prefix}_p10": np.nan,
            f"{prefix}_p25": np.nan,
            f"{prefix}_p75": np.nan,
            f"{prefix}_p90": np.nan,
            f"{prefix}_range": np.nan,
        }

    return {
        f"{prefix}_mean": float(np.mean(arr)),
        f"{prefix}_median": float(np.median(arr)),
        f"{prefix}_std": float(np.std(arr)),
        f"{prefix}_min": float(np.min(arr)),
        f"{prefix}_max": float(np.max(arr)),
        f"{prefix}_p10": float(np.percentile(arr, 10)),
        f"{prefix}_p25": float(np.percentile(arr, 25)),
        f"{prefix}_p75": float(np.percentile(arr, 75)),
        f"{prefix}_p90": float(np.percentile(arr, 90)),
        f"{prefix}_range": float(np.max(arr) - np.min(arr)),
    }


def mask_geometry(mask):
    mask_u8 = mask.astype(np.uint8)
    h, w = mask.shape
    area = int(mask_u8.sum())

    if area <= 0:
        return None

    ys, xs = np.where(mask_u8 > 0)
    x1, x2 = int(xs.min()), int(xs.max())
    y1, y2 = int(ys.min()), int(ys.max())

    bbox_w = x2 - x1 + 1
    bbox_h = y2 - y1 + 1
    bbox_area = bbox_w * bbox_h

    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    perimeter = float(sum(cv2.arcLength(c, True) for c in contours)) if contours else 0.0
    circularity = float(4 * np.pi * area / (perimeter * perimeter + 1e-6)) if perimeter > 0 else 0.0

    return {
        "image_width": w,
        "image_height": h,
        "image_area": w * h,
        "mask_area_px": area,
        "mask_area_ratio": area / float(w * h),
        "bbox_x1": x1,
        "bbox_y1": y1,
        "bbox_x2": x2,
        "bbox_y2": y2,
        "bbox_width": bbox_w,
        "bbox_height": bbox_h,
        "bbox_area": bbox_area,
        "bbox_area_ratio": bbox_area / float(w * h),
        "bbox_aspect_ratio": bbox_w / max(bbox_h, 1),
        "perimeter": perimeter,
        "circularity": circularity,
    }


def extract_features(depth, mask):
    geo = mask_geometry(mask)
    if geo is None:
        return None

    mask_depth = depth[mask]
    feats = {}
    feats.update(geo)
    feats.update(safe_stats(mask_depth, "depth"))

    # Ring around object as local background/plate reference
    mask_u8 = mask.astype(np.uint8)
    kernel = np.ones((35, 35), np.uint8)
    dilated = cv2.dilate(mask_u8, kernel, iterations=1).astype(bool)
    ring = dilated & (~mask)

    ring_depth = depth[ring]
    feats.update(safe_stats(ring_depth, "ring_depth"))

    food_med = feats.get("depth_median", np.nan)
    ring_med = feats.get("ring_depth_median", np.nan)
    ring_std = feats.get("ring_depth_std", np.nan)

    if np.isfinite(food_med) and np.isfinite(ring_med):
        height_signed = ring_med - food_med
        height_abs = abs(height_signed)
    else:
        height_signed = np.nan
        height_abs = np.nan

    feats["height_proxy_signed"] = float(height_signed) if np.isfinite(height_signed) else np.nan
    feats["height_proxy_abs"] = float(height_abs) if np.isfinite(height_abs) else np.nan
    feats["height_proxy_norm"] = float(height_signed / max(ring_std, 1e-6)) if np.isfinite(height_signed) and np.isfinite(ring_std) else np.nan

    feats["volume_proxy_abs"] = feats["mask_area_px"] * (feats["height_proxy_abs"] if np.isfinite(feats["height_proxy_abs"]) else 0)
    feats["volume_proxy_signed"] = feats["mask_area_px"] * (feats["height_proxy_signed"] if np.isfinite(feats["height_proxy_signed"]) else 0)
    feats["bbox_volume_proxy_abs"] = feats["bbox_area"] * (feats["height_proxy_abs"] if np.isfinite(feats["height_proxy_abs"]) else 0)
    feats["depth_contrast_ratio"] = feats["height_proxy_abs"] / max(ring_med, 1e-6) if np.isfinite(ring_med) and np.isfinite(feats["height_proxy_abs"]) else np.nan

    return feats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mask-zip", required=True)
    ap.add_argument("--image-zip", required=True)
    ap.add_argument("--depth-zip", required=True)
    ap.add_argument("--out-csv", required=True)
    ap.add_argument("--scene-start", type=int, default=0)
    ap.add_argument("--scene-end", type=int, default=100)
    ap.add_argument("--max-scenes", type=int, default=None)
    ap.add_argument("--max-rows", type=int, default=None)
    args = ap.parse_args()

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    skip = defaultdict(int)

    with zipfile.ZipFile(args.mask_zip) as mask_zf, \
         zipfile.ZipFile(args.image_zip) as img_zf, \
         zipfile.ZipFile(args.depth_zip) as depth_zf:

        mask_names = set(mask_zf.namelist())
        img_names = set(img_zf.namelist())
        depth_names = set(depth_zf.namelist())

        scenes = list(range(args.scene_start, args.scene_end + 1))
        if args.max_scenes is not None:
            scenes = scenes[:args.max_scenes]

        for scene_num in tqdm(scenes, desc="Scenes"):
            scene_id = f"{scene_num:04d}"
            scene_folder = f"scene_{scene_id}"
            meta_name = f"metadata/metadata/{scene_folder}/{scene_id}_metadata.json"

            if meta_name not in mask_names:
                skip["missing_metadata"] += 1
                continue

            try:
                meta = read_json_from_zip(mask_zf, meta_name)
            except Exception:
                skip["bad_metadata"] += 1
                continue

            objects = []
            for key, item in meta.items():
                cls = item.get("class")
                if cls in {"UNLABELLED", "plate"}:
                    continue

                instance_id = int(item.get("instance_id", -1))
                model_label = item.get("model_label", "")
                weight_g = parse_weight_g(model_label)

                if instance_id <= 1 or weight_g is None or weight_g <= 0:
                    skip["bad_object_weight"] += 1
                    continue

                objects.append({
                    "object_key": key,
                    "class_name": cls,
                    "model_label": model_label,
                    "semantic_id": item.get("semantic_id"),
                    "instance_id": instance_id,
                    "target_weight_g": weight_g,
                })

            if not objects:
                skip["no_food_objects"] += 1
                continue

            # 12 viewports based on observed structure
            for viewport in range(1, 13):
                stem = f"{scene_id}_viewport_{viewport}"
                img_name = f"{scene_folder}/{stem}.png"
                depth_name = f"{scene_folder}/{stem}.npy"

                if img_name not in img_names:
                    skip["missing_rgb"] += 1
                    continue
                if depth_name not in depth_names:
                    skip["missing_depth"] += 1
                    continue

                try:
                    # Only load once per viewport
                    rgb = read_rgb_from_zip(img_zf, img_name)
                    depth = read_depth_from_zip(depth_zf, depth_name)
                    rgb_w, rgb_h = rgb.size
                except Exception:
                    skip["bad_rgb_or_depth"] += 1
                    continue

                for obj in objects:
                    prim = obj["instance_id"]
                    mask_png = f"amodal_segmentation/amodal_segmentation/{scene_folder}/{stem}_prim_{prim}.png"
                    mask_json = f"amodal_segmentation/amodal_segmentation/{scene_folder}/{stem}_prim_{prim}.json"

                    if mask_png not in mask_names or mask_json not in mask_names:
                        skip["missing_mask"] += 1
                        continue

                    try:
                        mask_rgb = read_mask_from_zip(mask_zf, mask_png)
                        color_map = read_json_from_zip(mask_zf, mask_json)
                        mask = binary_mask_from_rgb(mask_rgb, color_map, prim)
                    except Exception:
                        skip["bad_mask"] += 1
                        continue

                    if mask is None or mask.sum() < 20:
                        skip["empty_mask"] += 1
                        continue

                    if depth.shape[:2] != mask.shape[:2]:
                        skip["shape_mismatch"] += 1
                        continue

                    feats = extract_features(depth, mask)
                    if feats is None:
                        skip["feature_fail"] += 1
                        continue

                    row = {
                        "dataset_source": "nutritionverse_synth",
                        "scene_id": scene_id,
                        "scene_num": scene_num,
                        "viewport_id": viewport,
                        "instance_id": obj["instance_id"],
                        "semantic_id": obj["semantic_id"],
                        "object_key": obj["object_key"],
                        "class_name": obj["class_name"],
                        "model_label": obj["model_label"],
                        "target_weight_g": obj["target_weight_g"],
                        "split": split_from_scene(scene_num),
                        "rgb_zip_path": img_name,
                        "depth_zip_path": depth_name,
                        "mask_zip_path": mask_png,
                        "rgb_width": rgb_w,
                        "rgb_height": rgb_h,
                    }
                    row.update(feats)
                    rows.append(row)

                    if args.max_rows is not None and len(rows) >= args.max_rows:
                        break

                if args.max_rows is not None and len(rows) >= args.max_rows:
                    break

            if args.max_rows is not None and len(rows) >= args.max_rows:
                break

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)

    print("\nDONE ✅")
    print("Rows:", len(df))
    print("Classes:", df["class_name"].nunique() if len(df) else 0)
    print("Output:", out_csv)
    print("Skip:", dict(skip))

    if len(df):
        print(df[["scene_id", "viewport_id", "class_name", "target_weight_g", "mask_area_px", "depth_median", "height_proxy_signed", "volume_proxy_abs", "split"]].head(20))


if __name__ == "__main__":
    main()