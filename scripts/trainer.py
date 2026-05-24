"""Training pipeline skeleton for BeFit Food Vision V2.

Goal:
1) Train YOLOv8 segmentation on item-level food labels only.
2) Train a weight regression model from geometry/depth features + real gram labels.
3) Export deploy artifacts to models/ and labels/.

This script is intentionally safe: it validates expected files and gives clear next steps.
Add your dataset paths, data.yaml, and weight CSV before running real training.
"""
import argparse
import json
from pathlib import Path


DEFAULT_MODEL_DIR = "models"
DEFAULT_LABEL_DIR = "labels"


def ensure_dirs(base_dir: Path) -> None:
    for folder in ["models", "labels", "data", "outputs", "logs", "deploy"]:
        (base_dir / folder).mkdir(parents=True, exist_ok=True)


def prepare(base_dir: Path) -> None:
    ensure_dirs(base_dir)
    manifest = {
        "project": "BeFit Food Vision V2",
        "required_artifacts": {
            "yolo_weights": "models/yolo_food_items_seg.pt",
            "weight_estimator": "models/weight_estimator.pkl",
            "nutrition_mapping": "labels/nutrition_mapping.json",
        },
        "training_steps": [
            "Prepare item-level segmentation dataset; no meal/dish classes.",
            "Train YOLOv8 segmentation with data.yaml.",
            "Extract bbox/mask/depth features and train weight regression from gram labels.",
            "Validate API on real meal images and compare estimated calories vs labels.",
        ],
    }
    (base_dir / "deploy" / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("✓ Project folders prepared")
    print("✓ Wrote deploy/manifest.json")


def train_yolo(base_dir: Path, data_yaml: str, epochs: int, imgsz: int) -> None:
    data_path = Path(data_yaml)
    if not data_path.exists():
        raise FileNotFoundError(
            f"YOLO data.yaml not found: {data_path}. Create item-level segmentation dataset first."
        )
    from ultralytics import YOLO

    model = YOLO("yolov8n-seg.pt")
    model.train(data=str(data_path), epochs=epochs, imgsz=imgsz, project=str(base_dir / "outputs"), name="yolo_food_items_seg")
    best = base_dir / "outputs" / "yolo_food_items_seg" / "weights" / "best.pt"
    target = base_dir / "models" / "yolo_food_items_seg.pt"
    if best.exists():
        target.write_bytes(best.read_bytes())
        print(f"✓ YOLO weights exported to {target}")


def train_weight_model(base_dir: Path, feature_csv: str) -> None:
    csv_path = Path(feature_csv)
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Feature CSV not found: {csv_path}. Expected columns: features + target_weight_g."
        )
    import joblib
    import pandas as pd
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.metrics import mean_absolute_error
    from sklearn.model_selection import train_test_split

    df = pd.read_csv(csv_path)
    if "target_weight_g" not in df.columns:
        raise ValueError("feature_csv must contain target_weight_g")
    feature_cols = [c for c in df.columns if c != "target_weight_g"]
    x_train, x_val, y_train, y_val = train_test_split(df[feature_cols], df["target_weight_g"], test_size=0.2, random_state=42)
    model = RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)
    model.fit(x_train, y_train)
    preds = model.predict(x_val)
    mae = mean_absolute_error(y_val, preds)
    payload = {"model": model, "feature_columns": feature_cols, "mae_g": float(mae)}
    output = base_dir / "models" / "weight_estimator.pkl"
    joblib.dump(payload, output)
    print(f"✓ Weight estimator exported to {output} | MAE={mae:.2f}g")


def validate_artifacts(base_dir: Path) -> None:
    required = [
        base_dir / "models" / "yolo_food_items_seg.pt",
        base_dir / "models" / "weight_estimator.pkl",
        base_dir / "labels" / "nutrition_mapping.json",
    ]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        print("⚠ Missing deploy artifacts:")
        for item in missing:
            print(f"  - {item}")
    else:
        print("✓ All deploy artifacts exist")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["prepare", "train-yolo", "train-weight", "validate", "all"])
    parser.add_argument("--base-dir", default=".")
    parser.add_argument("--data-yaml", default="data/data.yaml")
    parser.add_argument("--feature-csv", default="data/weight_features.csv")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()

    base_dir = Path(args.base_dir).resolve()
    ensure_dirs(base_dir)

    if args.command in {"prepare", "all"}:
        prepare(base_dir)
    if args.command in {"train-yolo", "all"}:
        train_yolo(base_dir, args.data_yaml, args.epochs, args.imgsz)
    if args.command in {"train-weight", "all"}:
        train_weight_model(base_dir, args.feature_csv)
    if args.command in {"validate", "all"}:
        validate_artifacts(base_dir)


if __name__ == "__main__":
    main()
