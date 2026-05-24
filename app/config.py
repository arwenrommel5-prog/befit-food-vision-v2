"""Application configuration for BeFit Food Vision V2."""
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    api_version: str = "v1"
    environment: str = "development"
    port: int = 8000

    yolo_weights_path: str = "models/yolo_food_items_seg.pt"
    weight_estimator_path: str = "models/weight_estimator.pkl"
    nutrition_mapping_path: str = "labels/nutrition_mapping.json"
    depth_model_name: str = "depth-anything-v2-small"
    enable_depth: bool = False

    max_image_size_mb: int = 10
    max_items_per_image: int = 20
    min_detection_confidence: float = 0.25

    log_level: str = "INFO"
    log_format: str = "json"
    usda_api_key: str | None = None

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    @property
    def yolo_path(self) -> Path:
        return Path(self.yolo_weights_path)

    @property
    def weight_model_path(self) -> Path:
        return Path(self.weight_estimator_path)

    @property
    def nutrition_path(self) -> Path:
        return Path(self.nutrition_mapping_path)


settings = Settings()
