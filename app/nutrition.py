"""Nutrition lookup and macro calculation."""
import json
from pathlib import Path
from typing import Dict, Tuple

from loguru import logger


class NutritionDB:
    def __init__(self, mapping_path: str):
        self.mapping_path = Path(mapping_path)
        self.data: Dict[str, dict] = {}
        self.loaded = False
        self._load()

    @staticmethod
    def normalize_name(name: str) -> str:
        return name.strip().lower().replace(" ", "_").replace("-", "_")

    def _load(self) -> None:
        if not self.mapping_path.exists():
            logger.warning(f"Nutrition mapping not found: {self.mapping_path}")
            return
        with self.mapping_path.open("r", encoding="utf-8") as f:
            raw = json.load(f)
        self.data = {self.normalize_name(k): v for k, v in raw.items()}
        self.loaded = True
        logger.info(f"✓ Nutrition mapping loaded: {len(self.data)} items")

    def has_item(self, item_name: str) -> bool:
        return self.normalize_name(item_name) in self.data

    def get_item(self, item_name: str) -> Tuple[dict, str]:
        key = self.normalize_name(item_name)
        if key in self.data:
            return self.data[key], key

        # light aliasing for common detector labels
        aliases = {
            "white rice": "rice",
            "boiled rice": "rice",
            "fried egg": "egg",
            "boiled egg": "egg",
            "chicken breast": "chicken",
            "grilled chicken": "chicken",
        }
        alias_key = aliases.get(item_name.strip().lower())
        if alias_key and alias_key in self.data:
            return self.data[alias_key], alias_key

        raise KeyError(f"No nutrition data for '{item_name}'")

    def calculate(self, item_name: str, weight_g: float) -> dict:
        item, resolved_key = self.get_item(item_name)
        factor = max(weight_g, 0.0) / 100.0
        return {
            "resolved_name": resolved_key,
            "calories": round(item.get("kcal_per_100g", 0) * factor, 2),
            "protein_g": round(item.get("protein_per_100g", 0) * factor, 2),
            "carbs_g": round(item.get("carbs_per_100g", 0) * factor, 2),
            "fat_g": round(item.get("fat_per_100g", 0) * factor, 2),
            "density_g_cm3": float(item.get("density_g_cm3", 1.0)),
            "nutrition_source": item.get("source", "unknown"),
        }
