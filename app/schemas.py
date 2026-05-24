"""Pydantic schemas for API request/response validation."""
from enum import Enum
from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field, field_validator


MEAL_CATEGORY_TERMS = {
    "meal", "plate", "dish", "breakfast", "lunch", "dinner", "snack",
    "food", "mixed_food", "combo", "set_menu"
}


class WeightMethod(str, Enum):
    LEARNED_REGRESSION = "learned_regression"
    HEURISTIC = "heuristic"


class IngredientDetection(BaseModel):
    name: str = Field(..., description="Ingredient/food item name from taxonomy, not a meal category")
    confidence: float = Field(..., ge=0.0, le=1.0)
    estimated_weight_g: float = Field(..., gt=0)
    calories: float = Field(..., ge=0)
    protein_g: float = Field(..., ge=0)
    carbs_g: float = Field(..., ge=0)
    fat_g: float = Field(..., ge=0)
    bbox: List[int] = Field(..., min_length=4, max_length=4)
    weight_method: WeightMethod = Field(...)

    model_config = {
        "json_schema_extra": {
            "example": {
                "name": "egg",
                "confidence": 0.91,
                "estimated_weight_g": 55.0,
                "calories": 85.2,
                "protein_g": 7.1,
                "carbs_g": 0.6,
                "fat_g": 6.0,
                "bbox": [100, 120, 220, 240],
                "weight_method": "learned_regression"
            }
        }
    }


class Macros(BaseModel):
    protein_g: float = Field(..., ge=0)
    carbs_g: float = Field(..., ge=0)
    fat_g: float = Field(..., ge=0)


class DailyBudget(BaseModel):
    target_calories: Optional[int] = Field(None, ge=0)
    consumed_before_this_meal: Optional[int] = Field(None, ge=0)
    this_meal_calories: float = Field(..., ge=0)
    remaining_after_this_meal: Optional[float] = None


class VisionResponse(BaseModel):
    status: str = Field(..., pattern="^(success|error|degraded)$")
    feature_name: Literal["befit food vision"] = "befit food vision"
    user_id: str
    processing_time_ms: float = Field(..., ge=0)
    total_calories: float = Field(..., ge=0)
    macros: Macros
    daily_budget: Optional[DailyBudget] = None
    ingredients_detected: List[IngredientDetection]
    annotated_image_base64: str = Field(..., pattern="^data:image/jpeg;base64,")
    warnings: List[str] = Field(default_factory=list)

    @field_validator("ingredients_detected")
    @classmethod
    def validate_no_meal_classification(cls, items: List[IngredientDetection]) -> List[IngredientDetection]:
        for item in items:
            normalized = item.name.lower().replace("-", "_").replace(" ", "_")
            parts = set(normalized.split("_")) | {normalized}
            if parts & MEAL_CATEGORY_TERMS:
                raise ValueError(f"Item-based only: '{item.name}' appears to be a meal category")
        return items

    model_config = {"extra": "forbid"}


class HealthResponse(BaseModel):
    status: str = Field(..., pattern="^(healthy|degraded|unhealthy)$")
    version: str
    models_loaded: Dict[str, bool]
    missing_files: List[str] = Field(default_factory=list)
    timestamp: float
