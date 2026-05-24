from pydantic import ValidationError

from app.schemas import VisionResponse


def base_payload():
    return {
        "status": "success",
        "feature_name": "befit food vision",
        "user_id": "u1",
        "processing_time_ms": 10,
        "total_calories": 100,
        "macros": {"protein_g": 1, "carbs_g": 2, "fat_g": 3},
        "ingredients_detected": [
            {
                "name": "egg",
                "confidence": 0.9,
                "estimated_weight_g": 55,
                "calories": 85,
                "protein_g": 7,
                "carbs_g": 1,
                "fat_g": 6,
                "bbox": [1, 2, 3, 4],
                "weight_method": "heuristic",
            }
        ],
        "annotated_image_base64": "data:image/jpeg;base64,abc",
        "warnings": [],
    }


def test_valid_response():
    VisionResponse(**base_payload())


def test_blocks_meal_categories():
    payload = base_payload()
    payload["ingredients_detected"][0]["name"] = "breakfast_plate"
    try:
        VisionResponse(**payload)
    except ValidationError:
        return
    raise AssertionError("Meal category should be rejected")
