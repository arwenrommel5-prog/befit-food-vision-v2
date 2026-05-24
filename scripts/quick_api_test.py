"""Quick local API test.
Usage:
  python scripts/quick_api_test.py path/to/food.jpg http://127.0.0.1:8000
"""
import sys
from pathlib import Path

import requests


def main() -> None:
    if len(sys.argv) < 2:
        print(__doc__)
        raise SystemExit(1)
    image_path = Path(sys.argv[1])
    base_url = sys.argv[2].rstrip("/") if len(sys.argv) > 2 else "http://127.0.0.1:8000"
    if not image_path.exists():
        raise FileNotFoundError(image_path)

    with image_path.open("rb") as f:
        response = requests.post(
            f"{base_url}/api/v1/befit-vision",
            files={"image": (image_path.name, f, "image/jpeg")},
            data={"user_id": "test-user", "user_daily_target_calories": 2200, "calories_consumed_today": 700},
            timeout=120,
        )
    print(response.status_code)
    print(response.text[:2000])


if __name__ == "__main__":
    main()
