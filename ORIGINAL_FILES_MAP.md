# Original snippets mapped to cleaned project

| Original content | Cleaned file |
|---|---|
| FastAPI main entrypoint | `app/main.py` |
| Pydantic schemas | `app/schemas.py` |
| Core inference engine idea | `app/engine.py`, `app/detector.py`, `app/weight_estimator.py`, `app/nutrition.py` |
| Depth estimation module | `app/depth_estimator.py` |
| Annotation utilities | `app/annotation.py` |
| Nutrition JSON | `labels/nutrition_mapping.json` |
| Requirements snippet | `requirements.txt` |
| Railway config | `railway.toml` |
| Start script | `start.sh` |
| Env variables | `.env.example` |
| Colab notebook | `notebooks/befit_food_vision_v2_training.ipynb` |
| Gitignore | `.gitignore` |

## Notes

The cleaned version separates responsibilities instead of putting too much logic in one file. It also runs in degraded mode when trained models are missing, so the API can still start and show clear health warnings.
