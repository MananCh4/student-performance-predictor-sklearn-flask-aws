# Student Performance Predictor

Predicts a student's final grade (G3) using historical academic records,
attendance, and personal background data.

## Dataset
UCI Student Performance Dataset (Portuguese subject)
- 649 students, 33 features
- Target: G3 (final grade 0-19)

## Models Compared
| Model | RMSE | R² |
|---|---|---|
| Linear Regression | 1.1988 | 0.8526 |
| Ridge Regression | 1.1982 | 0.8528 |
| Random Forest (default) | 1.2280 | 0.8454 |
| Random Forest (tuned) | 1.2459 | 0.8408 |

Best model: **Ridge Regression**

## Tech Stack
- Python, scikit-learn, Optuna, FastAPI, pandas, numpy

## Project Structure
```
src/preprocess.py  - data loading and encoding
src/train.py       - model training and HPO
src/evaluate.py    - metrics and feature importance
src/run.py         - main pipeline script
api/main.py        - FastAPI endpoint
```

## How to Run
```bash
pip install -r requirements.txt
python src/run.py
uvicorn api.main:app --reload
```

## API
- POST /predict - takes student features, returns predicted G3
- GET /docs - interactive Swagger UI