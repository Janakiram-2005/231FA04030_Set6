# 231FA04030_Set6 — Set 6: Water Quality Classification (MLOps External Assessment)

End-to-end MLOps pipeline for **Set 6 – Water Quality Classification** (`set6_water_quality.csv`), classifying water samples as `potable` or `non_potable` from 9 physicochemical measurements (`ph`, `hardness`, `solids`, `chloramines`, `sulfate`, `conductivity`, `organic_carbon`, `trihalomethanes`, `turbidity`).

## Project Structure

```text
231FA04030_Set6/
├── .github/workflows/ci.yml      # GitHub Actions CI (Ruff lint, FastAPI import check, Pytest gate)
├── app/main.py                   # FastAPI serving app (/health, /predict)
├── data/set6_water_quality.csv   # Set 6 dataset (605 rows, 10 columns)
├── evidence/                     # EDA plots/report, confusion matrices, MLflow table, logs, API output
├── mlruns/                       # MLflow tracking store (Set6_Water_Quality_Classification)
├── models/                       # Serialized winning pipeline (best_model.joblib) & metadata
├── pipelines/
│   ├── ml_pipeline.py            # KFP v2 components + local runner
│   └── ml_pipeline.yaml          # Compiled Kubeflow Pipelines specification
├── src/
│   ├── eda.py                    # Exploratory Data Analysis & visualizations
│   ├── preprocess.py             # Deduplication, domain feature engineering, imputation & scaling
│   ├── train.py                  # Self-healing optimization loop & MLflow experiment logging
│   └── evaluate.py               # Accuracy, Precision, Recall, F1 & Confusion Matrix plots
├── tests/                        # Pytest unit & model performance quality-gate tests
├── Dockerfile                    # Production FastAPI container (port 8000)
├── requirements.txt              # Pinned Python dependencies
└── WHITE_PAPER_NOTES.md          # Complete exam white-paper reference sheet
```

## Quickstart Commands

```bash
# 1. Run Exploratory Data Analysis
python -m src.eda

# 2. Train Models + Self-Healing Optimization + MLflow Tracking
python -m src.train

# 3. Open MLflow UI (with file store enabled for MLflow 3.x)
MLFLOW_ALLOW_FILE_STORE=true mlflow ui

# 4. Compile & Run KFP Orchestration Pipeline Locally
python -m pipelines.ml_pipeline

# 5. Lint & Test (CI checks)
ruff check .
pytest -v

# 6. Build & Run Docker Container
docker build -t mlops-api .
docker run -d -p 8000:8000 --name mlops-container mlops-api
```
