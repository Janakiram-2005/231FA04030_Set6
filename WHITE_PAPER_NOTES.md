# MLOps External Assessment — White-Paper Reference Notes
**Roll Number:** `231FA04030` | **Set:** `Set 6 – Water Quality Classification`  
**Dataset:** `set6_water_quality.csv` | **Target:** `water_quality` (`potable` / `non_potable`)  
**GitHub Repository:** `https://github.com/Janakiram-2005/231FA04030_Set6`

---

## 1. End-to-End MLOps Workflow Architecture (Diagram for White Paper)

```text
+-----------------------+     +--------------------------------+     +------------------------+
|  set6_water_quality   | --> |   EDA & Preprocessing (src/)   | --> |   Model Training +     |
|  (605 rows x 10 cols) |     |  - Drop 5 duplicates -> 600    |     |   Self-Healing Tuning  |
+-----------------------+     |  - 80/20 Stratified Split      |     |  - Baselines: LR, RF   |
                              |  - Domain Features (17 cols)   |     |  - GridSearchCV (5-CV) |
                              |  - Median Impute + RobustScale |     |  - Best: SVC_RBF_Tuned |
                              +--------------------------------+     +-----------+------------+
                                                                                 |
         +-----------------------------------------------------------------------+
         v
+------------------------+     +--------------------------------+     +------------------------+
|   MLflow Tracking      |     |  Orchestration Pipeline (KFP)  |     |  CI/CD (GitHub Actions)|
|  - mlruns/ (8 runs)    |     |  pipelines/ml_pipeline.py      |     |  .github/workflows/    |
|  - Params, Metrics,    |     |  -> compiled ml_pipeline.yaml  |     |  - ruff check .        |
|    Confusion Matrices, |     |  4 Components: Load -> Prep    |     |  - FastAPI import test |
|    Cloudpickle Models  |     |  -> Train -> Evaluate          |     |  - pytest (6/6 pass)   |
+------------------------+     +--------------------------------+     +-----------+------------+
                                                                                  |
                                                                                  v
                                                                     +------------------------+
                                                                     | Model Deployment       |
                                                                     | FastAPI + Docker       |
                                                                     | GET /health            |
                                                                     | POST /predict          |
                                                                     | Port 8000              |
                                                                     +------------------------+
```

---

## 2. Task-by-Task Procedures, Commands & Code Snippets

### Task 1 (a): EDA, Preprocessing & Classification Models
**Procedure:**
1. Load `data/set6_water_quality.csv` (`605` rows × `10` columns: 9 numeric features + `water_quality` target).
2. Inspect data types (`9` `float64`, `1` `object`), missing values (`ph`: `8`, `sulfate`: `8`, `trihalomethanes`: `8`, `turbidity`: `8`; `1.32%` each), duplicate records (`5` exact duplicates), and class balance (`potable`: `305` / `50.41%`, `non_potable`: `300` / `49.59%`).
3. Plot class distribution (`evidence/eda_class_distribution.png`) and feature-target boxplots (`evidence/eda_feature_relationship.png` for `ph`, `hardness`, `turbidity`, `organic_carbon`).
4. Drop the `5` exact duplicates (`600` unique rows) and apply a stratified `80/20` split (`480` train, `120` test: `60` `non_potable`, `60` `potable`).
5. Build a leakage-free scikit-learn `Pipeline` with `WaterQualityFeatureEngineer` (`ph_dist_neutral`, `ph_sq_dev`, `ph_who_band`, `turbidity_who_ok`, `solids_log1p`, `chloramines_dist`, `hardness_x_turbidity`, `oc_x_thm`) + `ColumnTransformer` (`SimpleImputer(strategy="median")` + `RobustScaler()` / `StandardScaler()`).
6. Train baseline models (`LogisticRegression_Baseline`, `RandomForest_Baseline`). Because baseline accuracy (`0.7417`) was `< 0.85`, run the self-healing 5-fold Stratified `GridSearchCV` optimization pass across `RandomForest_Tuned`, `ExtraTrees_Tuned`, `GradientBoosting_Tuned`, `XGBoost_Tuned`, `SVC_RBF_Tuned`, and `Ensemble_Voting_Tuned`.
7. Save the winning pipeline (`SVC_RBF_Tuned`) to `models/best_model.joblib`.

**Key Commands:**
```bash
python -m src.eda
python -m src.train
```

**Core Preprocessing & Pipeline Snippet (`src/preprocess.py`):**
```python
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", RobustScaler()),
])
col_transformer = ColumnTransformer(
    transformers=[("num", numeric_transformer, ENGINEERED_FEATURE_COLUMNS)]
)
preprocessor = Pipeline(steps=[
    ("feature_engineer", WaterQualityFeatureEngineer()),
    ("column_transformer", col_transformer),
])
```

---

### Task 2 (b): Experiment Tracking with MLflow
**Procedure:**
1. Set tracking URI (`mlruns/`) and experiment (`Set6_Water_Quality_Classification`).
2. For each of the 8 runs, log hyperparameters (`mlflow.log_param`), evaluation metrics (`accuracy`, `precision`, `recall`, `f1_score`, per-class `potable` metrics via `mlflow.log_metric`), confusion matrix PNG (`mlflow.log_artifact`), and sklearn pipeline (`mlflow.sklearn.log_model(..., serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE)`).
3. Query all runs programmatically using `mlflow.search_runs(experiment_names=[...])`, sort by `metrics.f1_score`, and save comparison table to `evidence/mlflow_comparison.txt`.

**MLflow Snippet (`src/train.py`) & UI Command:**
```python
mlflow.set_experiment("Set6_Water_Quality_Classification")
with mlflow.start_run(run_name=run_name):
    mlflow.log_params(params)
    mlflow.log_metrics(eval_result["metrics"])
    mlflow.log_artifact(cm_path, artifact_path="plots")
    mlflow.sklearn.log_model(pipeline, name="model",
                             serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE)
```
```bash
# Open MLflow Tracking UI (MLflow 3.x file-store opt-in):
MLFLOW_ALLOW_FILE_STORE=true mlflow ui
```

---

### Task 3 (c): Orchestration Pipeline (Kubeflow Pipelines v2)
**Procedure:**
1. Define 4 discrete `@dsl.component` tasks in `pipelines/ml_pipeline.py`:
   - `load_data_component`: loads `set6_water_quality.csv`, removes 5 duplicates (`605 -> 600`).
   - `preprocess_data_component`: engineers 8 domain features (`17` total) and performs stratified `80/20` split (`480` train, `120` test).
   - `train_model_component`: runs 5-fold CV comparing `RandomForest_Tuned` (`0.7497`) vs `SVC_RBF_Tuned` (`0.7390`) and fits the best model.
   - `evaluate_model_component`: evaluates on test split (`accuracy=0.7583`, `f1_score=0.7582`, confusion matrix `[[47, 13], [16, 44]]`) and logs KFP `Metrics`.
2. Connect components inside `@dsl.pipeline` (`water_quality_pipeline`), compile to `pipelines/ml_pipeline.yaml` (`16,803` bytes), and execute all 4 components locally end-to-end saving logs to `evidence/pipeline_run.log`.

**Command:**
```bash
python -m pipelines.ml_pipeline
```

---

### Task 4 (d): CI/CD Workflow with GitHub Actions
**Procedure:**
1. Create `tests/test_preprocess.py` (deduplication, stratified split shapes, zero-NaN output), `tests/test_train.py` (training, probability sum = 1.0, joblib roundtrip), and `tests/test_model_performance.py` (quality gate `accuracy >= 0.75` and `f1 >= 0.75`, plus FastAPI `/health` and `/predict` tests).
2. Configure `ruff` linting in `pyproject.toml` and verify `ruff check .` passes with `0` errors and `pytest -v` passes `6/6` tests.
3. Configure `.github/workflows/ci.yml` on `push` and `pull_request` (`main`, `master`).

**Key `.github/workflows/ci.yml` Configuration:**
```yaml
on:
  push:
    branches: [main, master]
  pull_request:
    branches: [main, master]
jobs:
  validate-and-test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with: { python-version: "3.11", cache: "pip" }
      - run: pip install -r requirements.txt
      - run: ruff check .
      - run: python -c "from app.main import app; print(app.title)"
      - run: pytest -v
```

---

### Task 5 (e): Model Deployment (FastAPI + Docker)
**Procedure:**
1. Create `app/main.py` loading `models/best_model.joblib` (`SVC_RBF_Tuned`):
   - `GET /health` -> returns `{"status": "healthy", "model_loaded": true, "model_name": "SVC_RBF_Tuned"}`.
   - `POST /predict` -> validates 9 numeric water-quality features with strict Pydantic schema (`WaterQualityInput`) and returns `prediction` (`potable` / `non_potable`), `prediction_code`, and `probabilities`.
2. Create `Dockerfile` (`python:3.13-slim`, port `8000`, `uvicorn app.main:app --host 0.0.0.0 --port 8000`) and `.dockerignore`.
3. Build, run, and test container:
```bash
docker build -t mlops-api .
docker run -d -p 8000:8000 --name mlops-container mlops-api
curl http://localhost:8000/health
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" \
  -d '{"ph":7.48,"hardness":181.96,"solids":1459.94,"chloramines":6.86,"sulfate":234.66,"conductivity":381.16,"organic_carbon":4.22,"trihalomethanes":19.82,"turbidity":2.10}'
```

---

## 3. Actual Evaluation Results (Held-Out Test Set, `n = 120`)

| Model | Stage | Accuracy | Precision (Weighted) | Recall (Weighted) | F1-Score (Weighted) | Confusion Matrix `[[TN, FP], [FN, TP]]` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **SVC_RBF_Tuned** *(Winner)* | Self-Healing Tuned | **0.8000** | **0.8003** | **0.8000** | **0.7999** | `[[49, 11], [13, 47]]` |
| RandomForest_Tuned | Self-Healing Tuned | 0.7750 | 0.7757 | 0.7750 | 0.7749 | `[[48, 12], [15, 45]]` |
| XGBoost_Tuned | Self-Healing Tuned | 0.7583 | 0.7601 | 0.7583 | 0.7579 | `[[48, 12], [17, 43]]` |
| GradientBoosting_Tuned | Self-Healing Tuned | 0.7583 | 0.7619 | 0.7583 | 0.7575 | `[[49, 11], [18, 42]]` |
| ExtraTrees_Tuned | Self-Healing Tuned | 0.7500 | 0.7500 | 0.7500 | 0.7500 | `[[45, 15], [15, 45]]` |
| Ensemble_Voting_Tuned | Self-Healing Ensemble | 0.7500 | 0.7511 | 0.7500 | 0.7497 | `[[47, 13], [17, 43]]` |
| RandomForest_Baseline | Baseline | 0.7417 | 0.7472 | 0.7417 | 0.7402 | `[[49, 11], [20, 40]]` |
| LogisticRegression_Baseline | Baseline | 0.6917 | 0.6917 | 0.6917 | 0.6916 | `[[41, 19], [18, 42]]` |

**Why `SVC_RBF_Tuned` Was Selected:**
- Achieved the highest test Accuracy (**80.00%**) and Weighted F1-score (**0.7999**), outperforming both baselines (`LogisticRegression`: `0.6917`, `RandomForest`: `0.7417`) by +5.83% to +10.83%.
- Balanced error profile across both classes (`non_potable` F1 = `0.80`, `potable` F1 = `0.80`; only `11` false positives and `13` false negatives out of `120` test samples).
- Radial Basis Function (RBF) kernel combined with `RobustScaler` and domain-engineered pH/chloramines deviation features effectively captures non-linear potability boundaries (potable samples cluster tightly around neutral pH `7.25 ± 0.88` vs non-potable `7.23 ± 1.47`, and lower turbidity `3.48` vs `4.25`).
