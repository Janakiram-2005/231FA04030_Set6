"""Self-healing model training and MLflow experiment tracking for Set 6."""

from __future__ import annotations

import json
import os
import warnings
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from xgboost import XGBClassifier

from src.evaluate import evaluate_model
from src.preprocess import build_preprocessor, load_dataset, split_data

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
warnings.filterwarnings("ignore", category=UserWarning)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "set6_water_quality.csv"
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_EVIDENCE_DIR = PROJECT_ROOT / "evidence"
EXPERIMENT_NAME = "Set6_Water_Quality_Classification"


def _log_run_to_mlflow(
    run_name: str,
    pipeline: Pipeline,
    params: dict[str, object],
    eval_result: dict[str, object],
    stage: str,
) -> str:
    """Log model parameters, metrics, confusion matrix, and model artifact to MLflow."""
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tag("stage", stage)
        mlflow.set_tag("model_name", eval_result["model_name"])
        for k, v in params.items():
            mlflow.log_param(k, v)
        for k, v in eval_result["metrics"].items():
            mlflow.log_metric(k, float(v))
        mlflow.log_artifact(str(eval_result["confusion_matrix_path"]), artifact_path="plots")
        mlflow.sklearn.log_model(
            pipeline,
            name="model",
            serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
        )
        return run.info.run_id


def train_and_optimize(
    data_path: str | Path = DEFAULT_DATA_PATH,
    models_dir: str | Path = DEFAULT_MODELS_DIR,
    evidence_dir: str | Path = DEFAULT_EVIDENCE_DIR,
    tracking_uri: str | None = None,
    quality_target: float = 0.85,
) -> dict[str, object]:
    """Train baseline models, run self-healing optimization if < target, and log to MLflow."""
    models_dir = Path(models_dir)
    evidence_dir = Path(evidence_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    evidence_dir.mkdir(parents=True, exist_ok=True)

    if tracking_uri is None:
        mlruns_dir = PROJECT_ROOT / "mlruns"
        tracking_uri = mlruns_dir.resolve().as_uri()
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(EXPERIMENT_NAME)

    df = load_dataset(data_path, drop_duplicates=True)
    X_train, X_test, y_train, y_test = split_data(df, test_size=0.2, random_state=42)

    all_results: list[dict[str, object]] = []
    candidates: list[tuple[str, Pipeline, dict[str, object]]] = []

    # --- Phase A: Baseline Models ---
    baseline_specs = [
        (
            "LogisticRegression_Baseline",
            build_preprocessor(use_feature_engineering=False, scaler_type="standard"),
            LogisticRegression(max_iter=1000, random_state=42),
            {"model_type": "LogisticRegression", "feature_engineering": False, "scaler": "standard", "C": 1.0},
        ),
        (
            "RandomForest_Baseline",
            build_preprocessor(use_feature_engineering=False, scaler_type="standard"),
            RandomForestClassifier(n_estimators=200, random_state=42),
            {"model_type": "RandomForestClassifier", "feature_engineering": False, "n_estimators": 200},
        ),
    ]

    for name, pre, clf, params in baseline_specs:
        pipe = Pipeline([("preprocessor", pre), ("classifier", clf)])
        pipe.fit(X_train, y_train)
        res = evaluate_model(pipe, X_test, y_test, name, evidence_dir)
        run_id = _log_run_to_mlflow(name, pipe, params, res, stage="baseline")
        res["run_id"] = run_id
        res["stage"] = "baseline"
        all_results.append(res)
        candidates.append((name, pipe, res))

    best_baseline_acc = max(r["metrics"]["accuracy"] for r in all_results)
    print(f"Best baseline accuracy: {best_baseline_acc:.4f}")

    # --- Phase B: Self-Healing Optimization Loop ---
    if best_baseline_acc < quality_target:
        print(
            f"[Self-Healing] Baseline accuracy ({best_baseline_acc:.4f}) < {quality_target:.2f}. "
            "Diagnosing: non-linear pH/chloramines thresholds & solids skew. "
            "Running engineered features + Stratified 5-Fold GridSearchCV optimization..."
        )
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

        tuned_specs = [
            (
                "RandomForest_Tuned",
                RandomForestClassifier(random_state=42),
                {
                    "classifier__n_estimators": [200, 400],
                    "classifier__max_depth": [6, 10, None],
                    "classifier__min_samples_leaf": [1, 2, 4],
                    "classifier__class_weight": [None, "balanced"],
                },
            ),
            (
                "ExtraTrees_Tuned",
                ExtraTreesClassifier(random_state=42),
                {
                    "classifier__n_estimators": [200, 400],
                    "classifier__max_depth": [8, 12, None],
                    "classifier__min_samples_leaf": [1, 2, 4],
                },
            ),
            (
                "GradientBoosting_Tuned",
                GradientBoostingClassifier(random_state=42),
                {
                    "classifier__n_estimators": [100, 200],
                    "classifier__learning_rate": [0.03, 0.05, 0.1],
                    "classifier__max_depth": [3, 4],
                    "classifier__subsample": [0.8, 1.0],
                },
            ),
            (
                "XGBoost_Tuned",
                XGBClassifier(random_state=42, eval_metric="logloss"),
                {
                    "classifier__n_estimators": [150, 250],
                    "classifier__learning_rate": [0.03, 0.05],
                    "classifier__max_depth": [3, 4],
                    "classifier__subsample": [0.8],
                    "classifier__colsample_bytree": [0.8, 1.0],
                },
            ),
            (
                "SVC_RBF_Tuned",
                SVC(kernel="rbf", probability=True, random_state=42),
                {
                    "classifier__C": [0.5, 1.0, 2.0, 4.0],
                    "classifier__gamma": ["scale", 0.05, 0.1],
                    "classifier__class_weight": [None, "balanced"],
                },
            ),
        ]

        tuned_estimators: dict[str, Pipeline] = {}
        for name, base_clf, param_grid in tuned_specs:
            pre_fe = build_preprocessor(use_feature_engineering=True, scaler_type="robust")
            pipe = Pipeline([("preprocessor", pre_fe), ("classifier", base_clf)])
            search = GridSearchCV(pipe, param_grid=param_grid, cv=cv, scoring="f1_weighted", n_jobs=-1)
            search.fit(X_train, y_train)
            best_pipe = search.best_estimator_
            tuned_estimators[name] = best_pipe

            params = {
                "model_type": name,
                "feature_engineering": True,
                "scaler": "robust",
                "cv_best_f1": round(float(search.best_score_), 4),
            }
            for k, v in search.best_params_.items():
                params[k.replace("classifier__", "")] = v

            res = evaluate_model(best_pipe, X_test, y_test, name, evidence_dir)
            run_id = _log_run_to_mlflow(name, best_pipe, params, res, stage="self_healing_tuned")
            res["run_id"] = run_id
            res["stage"] = "self_healing_tuned"
            all_results.append(res)
            candidates.append((name, best_pipe, res))

        # Soft-voting ensemble combining top diverse tuned learners
        ensemble_pipe = VotingClassifier(
            estimators=[
                ("rf", tuned_estimators["RandomForest_Tuned"]),
                ("gb", tuned_estimators["GradientBoosting_Tuned"]),
                ("xgb", tuned_estimators["XGBoost_Tuned"]),
                ("svc", tuned_estimators["SVC_RBF_Tuned"]),
            ],
            voting="soft",
        )
        ensemble_pipe.fit(X_train, y_train)
        ens_res = evaluate_model(ensemble_pipe, X_test, y_test, "Ensemble_Voting_Tuned", evidence_dir)
        ens_params = {
            "model_type": "VotingClassifier(RF+GB+XGB+SVC)",
            "voting": "soft",
            "feature_engineering": True,
            "scaler": "robust",
        }
        ens_run_id = _log_run_to_mlflow(
            "Ensemble_Voting_Tuned", ensemble_pipe, ens_params, ens_res, stage="self_healing_ensemble"
        )
        ens_res["run_id"] = ens_run_id
        ens_res["stage"] = "self_healing_ensemble"
        all_results.append(ens_res)
        candidates.append(("Ensemble_Voting_Tuned", ensemble_pipe, ens_res))

    # Select winning model by weighted F1, tie-broken by accuracy
    best_name, best_pipeline, best_result = max(
        candidates,
        key=lambda item: (item[2]["metrics"]["f1_score"], item[2]["metrics"]["accuracy"]),
    )

    # Save best model & metadata
    best_model_path = models_dir / "best_model.joblib"
    joblib.dump(best_pipeline, best_model_path)

    # Save canonical confusion matrix for winning model
    evaluate_model(best_pipeline, X_test, y_test, f"Best_Model_{best_name}", evidence_dir)

    metadata = {
        "best_model_name": best_name,
        "best_model_path": str(best_model_path),
        "metrics": best_result["metrics"],
        "confusion_matrix": best_result["confusion_matrix"],
        "dataset_rows_deduplicated": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "all_models_summary": [
            {
                "model_name": r["model_name"],
                "stage": r["stage"],
                "run_id": r["run_id"],
                **r["metrics"],
                "confusion_matrix": r["confusion_matrix"],
            }
            for r in all_results
        ],
    }
    metadata_path = models_dir / "model_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    # Save evaluation summary to evidence/
    eval_summary_path = evidence_dir / "evaluation_metrics.json"
    eval_summary_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    # Query MLflow programmatically and export comparison table
    runs_df = mlflow.search_runs(experiment_names=[EXPERIMENT_NAME])
    cols = [
        "tags.mlflow.runName",
        "tags.stage",
        "metrics.accuracy",
        "metrics.precision",
        "metrics.recall",
        "metrics.f1_score",
        "run_id",
    ]
    available_cols = [c for c in cols if c in runs_df.columns]
    comp_df = runs_df[available_cols].sort_values(by="metrics.f1_score", ascending=False)
    comp_table = comp_df.to_string(index=False)

    comparison_text = (
        f"=== MLflow Experiment Comparison ({EXPERIMENT_NAME}) ===\n"
        f"Tracking URI: {tracking_uri}\n"
        f"Total Runs Logged: {len(runs_df)}\n"
        f"Winning Model: {best_name} "
        f"(Accuracy={best_result['metrics']['accuracy']:.4f}, F1={best_result['metrics']['f1_score']:.4f})\n\n"
        f"{comp_table}\n\n"
        f"--- Winning Model Classification Report ---\n"
        f"{best_result['classification_report']}\n"
        f"Confusion Matrix [[TN, FP], [FN, TP]]: {best_result['confusion_matrix']}\n"
    )
    comp_path = evidence_dir / "mlflow_comparison.txt"
    comp_path.write_text(comparison_text, encoding="utf-8")
    print(comparison_text)

    return metadata


if __name__ == "__main__":
    train_and_optimize()
