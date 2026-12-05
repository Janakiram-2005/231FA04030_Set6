"""Kubeflow Pipelines (KFP v2) + Local Orchestration Runner for Set 6 Water Quality."""

import json
import logging
import tempfile
from pathlib import Path
from typing import Any, Dict, Union

from kfp import compiler, dsl
from kfp.dsl import Dataset, Input, Metrics, Model, Output

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "set6_water_quality.csv"
DEFAULT_YAML_PATH = Path(__file__).resolve().parent / "ml_pipeline.yaml"
DEFAULT_LOG_PATH = PROJECT_ROOT / "evidence" / "pipeline_run.log"


@dsl.component(
    base_image="python:3.11-slim",
    packages_to_install=["pandas==2.3.2", "scikit-learn==1.7.2", "joblib==1.5.2", "numpy==2.2.6"],
)
def load_data_component(
    input_csv: str,
    cleaned_dataset: Output[Dataset],
) -> dict:
    """Component 1: Load raw water-quality CSV, deduplicate exact records, and persist output."""
    import pandas as pd

    df = pd.read_csv(input_csv)
    raw_rows = len(df)
    df_clean = df.drop_duplicates().reset_index(drop=True)
    df_clean.to_csv(cleaned_dataset.path, index=False)
    return {
        "raw_rows": int(raw_rows),
        "clean_rows": int(len(df_clean)),
        "duplicates_removed": int(raw_rows - len(df_clean)),
        "columns": list(df_clean.columns),
    }


@dsl.component(
    base_image="python:3.11-slim",
    packages_to_install=["pandas==2.3.2", "scikit-learn==1.7.2", "joblib==1.5.2", "numpy==2.2.6"],
)
def preprocess_data_component(
    cleaned_dataset: Input[Dataset],
    train_dataset: Output[Dataset],
    test_dataset: Output[Dataset],
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict:
    """Component 2: Perform stratified split and engineer domain water-quality features."""
    import numpy as np
    import pandas as pd
    from sklearn.model_selection import train_test_split

    df = pd.read_csv(cleaned_dataset.path)
    label_map = {"non_potable": 0, "potable": 1}
    feature_cols = [c for c in df.columns if c != "water_quality"]
    X = df[feature_cols].copy()
    y = df["water_quality"].map(label_map).astype(int)

    # Leakage-free row-level domain feature engineering before split
    X["ph_dist_neutral"] = (X["ph"] - 7.2).abs()
    X["ph_sq_dev"] = (X["ph"] - 7.2) ** 2
    X["ph_who_band"] = ((X["ph"] >= 6.5) & (X["ph"] <= 8.5)).astype(float)
    X["turbidity_who_ok"] = (X["turbidity"] <= 5.0).astype(float)
    X["solids_log1p"] = np.log1p(X["solids"].clip(lower=0))
    X["chloramines_dist"] = (X["chloramines"] - 7.1).abs()
    X["hardness_x_turbidity"] = X["hardness"] * X["turbidity"]
    X["oc_x_thm"] = X["organic_carbon"] * X["trihalomethanes"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    train_df = X_train.copy()
    train_df["target"] = y_train.values
    test_df = X_test.copy()
    test_df["target"] = y_test.values

    train_df.to_csv(train_dataset.path, index=False)
    test_df.to_csv(test_dataset.path, index=False)

    return {
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "num_features": int(X.shape[1]),
    }


@dsl.component(
    base_image="python:3.11-slim",
    packages_to_install=["pandas==2.3.2", "scikit-learn==1.7.2", "joblib==1.5.2", "numpy==2.2.6"],
)
def train_model_component(
    train_dataset: Input[Dataset],
    trained_model: Output[Model],
) -> dict:
    """Component 3: Fit imputation/scaling + compare RandomForest and tuned SVC_RBF."""
    import joblib
    import pandas as pd
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import RobustScaler
    from sklearn.svm import SVC

    train_df = pd.read_csv(train_dataset.path)
    X_train = train_df.drop(columns=["target"])
    y_train = train_df["target"].astype(int)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    candidates = {
        "RandomForest_Tuned": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", RobustScaler()),
                ("clf", RandomForestClassifier(n_estimators=400, max_depth=10, min_samples_leaf=2, random_state=42)),
            ]
        ),
        "SVC_RBF_Tuned": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", RobustScaler()),
                ("clf", SVC(C=2.0, gamma="scale", kernel="rbf", probability=True, random_state=42)),
            ]
        ),
    }

    cv_scores = {}
    for name, pipe in candidates.items():
        score = float(cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1_weighted").mean())
        cv_scores[name] = round(score, 4)

    best_name = max(cv_scores, key=cv_scores.get)
    best_pipe = candidates[best_name]
    best_pipe.fit(X_train, y_train)
    joblib.dump(best_pipe, trained_model.path)

    return {"selected_model": best_name, "cv_f1_scores": cv_scores}


@dsl.component(
    base_image="python:3.11-slim",
    packages_to_install=["pandas==2.3.2", "scikit-learn==1.7.2", "joblib==1.5.2", "numpy==2.2.6"],
)
def evaluate_model_component(
    test_dataset: Input[Dataset],
    trained_model: Input[Model],
    eval_metrics: Output[Metrics],
) -> dict:
    """Component 4: Evaluate trained model on test set and log metrics."""
    import joblib
    import pandas as pd
    from sklearn.metrics import (
        accuracy_score,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
    )

    test_df = pd.read_csv(test_dataset.path)
    X_test = test_df.drop(columns=["target"])
    y_test = test_df["target"].astype(int)

    model = joblib.load(trained_model.path)
    y_pred = model.predict(X_test)

    acc = float(accuracy_score(y_test, y_pred))
    prec = float(precision_score(y_test, y_pred, average="weighted", zero_division=0))
    rec = float(recall_score(y_test, y_pred, average="weighted", zero_division=0))
    f1 = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))
    cm = confusion_matrix(y_test, y_pred).tolist()

    eval_metrics.log_metric("accuracy", acc)
    eval_metrics.log_metric("precision", prec)
    eval_metrics.log_metric("recall", rec)
    eval_metrics.log_metric("f1_score", f1)

    return {
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "confusion_matrix": cm,
    }


@dsl.pipeline(
    name="set6-water-quality-ml-pipeline",
    description="End-to-end MLOps pipeline for Set 6 Water Quality Classification.",
)
def water_quality_pipeline(input_csv: str = "data/set6_water_quality.csv") -> None:
    """Define KFP v2 DAG connecting Data Loading -> Preprocessing -> Training -> Evaluation."""
    load_task = load_data_component(input_csv=input_csv)
    prep_task = preprocess_data_component(cleaned_dataset=load_task.outputs["cleaned_dataset"])
    train_task = train_model_component(train_dataset=prep_task.outputs["train_dataset"])
    evaluate_model_component(
        test_dataset=prep_task.outputs["test_dataset"],
        trained_model=train_task.outputs["trained_model"],
    )


def compile_kfp_pipeline(yaml_path: Union[str, Path] = DEFAULT_YAML_PATH) -> Path:
    """Compile the KFP v2 pipeline into a portable YAML specification."""
    yaml_path = Path(yaml_path)
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    compiler.Compiler().compile(
        pipeline_func=water_quality_pipeline,
        package_path=str(yaml_path),
    )
    return yaml_path


class _LocalArtifact:
    """Lightweight local stand-in for KFP Input/Output artifacts."""

    def __init__(self, path: str) -> None:
        self.path = path
        self.metrics: Dict[str, float] = {}

    def log_metric(self, name: str, value: float) -> None:
        self.metrics[name] = value


def run_local_pipeline(
    data_path: Union[str, Path] = DEFAULT_DATA_PATH,
    yaml_path: Union[str, Path] = DEFAULT_YAML_PATH,
    log_path: Union[str, Path] = DEFAULT_LOG_PATH,
) -> Dict[str, Any]:
    """Compile KFP YAML and execute all 4 pipeline components locally end-to-end."""
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("set6_pipeline")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    file_handler = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)

    logger.info("Compiling Kubeflow Pipeline to %s", yaml_path)
    compiled_path = compile_kfp_pipeline(yaml_path)
    logger.info("Compiled KFP YAML successfully (%d bytes)", compiled_path.stat().st_size)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        cleaned_art = _LocalArtifact(str(tmp / "cleaned.csv"))
        train_art = _LocalArtifact(str(tmp / "train.csv"))
        test_art = _LocalArtifact(str(tmp / "test.csv"))
        model_art = _LocalArtifact(str(tmp / "model.joblib"))
        metrics_art = _LocalArtifact(str(tmp / "metrics.json"))

        logger.info("[Step 1/4] Running load_data_component...")
        load_res = load_data_component.python_func(
            input_csv=str(data_path),
            cleaned_dataset=cleaned_art,
        )
        logger.info("load_data_component output: %s", json.dumps(load_res))

        logger.info("[Step 2/4] Running preprocess_data_component...")
        prep_res = preprocess_data_component.python_func(
            cleaned_dataset=cleaned_art,
            train_dataset=train_art,
            test_dataset=test_art,
        )
        logger.info("preprocess_data_component output: %s", json.dumps(prep_res))

        logger.info("[Step 3/4] Running train_model_component...")
        train_res = train_model_component.python_func(
            train_dataset=train_art,
            trained_model=model_art,
        )
        logger.info("train_model_component output: %s", json.dumps(train_res))

        logger.info("[Step 4/4] Running evaluate_model_component...")
        eval_res = evaluate_model_component.python_func(
            test_dataset=test_art,
            trained_model=model_art,
            eval_metrics=metrics_art,
        )
        logger.info("evaluate_model_component output: %s", json.dumps(eval_res))

    summary = {
        "kfp_yaml": str(compiled_path),
        "load": load_res,
        "preprocess": prep_res,
        "train": train_res,
        "evaluate": eval_res,
    }
    logger.info("Pipeline execution completed successfully.")
    return summary


if __name__ == "__main__":
    run_local_pipeline()
