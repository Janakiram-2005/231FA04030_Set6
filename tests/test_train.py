"""Unit tests for model training pipeline."""

from pathlib import Path

import joblib
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from src.preprocess import build_preprocessor, load_dataset, split_data

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "set6_water_quality.csv"


def test_model_training_and_prediction(tmp_path: Path) -> None:
    df = load_dataset(DATA_PATH, drop_duplicates=True)
    X_train, X_test, y_train, _ = split_data(df, test_size=0.2, random_state=42)

    pipe = Pipeline(
        [
            ("preprocessor", build_preprocessor(use_feature_engineering=True, scaler_type="robust")),
            ("classifier", SVC(C=2.0, gamma="scale", kernel="rbf", probability=True, random_state=42)),
        ]
    )
    pipe.fit(X_train, y_train)

    preds = pipe.predict(X_test)
    probs = pipe.predict_proba(X_test)

    assert preds.shape == (len(X_test),)
    assert set(np.unique(preds)).issubset({0, 1})
    assert probs.shape == (len(X_test), 2)
    assert np.allclose(probs.sum(axis=1), 1.0)

    artifact = tmp_path / "test_model.joblib"
    joblib.dump(pipe, artifact)
    reloaded = joblib.load(artifact)
    assert np.array_equal(preds, reloaded.predict(X_test))
