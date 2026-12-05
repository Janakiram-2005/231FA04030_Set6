"""Model performance quality gate and FastAPI serving tests."""

from pathlib import Path

import joblib
from fastapi.testclient import TestClient
from sklearn.metrics import accuracy_score, f1_score

from app.main import app
from src.preprocess import load_dataset, split_data

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "set6_water_quality.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "best_model.joblib"

MIN_ACCURACY_GATE = 0.75
MIN_F1_GATE = 0.75


def test_best_model_meets_quality_gate() -> None:
    assert MODEL_PATH.exists(), f"Missing trained model at {MODEL_PATH}"
    model = joblib.load(MODEL_PATH)

    df = load_dataset(DATA_PATH, drop_duplicates=True)
    _, X_test, _, y_test = split_data(df, test_size=0.2, random_state=42)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average="weighted")

    assert acc >= MIN_ACCURACY_GATE, f"Accuracy {acc:.4f} < gate {MIN_ACCURACY_GATE}"
    assert f1 >= MIN_F1_GATE, f"Weighted F1 {f1:.4f} < gate {MIN_F1_GATE}"


def test_fastapi_health_and_predict() -> None:
    client = TestClient(app)

    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    health_data = health_resp.json()
    assert health_data["status"] == "healthy"
    assert health_data["model_loaded"] is True

    sample_payload = {
        "ph": 7.476657,
        "hardness": 181.958836,
        "solids": 1459.936529,
        "chloramines": 6.859515,
        "sulfate": 234.656042,
        "conductivity": 381.159529,
        "organic_carbon": 4.217709,
        "trihalomethanes": 19.821796,
        "turbidity": 2.095257,
    }
    pred_resp = client.post("/predict", json=sample_payload)
    assert pred_resp.status_code == 200
    pred_data = pred_resp.json()
    assert pred_data["prediction"] in {"potable", "non_potable"}
    assert pred_data["prediction_code"] in {0, 1}
    assert abs(sum(pred_data["probabilities"].values()) - 1.0) < 1e-4
