"""FastAPI prediction service for Set 6 Water Quality Classification."""

from __future__ import annotations

import json
import os
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.preprocess import INV_LABEL_MAPPING, RAW_FEATURE_COLUMNS

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = Path(os.getenv("MODEL_PATH", str(PROJECT_ROOT / "models" / "best_model.joblib")))
DEFAULT_META_PATH = Path(os.getenv("MODEL_META_PATH", str(PROJECT_ROOT / "models" / "model_metadata.json")))


class WaterQualityInput(BaseModel):
    """Strict input schema matching set6_water_quality.csv feature columns."""

    ph: float = Field(..., ge=0.0, le=14.0, description="Water pH level (0-14)")
    hardness: float = Field(..., ge=0.0, description="Water hardness (mg/L)")
    solids: float = Field(..., ge=0.0, description="Total dissolved solids (ppm)")
    chloramines: float = Field(..., ge=0.0, description="Chloramines concentration (ppm)")
    sulfate: float = Field(..., ge=0.0, description="Sulfate concentration (mg/L)")
    conductivity: float = Field(..., ge=0.0, description="Electrical conductivity (uS/cm)")
    organic_carbon: float = Field(..., ge=0.0, description="Total organic carbon (ppm)")
    trihalomethanes: float = Field(..., ge=0.0, description="Trihalomethanes (ug/L)")
    turbidity: float = Field(..., ge=0.0, description="Turbidity (NTU)")

    model_config = {
        "json_schema_extra": {
            "example": {
                "ph": 7.4767,
                "hardness": 181.9588,
                "solids": 1459.9365,
                "chloramines": 6.8595,
                "sulfate": 234.6560,
                "conductivity": 381.1595,
                "organic_carbon": 4.2177,
                "trihalomethanes": 19.8218,
                "turbidity": 2.0953,
            }
        }
    }


class PredictionResponse(BaseModel):
    """Prediction response schema returning water quality label and class probabilities."""

    prediction: str
    prediction_code: int
    probabilities: dict[str, float]
    model_name: str


def _load_artifacts() -> tuple[object | None, dict[str, object]]:
    model = joblib.load(DEFAULT_MODEL_PATH) if DEFAULT_MODEL_PATH.exists() else None
    meta: dict[str, object] = {}
    if DEFAULT_META_PATH.exists():
        meta = json.loads(DEFAULT_META_PATH.read_text(encoding="utf-8"))
    return model, meta


model, model_metadata = _load_artifacts()

app = FastAPI(
    title="Set 6 Water Quality Classification API",
    description="MLOps FastAPI service classifying water samples as potable or non_potable.",
    version="1.0.0",
)


@app.get("/health")
def health_check() -> dict[str, object]:
    """Return service health and loaded model status."""
    return {
        "status": "healthy" if model is not None else "degraded",
        "model_loaded": model is not None,
        "model_name": model_metadata.get("best_model_name", "unknown"),
        "model_path": str(DEFAULT_MODEL_PATH),
    }


@app.post("/predict", response_model=PredictionResponse)
def predict_water_quality(payload: WaterQualityInput) -> PredictionResponse:
    """Predict whether a water sample is potable or non_potable."""
    if model is None:
        raise HTTPException(status_code=503, detail="Model artifact is not loaded.")

    row = pd.DataFrame([payload.model_dump()])[RAW_FEATURE_COLUMNS]
    pred_code = int(model.predict(row)[0])
    pred_label = INV_LABEL_MAPPING[pred_code]

    if hasattr(model, "predict_proba"):
        probs_arr = model.predict_proba(row)[0]
        probabilities = {
            "non_potable": round(float(probs_arr[0]), 6),
            "potable": round(float(probs_arr[1]), 6),
        }
    else:
        probabilities = {pred_label: 1.0}

    return PredictionResponse(
        prediction=pred_label,
        prediction_code=pred_code,
        probabilities=probabilities,
        model_name=str(model_metadata.get("best_model_name", "Set6_Classifier")),
    )
