"""Data loading, feature engineering, and preprocessing pipeline for Set 6."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler

TARGET_COLUMN = "water_quality"
LABEL_MAPPING = {"non_potable": 0, "potable": 1}
INV_LABEL_MAPPING = {0: "non_potable", 1: "potable"}

RAW_FEATURE_COLUMNS = [
    "ph",
    "hardness",
    "solids",
    "chloramines",
    "sulfate",
    "conductivity",
    "organic_carbon",
    "trihalomethanes",
    "turbidity",
]

ENGINEERED_FEATURE_COLUMNS = RAW_FEATURE_COLUMNS + [
    "ph_dist_neutral",
    "ph_sq_dev",
    "ph_who_band",
    "turbidity_who_ok",
    "solids_log1p",
    "chloramines_dist",
    "hardness_x_turbidity",
    "oc_x_thm",
]


class WaterQualityFeatureEngineer(BaseEstimator, TransformerMixin):
    """Add domain-inspired water potability interaction and deviation features."""

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> WaterQualityFeatureEngineer:
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X, columns=RAW_FEATURE_COLUMNS)
        df["ph_dist_neutral"] = (df["ph"] - 7.2).abs()
        df["ph_sq_dev"] = (df["ph"] - 7.2) ** 2
        df["ph_who_band"] = ((df["ph"] >= 6.5) & (df["ph"] <= 8.5)).astype(float)
        df["turbidity_who_ok"] = (df["turbidity"] <= 5.0).astype(float)
        df["solids_log1p"] = np.log1p(df["solids"].clip(lower=0))
        df["chloramines_dist"] = (df["chloramines"] - 7.1).abs()
        df["hardness_x_turbidity"] = df["hardness"] * df["turbidity"]
        df["oc_x_thm"] = df["organic_carbon"] * df["trihalomethanes"]
        return df


def load_dataset(data_path: str | Path, drop_duplicates: bool = True) -> pd.DataFrame:
    """Load the water quality CSV dataset and optionally deduplicate exact rows."""
    df = pd.read_csv(data_path)
    if drop_duplicates:
        df = df.drop_duplicates().reset_index(drop=True)
    return df


def split_data(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Perform stratified train/test split on features and binary-encoded target."""
    X = df[RAW_FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].map(LABEL_MAPPING).astype(int)
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)


def build_preprocessor(use_feature_engineering: bool = False, scaler_type: str = "standard") -> Pipeline:
    """Build leakage-free preprocessing pipeline handling missing values and scaling."""
    scaler = RobustScaler() if scaler_type == "robust" else StandardScaler()
    cols = ENGINEERED_FEATURE_COLUMNS if use_feature_engineering else RAW_FEATURE_COLUMNS

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", scaler),
        ]
    )

    col_transformer = ColumnTransformer(
        transformers=[("num", numeric_transformer, cols)],
        remainder="drop",
    )

    steps: list[tuple[str, object]] = []
    if use_feature_engineering:
        steps.append(("feature_engineer", WaterQualityFeatureEngineer()))
    steps.append(("column_transformer", col_transformer))
    return Pipeline(steps=steps)
