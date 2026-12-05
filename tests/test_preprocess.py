"""Unit tests for data loading and preprocessing components."""

from pathlib import Path

import numpy as np

from src.preprocess import (
    ENGINEERED_FEATURE_COLUMNS,
    RAW_FEATURE_COLUMNS,
    build_preprocessor,
    load_dataset,
    split_data,
)

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "set6_water_quality.csv"


def test_load_dataset_deduplicates() -> None:
    raw_df = load_dataset(DATA_PATH, drop_duplicates=False)
    clean_df = load_dataset(DATA_PATH, drop_duplicates=True)
    assert raw_df.shape == (605, 10)
    assert clean_df.shape == (600, 10)
    assert clean_df.duplicated().sum() == 0


def test_split_data_stratified_shapes() -> None:
    df = load_dataset(DATA_PATH, drop_duplicates=True)
    X_train, X_test, y_train, y_test = split_data(df, test_size=0.2, random_state=42)
    assert list(X_train.columns) == RAW_FEATURE_COLUMNS
    assert X_train.shape == (480, 9)
    assert X_test.shape == (120, 9)
    assert set(y_train.unique()) == {0, 1}
    assert y_test.value_counts().to_dict() == {0: 60, 1: 60}


def test_preprocessor_outputs_no_nans() -> None:
    df = load_dataset(DATA_PATH, drop_duplicates=True)
    X_train, X_test, _, _ = split_data(df, test_size=0.2, random_state=42)

    pre_raw = build_preprocessor(use_feature_engineering=False, scaler_type="standard")
    X_tr_raw = pre_raw.fit_transform(X_train)
    X_te_raw = pre_raw.transform(X_test)
    assert X_tr_raw.shape == (480, len(RAW_FEATURE_COLUMNS))
    assert X_te_raw.shape == (120, len(RAW_FEATURE_COLUMNS))
    assert not np.isnan(X_tr_raw).any()
    assert not np.isnan(X_te_raw).any()

    pre_eng = build_preprocessor(use_feature_engineering=True, scaler_type="robust")
    X_tr_eng = pre_eng.fit_transform(X_train)
    X_te_eng = pre_eng.transform(X_test)
    assert X_tr_eng.shape == (480, len(ENGINEERED_FEATURE_COLUMNS))
    assert X_te_eng.shape == (120, len(ENGINEERED_FEATURE_COLUMNS))
    assert not np.isnan(X_tr_eng).any()
    assert not np.isnan(X_te_eng).any()
