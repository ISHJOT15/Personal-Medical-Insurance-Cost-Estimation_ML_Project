"""Automated verification tests for leakage prevention, preprocessing, pipeline artifacts, and report integrity."""

from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd

from src.config import (
    ARTIFACTS_DIR,
    CHRONIC_BINARY_COLS,
    ID_COL,
    LEAKAGE_EXCLUDED_COLS,
    LIMITATION_BINARY_COLS,
    RAW_FEATURE_COLS,
    REPORTS_DIR,
    TARGET_COL,
    WEIGHT_COL,
)
from src.data_prep import clean_reserve_codes, load_curated_dataset
from src.features import MedicalFeatureEngineer, UnsupervisedFeatureAugmenter, build_preprocessor
from src.modeling import make_stratified_split


def test_no_leakage_columns_in_curated_dataset() -> None:
    df = load_curated_dataset()
    for bad_col in LEAKAGE_EXCLUDED_COLS:
        assert bad_col not in df.columns, f"Leakage column {bad_col} present in curated dataset!"
    assert ID_COL not in RAW_FEATURE_COLS
    assert WEIGHT_COL not in RAW_FEATURE_COLS
    assert TARGET_COL not in RAW_FEATURE_COLS
    assert TARGET_COL in df.columns
    assert set(RAW_FEATURE_COLS).issubset(df.columns)


def test_reserve_code_cleaning_preserves_valid_negative_income() -> None:
    sample = {col: [1.0, 2.0] for col in RAW_FEATURE_COLS}
    sample["AGE23X"] = [35.0, 52.0]
    sample["FAMINC23"] = [-230.0, -7.0]
    sample["POVLEV23"] = [-1.5, -8.0]
    sample["RTHLTH31"] = [-1.0, 3.0]
    sample["HIBPDX"] = [1.0, 2.0]
    df = pd.DataFrame(sample)
    cleaned = clean_reserve_codes(df)

    assert cleaned.loc[0, "FAMINC23"] == -230.0
    assert np.isnan(cleaned.loc[1, "FAMINC23"])
    assert cleaned.loc[0, "POVLEV23"] == -1.5
    assert np.isnan(cleaned.loc[1, "POVLEV23"])
    assert np.isnan(cleaned.loc[0, "RTHLTH31"])
    assert cleaned.loc[0, "HIBPDX"] == 1.0
    assert cleaned.loc[1, "HIBPDX"] == 0.0


def test_feature_engineer_nan_propagation() -> None:
    df = load_curated_dataset().iloc[:5][RAW_FEATURE_COLS].copy()
    df.loc[0, "RTHLTH31"] = np.nan
    eng = MedicalFeatureEngineer(enabled=True).fit(df)
    out = eng.transform(df)
    assert np.isnan(out.loc[0, "age_x_rthlth"])
    assert out.loc[0, "missing_flag_count"] >= 1.0


def test_preprocessor_and_unsupervised_augmenter_shapes() -> None:
    df = load_curated_dataset().iloc[:120]
    X = df[RAW_FEATURE_COLS]
    pre = build_preprocessor(use_engineered=True, scale_numeric=True)
    X_enc = pre.fit_transform(X[:80])
    X_val = pre.transform(X[80:])
    assert X_enc.shape[1] == X_val.shape[1]
    assert np.all(np.isfinite(X_val))

    aug = UnsupervisedFeatureAugmenter(n_pca=10, n_pca_keep=5, n_gmm=4).fit(X_enc)
    X_aug = aug.transform(X_val)
    assert X_aug.shape[1] == X_val.shape[1] + 5 + 4
    assert np.all(np.isfinite(X_aug))


def test_stratified_split_preserves_zero_spend_rate() -> None:
    df = load_curated_dataset()
    X_tr, X_te, y_tr, y_te = make_stratified_split(df)
    assert len(X_tr) + len(X_te) == len(df)
    zero_tr = np.mean(y_tr == 0)
    zero_te = np.mean(y_te == 0)
    assert abs(zero_tr - zero_te) < 0.003


def test_saved_artifacts_predict_monotonically_for_risk_profiles() -> None:
    best_log = joblib.load(ARTIFACTS_DIR / "best_log_pipeline.joblib")
    best_act = joblib.load(ARTIFACTS_DIR / "best_actuarial_pipeline.joblib")
    ols_log = joblib.load(ARTIFACTS_DIR / "baseline_ols_log_pipeline.joblib")
    unsup = joblib.load(ARTIFACTS_DIR / "unsupervised_risk_bundle.joblib")
    assert not (ARTIFACTS_DIR / "two_part_hurdle_pipeline.joblib").exists()

    df = load_curated_dataset()
    base = {c: float(df[c].median()) for c in RAW_FEATURE_COLS}
    for c in CHRONIC_BINARY_COLS + LIMITATION_BINARY_COLS:
        base[c] = 0.0
    base.update({"AGE23X": 25.0, "RTHLTH31": 1.0, "MNHLTH31": 1.0, "INSCOV23": 1.0, "PRVEV23": 1.0, "MCREV23": 0.0, "MCDEV23": 0.0, "UNINS23": 0.0})

    high_risk = dict(base)
    high_risk.update({"AGE23X": 72.0, "RTHLTH31": 4.0, "MCREV23": 1.0, "HIBPDX": 1.0, "DIABDX_M18": 1.0, "CHDDX": 1.0, "ARTHDX": 1.0, "WLKLIM31": 1.0})

    batch = pd.DataFrame([base, high_risk])[RAW_FEATURE_COLS]
    p_log = best_log.predict(batch)
    p_act = best_act.predict(batch)
    p_ols = ols_log.predict(batch)

    assert np.all(np.isfinite(p_log)) and np.all(p_log >= 0)
    assert np.all(np.isfinite(p_act)) and np.all(p_act >= 0)
    assert np.all(np.isfinite(p_ols)) and np.all(p_ols >= 0)
    assert p_log[1] > p_log[0]
    assert p_act[1] > p_act[0]
    assert p_ols[1] > p_ols[0]

    X_unsup = unsup["pre_unsup"].transform(batch)
    X_pca10 = unsup["pca"].transform(X_unsup)[:, :10]
    gmm_probs = unsup["gmm"].predict_proba(X_pca10)
    assert np.allclose(gmm_probs.sum(axis=1), 1.0, atol=1e-5)


def test_reports_and_metadata_integrity() -> None:
    res = pd.read_csv(REPORTS_DIR / "experiment_results.csv")
    required_cols = {
        "Model",
        "Family",
        "Target Space",
        "Best Hyperparameters",
        "CV Metric",
        "CV Score",
        "Test R2 (Log)",
        "Test RMSE (Log)",
        "Test R2 ($)",
        "Test RMSE ($)",
        "Test MAE ($)",
        "Test MedAE ($)",
        "Test Spearman rho",
        "Notes",
    }
    assert required_cols.issubset(res.columns)
    assert len(res) == 15
    assert not res[list(required_cols)].isna().any().any()

    excluded_complex = ["Hurdle", "Tweedie", "HistGBR", "HistGradientBoosting", "Poisson"]
    for bad in excluded_complex:
        assert not res["Model"].str.contains(bad, case=False).any(), f"Complex model {bad} still in experiment_results.csv"

    meta = json.loads((REPORTS_DIR / "model_metadata.json").read_text(encoding="utf-8"))
    assert meta["best_log_model"] in set(res["Model"])
    assert meta["best_raw_model"] in set(res["Model"])
    assert (REPORTS_DIR / "PredictX_4.8.pdf").exists()
    assert not (REPORTS_DIR / "AIT511_Project2_Report.pdf").exists()
