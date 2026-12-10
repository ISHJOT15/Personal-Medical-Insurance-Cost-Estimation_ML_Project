"""Data ingestion, cohort filtering, AHRQ reserve-code cleaning, and leakage audit."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import requests

from src.config import (
    AHRQ_RESERVE_CODES,
    ALL_BINARY_YN_COLS,
    COHORT_AUDIT_PATH,
    CONTINUOUS_COLS,
    CURATED_CSV_PATH,
    FEATURE_DISPLAY_NAMES,
    ID_COL,
    MEPS_ACCESS_DATE,
    MEPS_DETAIL_URL,
    MEPS_DTA_ZIP_URL,
    MEPS_PUF_CODE,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    RAW_DTA_PATH,
    RAW_FEATURE_COLS,
    RAW_ZIP_PATH,
    REPORTS_DIR,
    TARGET_COL,
    WEIGHT_COL,
    get_feature_domain,
    get_feature_type,
)


def download_meps_dta(force: bool = False) -> Path:
    """Download and extract the official AHRQ MEPS HC-251 Stata dataset."""
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    if RAW_DTA_PATH.exists() and not force:
        return RAW_DTA_PATH

    if not RAW_ZIP_PATH.exists() or force:
        response = requests.get(MEPS_DTA_ZIP_URL, timeout=120)
        response.raise_for_status()
        RAW_ZIP_PATH.write_bytes(response.content)

    with zipfile.ZipFile(RAW_ZIP_PATH, "r") as zf:
        zf.extractall(RAW_DATA_DIR)

    if not RAW_DTA_PATH.exists():
        raise FileNotFoundError(f"Expected extracted Stata file at {RAW_DTA_PATH}")
    return RAW_DTA_PATH


def clean_reserve_codes(df: pd.DataFrame) -> pd.DataFrame:
    """Convert AHRQ negative reserve codes into NaN while preserving genuine negative income."""
    cleaned = df.copy()
    income_cols = {"FAMINC23", "POVLEV23"}

    for col in RAW_FEATURE_COLS:
        series = cleaned[col].astype(float)
        if col in income_cols:
            # FAMINC23/POVLEV23 can legitimately be negative due to net business/farm losses.
            cleaned[col] = series.mask(series.isin(AHRQ_RESERVE_CODES))
        else:
            cleaned[col] = series.mask(series < 0)

    for col in ALL_BINARY_YN_COLS:
        # MEPS binary flags encode 1 = Yes, 2 = No; map cleanly to {1.0, 0.0}.
        cleaned[col] = cleaned[col].map({1.0: 1.0, 2.0: 0.0})

    return cleaned


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, quantile: float) -> float:
    """Compute survey-weighted empirical quantile."""
    order = np.argsort(values)
    v = values[order]
    w = weights[order]
    cum_w = np.cumsum(w) / np.sum(w)
    return float(np.interp(quantile, cum_w, v))


def prepare_curated_dataset(dta_path: Path | None = None) -> tuple[pd.DataFrame, Dict]:
    """Filter full-year in-scope adults, decode missing codes, and save curated CSV + audit JSON."""
    if dta_path is None:
        dta_path = download_meps_dta(force=False)

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # Read metadata column count and Stata variable labels safely before loading selected columns.
    with pd.read_stata(dta_path, iterator=True) as reader:
        var_labels = reader.variable_labels()
    raw_total_cols = len(var_labels)
    bmi_cols_found = [
        k for k, v in var_labels.items() if "BMI" in k.upper() or "BODY MASS" in str(v).upper()
    ]

    audit_payer_cols = ["TOTPRV23", "TOTSLF23", "TOTMCR23", "TOTMCD23"]
    load_cols = [ID_COL, WEIGHT_COL, TARGET_COL] + RAW_FEATURE_COLS + audit_payer_cols
    raw_df = pd.read_stata(dta_path, columns=load_cols, convert_categoricals=False)

    raw_total_rows = int(len(raw_df))
    adults_df = raw_df[raw_df["AGE23X"] >= 18].copy()
    adults_count = int(len(adults_df))
    pediatric_excluded = raw_total_rows - adults_count

    zero_weight_df = adults_df[adults_df[WEIGHT_COL] <= 0].copy()
    in_scope_df = adults_df[adults_df[WEIGHT_COL] > 0].copy()
    final_count = int(len(in_scope_df))
    zero_weight_excluded = adults_count - final_count

    # Compute payer composition statistics for EDA/audit only, then drop payer columns to prevent leakage.
    total_exp_sum = float(in_scope_df[TARGET_COL].sum())
    payer_shares = {
        "private_insurance_share": float(in_scope_df["TOTPRV23"].sum() / total_exp_sum),
        "medicare_share": float(in_scope_df["TOTMCR23"].sum() / total_exp_sum),
        "medicaid_share": float(in_scope_df["TOTMCD23"].sum() / total_exp_sum),
        "out_of_pocket_share": float(in_scope_df["TOTSLF23"].sum() / total_exp_sum),
    }

    ml_df = in_scope_df[[ID_COL, WEIGHT_COL] + RAW_FEATURE_COLS + [TARGET_COL]].copy()
    ml_df[ID_COL] = ml_df[ID_COL].astype(str)
    ml_df[WEIGHT_COL] = ml_df[WEIGHT_COL].astype(float)
    ml_df[TARGET_COL] = ml_df[TARGET_COL].astype(float)
    ml_df = clean_reserve_codes(ml_df).reset_index(drop=True)

    missing_summary = {
        col: {
            "missing_count": int(ml_df[col].isna().sum()),
            "missing_pct": round(float(ml_df[col].isna().mean() * 100), 3),
        }
        for col in RAW_FEATURE_COLS
        if ml_df[col].isna().any()
    }

    # Build complete 45-feature schema table verified against HC-251 Stata metadata
    schema_rows = []
    for col in RAW_FEATURE_COLS:
        s = ml_df[col].dropna()
        schema_rows.append(
            {
                "Variable": col,
                "Display Name": FEATURE_DISPLAY_NAMES.get(col, col),
                "Domain": get_feature_domain(col),
                "Type": get_feature_type(col),
                "Stata Label": str(var_labels.get(col, "")),
                "Missing Count": int(ml_df[col].isna().sum()),
                "Missing (%)": round(float(ml_df[col].isna().mean() * 100), 3),
                "Min": round(float(s.min()), 2),
                "Median / Mode": round(float(s.median() if col in CONTINUOUS_COLS else s.mode().iloc[0]), 2),
                "Max": round(float(s.max()), 2),
            }
        )
    schema_df = pd.DataFrame(schema_rows)
    schema_df.to_csv(REPORTS_DIR / "feature_schema.csv", index=False)

    y = ml_df[TARGET_COL].values
    w = ml_df[WEIGHT_COL].values
    y_series = ml_df[TARGET_COL]
    high_cost_mask = y >= 100000.0
    neg_faminc_mask = ml_df["FAMINC23"] < 0

    audit = {
        "dataset_name": "AHRQ Medical Expenditure Panel Survey (MEPS) Household Component",
        "puf_code": MEPS_PUF_CODE,
        "survey_year": 2023,
        "download_url": MEPS_DTA_ZIP_URL,
        "detail_url": MEPS_DETAIL_URL,
        "access_date": MEPS_ACCESS_DATE,
        "raw_file": dta_path.name,
        "raw_total_rows": raw_total_rows,
        "raw_total_cols": raw_total_cols,
        "bmi_columns_present_in_h251": bmi_cols_found,
        "pediatric_excluded_lt18": pediatric_excluded,
        "adults_18_plus": adults_count,
        "zero_weight_partial_year_excluded": zero_weight_excluded,
        "zero_weight_excluded_stats": {
            "count": int(len(zero_weight_df)),
            "median_totexp23": round(float(zero_weight_df[TARGET_COL].median()), 2) if len(zero_weight_df) else 0.0,
            "mean_totexp23": round(float(zero_weight_df[TARGET_COL].mean()), 2) if len(zero_weight_df) else 0.0,
            "zero_pct": round(float((zero_weight_df[TARGET_COL] == 0).mean() * 100), 2) if len(zero_weight_df) else 0.0,
        },
        "final_cohort_rows": final_count,
        "final_feature_count": len(RAW_FEATURE_COLS),
        "unique_person_ids": int(ml_df[ID_COL].nunique()),
        "exact_feature_duplicates": int(ml_df[RAW_FEATURE_COLS].duplicated().sum()),
        "exact_feature_target_duplicates": int(ml_df[RAW_FEATURE_COLS + [TARGET_COL]].duplicated().sum()),
        "target_column": TARGET_COL,
        "target_summary": {
            "zero_expenditure_count": int((y_series == 0).sum()),
            "zero_expenditure_pct": round(float((y_series == 0).mean() * 100), 2),
            "min": float(y_series.min()),
            "q25": float(y_series.quantile(0.25)),
            "median": float(y_series.median()),
            "mean": round(float(y_series.mean()), 2),
            "std": round(float(y_series.std()), 2),
            "q75": float(y_series.quantile(0.75)),
            "q90": float(y_series.quantile(0.90)),
            "q95": float(y_series.quantile(0.95)),
            "q99": float(y_series.quantile(0.99)),
            "max": float(y_series.max()),
            "skewness": round(float(y_series.skew()), 3),
            "kurtosis": round(float(y_series.kurtosis()), 3),
        },
        "survey_weighted_target_summary": {
            "weighted_mean": round(float(np.average(y, weights=w)), 2),
            "weighted_median": round(_weighted_quantile(y, w, 0.50), 2),
            "weighted_zero_pct": round(float(np.average((y == 0).astype(float), weights=w) * 100), 2),
        },
        "outlier_and_income_audit": {
            "negative_faminc_count": int(neg_faminc_mask.sum()),
            "min_faminc23": round(float(ml_df["FAMINC23"].min()), 2),
            "high_cost_ge_100k_count": int(high_cost_mask.sum()),
            "high_cost_ge_100k_pct": round(float(high_cost_mask.mean() * 100), 2),
            "high_cost_ge_100k_spend_share_pct": round(float(y[high_cost_mask].sum() / y.sum() * 100), 2),
        },
        "payer_shares_of_total_expenditure": {k: round(v * 100, 2) for k, v in payer_shares.items()},
        "missing_values_after_reserve_decoding": missing_summary,
    }

    ml_df.to_csv(CURATED_CSV_PATH, index=False)
    COHORT_AUDIT_PATH.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return ml_df, audit


def load_curated_dataset() -> pd.DataFrame:
    """Load curated adult cohort CSV, preparing it first if absent."""
    if not CURATED_CSV_PATH.exists():
        df, _ = prepare_curated_dataset()
        return df
    return pd.read_csv(CURATED_CSV_PATH, dtype={ID_COL: str})
