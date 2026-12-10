"""Leak-free domain feature engineering, preprocessing pipelines, and unsupervised transformers."""

from __future__ import annotations

from typing import List, Optional

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.mixture import GaussianMixture
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    ALL_BINARY_YN_COLS,
    CATEGORICAL_COLS,
    CHRONIC_BINARY_COLS,
    CONTINUOUS_COLS,
    LIMITATION_BINARY_COLS,
    ORDINAL_COLS,
    RANDOM_STATE,
    RAW_FEATURE_COLS,
)

CARDIO_COLS = ["HIBPDX", "CHOLDX", "CHDDX", "ANGIDX", "MIDX", "OHRTDX", "STRKDX"]
RESPIRATORY_COLS = ["EMPHDX", "CHBRON31", "ASTHDX"]

ENGINEERED_NUMERIC_COLS = [
    "chronic_count",
    "cardio_count",
    "respiratory_count",
    "limitation_count",
    "any_chronic",
    "multimorbid_flag",
    "is_medicare_age",
    "age_sq",
    "log_faminc",
    "age_x_chronic",
    "age_x_rthlth",
    "chronic_x_limitation",
    "rthlth_x_uninsured",
    "missing_flag_count",
]


class MedicalFeatureEngineer(BaseEstimator, TransformerMixin):
    """Stateless row-wise feature engineer capturing clinical burden and non-linear interactions."""

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled

    def fit(self, X: pd.DataFrame, y: Optional[np.ndarray] = None) -> "MedicalFeatureEngineer":
        self.feature_names_in_ = np.array(list(X.columns), dtype=object)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X[RAW_FEATURE_COLS].copy()
        if not self.enabled:
            return df

        chronic_count = df[CHRONIC_BINARY_COLS].fillna(0.0).sum(axis=1)
        cardio_count = df[CARDIO_COLS].fillna(0.0).sum(axis=1)
        respiratory_count = df[RESPIRATORY_COLS].fillna(0.0).sum(axis=1)
        limitation_count = df[LIMITATION_BINARY_COLS].fillna(0.0).sum(axis=1)

        df["chronic_count"] = chronic_count
        df["cardio_count"] = cardio_count
        df["respiratory_count"] = respiratory_count
        df["limitation_count"] = limitation_count
        df["any_chronic"] = (chronic_count >= 1).astype(float)
        df["multimorbid_flag"] = (chronic_count >= 3).astype(float)
        df["is_medicare_age"] = (df["AGE23X"] >= 65).astype(float)
        df["age_sq"] = (df["AGE23X"] / 100.0) ** 2
        df["log_faminc"] = np.sign(df["FAMINC23"]) * np.log1p(np.abs(df["FAMINC23"]))
        df["age_x_chronic"] = (df["AGE23X"] / 10.0) * chronic_count
        # Keep NaN propagation so SimpleImputer fits medians exclusively on training folds.
        df["age_x_rthlth"] = (df["AGE23X"] / 10.0) * df["RTHLTH31"]
        df["chronic_x_limitation"] = chronic_count * limitation_count
        df["rthlth_x_uninsured"] = df["RTHLTH31"] * df["UNINS23"]
        df["missing_flag_count"] = X[RAW_FEATURE_COLS].isna().sum(axis=1).astype(float)
        return df

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        cols = list(RAW_FEATURE_COLS)
        if self.enabled:
            cols += ENGINEERED_NUMERIC_COLS
        return np.array(cols, dtype=object)


def get_numeric_feature_columns(use_engineered: bool = True) -> List[str]:
    """Return numeric, ordinal, and binary column names after optional feature engineering."""
    cols = list(CONTINUOUS_COLS + ORDINAL_COLS + ALL_BINARY_YN_COLS)
    if use_engineered:
        cols += ENGINEERED_NUMERIC_COLS
    return cols


def build_preprocessor(use_engineered: bool = True, scale_numeric: bool = True) -> Pipeline:
    """Build full leak-free feature-engineering + imputation + encoding Pipeline."""
    num_cols = get_numeric_feature_columns(use_engineered=use_engineered)
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))
    num_pipe = Pipeline(num_steps)

    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "ohe",
                OneHotEncoder(
                    drop="first",
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )

    col_tx = ColumnTransformer(
        transformers=[
            ("num", num_pipe, num_cols),
            ("cat", cat_pipe, CATEGORICAL_COLS),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    return Pipeline(
        [
            ("engineer", MedicalFeatureEngineer(enabled=use_engineered)),
            ("preprocess", col_tx),
        ]
    )


class UnsupervisedFeatureAugmenter(BaseEstimator, TransformerMixin):
    """Leak-free fold-fitted PCA + GMM posterior probability augmentation for supervised pipelines."""

    def __init__(self, n_pca: int = 10, n_pca_keep: int = 5, n_gmm: int = 4, random_state: int = RANDOM_STATE) -> None:
        self.n_pca = n_pca
        self.n_pca_keep = n_pca_keep
        self.n_gmm = n_gmm
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> "UnsupervisedFeatureAugmenter":
        self.scaler_ = StandardScaler().fit(X)
        X_sc = self.scaler_.transform(X)
        self.pca_ = PCA(n_components=self.n_pca, random_state=self.random_state).fit(X_sc)
        X_pca = self.pca_.transform(X_sc)
        self.gmm_ = GaussianMixture(
            n_components=self.n_gmm,
            covariance_type="full",
            n_init=3,
            random_state=self.random_state,
        ).fit(X_pca)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X_sc = self.scaler_.transform(X)
        X_pca = self.pca_.transform(X_sc)
        gmm_probs = self.gmm_.predict_proba(X_pca)
        return np.hstack([X, X_pca[:, : self.n_pca_keep], gmm_probs])
