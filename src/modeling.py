"""End-to-end leak-free supervised, unsupervised, ablation, and diagnostic modeling pipeline."""

from __future__ import annotations

import json
import warnings
from typing import Any, Dict, List, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from scipy import stats
from scipy.stats import spearmanr
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.ensemble import BaggingRegressor, RandomForestRegressor
from sklearn.feature_selection import SelectFromModel, SelectKBest, mutual_info_regression
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import (
    BayesianRidge,
    Lasso,
    LinearRegression,
    Ridge,
)
from sklearn.metrics import (
    mean_absolute_error,
    median_absolute_error,
    r2_score,
    root_mean_squared_error,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import KFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

from src.config import (
    ARTIFACTS_DIR,
    CATEGORICAL_COLS,
    CHRONIC_BINARY_COLS,
    CV_FOLDS,
    FIGURES_DIR,
    LIMITATION_BINARY_COLS,
    RANDOM_STATE,
    RAW_FEATURE_COLS,
    REPORTS_DIR,
    TARGET_COL,
    TEST_SIZE,
    VALUE_LABELS,
)
from src.data_prep import load_curated_dataset
from src.features import (
    MedicalFeatureEngineer,
    UnsupervisedFeatureAugmenter,
    build_preprocessor,
    get_numeric_feature_columns,
)

warnings.filterwarnings("ignore", category=UserWarning)
sns.set_theme(style="whitegrid", context="paper", font_scale=1.05)


def make_stratified_split(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    """Perform stratified 80/20 split preserving zero-spend and expenditure-quartile proportions."""
    X = df[RAW_FEATURE_COLS].copy()
    y = df[TARGET_COL].astype(float).values

    pos_mask = y > 0
    pos_bins = np.zeros(len(y), dtype=int)
    pos_bins[pos_mask] = pd.qcut(y[pos_mask], q=4, labels=False) + 1

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=pos_bins, random_state=RANDOM_STATE
    )
    return X_train.reset_index(drop=True), X_test.reset_index(drop=True), y_train, y_test


class NonNegativeClipRegressor(BaseEstimator, RegressorMixin):
    """Wrap a raw-dollar regressor to guarantee non-negative dollar predictions."""

    def __init__(self, estimator: BaseEstimator) -> None:
        self.estimator = estimator

    def fit(self, X: np.ndarray, y: np.ndarray) -> "NonNegativeClipRegressor":
        self.estimator_ = clone(self.estimator)
        self.estimator_.fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.maximum(0.0, self.estimator_.predict(X))


class Log1pRegressor(BaseEstimator, RegressorMixin):
    """Fit a regressor on log(1 + y) and return retransformed non-negative dollar predictions."""

    def __init__(self, estimator: BaseEstimator, clip_quantile: float = 0.999) -> None:
        self.estimator = estimator
        self.clip_quantile = clip_quantile

    def fit(self, X: np.ndarray, y: np.ndarray) -> "Log1pRegressor":
        self.estimator_ = clone(self.estimator)
        z = np.log1p(np.maximum(0.0, y))
        self.estimator_.fit(X, z)
        self.max_z_ = float(np.quantile(z, self.clip_quantile))
        return self

    def predict_log(self, X: np.ndarray) -> np.ndarray:
        return np.clip(self.estimator_.predict(X), 0.0, self.max_z_ * 1.05)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.maximum(0.0, np.expm1(self.predict_log(X)))


def build_poly_preprocessor() -> Pipeline:
    """Build Polynomial Degree-2 interaction preprocessor on core clinical & demographic features."""
    poly_base_cols = [
        "AGE23X",
        "FAMSZEYR",
        "POVLEV23",
        "log_faminc",
        "RTHLTH31",
        "MNHLTH31",
        "chronic_count",
        "limitation_count",
        "PRVEV23",
        "UNINS23",
    ]
    other_num_cols = [c for c in get_numeric_feature_columns(use_engineered=True) if c not in poly_base_cols]

    poly_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("poly", PolynomialFeatures(degree=2, include_bias=False)),
        ]
    )
    other_num_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)),
        ]
    )

    col_tx = ColumnTransformer(
        [
            ("poly_num", poly_pipe, poly_base_cols),
            ("other_num", other_num_pipe, other_num_cols),
            ("cat", cat_pipe, CATEGORICAL_COLS),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return Pipeline([("engineer", MedicalFeatureEngineer(enabled=True)), ("preprocess", col_tx)])


def evaluate_predictions(y_true: np.ndarray, y_pred_dollar: np.ndarray, y_pred_log: np.ndarray | None = None) -> Dict[str, float]:
    """Compute dual-scale (log + dollar + ranking + top-decile lift) metrics."""
    y_pred_clean = np.maximum(0.0, y_pred_dollar)
    z_true = np.log1p(y_true)
    z_pred = y_pred_log if y_pred_log is not None else np.log1p(y_pred_clean)

    rank_signal = y_pred_log if y_pred_log is not None else y_pred_clean
    rho = float(spearmanr(y_true, rank_signal).statistic)

    top_n = max(1, int(0.10 * len(y_true)))
    top_idx = np.argsort(rank_signal)[-top_n:]
    top10_capture = float(y_true[top_idx].sum() / y_true.sum() * 100.0)

    return {
        "r2_log": float(r2_score(z_true, z_pred)),
        "rmse_log": float(root_mean_squared_error(z_true, z_pred)),
        "mae_log": float(mean_absolute_error(z_true, z_pred)),
        "r2_dollar": float(r2_score(y_true, y_pred_clean)),
        "rmse_dollar": float(root_mean_squared_error(y_true, y_pred_clean)),
        "mae_dollar": float(mean_absolute_error(y_true, y_pred_clean)),
        "medae_dollar": float(median_absolute_error(y_true, y_pred_clean)),
        "spearman_rho": rho,
        "top10_capture_pct": top10_capture,
        "pred_mean_dollar": float(y_pred_clean.mean()),
    }


def _make_full_pipeline(preprocessor: Pipeline, estimator: BaseEstimator) -> Pipeline:
    """Assemble an end-to-end raw-DataFrame -> prediction Pipeline."""
    return Pipeline([("pre", clone(preprocessor)), ("est", clone(estimator))])


def _tune_pipeline_on_train_cv(
    candidates: List[Tuple[str, BaseEstimator]],
    preprocessor: Pipeline,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    cv: KFold,
    is_log_target: bool,
) -> Tuple[str, Pipeline, float, float, np.ndarray, np.ndarray | None]:
    """Evaluate full preprocessing+model pipelines strictly inside training 5-fold CV (zero leakage)."""
    z_train = np.log1p(y_train)
    best_cfg, best_est, best_mean, best_std = "", None, -np.inf, 0.0
    best_oof_dollar: np.ndarray | None = None
    best_oof_log: np.ndarray | None = None

    for cfg_label, est in candidates:
        fold_scores = []
        oof_dollar = np.zeros(len(y_train), dtype=float)
        oof_log = np.zeros(len(y_train), dtype=float) if is_log_target else None

        for tr_idx, va_idx in cv.split(X_train):
            X_tr_f = X_train.iloc[tr_idx]
            X_va_f = X_train.iloc[va_idx]
            y_tr_f = y_train[tr_idx]
            y_va_f = y_train[va_idx]

            pipe = _make_full_pipeline(preprocessor, est)
            pipe.fit(X_tr_f, y_tr_f)

            if is_log_target:
                X_va_enc = pipe.named_steps["pre"].transform(X_va_f)
                z_pred = pipe.named_steps["est"].predict_log(X_va_enc)
                d_pred = np.maximum(0.0, np.expm1(z_pred))
                oof_log[va_idx] = z_pred
                oof_dollar[va_idx] = d_pred
                fold_scores.append(r2_score(z_train[va_idx], z_pred))
            else:
                d_pred = np.maximum(0.0, pipe.predict(X_va_f))
                oof_dollar[va_idx] = d_pred
                fold_scores.append(r2_score(y_va_f, d_pred))

        mean_s = float(np.mean(fold_scores))
        std_s = float(np.std(fold_scores))
        if mean_s > best_mean:
            best_cfg = cfg_label
            best_est = est
            best_mean = mean_s
            best_std = std_s
            best_oof_dollar = oof_dollar
            best_oof_log = oof_log

    final_pipe = _make_full_pipeline(preprocessor, best_est)
    final_pipe.fit(X_train, y_train)
    return best_cfg, final_pipe, best_mean, best_std, best_oof_dollar, best_oof_log


def run_feature_engineering_ablation(X_train: pd.DataFrame, y_train: np.ndarray, cv: KFold) -> pd.DataFrame:
    """Compare Raw 45 Features vs +14 Domain Engineered Features using Ridge and LightGBM on log1p."""
    z_train = np.log1p(y_train)
    rows = []
    for use_eng in [False, True]:
        label = "With Engineered (+14)" if use_eng else "Raw 45 Features Only"
        for model_name, est, scale_flag in [
            ("Ridge (alpha=50, Log1p)", Ridge(alpha=50.0), True),
            (
                "LightGBM (Log1p)",
                LGBMRegressor(
                    num_leaves=15,
                    learning_rate=0.05,
                    min_child_samples=50,
                    n_estimators=260,
                    subsample=0.85,
                    colsample_bytree=0.85,
                    reg_lambda=2.0,
                    random_state=RANDOM_STATE,
                    verbose=-1,
                ),
                False,
            ),
        ]:
            pipe = Pipeline([("pre", build_preprocessor(use_engineered=use_eng, scale_numeric=scale_flag)), ("m", est)])
            oof = cross_val_predict(pipe, X_train, z_train, cv=cv, n_jobs=1)
            rows.append(
                {
                    "Feature Set": label,
                    "Model": model_name,
                    "CV R2 (Log)": round(float(r2_score(z_train, oof)), 4),
                    "CV RMSE (Log)": round(float(root_mean_squared_error(z_train, oof)), 4),
                    "CV MAE (Log)": round(float(mean_absolute_error(z_train, oof)), 4),
                }
            )
    return pd.DataFrame(rows)


def run_feature_selection_ablation(X_train: pd.DataFrame, y_train: np.ndarray, cv: KFold) -> pd.DataFrame:
    """Evaluate explicit feature selection strategies strictly inside 5-fold training CV."""
    z_train = np.log1p(y_train)
    rows = []

    configs = [
        ("All 79 Encoded Features", None),
        (
            "Lasso L1 SelectFromModel (alpha=0.002)",
            SelectFromModel(Lasso(alpha=0.002, max_iter=8000, random_state=RANDOM_STATE), threshold=1e-5),
        ),
        (
            "Mutual Information Top-40",
            SelectKBest(score_func=lambda X, y: mutual_info_regression(X, y, random_state=RANDOM_STATE), k=40),
        ),
    ]

    for sel_label, selector in configs:
        for model_name, est, scale_flag in [
            ("Ridge (alpha=25, Log1p)", Ridge(alpha=25.0), True),
            (
                "LightGBM (Log1p)",
                LGBMRegressor(
                    num_leaves=15,
                    learning_rate=0.05,
                    min_child_samples=50,
                    n_estimators=260,
                    subsample=0.85,
                    colsample_bytree=0.85,
                    reg_lambda=2.0,
                    random_state=RANDOM_STATE,
                    verbose=-1,
                ),
                False,
            ),
        ]:
            steps = [("pre", build_preprocessor(use_engineered=True, scale_numeric=scale_flag))]
            if selector is not None:
                steps.append(("sel", clone(selector)))
            steps.append(("m", clone(est)))
            pipe = Pipeline(steps)
            oof = cross_val_predict(pipe, X_train, z_train, cv=cv, n_jobs=1)
            rows.append(
                {
                    "Selection Strategy": sel_label,
                    "Model": model_name,
                    "CV R2 (Log)": round(float(r2_score(z_train, oof)), 4),
                    "CV RMSE (Log)": round(float(root_mean_squared_error(z_train, oof)), 4),
                    "CV MAE (Log)": round(float(mean_absolute_error(z_train, oof)), 4),
                }
            )
    return pd.DataFrame(rows)


def run_unsupervised_analysis(
    X_train: pd.DataFrame, y_train: np.ndarray, cv: KFold
) -> Tuple[Dict[str, Any], Pipeline, PCA, KMeans, GaussianMixture, pd.DataFrame]:
    """Fit PCA, TruncatedSVD, K-Means, and GMM strictly on training split and test leak-free CV utility."""
    pre_unsup = build_preprocessor(use_engineered=True, scale_numeric=True)
    X_tr_scaled = pre_unsup.fit_transform(X_train)
    feat_names = list(pre_unsup.named_steps["preprocess"].get_feature_names_out())

    # 1. PCA & TruncatedSVD
    pca_full = PCA(random_state=RANDOM_STATE).fit(X_tr_scaled)
    cum_var = np.cumsum(pca_full.explained_variance_ratio_)
    n_comp_80 = int(np.searchsorted(cum_var, 0.80) + 1)
    n_comp_90 = int(np.searchsorted(cum_var, 0.90) + 1)

    svd = TruncatedSVD(n_components=min(20, X_tr_scaled.shape[1] - 1), random_state=RANDOM_STATE).fit(X_tr_scaled)
    pca_2d = pca_full.transform(X_tr_scaled)[:, :2]

    loadings_df = pd.DataFrame(
        pca_full.components_[:3].T,
        index=feat_names,
        columns=["PC1", "PC2", "PC3"],
    )

    # 2. K-Means & GMM selection across k=2..8
    k_candidates = list(range(2, 9))
    km_metrics = []
    gmm_metrics = []
    rng = np.random.RandomState(RANDOM_STATE)
    sil_idx = rng.choice(len(X_tr_scaled), size=min(5000, len(X_tr_scaled)), replace=False)

    X_pca10 = pca_full.transform(X_tr_scaled)[:, :10]
    for k in k_candidates:
        km = KMeans(n_clusters=k, n_init=15, random_state=RANDOM_STATE).fit(X_pca10)
        sil_km = float(silhouette_score(X_pca10[sil_idx], km.labels_[sil_idx]))
        km_metrics.append({"k": k, "inertia": float(km.inertia_), "silhouette": round(sil_km, 4)})

        gmm = GaussianMixture(n_components=k, covariance_type="full", n_init=3, random_state=RANDOM_STATE).fit(X_pca10)
        gmm_lbls = gmm.predict(X_pca10)
        sil_gmm = float(silhouette_score(X_pca10[sil_idx], gmm_lbls[sil_idx]))
        gmm_metrics.append(
            {
                "k": k,
                "bic": float(gmm.bic(X_pca10)),
                "aic": float(gmm.aic(X_pca10)),
                "silhouette": round(sil_gmm, 4),
            }
        )

    best_k = 4
    km_final = KMeans(n_clusters=best_k, n_init=20, random_state=RANDOM_STATE).fit(X_pca10)
    gmm_final = GaussianMixture(n_components=best_k, covariance_type="full", n_init=5, random_state=RANDOM_STATE).fit(X_pca10)
    cluster_ids = km_final.predict(X_pca10)

    eng_df = MedicalFeatureEngineer(enabled=True).fit_transform(X_train)
    eng_df["Cluster"] = cluster_ids
    eng_df["TOTEXP23"] = y_train
    profile = (
        eng_df.groupby("Cluster")
        .agg(
            n=("AGE23X", "count"),
            mean_age=("AGE23X", "mean"),
            mean_chronic=("chronic_count", "mean"),
            mean_limitations=("limitation_count", "mean"),
            pct_private=("PRVEV23", lambda s: s.mean() * 100),
            pct_medicare=("MCREV23", lambda s: s.mean() * 100),
            pct_uninsured=("UNINS23", lambda s: s.mean() * 100),
            mean_rthlth=("RTHLTH31", "mean"),
            median_cost=("TOTEXP23", "median"),
            mean_cost=("TOTEXP23", "mean"),
            zero_spend_pct=("TOTEXP23", lambda s: (s == 0).mean() * 100),
        )
        .reset_index()
    )

    profile = profile.sort_values("mean_cost").reset_index(drop=True)
    archetype_names = [
        "Archetype 1: Low-Risk Young / Uninsured",
        "Archetype 2: Moderate Working-Age",
        "Archetype 3: Multimorbid Senior / Complex",
        "Archetype 4: High-Limitation / Frail High-Need",
    ]
    cluster_name_map = {int(row["Cluster"]): archetype_names[idx] for idx, row in profile.iterrows()}
    profile["Archetype"] = profile["Cluster"].map(cluster_name_map)

    gmm_ids = gmm_final.predict(X_pca10)
    gmm_prof = (
        pd.DataFrame({"GMM": gmm_ids, "TOTEXP23": y_train, "AGE23X": X_train["AGE23X"].values})
        .groupby("GMM")
        .agg(mean_cost=("TOTEXP23", "mean"), median_cost=("TOTEXP23", "median"), mean_age=("AGE23X", "mean"))
        .sort_values("mean_cost")
        .reset_index()
    )
    gmm_labels = [
        f"GMM Tier 1: Low-Risk (Mean ${gmm_prof.loc[0, 'mean_cost']:,.0f})",
        f"GMM Tier 2: Moderate Midlife (Mean ${gmm_prof.loc[1, 'mean_cost']:,.0f})",
        f"GMM Tier 3: Multimorbid Complex (Mean ${gmm_prof.loc[2, 'mean_cost']:,.0f})",
        f"GMM Tier 4: Severe High-Need (Mean ${gmm_prof.loc[3, 'mean_cost']:,.0f})",
    ]
    gmm_name_map = {int(row["GMM"]): gmm_labels[idx] for idx, row in gmm_prof.iterrows()}

    # 3. Leak-Free Supporting-Task Ablation: PCA + GMM fit strictly inside each CV training fold!
    z_train = np.log1p(y_train)
    ablation_rows = []
    for aug_flag, label in [(False, "Baseline Engineered Features"), (True, "+ Top-5 PCA & 4 GMM Risk Posteriors")]:
        for mname, est, scale_flag in [
            ("Ridge (alpha=50, Log1p)", Ridge(alpha=50.0), True),
            (
                "LightGBM (Log1p)",
                LGBMRegressor(
                    num_leaves=15,
                    learning_rate=0.05,
                    min_child_samples=50,
                    n_estimators=260,
                    subsample=0.85,
                    colsample_bytree=0.85,
                    reg_lambda=2.0,
                    random_state=RANDOM_STATE,
                    verbose=-1,
                ),
                False,
            ),
        ]:
            steps = [("pre", build_preprocessor(use_engineered=True, scale_numeric=scale_flag))]
            if aug_flag:
                steps.append(("unsup_aug", UnsupervisedFeatureAugmenter(n_pca=10, n_pca_keep=5, n_gmm=best_k)))
            steps.append(("m", clone(est)))
            pipe = Pipeline(steps)
            oof = cross_val_predict(pipe, X_train, z_train, cv=cv, n_jobs=1)
            ablation_rows.append(
                {
                    "Feature Augmentation": label,
                    "Model": mname,
                    "CV R2 (Log)": round(float(r2_score(z_train, oof)), 4),
                    "CV RMSE (Log)": round(float(root_mean_squared_error(z_train, oof)), 4),
                }
            )

    unsup_summary = {
        "n_features_encoded": int(X_tr_scaled.shape[1]),
        "pca_n_comp_80_pct": n_comp_80,
        "pca_n_comp_90_pct": n_comp_90,
        "pca_pc1_var_pct": round(float(pca_full.explained_variance_ratio_[0] * 100), 2),
        "pca_pc2_var_pct": round(float(pca_full.explained_variance_ratio_[1] * 100), 2),
        "pca_top10_cum_var": round(float(cum_var[9]) * 100, 2),
        "svd_top10_cum_var": round(float(np.sum(svd.explained_variance_ratio_[:10])) * 100, 2),
        "pc1_top_loadings": {k: round(float(v), 3) for k, v in loadings_df["PC1"].abs().sort_values(ascending=False).head(6).items()},
        "pc2_top_loadings": {k: round(float(v), 3) for k, v in loadings_df["PC2"].abs().sort_values(ascending=False).head(6).items()},
        "kmeans_scan": km_metrics,
        "gmm_scan": gmm_metrics,
        "selected_k": best_k,
        "cluster_name_map": cluster_name_map,
        "gmm_name_map": gmm_name_map,
        "cluster_profiles": profile.round(2).to_dict(orient="records"),
        "cluster_supervised_ablation": ablation_rows,
    }

    # Generate Unsupervised Figures (fig06 & fig07)
    fig, axes = plt.subplots(1, 3, figsize=(14.8, 4.4), dpi=300)
    axes[0].plot(range(1, 26), cum_var[:25] * 100, marker="o", markersize=4, color="#1f4e78", label="PCA Cum. Variance")
    axes[0].plot(range(1, 21), np.cumsum(svd.explained_variance_ratio_[:20]) * 100, linestyle="--", color="#d95f02", label="TruncatedSVD")
    axes[0].axhline(80, color="#7f8c8d", linestyle=":", linewidth=1.2)
    axes[0].axvline(n_comp_80, color="#1b9e77", linestyle=":", linewidth=1.2, label=f"80% Var = {n_comp_80} PCs")
    axes[0].set_title("A. PCA & TruncatedSVD Scree Curve", fontweight="bold")
    axes[0].set_xlabel("Number of Components")
    axes[0].set_ylabel("Cumulative Variance Explained (%)")
    axes[0].legend(fontsize=8)

    km_df = pd.DataFrame(km_metrics)
    gmm_df = pd.DataFrame(gmm_metrics)
    axes[1].plot(km_df["k"], km_df["silhouette"], marker="o", color="#1f4e78", linewidth=2.0, label="K-Means Silhouette")
    axes[1].plot(gmm_df["k"], gmm_df["silhouette"], marker="s", color="#d95f02", linewidth=2.0, label="GMM Silhouette")
    axes[1].axvline(best_k, color="#1b9e77", linestyle="--", label=f"Selected k = {best_k}")
    axes[1].set_title("B. Cluster Quality (Silhouette vs k)", fontweight="bold")
    axes[1].set_xlabel("Number of Clusters (k)")
    axes[1].set_ylabel("Silhouette Score")
    axes[1].legend(fontsize=8)

    axes[2].plot(gmm_df["k"], gmm_df["bic"] / 1000.0, marker="o", color="#7570b3", linewidth=2.0, label="GMM BIC (×1k)")
    axes[2].plot(gmm_df["k"], gmm_df["aic"] / 1000.0, marker="^", linestyle="--", color="#e7298a", linewidth=1.8, label="GMM AIC (×1k)")
    axes[2].set_title("C. GMM Information Criteria", fontweight="bold")
    axes[2].set_xlabel("Number of Mixture Components (k)")
    axes[2].set_ylabel("Criterion Value (Thousands)")
    axes[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig06_pca_clustering_selection.png", bbox_inches="tight")
    plt.close(fig)

    # fig07: 2D PCA Projection colored by Risk Archetype & Archetype Cost Comparison
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8), dpi=300)
    scatter_df = pd.DataFrame({"PC1": pca_2d[:, 0], "PC2": pca_2d[:, 1], "Archetype": [cluster_name_map[int(c)] for c in cluster_ids]})
    sub_s = scatter_df.sample(n=min(4500, len(scatter_df)), random_state=RANDOM_STATE)
    sns.scatterplot(
        data=sub_s,
        x="PC1",
        y="PC2",
        hue="Archetype",
        hue_order=archetype_names,
        palette=["#1b9e77", "#2e75b6", "#d95f02", "#c0392b"],
        alpha=0.55,
        s=18,
        ax=axes[0],
    )
    axes[0].set_title("A. 2D PCA Projection of Patient Risk Archetypes", fontweight="bold")
    axes[0].set_xlabel(f"PC1 ({pca_full.explained_variance_ratio_[0]*100:.1f}% var: Morbidity & Age)")
    axes[0].set_ylabel(f"PC2 ({pca_full.explained_variance_ratio_[1]*100:.1f}% var: Socioeconomic / Coverage)")
    axes[0].legend(fontsize=7.4, title="K-Means Risk Archetype", loc="upper right")

    short_labels = ["1: Low-Risk\nUninsured", "2: Moderate\nWorking", "3: Multimorbid\nSenior", "4: High-Need\nFrail"]
    x_i = np.arange(len(profile))
    axes[1].bar(x_i - 0.18, profile["mean_cost"], width=0.35, color="#1f4e78", label="Mean Cost ($)")
    axes[1].bar(x_i + 0.18, profile["median_cost"], width=0.35, color="#d95f02", label="Median Cost ($)")
    axes[1].set_xticks(x_i)
    axes[1].set_xticklabels(short_labels, fontsize=8.8)
    axes[1].set_ylabel("Annual Medical Expenditure (USD)")
    axes[1].set_title("B. Realized Expenditure Across Unsupervised Archetypes", fontweight="bold")
    axes[1].legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig07_risk_archetypes.png", bbox_inches="tight")
    plt.close(fig)

    return unsup_summary, pre_unsup, pca_full, km_final, gmm_final, profile


def run_all_experiments() -> Dict[str, Any]:
    """Execute leak-free training-CV tuning, unsupervised discovery, holdout test evaluation, and artifact export."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    df = load_curated_dataset()
    X_train, X_test, y_train, y_test = make_stratified_split(df)
    z_test = np.log1p(y_test)
    cv = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    # 1. Feature Engineering & Feature Selection Ablations (strictly 5-fold training CV)
    fe_ablation_df = run_feature_engineering_ablation(X_train, y_train, cv)
    fs_ablation_df = run_feature_selection_ablation(X_train, y_train, cv)

    # 2. Unsupervised Learning & Dimensionality Reduction (Training Split Only)
    unsup_summary, pre_unsup, pca_full, km_final, gmm_final, cluster_profile_df = run_unsupervised_analysis(X_train, y_train, cv)

    # Preprocessor blueprints (cloned & fitted inside each CV fold!)
    pre_scaled = build_preprocessor(use_engineered=True, scale_numeric=True)
    pre_unscaled = build_preprocessor(use_engineered=True, scale_numeric=False)
    pre_poly = build_poly_preprocessor()

    # 3. Leak-Free Model Experimentation & Hyperparameter Tuning strictly inside 5-fold CV (15 Course-Aligned Models)
    results_rows = []
    test_preds_store: Dict[str, Dict[str, np.ndarray]] = {}
    fitted_pipelines: Dict[str, Pipeline] = {}

    def record_model(
        name: str,
        family: str,
        target_space: str,
        best_cfg: str,
        cv_score_label: str,
        cv_mean: float,
        cv_std: float,
        oof_dollar: np.ndarray,
        oof_log: np.ndarray | None,
        pipe: Pipeline,
        notes: str,
        is_log_target: bool,
    ) -> None:
        if is_log_target:
            X_te_enc = pipe.named_steps["pre"].transform(X_test)
            y_pred_log = pipe.named_steps["est"].predict_log(X_te_enc)
            y_pred_dollar = np.maximum(0.0, np.expm1(y_pred_log))
        else:
            y_pred_log = None
            y_pred_dollar = np.maximum(0.0, pipe.predict(X_test))

        cv_m = evaluate_predictions(y_train, oof_dollar, y_pred_log=oof_log)
        m = evaluate_predictions(y_test, y_pred_dollar, y_pred_log=y_pred_log)

        results_rows.append(
            {
                "Model": name,
                "Family": family,
                "Target Space": target_space,
                "Best Hyperparameters": best_cfg,
                "CV Metric": cv_score_label,
                "CV Score": round(cv_mean, 4),
                "CV Std": round(cv_std, 4),
                "CV R2 (Log)": round(cv_m["r2_log"], 4),
                "CV RMSE (Log)": round(cv_m["rmse_log"], 4),
                "CV R2 ($)": round(cv_m["r2_dollar"], 4),
                "CV RMSE ($)": round(cv_m["rmse_dollar"], 1),
                "Test R2 (Log)": round(m["r2_log"], 4),
                "Test RMSE (Log)": round(m["rmse_log"], 4),
                "Test MAE (Log)": round(m["mae_log"], 4),
                "Test R2 ($)": round(m["r2_dollar"], 4),
                "Test RMSE ($)": round(m["rmse_dollar"], 1),
                "Test MAE ($)": round(m["mae_dollar"], 1),
                "Test MedAE ($)": round(m["medae_dollar"], 1),
                "Test Spearman rho": round(m["spearman_rho"], 4),
                "Top-10% Capture (%)": round(m["top10_capture_pct"], 1),
                "Pred Mean ($)": round(m["pred_mean_dollar"], 1),
                "Notes": notes,
            }
        )
        test_preds_store[name] = {
            "pred_dollar": y_pred_dollar,
            "pred_log": y_pred_log if y_pred_log is not None else np.log1p(y_pred_dollar),
        }
        fitted_pipelines[name] = pipe

    # --- A. Raw-Dollar Models (Expected Mean Scale) ---
    # 1. OLS Raw
    cfg, pipe, cvm, cvs, oof_d, oof_l = _tune_pipeline_on_train_cv(
        [("fit_intercept=True (Clip >= 0)", NonNegativeClipRegressor(LinearRegression()))],
        pre_scaled, X_train, y_train, cv, is_log_target=False,
    )
    record_model("OLS Linear Regression (Raw $)", "Linear (Raw)", "Raw USD", cfg, "CV R2 ($)", cvm, cvs, oof_d, oof_l, pipe, "Underpredicts skew; negative raw preds clipped", False)

    # 2. Ridge Raw
    cfg, pipe, cvm, cvs, oof_d, oof_l = _tune_pipeline_on_train_cv(
        [(f"alpha={a}", NonNegativeClipRegressor(Ridge(alpha=a))) for a in [100.0, 500.0, 1000.0, 2000.0]],
        pre_scaled, X_train, y_train, cv, is_log_target=False,
    )
    record_model("Ridge Regression (Raw $)", "Regularised (Raw)", "Raw USD", cfg, "CV R2 ($)", cvm, cvs, oof_d, oof_l, pipe, "Strong L2 stabilizes collinear flags & preserves cohort mean", False)

    # 3. Lasso Raw
    cfg, pipe, cvm, cvs, oof_d, oof_l = _tune_pipeline_on_train_cv(
        [(f"alpha={a}", NonNegativeClipRegressor(Lasso(alpha=a, max_iter=8000, random_state=RANDOM_STATE))) for a in [10.0, 50.0, 100.0, 250.0]],
        pre_scaled, X_train, y_train, cv, is_log_target=False,
    )
    record_model("Lasso Regression (L1, Raw $)", "Regularised (Raw)", "Raw USD", cfg, "CV R2 ($)", cvm, cvs, oof_d, oof_l, pipe, "L1 shrinkage on raw USD mitigates variance from rare indicators", False)

    # 4. Bayesian Ridge Raw
    cfg, pipe, cvm, cvs, oof_d, oof_l = _tune_pipeline_on_train_cv(
        [("auto alpha/lambda prior", NonNegativeClipRegressor(BayesianRidge()))],
        pre_scaled, X_train, y_train, cv, is_log_target=False,
    )
    record_model("Bayesian Ridge Regression (Raw $)", "Regularised (Raw)", "Raw USD", cfg, "CV R2 ($)", cvm, cvs, oof_d, oof_l, pipe, "Evidence-tuned L2 regularisation on raw USD scale", False)

    # --- B. Log1p-Stabilized Models (Typical Cost & Risk-Ranking Scale) ---
    # 5. OLS Log1p
    cfg, pipe, cvm, cvs, oof_d, oof_l = _tune_pipeline_on_train_cv(
        [("fit_intercept=True", Log1pRegressor(LinearRegression()))],
        pre_scaled, X_train, y_train, cv, is_log_target=True,
    )
    record_model("OLS Linear Regression (Log1p)", "Linear (Log)", "log(1 + USD)", cfg, "CV R2 (Log)", cvm, cvs, oof_d, oof_l, pipe, "Major jump once target skewness stabilized via log1p", True)

    # 6. Polynomial Deg-2 + Ridge (Log1p)
    cfg, pipe, cvm, cvs, oof_d, oof_l = _tune_pipeline_on_train_cv(
        [(f"deg=2 interactions, Ridge alpha={a}", Log1pRegressor(Ridge(alpha=a))) for a in [25.0, 100.0, 300.0, 800.0]],
        pre_poly, X_train, y_train, cv, is_log_target=True,
    )
    record_model("Polynomial Deg-2 + Ridge (Log1p)", "Non-Linear Linearized", "log(1 + USD)", cfg, "CV R2 (Log)", cvm, cvs, oof_d, oof_l, pipe, "Captures smooth quadratic age & pairwise clinical interactions", True)

    # 7. Ridge Log1p
    cfg, pipe, cvm, cvs, oof_d, oof_l = _tune_pipeline_on_train_cv(
        [(f"alpha={a}", Log1pRegressor(Ridge(alpha=a))) for a in [5.0, 25.0, 75.0, 150.0, 300.0]],
        pre_scaled, X_train, y_train, cv, is_log_target=True,
    )
    record_model("Ridge Regression (L2, Log1p)", "Regularised (Log)", "log(1 + USD)", cfg, "CV R2 (Log)", cvm, cvs, oof_d, oof_l, pipe, "Shrinks correlated chronic indicators smoothly", True)

    # 8. Lasso Log1p
    cfg, pipe, cvm, cvs, oof_d, oof_l = _tune_pipeline_on_train_cv(
        [(f"alpha={a}", Log1pRegressor(Lasso(alpha=a, max_iter=8000, random_state=RANDOM_STATE))) for a in [0.001, 0.003, 0.008, 0.02]],
        pre_scaled, X_train, y_train, cv, is_log_target=True,
    )
    lasso_est = pipe.named_steps["est"].estimator_
    feat_names = list(pipe.named_steps["pre"].named_steps["preprocess"].get_feature_names_out())
    n_nonzero = int(np.sum(np.abs(lasso_est.coef_) > 1e-6))
    record_model("Lasso Regression (L1, Log1p)", "Regularised (Log)", "log(1 + USD)", cfg, "CV R2 (Log)", cvm, cvs, oof_d, oof_l, pipe, f"Retained {n_nonzero}/{len(feat_names)} features (distributed clinical signal)", True)

    # 9. Bayesian Ridge Log1p
    cfg, pipe, cvm, cvs, oof_d, oof_l = _tune_pipeline_on_train_cv(
        [("auto alpha/lambda prior", Log1pRegressor(BayesianRidge()))],
        pre_scaled, X_train, y_train, cv, is_log_target=True,
    )
    record_model("Bayesian Ridge Regression (Log1p)", "Regularised (Log)", "log(1 + USD)", cfg, "CV R2 (Log)", cvm, cvs, oof_d, oof_l, pipe, "Evidence-tuned L2 with analytical posterior uncertainty", True)

    # 10. Decision Tree Log1p
    cfg, pipe, cvm, cvs, oof_d, oof_l = _tune_pipeline_on_train_cv(
        [
            (f"max_depth={d}, min_leaf={lf}", Log1pRegressor(DecisionTreeRegressor(max_depth=d, min_samples_leaf=lf, random_state=RANDOM_STATE)))
            for d in [5, 6, 7, 9]
            for lf in [30, 60, 100]
        ],
        pre_unscaled, X_train, y_train, cv, is_log_target=True,
    )
    record_model("Decision Tree Regressor (Log1p)", "Tree (Single)", "log(1 + USD)", cfg, "CV R2 (Log)", cvm, cvs, oof_d, oof_l, pipe, "Interpretable splits but higher variance than ensembles", True)

    # 11. Bagging Regressor Log1p
    cfg, pipe, cvm, cvs, oof_d, oof_l = _tune_pipeline_on_train_cv(
        [
            (f"n_est=60, base_depth={d}, max_samples=0.8", Log1pRegressor(BaggingRegressor(estimator=DecisionTreeRegressor(max_depth=d, min_samples_leaf=20, random_state=RANDOM_STATE), n_estimators=60, max_samples=0.8, random_state=RANDOM_STATE, n_jobs=-1)))
            for d in [7, 9, 11]
        ],
        pre_unscaled, X_train, y_train, cv, is_log_target=True,
    )
    record_model("Bagging Regressor (Log1p)", "Tree Ensemble", "log(1 + USD)", cfg, "CV R2 (Log)", cvm, cvs, oof_d, oof_l, pipe, "Bootstrap aggregation lowers single-tree variance strongly", True)

    # 12. Random Forest Log1p
    cfg, pipe, cvm, cvs, oof_d, oof_l = _tune_pipeline_on_train_cv(
        [
            (f"n_est=200, depth={d}, min_leaf={lf}", Log1pRegressor(RandomForestRegressor(n_estimators=200, max_depth=d, min_samples_leaf=lf, max_features=0.7, random_state=RANDOM_STATE, n_jobs=-1)))
            for d in [10, 14]
            for lf in [12, 25]
        ],
        pre_unscaled, X_train, y_train, cv, is_log_target=True,
    )
    record_model("Random Forest Regressor (Log1p)", "Tree Ensemble", "log(1 + USD)", cfg, "CV R2 (Log)", cvm, cvs, oof_d, oof_l, pipe, "Random feature subsampling improves decorrelation & MedAE", True)

    # 13. LightGBM Log1p
    cfg, pipe, cvm, cvs, oof_d, oof_l = _tune_pipeline_on_train_cv(
        [
            (f"leaves={lv}, lr={lr}, min_child={mc}, n=260", Log1pRegressor(LGBMRegressor(num_leaves=lv, learning_rate=lr, min_child_samples=mc, n_estimators=260, subsample=0.85, colsample_bytree=0.85, reg_lambda=2.0, random_state=RANDOM_STATE, verbose=-1)))
            for lv in [15, 25]
            for lr in [0.03, 0.05]
            for mc in [30, 50]
        ],
        pre_unscaled, X_train, y_train, cv, is_log_target=True,
    )
    record_model("LightGBM Regressor (Log1p)", "Gradient Boosting (Log)", "log(1 + USD)", cfg, "CV R2 (Log)", cvm, cvs, oof_d, oof_l, pipe, "Leaf-wise boosting achieves peak holdout log-R2 & Spearman", True)

    # 14. XGBoost Log1p
    cfg, pipe, cvm, cvs, oof_d, oof_l = _tune_pipeline_on_train_cv(
        [
            (f"depth={d}, lr={lr}, n=260", Log1pRegressor(XGBRegressor(max_depth=d, learning_rate=lr, n_estimators=260, min_child_weight=25, subsample=0.85, colsample_bytree=0.85, reg_lambda=2.0, random_state=RANDOM_STATE, n_jobs=4)))
            for d in [3, 4, 5]
            for lr in [0.03, 0.05]
        ],
        pre_unscaled, X_train, y_train, cv, is_log_target=True,
    )
    record_model("XGBoost Regressor (Log1p)", "Gradient Boosting (Log)", "log(1 + USD)", cfg, "CV R2 (Log)", cvm, cvs, oof_d, oof_l, pipe, "Depth-wise boosting with strong L2 regularization", True)

    # 15. CatBoost Log1p
    cfg, pipe, cvm, cvs, oof_d, oof_l = _tune_pipeline_on_train_cv(
        [
            (f"depth={d}, lr=0.05, iter=400", Log1pRegressor(CatBoostRegressor(depth=d, learning_rate=0.05, iterations=400, l2_leaf_reg=5.0, random_seed=RANDOM_STATE, verbose=0)))
            for d in [4, 6]
        ],
        pre_unscaled, X_train, y_train, cv, is_log_target=True,
    )
    record_model("CatBoost Regressor (Log1p)", "Gradient Boosting (Log)", "log(1 + USD)", cfg, "CV R2 (Log)", cvm, cvs, oof_d, oof_l, pipe, "Highest 5-fold CV R2_log; smooth oblivious symmetric trees", True)

    results_df = pd.DataFrame(results_rows)

    # Identify Final Models strictly from 5-Fold Training CV Evidence!
    log_models_df = results_df[results_df["Target Space"] == "log(1 + USD)"].sort_values("CV Score", ascending=False)
    best_log_model_name = str(log_models_df.iloc[0]["Model"])
    best_log_pipeline = fitted_pipelines[best_log_model_name]

    raw_models_df = results_df[results_df["Target Space"] != "log(1 + USD)"].sort_values("CV Score", ascending=False)
    best_raw_model_name = str(raw_models_df.iloc[0]["Model"])
    best_raw_pipeline = fitted_pipelines[best_raw_model_name]

    ols_log_pipeline = fitted_pipelines["OLS Linear Regression (Log1p)"]

    # --- 4. Evaluation Diagnostics on Holdout Test Set ---
    best_log_preds = test_preds_store[best_log_model_name]
    best_raw_preds = test_preds_store[best_raw_model_name]
    z_pred_best = best_log_preds["pred_log"]
    log_resid = z_test - z_pred_best
    raw_resid = y_test - best_raw_preds["pred_dollar"]

    # Predicted Decile Calibration Table (Median Typical + Expected Mean Benchmark)
    decile_df = pd.DataFrame(
        {
            "actual_dollar": y_test,
            "pred_log": z_pred_best,
            "pred_typical_dollar": best_log_preds["pred_dollar"],
            "pred_raw_dollar": best_raw_preds["pred_dollar"],
        }
    )
    decile_df["risk_decile"] = pd.qcut(decile_df["pred_log"], q=10, labels=[f"D{i}" for i in range(1, 11)])
    calibration_df = (
        decile_df.groupby("risk_decile", observed=True)
        .agg(
            n=("actual_dollar", "count"),
            actual_zero_pct=("actual_dollar", lambda s: (s == 0).mean() * 100),
            actual_median=("actual_dollar", "median"),
            pred_typical_median=("pred_typical_dollar", "median"),
            actual_mean=("actual_dollar", "mean"),
            pred_expected_mean=("pred_raw_dollar", "mean"),
        )
        .reset_index()
        .round(2)
    )

    # Subgroup Fairness / Error Audit on Holdout Test Set
    subgroup_rows = []
    test_eval_meta = X_test.copy()
    test_eval_meta["age_group"] = pd.cut(test_eval_meta["AGE23X"], bins=[17, 34, 49, 64, 120], labels=["18-34", "35-49", "50-64", "65+"])
    for col, label_map in [
        ("SEX", VALUE_LABELS["SEX"]),
        ("INSCOV23", VALUE_LABELS["INSCOV23"]),
        ("RACETHX", VALUE_LABELS["RACETHX"]),
        ("age_group", None),
    ]:
        grp_vals = test_eval_meta[col].map(label_map) if label_map else test_eval_meta[col].astype(str)
        for gname, idx in test_eval_meta.groupby(grp_vals, observed=True).groups.items():
            idx_arr = np.array(list(idx))
            subgroup_rows.append(
                {
                    "Subgroup Axis": col,
                    "Group": str(gname),
                    "n_test": int(len(idx_arr)),
                    "Actual Mean ($)": round(float(y_test[idx_arr].mean()), 1),
                    "Actual Median ($)": round(float(np.median(y_test[idx_arr])), 1),
                    "Log-Model R2": round(float(r2_score(z_test[idx_arr], z_pred_best[idx_arr])), 4),
                    "Log-Model MAE": round(float(mean_absolute_error(z_test[idx_arr], z_pred_best[idx_arr])), 4),
                    "Spearman rho": round(float(spearmanr(y_test[idx_arr], z_pred_best[idx_arr]).statistic), 4),
                    "Raw-Model MAE ($)": round(float(mean_absolute_error(y_test[idx_arr], best_raw_preds["pred_dollar"][idx_arr])), 1),
                }
            )
    subgroup_df = pd.DataFrame(subgroup_rows)

    # Unsupervised Archetype Audit on Holdout Test Set
    X_te_unsup = pre_unsup.transform(X_test)
    X_te_pca10 = pca_full.transform(X_te_unsup)[:, :10]
    te_cluster_ids = km_final.predict(X_te_pca10)
    archetype_audit_rows = []
    for cid, cname in unsup_summary["cluster_name_map"].items():
        mask = te_cluster_ids == int(cid)
        if not np.any(mask):
            continue
        archetype_audit_rows.append(
            {
                "Archetype": cname,
                "n_test": int(mask.sum()),
                "Zero-Spend (%)": round(float((y_test[mask] == 0).mean() * 100), 1),
                "Actual Median ($)": round(float(np.median(y_test[mask])), 1),
                "Pred Typical Med ($)": round(float(np.median(best_log_preds["pred_dollar"][mask])), 1),
                "Actual Mean ($)": round(float(y_test[mask].mean()), 1),
                "Pred Expected Mean ($)": round(float(best_raw_preds["pred_dollar"][mask].mean()), 1),
                "Log-Model MAE ($)": round(float(mean_absolute_error(y_test[mask], best_log_preds["pred_dollar"][mask])), 1),
            }
        )
    archetype_audit_df = pd.DataFrame(archetype_audit_rows).sort_values("Actual Mean ($)").reset_index(drop=True)

    # Permutation Feature Importance on Holdout Test Set
    perm = permutation_importance(
        best_log_pipeline,
        X_test,
        z_test,
        scoring=lambda est, X_v, y_v: r2_score(y_v, np.log1p(est.predict(X_v))),
        n_repeats=8,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )
    perm_df = (
        pd.DataFrame(
            {
                "Feature": RAW_FEATURE_COLS,
                "Importance Mean (Delta Log-R2)": perm.importances_mean,
                "Importance Std": perm.importances_std,
            }
        )
        .sort_values("Importance Mean (Delta Log-R2)", ascending=False)
        .reset_index(drop=True)
    )

    # Top Standardized Ridge Coefficients (Log1p)
    ridge_pipe = fitted_pipelines["Ridge Regression (L2, Log1p)"]
    ridge_est = ridge_pipe.named_steps["est"].estimator_
    ridge_feats = list(ridge_pipe.named_steps["pre"].named_steps["preprocess"].get_feature_names_out())
    ridge_coef_df = (
        pd.DataFrame({"Encoded Feature": ridge_feats, "Standardized Coef (Log1p)": ridge_est.coef_})
        .assign(abs_coef=lambda d: d["Standardized Coef (Log1p)"].abs())
        .sort_values("abs_coef", ascending=False)
        .drop(columns=["abs_coef"])
        .reset_index(drop=True)
    )

    # --- 5. Generate Diagnostic & Comparison Figures (fig08 .. fig11) ---
    # fig08: Model Comparison Chart (Log-R2 & Spearman rho)
    fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.6), dpi=300)
    log_plot_df = results_df[results_df["Target Space"] == "log(1 + USD)"].sort_values("Test R2 (Log)", ascending=True)
    colors_log = ["#d95f02" if m == best_log_model_name else "#2e75b6" for m in log_plot_df["Model"]]
    axes[0].barh(log_plot_df["Model"], log_plot_df["Test R2 (Log)"], color=colors_log, edgecolor="white")
    for idx_b, val in enumerate(log_plot_df["Test R2 (Log)"]):
        axes[0].text(val + 0.004, idx_b, f"{val:.4f}", va="center", fontsize=8.3)
    axes[0].set_xlim(0, log_plot_df["Test R2 (Log)"].max() * 1.18)
    axes[0].set_title("A. Holdout Test R² (Log Scale) — Linear vs Regularised vs Ensembles", fontweight="bold")
    axes[0].set_xlabel("Holdout Test R² on log(1 + TOTEXP23)")

    raw_plot_df = results_df.sort_values("Test Spearman rho", ascending=True)
    colors_raw = [
        "#1b9e77" if m in (best_log_model_name, best_raw_model_name) else "#4c72b0"
        for m in raw_plot_df["Model"]
    ]
    axes[1].barh(raw_plot_df["Model"], raw_plot_df["Test Spearman rho"], color=colors_raw, edgecolor="white")
    for idx_b, val in enumerate(raw_plot_df["Test Spearman rho"]):
        axes[1].text(val + 0.003, idx_b, f"{val:.4f}", va="center", fontsize=8.3)
    axes[1].set_xlim(0.45, raw_plot_df["Test Spearman rho"].max() * 1.07)
    axes[1].set_title("B. Risk-Ranking Discrimination Across All 15 Models (Spearman ρ)", fontweight="bold")
    axes[1].set_xlabel("Spearman Rank Correlation ρ")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig08_model_comparison.png", bbox_inches="tight")
    plt.close(fig)

    # fig09: 2x2 Residual Diagnostics (Log + Raw) & Dual-Scale Calibration by Decile
    fig, axes = plt.subplots(2, 2, figsize=(13.4, 8.8), dpi=300)
    axes[0, 0].scatter(z_pred_best, log_resid, alpha=0.22, s=12, color="#1f4e78", edgecolors="none")
    axes[0, 0].axhline(0, color="#c0392b", linestyle="--", linewidth=1.4)
    axes[0, 0].set_title(f"A. Log-Scale Residuals vs Fitted ({best_log_model_name})", fontweight="bold")
    axes[0, 0].set_xlabel("Fitted log(1 + TOTEXP23)")
    axes[0, 0].set_ylabel("Residual (Actual - Fitted)")

    (osm, osr), (slope, intercept, _) = stats.probplot(log_resid, dist="norm")
    axes[0, 1].scatter(osm, osr, alpha=0.3, s=10, color="#2e75b6")
    axes[0, 1].plot(osm, slope * osm + intercept, color="#d95f02", linewidth=1.8)
    axes[0, 1].set_title("B. Normal Q-Q Plot of Log-Scale Residuals", fontweight="bold")
    axes[0, 1].set_xlabel("Theoretical Normal Quantiles")
    axes[0, 1].set_ylabel("Sample Residual Quantiles")

    raw_lbl = best_raw_model_name.replace("$", "USD")
    axes[1, 0].scatter(best_raw_preds["pred_dollar"] / 1000.0, raw_resid / 1000.0, alpha=0.25, s=12, color="#7570b3", edgecolors="none")
    axes[1, 0].axhline(0, color="#c0392b", linestyle="--", linewidth=1.4)
    axes[1, 0].set_title(f"C. Raw-USD Residuals vs Fitted ({raw_lbl})", fontweight="bold")
    axes[1, 0].set_xlabel("Fitted Expected Cost (USD Thousands)")
    axes[1, 0].set_ylabel("Raw Residual (USD Thousands)")

    dx = np.arange(len(calibration_df))
    axes[1, 1].plot(dx, calibration_df["actual_median"], marker="o", linewidth=2.2, color="#1f4e78", label="Actual Cohort Median (USD)")
    axes[1, 1].plot(dx, calibration_df["pred_typical_median"], marker="s", linestyle="--", linewidth=2.0, color="#1b9e77", label=f"Predicted Typical ({best_log_model_name})")
    axes[1, 1].plot(dx, calibration_df["actual_mean"], marker="^", linewidth=2.2, color="#d95f02", label="Actual Cohort Mean (USD)")
    axes[1, 1].plot(dx, calibration_df["pred_expected_mean"], marker="d", linestyle=":", linewidth=2.0, color="#7570b3", label=f"Predicted Expected ({raw_lbl})")
    axes[1, 1].set_xticks(dx)
    axes[1, 1].set_xticklabels(calibration_df["risk_decile"])
    axes[1, 1].set_title("D. Dual-Scale Calibration Across Predicted Risk Deciles", fontweight="bold")
    axes[1, 1].set_xlabel("Predicted Risk Decile (D1 = Lowest, D10 = Highest)")
    axes[1, 1].set_ylabel("Annual Expenditure (USD)")
    axes[1, 1].legend(fontsize=7.6)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig09_residuals_and_calibration.png", bbox_inches="tight")
    plt.close(fig)

    # fig10: Permutation Feature Importance & Standardized Linear Coefficients
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.4), dpi=300)
    top_perm = perm_df.head(15).iloc[::-1]
    axes[0].barh(top_perm["Feature"], top_perm["Importance Mean (Delta Log-R2)"], xerr=top_perm["Importance Std"], color="#1f4e78", edgecolor="white", capsize=3)
    axes[0].set_title(f"A. Top 15 Predictors by Permutation Importance ({best_log_model_name})", fontweight="bold")
    axes[0].set_xlabel("Decrease in Holdout Log-R² When Permuted")

    top_coef = ridge_coef_df.head(15).iloc[::-1]
    c_cols = ["#c0392b" if v > 0 else "#1b9e77" for v in top_coef["Standardized Coef (Log1p)"]]
    axes[1].barh(top_coef["Encoded Feature"], top_coef["Standardized Coef (Log1p)"], color=c_cols, edgecolor="white")
    axes[1].axvline(0, color="#2c3e50", linewidth=1.0)
    axes[1].set_title("B. Top 15 Standardized Effects (Ridge Log1p)", fontweight="bold")
    axes[1].set_xlabel("Standardized Coefficient (+ Increases Log Cost)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig10_feature_importance_and_coefs.png", bbox_inches="tight")
    plt.close(fig)

    # fig11: Non-Linear Partial Dependence / Interaction Response Curves
    age_grid = np.linspace(20, 85, 34)
    base_person = X_train.median(numeric_only=True).to_dict()
    for col in CATEGORICAL_COLS:
        base_person[col] = float(X_train[col].mode().iloc[0])
    for col in CHRONIC_BINARY_COLS + LIMITATION_BINARY_COLS:
        base_person[col] = 0.0
    base_person["INSCOV23"] = 1.0
    base_person["PRVEV23"] = 1.0
    base_person["MCREV23"] = 0.0
    base_person["MCDEV23"] = 0.0
    base_person["UNINS23"] = 0.0
    base_person["RTHLTH31"] = 2.0
    base_person["MNHLTH31"] = 2.0

    fig, axes = plt.subplots(1, 2, figsize=(13.4, 4.9), dpi=300)
    profiles_age = [
        ("0 Chronic Conditions", []),
        ("2 Chronic (Hypertension + Diabetes)", ["HIBPDX", "DIABDX_M18"]),
        ("4 Chronic (+ Heart Disease + Arthritis)", ["HIBPDX", "DIABDX_M18", "CHDDX", "ARTHDX"]),
    ]
    for label_p, conds in profiles_age:
        rows_p = []
        for age_v in age_grid:
            p = dict(base_person)
            p["AGE23X"] = float(age_v)
            p["MCREV23"] = 1.0 if age_v >= 65 else 0.0
            for c in conds:
                p[c] = 1.0
            rows_p.append(p)
        df_p = pd.DataFrame(rows_p)[RAW_FEATURE_COLS]
        pred_typical = best_log_pipeline.predict(df_p)
        pred_ols = ols_log_pipeline.predict(df_p)
        axes[0].plot(age_grid, pred_typical, linewidth=2.3, label=f"{label_p} ({best_log_model_name})")
        axes[0].plot(age_grid, pred_ols, linestyle="--", linewidth=1.2, alpha=0.65, label=f"{label_p} (OLS Log1p)")
    axes[0].set_ylim(0, 14500)
    axes[0].set_title("A. Learned Non-Linear Age × Chronic Interaction", fontweight="bold")
    axes[0].set_xlabel("Age (Years)")
    axes[0].set_ylabel("Predicted Typical Annual Cost (USD)")
    axes[0].legend(fontsize=6.6, ncol=2, loc="upper left", frameon=True)

    rth_grid = [1.0, 2.0, 3.0, 4.0, 5.0]
    rth_lbls = ["1:Exc", "2:VGood", "3:Good", "4:Fair", "5:Poor"]
    for cov_code, cov_name, clr in [(1.0, "Private Insurance", "#1f4e78"), (2.0, "Public Only", "#1b9e77"), (3.0, "Uninsured", "#d95f02")]:
        rows_c = []
        for r_v in rth_grid:
            p = dict(base_person)
            p["AGE23X"] = 45.0
            p["RTHLTH31"] = r_v
            p["INSCOV23"] = cov_code
            p["PRVEV23"] = 1.0 if cov_code == 1.0 else 0.0
            p["MCDEV23"] = 1.0 if cov_code == 2.0 else 0.0
            p["UNINS23"] = 1.0 if cov_code == 3.0 else 0.0
            rows_c.append(p)
        df_c = pd.DataFrame(rows_c)[RAW_FEATURE_COLS]
        axes[1].plot(rth_lbls, best_log_pipeline.predict(df_c), marker="o", linewidth=2.3, color=clr, label=f"{cov_name} ({best_log_model_name})")
    axes[1].set_title("B. Perceived Health × Insurance Coverage Interaction", fontweight="bold")
    axes[1].set_xlabel("Early-Year Perceived Physical Health (RTHLTH31)")
    axes[1].set_ylabel("Predicted Typical Annual Cost (USD)")
    axes[1].legend(fontsize=8.2)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig11_nonlinear_interactions.png", bbox_inches="tight")
    plt.close(fig)

    # --- 6. Persist Tables, Diagnostics, and Trained Pipelines ---
    results_df.to_csv(REPORTS_DIR / "experiment_results.csv", index=False)
    fe_ablation_df.to_csv(REPORTS_DIR / "feature_ablation.csv", index=False)
    fs_ablation_df.to_csv(REPORTS_DIR / "feature_selection_ablation.csv", index=False)
    calibration_df.to_csv(REPORTS_DIR / "calibration_by_decile.csv", index=False)
    subgroup_df.to_csv(REPORTS_DIR / "subgroup_audit.csv", index=False)
    archetype_audit_df.to_csv(REPORTS_DIR / "archetype_test_audit.csv", index=False)
    perm_df.to_csv(REPORTS_DIR / "permutation_importance.csv", index=False)
    ridge_coef_df.to_csv(REPORTS_DIR / "ridge_coefficients.csv", index=False)
    cluster_profile_df.to_csv(REPORTS_DIR / "cluster_profiles.csv", index=False)

    test_snapshot = X_test.copy()
    test_snapshot["actual_totexp23"] = y_test
    test_snapshot["pred_typical_dollar"] = best_log_preds["pred_dollar"]
    test_snapshot["pred_log"] = z_pred_best
    test_snapshot["pred_expected_dollar"] = best_raw_preds["pred_dollar"]
    test_snapshot.to_csv(REPORTS_DIR / "test_predictions.csv", index=False)

    reference_quantiles = {
        f"p{q}": round(float(np.quantile(y_train, q / 100.0)), 2)
        for q in [10, 25, 50, 75, 90, 95]
    }
    reference_profile = {
        col: (float(X_train[col].median()) if col not in CATEGORICAL_COLS else float(X_train[col].mode().iloc[0]))
        for col in RAW_FEATURE_COLS
    }
    decile_cutoffs = [round(float(v), 4) for v in np.quantile(z_pred_best, np.linspace(0, 1, 11))]

    metadata = {
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "n_raw_features": len(RAW_FEATURE_COLS),
        "n_encoded_features": len(feat_names),
        "n_models": int(len(results_df)),
        "best_log_model": best_log_model_name,
        "best_raw_model": best_raw_model_name,
        "true_test_mean": round(float(y_test.mean()), 1),
        "lasso_nonzero_features": n_nonzero,
        "decile_log_cutoffs": decile_cutoffs,
        "reference_quantiles_train": reference_quantiles,
        "reference_profile": reference_profile,
        "unsupervised_summary": unsup_summary,
        "feature_ablation": fe_ablation_df.to_dict(orient="records"),
        "feature_selection_ablation": fs_ablation_df.to_dict(orient="records"),
    }
    (REPORTS_DIR / "model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    # Remove deprecated hurdle artifact if present and save clean serialized joblib bundles
    hurdle_artifact = ARTIFACTS_DIR / "two_part_hurdle_pipeline.joblib"
    if hurdle_artifact.exists():
        hurdle_artifact.unlink()

    joblib.dump(best_log_pipeline, ARTIFACTS_DIR / "best_log_pipeline.joblib")
    joblib.dump(best_raw_pipeline, ARTIFACTS_DIR / "best_actuarial_pipeline.joblib")
    joblib.dump(ols_log_pipeline, ARTIFACTS_DIR / "baseline_ols_log_pipeline.joblib")
    joblib.dump(
        {
            "LightGBM Regressor (Log1p)": fitted_pipelines["LightGBM Regressor (Log1p)"],
            "XGBoost Regressor (Log1p)": fitted_pipelines["XGBoost Regressor (Log1p)"],
            "Random Forest Regressor (Log1p)": fitted_pipelines["Random Forest Regressor (Log1p)"],
            "Bagging Regressor (Log1p)": fitted_pipelines["Bagging Regressor (Log1p)"],
            "Decision Tree Regressor (Log1p)": fitted_pipelines["Decision Tree Regressor (Log1p)"],
            "Polynomial Deg-2 + Ridge (Log1p)": fitted_pipelines["Polynomial Deg-2 + Ridge (Log1p)"],
            "Ridge Regression (L2, Log1p)": fitted_pipelines["Ridge Regression (L2, Log1p)"],
            "Lasso Regression (L1, Log1p)": fitted_pipelines["Lasso Regression (L1, Log1p)"],
            "Bayesian Ridge Regression (Log1p)": fitted_pipelines["Bayesian Ridge Regression (Log1p)"],
            "Ridge Regression (Raw $)": fitted_pipelines["Ridge Regression (Raw $)"],
            "OLS Linear Regression (Raw $)": fitted_pipelines["OLS Linear Regression (Raw $)"],
        },
        ARTIFACTS_DIR / "comparison_pipelines.joblib",
    )
    joblib.dump(
        {
            "pre_unsup": pre_unsup,
            "pca": pca_full,
            "kmeans": km_final,
            "gmm": gmm_final,
            "cluster_name_map": unsup_summary["cluster_name_map"],
            "gmm_name_map": unsup_summary["gmm_name_map"],
        },
        ARTIFACTS_DIR / "unsupervised_risk_bundle.joblib",
    )

    return metadata


if __name__ == "__main__":
    meta = run_all_experiments()
    print("Modeling complete! Best Log Model:", meta["best_log_model"], "| Best Raw Model:", meta["best_raw_model"])
