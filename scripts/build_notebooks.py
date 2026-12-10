"""Build rich, self-contained, executable Jupyter notebooks matching the project workflow."""

from __future__ import annotations

from pathlib import Path
import nbformat as nbf

NOTEBOOKS_DIR = Path(__file__).resolve().parent.parent / "notebooks"


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def code(src: str):
    return nbf.v4.new_code_cell(src.strip())


def save_nb(filename: str, cells: list) -> None:
    NOTEBOOKS_DIR.mkdir(parents=True, exist_ok=True)
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    nbf.write(nb, NOTEBOOKS_DIR / filename)


def build_all_notebooks() -> None:
    # Notebook 1: EDA & Problem Formulation
    save_nb(
        "01_EDA_and_Problem_Formulation.ipynb",
        [
            md(
                """
# 01. Problem Formulation, Dataset Selection & Exploratory Data Analysis

**Course:** AIT511 — Machine Learning Course Project-II | **Team Size:** 3 Members  
**Problem Statement (4.8):** Personal Medical Insurance Cost Estimation  
**Dataset:** AHRQ Medical Expenditure Panel Survey (MEPS) Household Component **HC-251 (2023 Full-Year Consolidated Data File)**

### Problem Formulation & Non-Quotation Caveat
- **Target Variable (`TOTEXP23`):** Total annual personal healthcare expenditure in USD across all payers.
- **Important Domain Distinction:** As noted in Section 8.2.8 of the guidelines, MEPS measures realized annual healthcare expenditures across all payment sources rather than quoted commercial insurance premiums. Accordingly, predictions represent **educational statistical expenditure estimates** rather than insurance quotations.
- **Cohort Construction:** Starting from raw respondents (`AGE23X >= 18`, excluding minors whose adult diagnosis/smoking items are inapplicable, and `PERWT23F > 0`, excluding partial-year/zero-weight records), yielding **14,768 adults** and **45 pre-prediction attributes**.
"""
            ),
            code(
                """
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent))

import pandas as pd
import numpy as np
from IPython.display import Image, display
from src.config import COHORT_AUDIT_PATH, FIGURES_DIR, REPORTS_DIR, TARGET_COL
from src.data_prep import load_curated_dataset
from src.eda import compute_eda_features

df = load_curated_dataset()
audit = json.loads(COHORT_AUDIT_PATH.read_text(encoding="utf-8"))
eda_summary = json.loads((REPORTS_DIR / "eda_summary.json").read_text(encoding="utf-8"))

print(f"Curated Adult Cohort Shape: {df.shape}")
print(f"Unique DUPERSIDs: {audit['unique_person_ids']:,} | Feature-space duplicates: {audit['exact_feature_duplicates']}")
print(f"BMI columns in HC-251 raw metadata: {audit['bmi_columns_present_in_h251']}")
print("\\nTarget Summary (TOTEXP23):")
display(pd.Series(audit["target_summary"]).to_frame("Value"))
"""
            ),
            code(
                """
print("Survey-Weighted vs Unweighted Target Summary:")
display(pd.DataFrame({
    "Unweighted Sample": [audit["target_summary"]["mean"], audit["target_summary"]["median"], audit["target_summary"]["zero_expenditure_pct"]],
    "Survey-Weighted (PERWT23F)": [audit["survey_weighted_target_summary"]["weighted_mean"], audit["survey_weighted_target_summary"]["weighted_median"], audit["survey_weighted_target_summary"]["weighted_zero_pct"]],
}, index=["Mean ($)", "Median ($)", "Zero-Spend (%)"]))

print("\\nPayer Shares of Total Cohort Expenditure (%):")
display(pd.Series(audit["payer_shares_of_total_expenditure"]).to_frame("Share (%)"))

print("\\nOutlier & Negative Income Audit:")
display(pd.Series(audit["outlier_and_income_audit"]).to_frame("Value"))
"""
            ),
            code(
                """
eda_df = compute_eda_features(df)
print("Expenditure Escalation by Chronic Condition Tier:")
display(eda_df.groupby("chronic_tier", observed=True)[TARGET_COL].agg(
    n="count",
    zero_pct=lambda s: round((s == 0).mean() * 100, 2),
    median="median",
    mean=lambda s: round(s.mean(), 2),
))

print("\\nExpenditure & Access Disparity by Coverage Regime:")
display(pd.DataFrame(eda_summary["coverage_summary"]).T)

print("\\nComplete 45-Feature Schema & Data Types (First 20 rows):")
schema_df = pd.read_csv(REPORTS_DIR / "feature_schema.csv")
display(schema_df.head(20))
"""
            ),
            code(
                """
print("Top Features by Spearman Rank Correlation with TOTEXP23:")
display(pd.Series(eda_summary["top_spearman_correlations_with_totexp"]).to_frame("Spearman rho"))

for fig_name in [
    "fig01_target_distribution.png",
    "fig02b_feature_distributions.png",
    "fig02_missingness_profile.png",
    "fig03_age_chronic_nonlinearity.png",
    "fig04_coverage_health_lifestyle.png",
    "fig05_spearman_correlation.png",
]:
    print(fig_name)
    display(Image(filename=str(FIGURES_DIR / fig_name), width=880))
"""
            ),
        ],
    )

    # Notebook 2: Preprocessing & Feature Engineering
    save_nb(
        "02_Preprocessing_and_Feature_Engineering.ipynb",
        [
            md(
                """
# 02. Data Preprocessing, Target Leakage Audit & Feature Engineering

**Course:** AIT511 — Machine Learning Course Project-II | **Team Size:** 3 Members

This notebook demonstrates:
1. **AHRQ Survey Reserve-Code Decoding:** Mapping `{-1, -7, -8, -15}` to `NaN` while preserving genuine negative business/farm income (`FAMINC23`, `POVLEV23`).
2. **Leakage Prevention Audit:** Confirming zero post-event utilization counts, payer-component sub-expenditures, survey IDs, or weights appear in `X`.
3. **Domain Feature Engineering (`MedicalFeatureEngineer`):** Building 14 derived features (`chronic_count`, `cardio_count`, `respiratory_count`, `limitation_count`, `any_chronic`, `multimorbid_flag`, `is_medicare_age`, `age_sq`, `log_faminc`, `missing_flag_count`, and clinical interactions `age_x_chronic`, `age_x_rthlth`, `chronic_x_limitation`, `rthlth_x_uninsured`) with strict `NaN` propagation so all imputation and scaling fits exclusively inside training CV folds.
4. **Feature Engineering & Feature Selection Ablations:** Quantifying 5-fold CV impact inside `X_train` only.
"""
            ),
            code(
                """
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent))

import numpy as np
import pandas as pd
from src.config import ID_COL, LEAKAGE_EXCLUDED_COLS, RAW_FEATURE_COLS, REPORTS_DIR, WEIGHT_COL
from src.data_prep import clean_reserve_codes, load_curated_dataset
from src.features import build_preprocessor
from src.modeling import make_stratified_split

df = load_curated_dataset()
assert not any(c in df.columns for c in LEAKAGE_EXCLUDED_COLS), "Leakage column found!"
assert ID_COL not in RAW_FEATURE_COLS and WEIGHT_COL not in RAW_FEATURE_COLS
print(f"Verified 0 leakage columns across {len(LEAKAGE_EXCLUDED_COLS)} audited post-event variables.")

# Verify reserve-code cleaning preserves negative income while masking {-1, -7, -8, -15}
sample = pd.DataFrame({c: [1.0, 2.0] for c in RAW_FEATURE_COLS})
sample["FAMINC23"] = [-230.0, -7.0]
sample["RTHLTH31"] = [-1.0, 3.0]
cleaned = clean_reserve_codes(sample)
print(f"Negative business income preserved: {cleaned.loc[0, 'FAMINC23']} | Reserve -7 masked: {np.isnan(cleaned.loc[1, 'FAMINC23'])} | -1 masked: {np.isnan(cleaned.loc[0, 'RTHLTH31'])}")
"""
            ),
            code(
                """
X_train, X_test, y_train, y_test = make_stratified_split(df)
print(f"Stratified 80/20 Split -> Train: {X_train.shape}, Test: {X_test.shape}")
print(f"Zero-spend rate -> Train: {(y_train == 0).mean():.4f} | Test: {(y_test == 0).mean():.4f}")

pre = build_preprocessor(use_engineered=True, scale_numeric=True)
X_tr_enc = pre.fit_transform(X_train)
X_te_enc = pre.transform(X_test)
print(f"Encoded Feature Matrix Shapes -> Train: {X_tr_enc.shape} | Test: {X_te_enc.shape}")
assert np.all(np.isfinite(X_tr_enc)) and np.all(np.isfinite(X_te_enc))
"""
            ),
            code(
                """
print("5-Fold Training CV Feature Engineering Ablation (Raw 45 vs +14 Engineered):")
display(pd.read_csv(REPORTS_DIR / "feature_ablation.csv"))

print("\\n5-Fold Training CV Feature Selection Ablation (All 79 vs Lasso L1 vs Mutual Info Top-40):")
display(pd.read_csv(REPORTS_DIR / "feature_selection_ablation.csv"))
"""
            ),
        ],
    )

    # Notebook 3: Model Experimentation & Unsupervised Analysis
    save_nb(
        "03_Model_Experimentation_and_Unsupervised_Analysis.ipynb",
        [
            md(
                """
# 03. Model Experimentation & Unsupervised Risk Archetypes

**Course:** AIT511 — Machine Learning Course Project-II | **Team Size:** 3 Members

This notebook summarizes our leak-free experimentation (all imputers, scalers, encoders, and unsupervised transformers fitted strictly inside training CV folds):
- **Linear & Regularised Regressors (Raw USD & Log1p):** OLS, Polynomial Degree-2 Interactions + Ridge, Ridge (L2), Lasso (L1), and Bayesian Ridge.
- **Tree & Boosting Ensembles (Log1p):** Decision Tree, Bagging, Random Forest, `LightGBM`, `XGBoost`, and `CatBoost`.
- **Unsupervised Learning (Training Split Only):** PCA, TruncatedSVD, K-Means (`k=2..8`), Gaussian Mixture Models (`k=2..8`), leak-free supporting-feature ablation, and archetype error audit.
"""
            ),
            code(
                """
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent))

import pandas as pd
from IPython.display import Image, display
from src.config import FIGURES_DIR, REPORTS_DIR

results_df = pd.read_csv(REPORTS_DIR / "experiment_results.csv")
meta = json.loads((REPORTS_DIR / "model_metadata.json").read_text(encoding="utf-8"))
clusters_df = pd.read_csv(REPORTS_DIR / "cluster_profiles.csv")

print(f"Consolidated Model Comparison Table ({len(results_df)} Tuned Configurations):")
cols = [
    "Model", "Target Space", "Best Hyperparameters", "CV Metric", "CV Score",
    "Test R2 (Log)", "Test RMSE (Log)", "Test R2 ($)", "Test RMSE ($)",
    "Test MAE ($)", "Test MedAE ($)", "Test Spearman rho", "Top-10% Capture (%)", "Notes"
]
display(results_df[cols])
"""
            ),
            code(
                """
print("Unsupervised Risk Archetype Clinical Profiles (k=4, Training Cohort):")
display(clusters_df)

print("\\nLeak-Free Supporting-Task Ablation (Fold-Fitted PCA + GMM Posteriors):")
display(pd.DataFrame(meta["unsupervised_summary"]["cluster_supervised_ablation"]))

print("\\nHoldout Test Performance Stratified by Unsupervised Archetype:")
display(pd.read_csv(REPORTS_DIR / "archetype_test_audit.csv"))

for fig_name in ["fig06_pca_clustering_selection.png", "fig07_risk_archetypes.png", "fig08_model_comparison.png"]:
    display(Image(filename=str(FIGURES_DIR / fig_name), width=900))
"""
            ),
        ],
    )

    # Notebook 4: Evaluation Diagnostics & Final Model Selection
    save_nb(
        "04_Evaluation_Diagnostics_and_Final_Selection.ipynb",
        [
            md(
                """
# 04. Model Evaluation, Residual Diagnostics & Final Model Selection

**Course:** AIT511 — Machine Learning Course Project-II | **Team Size:** 3 Members

Here we examine the untouched 20% holdout test set (`n = 2,954`) across:
- **Final Dual-Scale Selection (strictly from 5-fold CV evidence):** Primary Typical-Cost & Risk-Ranking Model (`CatBoost Regressor (Log1p)`) + Complementary Expected-Mean Benchmark (`Ridge Regression (Raw $)`).
- **Dual-Scale Calibration by Predicted Risk Decile:** Observed Median vs Typical Predicted Cost; Observed Mean vs Raw-Benchmark Expected Mean Cost.
- **Residual Diagnostics (Log-Scale & Raw-USD)** and Q-Q plot.
- **Global Feature Importance** (Permutation Importance + Standardized Ridge Effects) & **Non-Linear Interactions**.
- **Subgroup Fairness & Care-Access Disparity Audit** across Sex, Age Bracket, Race/Ethnicity, and Insurance Coverage Regime.
"""
            ),
            code(
                """
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent))

import pandas as pd
from IPython.display import Image, display
from src.config import FIGURES_DIR, REPORTS_DIR

meta = json.loads((REPORTS_DIR / "model_metadata.json").read_text(encoding="utf-8"))
print(f"Final Selected Primary Log-Scale Model  : {meta['best_log_model']}")
print(f"Best Raw-USD Expected-Mean Benchmark    : {meta['best_raw_model']}")

print("\\nCalibration Across Predicted Risk Deciles (Holdout Test):")
display(pd.read_csv(REPORTS_DIR / "calibration_by_decile.csv"))

print("\\nTop 15 Predictors by Holdout Permutation Importance:")
display(pd.read_csv(REPORTS_DIR / "permutation_importance.csv").head(15))
"""
            ),
            code(
                """
print("Holdout Subgroup Fairness & Care-Access Audit:")
display(pd.read_csv(REPORTS_DIR / "subgroup_audit.csv"))

for fig_name in ["fig09_residuals_and_calibration.png", "fig10_feature_importance_and_coefs.png", "fig11_nonlinear_interactions.png"]:
    display(Image(filename=str(FIGURES_DIR / fig_name), width=900))
"""
            ),
        ],
    )


if __name__ == "__main__":
    build_all_notebooks()
    print("Generated 4 notebooks in", NOTEBOOKS_DIR)
