# Personal Medical Cost & Risk Estimation (AHRQ MEPS 2023)

**Course:** AIT511 — Machine Learning Course Project-II (15 Marks)  
**Team Name:** PredictX (`Team Size: 3 Members`)  
**Problem Statement (4.8):** Personal Medical Insurance Cost Estimation  
**GitHub Repository:** https://github.com/ISHJOT15/Personal-Medical-Insurance-Cost-Estimation_ML_Project  
**Final Report PDF:** `reports/PredictX_4.8.pdf`  
**Primary Dataset:** Agency for Healthcare Research and Quality (AHRQ) — Medical Expenditure Panel Survey (MEPS), Household Component **HC-251 (2023 Full-Year Consolidated Data File)**

> **Educational Prediction Notice (Not an Insurance Quotation):**  
> Predictions produced by this project and its Streamlit application are **educational statistical estimates** of annual personal healthcare expenditure (`TOTEXP23`), **not** commercial insurance premium quotes, underwriting offers, or clinical advice.

---

## 1. Project Highlights & Dataset Rationale

Rather than relying on the widely mirrored 1,338-row simulated Kaggle `insurance.csv` file (which has 6 inputs and zero missing values), this project uses authoritative U.S. federal survey microdata from **AHRQ MEPS HC-251 (2023)**, directly listed in Section 8.2.8 of the project guidelines:

- **Source & Provenance:** [AHRQ MEPS HC-251 Detail Page](https://meps.ahrq.gov/mepsweb/data_stats/download_data_files_detail.jsp?cboPufNumber=HC-251) | Direct Archive: `https://meps.ahrq.gov/mepsweb/data_files/pufs/h251/h251dta.zip` (Accessed `2026-12-08`)
- **Cohort Curation Cascade (`18,919` → `14,768` Full-Year Adults):**
  - Raw PUF (`h251.dta`): `18,919` respondents × `1,374` variables
  - Exclude minors (`AGE23X < 18`, where adult chronic & smoking variables are coded `-1 Inapplicable`): `-3,796` → `15,123` adults
  - Exclude partial-year / non-key zero-weight records (`PERWT23F == 0`, whose median annual spend is `$90` with `45.35%` zeros): `-355` → **`14,768` full-year adults** (`100%` unique `DUPERSID`s)
- **Survey-Weight Robustness (`PERWT23F`):** Unweighted sample mean is `$9,763.73` (median `$2,547`, `12.81%` zero-spend); survey-weighted U.S. population benchmarks are `$8,578.53` mean, `$2,066.77` median, and `14.36%` zero-spend.
- **Target Variable (`TOTEXP23`):** Total annual personal healthcare expenditure (USD) across all payers (`Private Insurance: 36.22%`, `Medicare: 35.21%`, `Out-of-Pocket: 11.88%`, `Medicaid: 10.59%`).
  - Severe zero-inflation, heavy right skew, & outlier concentration: **`12.81%` exact zeros (`$0`)**, Median **`$2,547`**, Mean **`$9,763.73`** (`Std = $23,380.32`), 99th Percentile **`$106,586`**, Max **`$574,675`**, Skewness **`7.555`**, Kurtosis **`98.101`**. Top `1.14%` (`>= $100k`, `n = 168`) generate `19.37%` of total dollars.
- **Strict Zero-Leakage Feature Space (`45` Pre-Prediction Inputs → `79` Encoded Features):**
  - Retains only baseline demographics, socioeconomic status, insurance coverage regime, early-year self-rated physical/mental health (`RTHLTH31`, `MNHLTH31`), lifestyle (`OFTSMK53`, `PHYEXE53`), functional/sensory limitations (12 flags), and diagnosed chronic conditions (13 flags).
  - Explicitly excludes all 20 post-event service utilization counts (`OBTOTV23`, `ERTOT23`, `IPDIS23`, `RXTOT23`, `DVTOT23`, `HHTOTD23`), payer sub-expenditures (`TOTPRV23`, `TOTSLF23`, `TOTMCR23`, `TOTMCD23`), and end-of-year care-seeking SAQ items (`ADILCR42`, `ADRTCR42`, `ADHECR42`, `ADSPCL42`), plus `DUPERSID` and `PERWT23F`.
  - Decodes AHRQ special reserve codes (`-1`, `-7`, `-8`, `-15`) to `NaN` while preserving genuine negative net business/farm income (`FAMINC23` down to `-$230`).
  - Verified directly from `h251.dta` metadata that adult BMI columns are omitted from HC-251 (2023).

---

## 2. Repository Structure

```text
├── app.py                          # Five-tab interactive Streamlit web application
├── .streamlit/config.toml          # Light theme & telemetry configuration
├── requirements.txt                # Python package dependencies
├── README.md                       # Project documentation & setup guide
├── data/
│   ├── README.md                   # Dataset provenance, terms & download guide
│   ├── raw/                        # Local raw AHRQ archive & h251.dta (git-ignored)
│   └── processed/                  # Curated adult CSV (meps_2023_adults.csv) & cohort_audit.json
├── src/
│   ├── config.py                   # Paths, schemas, domain/type mappers & leakage lists
│   ├── data_prep.py                # Download, cohort filtering, reserve-code decoding & audit
│   ├── features.py                 # MedicalFeatureEngineer (+14), ColumnTransformer & UnsupervisedFeatureAugmenter
│   ├── eda.py                      # High-DPI EDA visualisations & summary JSON
│   └── modeling.py                 # Leak-free 5-fold CV tuning (15 models), ablations & diagnostics
├── scripts/
│   ├── fetch_data.py               # Reproducible data download & curation CLI
│   ├── run_experiments.py          # Runs EDA, ablations, 15-model tuning, clustering & artifact export
│   ├── build_notebooks.py          # Generates rich Jupyter notebooks
│   └── build_report.py             # Dynamically compiles final PDF report from verified outputs
├── notebooks/
│   ├── 01_EDA_and_Problem_Formulation.ipynb
│   ├── 02_Preprocessing_and_Feature_Engineering.ipynb
│   ├── 03_Model_Experimentation_and_Unsupervised_Analysis.ipynb
│   └── 04_Evaluation_Diagnostics_and_Final_Selection.ipynb
├── artifacts/                      # Saved joblib pipelines & unsupervised bundle
├── reports/
│   ├── figures/                    # 300-DPI EDA, clustering, diagnostic & Streamlit figures
│   ├── feature_schema.csv          # Complete 45-predictor taxonomy, types & bounds
│   ├── experiment_results.csv      # Consolidated 15-model CV + holdout test results
│   ├── feature_ablation.csv        # 5-fold CV feature engineering ablation
│   ├── feature_selection_ablation.csv  # 5-fold CV feature selection ablation
│   ├── calibration_by_decile.csv   # Predicted risk decile calibration table
│   ├── archetype_test_audit.csv    # Holdout supervised performance across unsupervised archetypes
│   ├── subgroup_audit.csv          # Error & access-disparity audit across demographic subgroups
│   └── PredictX_4.8.pdf          # Final project report in PDF format (<TEAM_NAME>_<PROBLEM_STATEMENT_NUMBER>.pdf)
└── tests/
    └── test_pipeline.py            # Automated leakage, preprocessing, artifact & report tests
```

---

## 3. Setup & Execution Instructions

### 3.1 Environment Setup
```bash
python3 -m venv .venv

# macOS / Linux:
source .venv/bin/activate
# macOS Apple Silicon (for XGBoost/LightGBM OpenMP runtime):
# brew install libomp

# Windows PowerShell:
# .venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

### 3.2 Data Acquisition & Curation
Downloads `h251dta.zip` directly from AHRQ MEPS (without redistributing raw archives in source control), filters to the `14,768` adult cohort, decodes reserve codes, audits BMI/weights/duplicates/outliers, and writes `data/processed/meps_2023_adults.csv`:
```bash
python scripts/fetch_data.py
```

### 3.3 Reproduce Full Experimentation & Model Training
Runs EDA plotting, 5-fold CV feature engineering & feature selection ablations, PCA/SVD/K-Means/GMM discovery + leak-free fold-fitted supporting-task ablation, leak-free per-fold 5-fold CV tuning across **15 supervised models** (`n = 11,814` train), single-pass evaluation on the untouched 20% holdout test split (`n = 2,954`), and exports `artifacts/*.joblib`:
```bash
python scripts/run_experiments.py
```

### 3.4 Launch the Interactive Streamlit Application
```bash
streamlit run app.py
```
Then open `http://localhost:8501` in your browser. Features across the 5 tabs:
1. **Cost Estimator:** Synchronized sidebar patient controls + 4 clinical presets + batch CSV scoring, Typical Annual Cost (`CatBoost Log1p`), Expected Cost Mean (`Ridge Raw-$`), Holdout Risk Decile (`D1–D10`), Unsupervised Risk Archetype (`K-Means` + `GMM` posteriors), cross-model comparison table, MEPS percentile bar context, and local sensitivity attribution.
2. **Benchmark:** Filterable 15-model comparison table (with MAE, RMSE, R², MedAE, Spearman ρ, Top-10% Capture), Feature Engineering & Feature Selection ablations, 4-panel residual & calibration diagnostics (`Log` + `Raw`), and 10-decile calibration.
3. **EDA & Importance:** Target skewness & catastrophic tail concentration, feature distributions, missingness profile, non-linear interactions, Spearman heatmap, and global permutation/Ridge importance.
4. **Risk Archetypes:** PCA/SVD scree curve, Silhouette/BIC selection, 2D PCA projection, cluster profiles, leak-free CV ablation, and holdout archetype error audit.
5. **Methodology & Audit:** Cohort funnel, survey-weight robustness (`PERWT23F`), zero-leakage audit, filterable 45-feature schema, subgroup fairness audit, and limitations.

### 3.5 Execute Notebooks, Rebuild Report & Run Automated Tests
```bash
python scripts/build_notebooks.py
jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
python scripts/build_report.py
pytest -v
```

---

## 4. Summary of Key Findings

- **Leak-Free Feature Engineering & Selection (5-Fold CV):** Adding 14 clinical & interaction features lifts CV `R²_log` consistently across both linear (`Ridge`) and gradient boosting (`LightGBM`) models. Retaining all 79 encoded features outperforms aggressive pruning (`Mutual Info Top-40`), confirming distributed signal across comorbidities (`Lasso` retains `71/79`).
- **Dual-Scale Model Comparison:**
  - **Primary Typical-Cost & Risk-Ranking Model (`CatBoost Regressor (Log1p)`):** Achieves the highest 5-fold CV `R²_log = 0.4201`, strong holdout generalization (`Test R²_log = 0.4063`, `Test RMSE_log = 2.4229`, `MedAE = $1,778`, `MAE = $7,765`, `Spearman ρ = 0.6438`), closely followed by `LightGBM` (`Test R²_log = 0.4081`, `Spearman ρ = 0.6441`) and `XGBoost` (`Test R²_log = 0.4055`).
  - **Complementary Expected-Cost Model (`Ridge Regression (Raw $)`):** Achieves the highest raw-dollar 5-fold CV `R²_$ = 0.1483` (`Test R²_$ = 0.1570`, `Test RMSE_$ = $21,339`), calibrating population expected mean at **`$9,735`** (vs true `$9,630`).
- **Unsupervised Risk Archetypes (`k = 4`):** PCA (`23` PCs for 80% variance) + K-Means (`Silhouette = 0.2778` at `k = 4`) separates four escalating risk tiers whose mean costs rise monotonically from **`$1,191`** (`52.3%` zero-spend) → **`$5,416`** → **`$13,329`** → **`$26,424`** without label supervision.
- **Access-Barrier Caveat:** Uninsured adults exhibit `51.43%` zero-spend (`median = $0`, `mean = $1,227`) due to deferred healthcare access rather than better health.
