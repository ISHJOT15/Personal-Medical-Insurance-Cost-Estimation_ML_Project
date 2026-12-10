"""Interactive Streamlit application for AIT511 Project-II: Personal Medical Cost & Risk Estimation."""

from __future__ import annotations

import json
from typing import Any, Dict, Tuple

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from src.config import (
    ARTIFACTS_DIR,
    CHRONIC_BINARY_COLS,
    COHORT_AUDIT_PATH,
    FEATURE_DISPLAY_NAMES,
    FIGURES_DIR,
    LIMITATION_BINARY_COLS,
    RAW_FEATURE_COLS,
    REPORTS_DIR,
    VALUE_LABELS,
)

st.set_page_config(
    page_title="Personal Medical Cost & Risk Estimator | AIT511 Project-II",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .disclaimer-box {
        padding: 0.65rem 0.95rem;
        border-radius: 0.5rem;
        border-left: 5px solid #d95f02;
        background-color: rgba(217, 95, 2, 0.10);
        margin-bottom: 0.75rem;
        font-size: 0.88rem;
    }
    [data-testid="stMetric"] {
        background-color: rgba(46, 117, 182, 0.08);
        border: 1px solid rgba(46, 117, 182, 0.25);
        padding: 0.50rem 0.65rem;
        border-radius: 0.5rem;
    }
    [data-testid="stMetricValue"] {
        font-size: 1.32rem !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_models() -> Dict[str, Any]:
    return {
        "best_log": joblib.load(ARTIFACTS_DIR / "best_log_pipeline.joblib"),
        "best_actuarial": joblib.load(ARTIFACTS_DIR / "best_actuarial_pipeline.joblib"),
        "ols_log": joblib.load(ARTIFACTS_DIR / "baseline_ols_log_pipeline.joblib"),
        "comparisons": joblib.load(ARTIFACTS_DIR / "comparison_pipelines.joblib"),
        "unsup": joblib.load(ARTIFACTS_DIR / "unsupervised_risk_bundle.joblib"),
    }


@st.cache_data
def load_reports() -> Dict[str, Any]:
    return {
        "audit": json.loads(COHORT_AUDIT_PATH.read_text(encoding="utf-8")),
        "metadata": json.loads((REPORTS_DIR / "model_metadata.json").read_text(encoding="utf-8")),
        "eda": json.loads((REPORTS_DIR / "eda_summary.json").read_text(encoding="utf-8")),
        "results": pd.read_csv(REPORTS_DIR / "experiment_results.csv"),
        "ablation": pd.read_csv(REPORTS_DIR / "feature_ablation.csv"),
        "fs_ablation": pd.read_csv(REPORTS_DIR / "feature_selection_ablation.csv"),
        "calibration": pd.read_csv(REPORTS_DIR / "calibration_by_decile.csv"),
        "subgroup": pd.read_csv(REPORTS_DIR / "subgroup_audit.csv"),
        "archetype_audit": pd.read_csv(REPORTS_DIR / "archetype_test_audit.csv"),
        "perm_imp": pd.read_csv(REPORTS_DIR / "permutation_importance.csv"),
        "ridge_coef": pd.read_csv(REPORTS_DIR / "ridge_coefficients.csv"),
        "clusters": pd.read_csv(REPORTS_DIR / "cluster_profiles.csv"),
        "schema": pd.read_csv(REPORTS_DIR / "feature_schema.csv"),
    }


def get_presets(reference: Dict[str, float]) -> Dict[str, Dict[str, float]]:
    base = {c: float(reference[c]) for c in RAW_FEATURE_COLS}
    for c in CHRONIC_BINARY_COLS + LIMITATION_BINARY_COLS:
        base[c] = 0.0

    healthy_young = dict(base)
    healthy_young.update(
        {
            "AGE23X": 27.0,
            "SEX": 2.0,
            "MARRY23X": 5.0,
            "HIDEG": 4.0,
            "FAMSZEYR": 1.0,
            "FAMINC23": 68000.0,
            "POVLEV23": 440.0,
            "POVCAT23": 5.0,
            "EMPST31": 1.0,
            "INSCOV23": 1.0,
            "PRVEV23": 1.0,
            "MCREV23": 0.0,
            "MCDEV23": 0.0,
            "UNINS23": 0.0,
            "OFTSMK53": 3.0,
            "PHYEXE53": 1.0,
            "RTHLTH31": 1.0,
            "MNHLTH31": 1.0,
        }
    )

    working_chronic = dict(base)
    working_chronic.update(
        {
            "AGE23X": 49.0,
            "SEX": 1.0,
            "MARRY23X": 1.0,
            "HIDEG": 3.0,
            "FAMSZEYR": 3.0,
            "FAMINC23": 75000.0,
            "POVLEV23": 300.0,
            "POVCAT23": 4.0,
            "EMPST31": 1.0,
            "INSCOV23": 1.0,
            "PRVEV23": 1.0,
            "MCREV23": 0.0,
            "MCDEV23": 0.0,
            "UNINS23": 0.0,
            "OFTSMK53": 1.0,
            "PHYEXE53": 0.0,
            "RTHLTH31": 3.0,
            "MNHLTH31": 2.0,
            "HIBPDX": 1.0,
            "DIABDX_M18": 1.0,
            "CHOLDX": 1.0,
        }
    )

    senior_complex = dict(base)
    senior_complex.update(
        {
            "AGE23X": 73.0,
            "SEX": 2.0,
            "MARRY23X": 2.0,
            "HIDEG": 3.0,
            "FAMSZEYR": 1.0,
            "FAMINC23": 36000.0,
            "POVLEV23": 240.0,
            "POVCAT23": 4.0,
            "EMPST31": 4.0,
            "INSCOV23": 2.0,
            "PRVEV23": 0.0,
            "MCREV23": 1.0,
            "MCDEV23": 0.0,
            "UNINS23": 0.0,
            "OFTSMK53": 3.0,
            "PHYEXE53": 0.0,
            "RTHLTH31": 4.0,
            "MNHLTH31": 3.0,
            "HIBPDX": 1.0,
            "CHOLDX": 1.0,
            "DIABDX_M18": 1.0,
            "CHDDX": 1.0,
            "ARTHDX": 1.0,
            "WLKLIM31": 1.0,
            "ACTLIM31": 1.0,
            "ANYLMI23": 1.0,
            "DFWLKC42": 1.0,
        }
    )

    uninsured_adult = dict(base)
    uninsured_adult.update(
        {
            "AGE23X": 38.0,
            "SEX": 1.0,
            "MARRY23X": 5.0,
            "HIDEG": 3.0,
            "FAMSZEYR": 2.0,
            "FAMINC23": 28000.0,
            "POVLEV23": 140.0,
            "POVCAT23": 3.0,
            "EMPST31": 1.0,
            "INSCOV23": 3.0,
            "PRVEV23": 0.0,
            "MCREV23": 0.0,
            "MCDEV23": 0.0,
            "UNINS23": 1.0,
            "OFTSMK53": 2.0,
            "PHYEXE53": 0.0,
            "RTHLTH31": 3.0,
            "MNHLTH31": 3.0,
            "HIBPDX": 1.0,
        }
    )

    return {
        "Healthy Young Adult (27)": healthy_young,
        "Working-Age Metabolic Risk (49)": working_chronic,
        "Complex Multimorbid Senior (73)": senior_complex,
        "Uninsured Adult with Hypertension (38)": uninsured_adult,
    }


def _sync_session_state_from_preset(preset_dict: Dict[str, float]) -> None:
    """Synchronize all sidebar widget keys cleanly whenever a preset is loaded or reset."""
    st.session_state["w_age"] = int(preset_dict["AGE23X"])
    st.session_state["w_sex"] = VALUE_LABELS["SEX"][int(preset_dict["SEX"])]
    st.session_state["w_region"] = VALUE_LABELS["REGION23"][int(preset_dict["REGION23"])]
    st.session_state["w_race"] = VALUE_LABELS["RACETHX"][int(preset_dict["RACETHX"])]
    st.session_state["w_marry"] = VALUE_LABELS["MARRY23X"][int(preset_dict["MARRY23X"])]
    st.session_state["w_hideg"] = VALUE_LABELS["HIDEG"][int(preset_dict["HIDEG"])]
    st.session_state["w_famsz"] = int(preset_dict["FAMSZEYR"])
    st.session_state["w_faminc"] = int(max(-5000, preset_dict["FAMINC23"]))
    st.session_state["w_povlev"] = int(min(1000, max(0, preset_dict["POVLEV23"])))
    st.session_state["w_empst"] = VALUE_LABELS["EMPST31"][int(preset_dict["EMPST31"])]
    st.session_state["w_inscov"] = VALUE_LABELS["INSCOV23"][int(preset_dict["INSCOV23"])]
    st.session_state["w_medicare"] = preset_dict["MCREV23"] == 1.0
    st.session_state["w_medicaid"] = preset_dict["MCDEV23"] == 1.0
    st.session_state["w_rthlth"] = VALUE_LABELS["RTHLTH31"][int(preset_dict["RTHLTH31"])]
    st.session_state["w_mnhlth"] = VALUE_LABELS["MNHLTH31"][int(preset_dict["MNHLTH31"])]
    st.session_state["w_smoke"] = VALUE_LABELS["OFTSMK53"][int(preset_dict["OFTSMK53"])]
    st.session_state["w_exercise"] = preset_dict["PHYEXE53"] == 1.0
    st.session_state["w_chronic"] = [c for c in CHRONIC_BINARY_COLS if preset_dict[c] == 1.0]
    st.session_state["w_lim"] = [c for c in LIMITATION_BINARY_COLS if preset_dict[c] == 1.0]


def render_input_sidebar(presets: Dict[str, Dict[str, float]]) -> Tuple[Dict[str, float], str]:
    st.sidebar.header("Patient Profile Controls")
    preset_names = list(presets.keys())
    if "w_preset" not in st.session_state:
        st.session_state["w_preset"] = preset_names[1]
        _sync_session_state_from_preset(presets[preset_names[1]])

    def _on_preset_change() -> None:
        _sync_session_state_from_preset(presets[st.session_state["w_preset"]])

    preset_choice = st.sidebar.selectbox(
        "Load Sample Patient Preset",
        preset_names,
        key="w_preset",
        on_change=_on_preset_change,
    )
    if st.sidebar.button("Reset Controls to Selected Preset", width="stretch"):
        _sync_session_state_from_preset(presets[preset_choice])

    p = dict(presets[preset_choice])

    with st.sidebar.expander("1. Demographics & Household", expanded=True):
        p["AGE23X"] = float(st.slider("Age (years)", 18, 85, key="w_age"))
        sex_label = st.radio("Sex", list(VALUE_LABELS["SEX"].values()), horizontal=True, key="w_sex")
        p["SEX"] = float([k for k, v in VALUE_LABELS["SEX"].items() if v == sex_label][0])

        reg_choice = st.selectbox("US Census Region", list(VALUE_LABELS["REGION23"].values()), key="w_region")
        p["REGION23"] = float([k for k, v in VALUE_LABELS["REGION23"].items() if v == reg_choice][0])

        race_choice = st.selectbox("Race / Ethnicity", list(VALUE_LABELS["RACETHX"].values()), key="w_race")
        p["RACETHX"] = float([k for k, v in VALUE_LABELS["RACETHX"].items() if v == race_choice][0])

        mar_choice = st.selectbox("Marital Status", list(VALUE_LABELS["MARRY23X"].values()), key="w_marry")
        p["MARRY23X"] = float([k for k, v in VALUE_LABELS["MARRY23X"].items() if v == mar_choice][0])

        edu_choice = st.selectbox("Highest Education", list(VALUE_LABELS["HIDEG"].values()), key="w_hideg")
        p["HIDEG"] = float([k for k, v in VALUE_LABELS["HIDEG"].items() if v == edu_choice][0])
        p["FAMSZEYR"] = float(st.slider("Family Size", 1, 10, key="w_famsz"))

    with st.sidebar.expander("2. Income & Insurance Coverage", expanded=True):
        p["FAMINC23"] = float(st.number_input("Family Income (USD)", min_value=-5000, max_value=500000, step=2500, key="w_faminc"))
        p["POVLEV23"] = float(st.slider("Income (% of Federal Poverty Line)", 0, 1000, key="w_povlev"))
        if p["POVLEV23"] < 100:
            p["POVCAT23"] = 1.0
        elif p["POVLEV23"] < 125:
            p["POVCAT23"] = 2.0
        elif p["POVLEV23"] < 200:
            p["POVCAT23"] = 3.0
        elif p["POVLEV23"] < 400:
            p["POVCAT23"] = 4.0
        else:
            p["POVCAT23"] = 5.0
        st.caption(f"Mapped Poverty Tier: **{VALUE_LABELS['POVCAT23'][int(p['POVCAT23'])]}**")

        emp_choice = st.selectbox("Employment Status", list(VALUE_LABELS["EMPST31"].values()), key="w_empst")
        p["EMPST31"] = float([k for k, v in VALUE_LABELS["EMPST31"].items() if v == emp_choice][0])

        cov_choice = st.selectbox("Insurance Coverage Regime", list(VALUE_LABELS["INSCOV23"].values()), key="w_inscov")
        cov_code = [k for k, v in VALUE_LABELS["INSCOV23"].items() if v == cov_choice][0]
        p["INSCOV23"] = float(cov_code)
        p["PRVEV23"] = 1.0 if cov_code == 1 else 0.0
        p["UNINS23"] = 1.0 if cov_code == 3 else 0.0
        if cov_code == 3:
            p["MCREV23"] = 0.0
            p["MCDEV23"] = 0.0
            st.caption("Uninsured all year: Medicare & Medicaid flags automatically set to 0.")
        else:
            p["MCREV23"] = 1.0 if st.checkbox("Covered by Medicare", key="w_medicare") else 0.0
            p["MCDEV23"] = 1.0 if st.checkbox("Covered by Medicaid", key="w_medicaid") else 0.0
            if cov_code == 2 and p["MCREV23"] == 0.0 and p["MCDEV23"] == 0.0:
                st.warning("Public Insurance Only selected without Medicare/Medicaid checked — please select at least one public source.")

    with st.sidebar.expander("3. Lifestyle & Perceived Health", expanded=True):
        rth_choice = st.selectbox("Perceived Physical Health", list(VALUE_LABELS["RTHLTH31"].values()), key="w_rthlth")
        p["RTHLTH31"] = float([k for k, v in VALUE_LABELS["RTHLTH31"].items() if v == rth_choice][0])

        mn_choice = st.selectbox("Perceived Mental Health", list(VALUE_LABELS["MNHLTH31"].values()), key="w_mnhlth")
        p["MNHLTH31"] = float([k for k, v in VALUE_LABELS["MNHLTH31"].items() if v == mn_choice][0])

        smk_choice = st.selectbox("Smoking Frequency", list(VALUE_LABELS["OFTSMK53"].values()), key="w_smoke")
        p["OFTSMK53"] = float([k for k, v in VALUE_LABELS["OFTSMK53"].items() if v == smk_choice][0])
        p["PHYEXE53"] = 1.0 if st.checkbox("Regular Exercise (5x/week)", key="w_exercise") else 0.0

    with st.sidebar.expander("4. Diagnosed Chronic Conditions", expanded=False):
        selected_chronic = st.multiselect(
            "Select Diagnosed Conditions",
            options=CHRONIC_BINARY_COLS,
            format_func=lambda c: FEATURE_DISPLAY_NAMES.get(c, c),
            key="w_chronic",
        )
        for c in CHRONIC_BINARY_COLS:
            p[c] = 1.0 if c in selected_chronic else 0.0

    with st.sidebar.expander("5. Functional & Sensory Limitations", expanded=False):
        selected_lim = st.multiselect(
            "Select Active Limitations",
            options=LIMITATION_BINARY_COLS,
            format_func=lambda c: FEATURE_DISPLAY_NAMES.get(c, c),
            key="w_lim",
        )
        for c in LIMITATION_BINARY_COLS:
            p[c] = 1.0 if c in selected_lim else 0.0

    return p, preset_choice


def assign_risk_decile(log_pred: float, cutoffs: list[float]) -> str:
    """Map predicted log(1 + cost) into holdout calibration decile D1..D10."""
    for idx in range(1, 11):
        if log_pred <= cutoffs[idx]:
            return f"D{idx}"
    return "D10"


def predict_profile(profile: Dict[str, float], models: Dict[str, Any], meta: Dict[str, Any]) -> Dict[str, Any]:
    row_df = pd.DataFrame([profile])[RAW_FEATURE_COLS]
    typical_cost = float(models["best_log"].predict(row_df)[0])
    typical_log = float(np.log1p(typical_cost))
    actuarial_cost = float(models["best_actuarial"].predict(row_df)[0])
    ols_cost = float(models["ols_log"].predict(row_df)[0])

    # Multi-model comparison predictions for this profile
    model_compare = [
        {"Model": f"{meta['best_log_model']} (Primary Typical)", "Scale": "Log1p -> Median ($)", "Predicted Cost ($)": round(typical_cost, 0)},
        {"Model": f"{meta['best_raw_model']} (Expected Mean)", "Scale": "Raw USD -> Mean ($)", "Predicted Cost ($)": round(actuarial_cost, 0)},
        {"Model": "OLS Linear Regression (Log1p Baseline)", "Scale": "Log1p -> Median ($)", "Predicted Cost ($)": round(ols_cost, 0)},
    ]
    for m_name, m_pipe in models["comparisons"].items():
        if m_name in {meta["best_log_model"], meta["best_raw_model"], "OLS Linear Regression (Log1p)"}:
            continue
        val = float(m_pipe.predict(row_df)[0])
        scale = "Raw USD -> Mean ($)" if "Raw" in m_name else "Log1p -> Median ($)"
        model_compare.append({"Model": m_name, "Scale": scale, "Predicted Cost ($)": round(val, 0)})

    unsup = models["unsup"]
    X_unsup = unsup["pre_unsup"].transform(row_df)
    pca_coords = unsup["pca"].transform(X_unsup)
    X_pca10 = pca_coords[:, :10]
    km_id = int(unsup["kmeans"].predict(X_pca10)[0])
    gmm_probs = unsup["gmm"].predict_proba(X_pca10)[0]
    cluster_name = unsup["cluster_name_map"].get(str(km_id), unsup["cluster_name_map"].get(km_id, f"Cluster {km_id}"))

    decile = assign_risk_decile(typical_log, meta["decile_log_cutoffs"])

    return {
        "typical_cost": typical_cost,
        "typical_log": typical_log,
        "risk_decile": decile,
        "actuarial_cost": actuarial_cost,
        "ols_typical_cost": ols_cost,
        "cluster_id": km_id,
        "cluster_name": cluster_name,
        "gmm_probs": gmm_probs,
        "model_compare_df": pd.DataFrame(model_compare),
    }


def compute_local_sensitivity(profile: Dict[str, float], base_typical: float, models: Dict[str, Any]) -> pd.DataFrame:
    """Measure marginal shift in predicted typical cost relative to healthy reference toggles."""
    scenarios = []

    if sum(profile[c] for c in CHRONIC_BINARY_COLS) > 0:
        p = dict(profile)
        for c in CHRONIC_BINARY_COLS:
            p[c] = 0.0
        val = float(models["best_log"].predict(pd.DataFrame([p])[RAW_FEATURE_COLS])[0])
        scenarios.append(("Diagnosed Chronic Conditions (vs 0)", base_typical - val))

    if sum(profile[c] for c in LIMITATION_BINARY_COLS) > 0:
        p = dict(profile)
        for c in LIMITATION_BINARY_COLS:
            p[c] = 0.0
        val = float(models["best_log"].predict(pd.DataFrame([p])[RAW_FEATURE_COLS])[0])
        scenarios.append(("Functional / Sensory Limitations (vs None)", base_typical - val))

    if profile["AGE23X"] > 30:
        p = dict(profile)
        p["AGE23X"] = 30.0
        p["MCREV23"] = 0.0
        val = float(models["best_log"].predict(pd.DataFrame([p])[RAW_FEATURE_COLS])[0])
        scenarios.append((f"Age Effect ({int(profile['AGE23X'])} vs 30 yrs)", base_typical - val))

    if profile["RTHLTH31"] > 1.0:
        p = dict(profile)
        p["RTHLTH31"] = 1.0
        val = float(models["best_log"].predict(pd.DataFrame([p])[RAW_FEATURE_COLS])[0])
        scenarios.append(("Perceived Health (Current vs Excellent)", base_typical - val))

    if profile["INSCOV23"] != 1.0:
        p = dict(profile)
        p["INSCOV23"] = 1.0
        p["PRVEV23"] = 1.0
        p["UNINS23"] = 0.0
        val = float(models["best_log"].predict(pd.DataFrame([p])[RAW_FEATURE_COLS])[0])
        scenarios.append(("Insurance Coverage (Current vs Private)", base_typical - val))

    if profile["OFTSMK53"] != 3.0:
        p = dict(profile)
        p["OFTSMK53"] = 3.0
        val = float(models["best_log"].predict(pd.DataFrame([p])[RAW_FEATURE_COLS])[0])
        scenarios.append(("Smoking Status (vs Non-Smoker)", base_typical - val))

    if not scenarios:
        scenarios.append(("Baseline Healthy Reference Profile", 0.0))

    df_sens = pd.DataFrame(scenarios, columns=["Factor", "Delta Typical Cost ($)"])
    return df_sens.sort_values("Delta Typical Cost ($)", key=abs, ascending=True)


def main() -> None:
    models = load_models()
    reports = load_reports()
    meta = reports["metadata"]
    audit = reports["audit"]
    results_df = reports["results"]

    st.title("Personal Medical Cost & Risk Estimation (MEPS 2023)")
    st.caption(
        f"AIT511 Machine Learning Course Project-II (Team Size: 3 Members) | Cohort: AHRQ MEPS HC-251 Adult Population (n = {audit['final_cohort_rows']:,}, "
        f"{meta['n_raw_features']} pre-prediction inputs → {meta['n_encoded_features']} encoded features)"
    )

    st.markdown(
        """
        <div class="disclaimer-box">
            <strong>Educational Prediction Disclaimer (Not an Insurance Quotation):</strong>
            This application provides <em>educational statistical estimates</em> of annual personal healthcare expenditure
            (<code>TOTEXP23</code>) trained on the U.S. AHRQ Medical Expenditure Panel Survey (HC-251, 2023).
            Realized healthcare expenditures are <strong>not</strong> commercial insurance premiums, underwriting quotes, or clinical medical advice.
        </div>
        """,
        unsafe_allow_html=True,
    )

    presets = get_presets(meta["reference_profile"])
    profile, _ = render_input_sidebar(presets)

    tab_est, tab_bench, tab_eda, tab_unsup, tab_method = st.tabs(
        [
            "1. Cost Estimator",
            "2. Benchmark",
            "3. EDA & Importance",
            "4. Risk Archetypes",
            "5. Methodology & Audit",
        ]
    )

    # --- TAB 1: Interactive Estimator ---
    with tab_est:
        pred = predict_profile(profile, models, meta)
        chronic_cnt = int(sum(profile[c] for c in CHRONIC_BINARY_COLS))
        lim_cnt = int(sum(profile[c] for c in LIMITATION_BINARY_COLS))
        decile_row = reports["calibration"][reports["calibration"]["risk_decile"] == pred["risk_decile"]].iloc[0]

        c1, c2, c3, c4 = st.columns(4)
        c1.metric(
            "Typical Cost (Median)",
            f"${pred['typical_cost']:,.0f}",
            delta=f"OLS Log1p: ${pred['ols_typical_cost']:,.0f}",
            delta_color="off",
            help=f"Point prediction from best Log1p model ({meta['best_log_model']}) retransformed via expm1.",
        )
        c2.metric(
            "Expected Cost (Mean)",
            f"${pred['actuarial_cost']:,.0f}",
            delta=f"Cohort Mean: ${audit['target_summary']['mean']:,.0f}",
            delta_color="off",
            help=f"Raw-USD linear expected mean from {meta['best_raw_model']}.",
        )
        c3.metric(
            "Holdout Risk Decile",
            f"{pred['risk_decile']} (of D1–D10)",
            delta=f"Obs. Zero: {decile_row['actual_zero_pct']:.1f}%",
            delta_color="off",
            help=f"Decile {pred['risk_decile']} Observed Median: ${decile_row['actual_median']:,.0f}, Observed Mean: ${decile_row['actual_mean']:,.0f}",
        )
        c4.metric(
            "Active Risk Burden",
            f"{chronic_cnt} Dx / {lim_cnt} Lim",
            delta=pred["cluster_name"].split(": ")[1].split(" / ")[0],
            delta_color="off",
            help=f"Diagnosed Chronic Conditions ({chronic_cnt}) & Limitations ({lim_cnt}); K-Means Cluster: {pred['cluster_name']}",
        )

        st.info(
            f"**Assigned Risk Profile:** `{pred['cluster_name']}`  |  **Holdout Calibration Tier `{pred['risk_decile']}`** "
            f"(Observed Cohort Zero-Spend: `{decile_row['actual_zero_pct']:.1f}%`, Observed Median: `${decile_row['actual_median']:,.0f}`, Observed Mean: `${decile_row['actual_mean']:,.0f}`).  \n"
            f"**Why do Typical Cost (`${pred['typical_cost']:,.0f}`) and Expected Mean (`${pred['actuarial_cost']:,.0f}`) differ?** "
            f"Healthcare spending is heavily right-skewed (skewness = {audit['target_summary']['skewness']}), so the log-scale typical estimate captures "
            f"what most similar individuals spend, while the raw-dollar expected mean incorporates low-probability catastrophic tail risk."
        )

        col_l, col_r = st.columns([1.1, 1.0])
        with col_l:
            st.subheader("Cohort Percentile Context (MEPS 2023 Adults)")
            q_train = meta["reference_quantiles_train"]
            benchmarks = [
                ("25th Pct", q_train["p25"], "MEPS Quantile"),
                ("Cohort Median", q_train["p50"], "MEPS Quantile"),
                ("Your Typical Est.", pred["typical_cost"], "Model Typical Estimate"),
                ("75th Pct", q_train["p75"], "MEPS Quantile"),
                ("Your Expected Mean", pred["actuarial_cost"], "Model Expected Mean"),
                ("90th Pct", q_train["p90"], "MEPS Quantile"),
            ]
            bdf = pd.DataFrame(benchmarks, columns=["Benchmark", "Annual USD", "Kind"]).sort_values("Annual USD", ascending=True)
            fig_bar = px.bar(
                bdf,
                x="Annual USD",
                y="Benchmark",
                color="Kind",
                orientation="h",
                text_auto="$.0f",
                category_orders={"Benchmark": list(bdf["Benchmark"])},
                color_discrete_map={
                    "MEPS Quantile": "#4c72b0",
                    "Model Typical Estimate": "#1b9e77",
                    "Model Expected Mean": "#d95f02",
                },
            )
            fig_bar.update_layout(
                height=360,
                margin=dict(l=10, r=45, t=20, b=75),
                legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="left", x=0, title=""),
                yaxis_title="",
                xaxis=dict(range=[0, max(bdf["Annual USD"]) * 1.18]),
            )
            st.plotly_chart(fig_bar, width="stretch")

        with col_r:
            st.subheader("What Drives This Estimate? (Local Sensitivity)")
            sens_df = compute_local_sensitivity(profile, pred["typical_cost"], models)
            fig_sens = px.bar(
                sens_df,
                x="Delta Typical Cost ($)",
                y="Factor",
                orientation="h",
                color=sens_df["Delta Typical Cost ($)"] >= 0,
                color_discrete_map={True: "#c0392b", False: "#1b9e77"},
            )
            fig_sens.update_layout(
                height=360,
                showlegend=False,
                margin=dict(l=10, r=25, t=20, b=45),
                xaxis_title="Dollar Shift vs Healthy ($)",
                yaxis_title="",
            )
            st.plotly_chart(fig_sens, width="stretch")

        c_m1, c_m2 = st.columns([1.25, 1.0])
        with c_m1:
            st.subheader("Cross-Model Predictions for Current Patient")
            st.dataframe(
                pred["model_compare_df"].sort_values("Predicted Cost ($)", ascending=False),
                hide_index=True,
                width="stretch",
                column_config={"Predicted Cost ($)": st.column_config.NumberColumn(format="$%,.0f")},
            )
        with c_m2:
            st.subheader("GMM Soft Archetype Probabilities")
            gmm_probs = pred["gmm_probs"]
            gmm_map = meta["unsupervised_summary"]["gmm_name_map"]
            prob_rows = [
                {
                    "GMM Risk Regime": gmm_map.get(str(i), gmm_map.get(i, f"Component {i}")),
                    "Posterior (%)": round(float(gmm_probs[i] * 100), 1),
                }
                for i in range(len(gmm_probs))
            ]
            st.dataframe(pd.DataFrame(prob_rows).sort_values("Posterior (%)", ascending=False), hide_index=True, width="stretch")

        with st.expander("Batch Scoring (Upload CSV of Patient Profiles)", expanded=False):
            st.caption("Upload a CSV containing the 45 raw MEPS pre-prediction columns to score multiple profiles simultaneously (for educational testing).")
            sample_template = pd.DataFrame([presets[k] for k in presets])[RAW_FEATURE_COLS]
            st.download_button(
                "Download Sample 4-Profile CSV Template",
                data=sample_template.to_csv(index=False),
                file_name="meps_sample_profiles.csv",
                mime="text/csv",
            )
            uploaded = st.file_uploader("Upload Patient CSV", type=["csv"])
            if uploaded is not None:
                batch_df = pd.read_csv(uploaded)
                missing_cols = [c for c in RAW_FEATURE_COLS if c not in batch_df.columns]
                if missing_cols:
                    st.error(f"Missing required columns: {missing_cols[:8]}...")
                else:
                    X_b = batch_df[RAW_FEATURE_COLS]
                    b_typ = models["best_log"].predict(X_b)
                    b_act = models["best_actuarial"].predict(X_b)
                    out_b = pd.DataFrame(
                        {
                            "AGE23X": X_b["AGE23X"],
                            "Typical Cost ($)": np.round(b_typ, 0),
                            "Expected Mean ($)": np.round(b_act, 0),
                        }
                    )
                    st.dataframe(out_b, width="stretch")

    # --- TAB 2: Model Benchmark & Diagnostics ---
    with tab_bench:
        st.subheader(f"Consolidated {meta['n_models']}-Model Comparison (Leak-Free 5-Fold CV + Untouched 20% Holdout Test)")
        st.caption(
            f"Final Primary Log-Scale Model: **{meta['best_log_model']}**  |  "
            f"Best Raw-USD Expected-Mean Model: **{meta['best_raw_model']}**"
        )
        family_filter = st.multiselect(
            "Filter Model Families",
            options=sorted(results_df["Family"].unique()),
            default=sorted(results_df["Family"].unique()),
        )
        filt_res = results_df[results_df["Family"].isin(family_filter)]
        display_cols = [
            "Model",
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
            "Top-10% Capture (%)",
        ]
        st.dataframe(filt_res[display_cols], hide_index=True, width="stretch")

        log_only = filt_res[filt_res["Target Space"] == "log(1 + USD)"].sort_values("Test R2 (Log)")
        if not log_only.empty:
            fig_m1 = px.bar(
                log_only,
                x="Test R2 (Log)",
                y="Model",
                orientation="h",
                color="Family",
                text="Test R2 (Log)",
                title="Log-Scale Explained Variance (Holdout Test R² on log(1 + TOTEXP23))",
            )
            fig_m1.update_traces(texttemplate="%{text:.4f}", textposition="outside")
            fig_m1.update_layout(
                height=450,
                yaxis_title="",
                margin=dict(l=10, r=55, t=45, b=105),
                legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="left", x=0, title=""),
                xaxis=dict(range=[0, log_only["Test R2 (Log)"].max() * 1.22]),
            )
            st.plotly_chart(fig_m1, width="stretch")

        rho_df = filt_res.sort_values("Test Spearman rho")
        fig_m2 = px.bar(
            rho_df,
            x="Test Spearman rho",
            y="Model",
            orientation="h",
            color="Target Space",
            text="Test Spearman rho",
            title="Risk-Ranking Accuracy Across Models (Holdout Test Spearman ρ)",
        )
        fig_m2.update_traces(texttemplate="%{text:.4f}", textposition="outside")
        fig_m2.update_layout(
            height=480,
            yaxis_title="",
            margin=dict(l=10, r=55, t=45, b=85),
            legend=dict(orientation="h", yanchor="top", y=-0.14, xanchor="left", x=0, title=""),
            xaxis=dict(range=[0.45, rho_df["Test Spearman rho"].max() * 1.10]),
        )
        st.plotly_chart(fig_m2, width="stretch")

        c_ab1, c_ab2 = st.columns(2)
        with c_ab1:
            st.subheader("Feature Engineering Ablation (5-Fold CV)")
            st.dataframe(reports["ablation"], hide_index=True, width="stretch")
        with c_ab2:
            st.subheader("Feature Selection Ablation (5-Fold CV)")
            st.dataframe(reports["fs_ablation"], hide_index=True, width="stretch")

        st.subheader("Holdout Residual Diagnostics (Log + Raw) & Predicted-Decile Calibration")
        st.image(str(FIGURES_DIR / "fig09_residuals_and_calibration.png"), width="stretch")
        st.dataframe(reports["calibration"], hide_index=True, width="stretch")

    # --- TAB 3: EDA & Non-Linear Interactions ---
    with tab_eda:
        st.subheader("Target Skewness, Tail Concentration, and Feature Distributions")
        st.image(str(FIGURES_DIR / "fig01_target_distribution.png"), width="stretch")
        st.image(str(FIGURES_DIR / "fig02b_feature_distributions.png"), width="stretch")
        c_e1, c_e2 = st.columns(2)
        with c_e1:
            st.image(str(FIGURES_DIR / "fig03_age_chronic_nonlinearity.png"), width="stretch")
        with c_e2:
            st.image(str(FIGURES_DIR / "fig11_nonlinear_interactions.png"), width="stretch")

        st.image(str(FIGURES_DIR / "fig04_coverage_health_lifestyle.png"), width="stretch")
        c_e3, c_e4 = st.columns([1.05, 1.0])
        with c_e3:
            st.subheader("AHRQ Reserve-Code Missingness Profile")
            st.image(str(FIGURES_DIR / "fig02_missingness_profile.png"), width="stretch")
        with c_e4:
            st.subheader("Spearman Rank Correlation Matrix")
            st.image(str(FIGURES_DIR / "fig05_spearman_correlation.png"), width="stretch")

        st.subheader("Global Predictor Importance & Standardized Effects")
        st.image(str(FIGURES_DIR / "fig10_feature_importance_and_coefs.png"), width="stretch")

    # --- TAB 4: Unsupervised Risk Archetypes ---
    with tab_unsup:
        unsup_meta = meta["unsupervised_summary"]
        st.subheader("Dimensionality Reduction & Patient Risk Segmentation (Training Split Only)")
        m1, m2, m3 = st.columns(3)
        m1.metric("Encoded Features", f"{unsup_meta['n_features_encoded']}")
        m2.metric("PCs for 80% / 90% Variance", f"{unsup_meta['pca_n_comp_80_pct']} / {unsup_meta['pca_n_comp_90_pct']}")
        m3.metric("Selected Archetypes (k)", f"{unsup_meta['selected_k']}")

        st.image(str(FIGURES_DIR / "fig06_pca_clustering_selection.png"), width="stretch")
        st.image(str(FIGURES_DIR / "fig07_risk_archetypes.png"), width="stretch")

        st.subheader("Training Cohort Unsupervised Archetype Profiles")
        st.dataframe(reports["clusters"], hide_index=True, width="stretch")

        c_u1, c_u2 = st.columns(2)
        with c_u1:
            st.subheader("Supporting-Task Ablation (Leak-Free Fold-Fitted PCA + GMM)")
            st.dataframe(pd.DataFrame(unsup_meta["cluster_supervised_ablation"]), hide_index=True, width="stretch")
        with c_u2:
            st.subheader("Holdout Test Supervised Performance Across Archetypes")
            st.dataframe(reports["archetype_audit"], hide_index=True, width="stretch")

    # --- TAB 5: Methodology, Leakage Audit & Limitations ---
    with tab_method:
        st.subheader("1. Cohort Construction, Survey Weights & Source Provenance")
        sw = audit["survey_weighted_target_summary"]
        oa = audit["outlier_and_income_audit"]
        zw = audit["zero_weight_excluded_stats"]
        st.markdown(
            f"""
            - **Source:** {audit['dataset_name']} (`{audit['puf_code']}`, Survey Year {audit['survey_year']})
            - **Official Download:** `{audit['download_url']}` (Accessed `{audit['access_date']}`)
            - **Cohort Selection Funnel:**
              - Raw MEPS HC-251 respondents: **{audit['raw_total_rows']:,}** rows × **{audit['raw_total_cols']:,}** columns
              - Exclude pediatric respondents (`AGE23X < 18`): **-{audit['pediatric_excluded_lt18']:,}** (adult chronic & smoking questions coded `-1 Inapplicable`)
              - Exclude partial-year / non-key zero-weight records (`PERWT23F == 0`): **-{audit['zero_weight_partial_year_excluded']:,}** (median expenditure = `USD {zw['median_totexp23']:,.0f}`, zero-spend `{zw['zero_pct']}%`)
              - **Final Analytic Adult Cohort:** **{audit['final_cohort_rows']:,}** rows × **{audit['final_feature_count']}** curated pre-prediction predictors (`100%` unique `DUPERSID`s)
            - **Survey Weight Robustness (`PERWT23F`):** Unweighted sample mean is `USD {audit['target_summary']['mean']:,.2f}` (median `USD {audit['target_summary']['median']:,.0f}`); survey-weighted U.S. adult population mean is `USD {sw['weighted_mean']:,.2f}` (median `USD {sw['weighted_median']:,.0f}`, zero-spend `{sw['weighted_zero_pct']}%`).
            - **Outliers & Duplicate Audit:** `{oa['high_cost_ge_100k_count']}` adults (`{oa['high_cost_ge_100k_pct']}%`) exceed `USD 100,000`, driving **`{oa['high_cost_ge_100k_spend_share_pct']}%`** of total dollars (retained intact as valid catastrophic realizations); `{oa['negative_faminc_count']}` genuine negative business/farm income (`USD {oa['min_faminc23']:,.0f}`) preserved; `{audit['exact_feature_duplicates']}` natural demographic covariate tie kept (0 ID duplicates).
            """
        )

        st.subheader("2. Zero-Leakage Audit & Target Domain Distinction")
        st.markdown(
            f"""
            - **Explicitly Excluded Post-Event / Leakage Variables (20 Audited):** Concurrent visit/prescription counts (`OBTOTV23`, `ERTOT23`, `IPDIS23`, `RXTOT23`, `DVTOT23`, `HHTOTD23`), payer sub-expenditures (`TOTPRV23`, `TOTSLF23`, `TOTMCR23`, `TOTMCD23`), and end-of-year SAQ healthcare-visit triggers (`ADILCR42`, `ADRTCR42`, `ADHECR42`, `ADSPCL42`).
            - **Dual-Scale Modeling Rationale:** Because `TOTEXP23` has `12.81%` exact zeros and `7.555` skewness, `log(1 + TOTEXP23)` stabilizes variance to accurately predict typical cost (`CatBoost Log1p`, median error `USD 1,778`) and rank risk (`Spearman ρ = 0.6438`), while `Ridge Regression (Raw $)` provides an unbiased expected-mean dollar benchmark (`USD 9,735` vs true `USD 9,630`).
            - **Expenditure vs. Commercial Premiums:** `TOTEXP23` measures realized annual healthcare expenditures paid across all payers (Private `{audit['payer_shares_of_total_expenditure']['private_insurance_share']}%`, Medicare `{audit['payer_shares_of_total_expenditure']['medicare_share']}%`, Out-of-Pocket `{audit['payer_shares_of_total_expenditure']['out_of_pocket_share']}%`, Medicaid `{audit['payer_shares_of_total_expenditure']['medicaid_share']}%`). Realized healthcare spending differs from commercial insurance premiums, which also embed deductibles, benefit design, risk pooling, and insurer administrative load.
            """
        )

        st.subheader("3. Complete 45-Feature Schema & Data Types")
        dom_filter = st.multiselect("Filter Feature Domains", sorted(reports["schema"]["Domain"].unique()), default=sorted(reports["schema"]["Domain"].unique()))
        st.dataframe(reports["schema"][reports["schema"]["Domain"].isin(dom_filter)], hide_index=True, width="stretch")

        st.subheader("4. Subgroup Error & Fairness Audit (Holdout Test Set)")
        st.caption(
            "Notice the Uninsured subgroup: over half have $0 annual spend because lack of coverage causes deferred care—not absence of clinical need."
        )
        st.dataframe(reports["subgroup"], hide_index=True, width="stretch")

        st.subheader("5. Known Limitations & Future Improvements")
        st.markdown(
            """
            1. **Irreducible Stochastic Variance:** Without prior-year claims history, annual medical expenditure has high unexpected-event variance (trauma, acute hospitalization), bounding population raw-dollar R² around `0.15–0.16` even with strong rank discrimination (`Spearman rho ~ 0.64`, `log R² ~ 0.41–0.42`).
            2. **Absence of BMI in MEPS 2023:** Verified directly from `h251.dta` metadata (`bmi_columns_present_in_h251 = []`), AHRQ omitted adult BMI from HC-251 (2023), removing a major metabolic risk indicator.
            3. **Access-Barrier Confounding:** Models trained on realized expenditure under-estimate biological need for uninsured and low-income adults unless paired with utilization-adjusted or risk-standardized calibration.
            """
        )


if __name__ == "__main__":
    main()
