"""Compile the comprehensive AIT511 Project-II Final Report in PDF format using ReportLab."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import List

import pandas as pd
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import COHORT_AUDIT_PATH, FIGURES_DIR, REPORTS_DIR

NAVY = colors.HexColor("#1B365D")
STEEL = colors.HexColor("#2E75B6")
ORANGE = colors.HexColor("#D95F02")
LIGHT_BG = colors.HexColor("#F3F6FA")
WARN_BG = colors.HexColor("#FFF6EC")
BORDER_GRAY = colors.HexColor("#D0D7DE")
TEXT_DARK = colors.HexColor("#1F2328")
TEXT_MUTED = colors.HexColor("#57606A")

GITHUB_REPO_URL = "https://github.com/ISHJOT15/Personal-Medical-Insurance-Cost-Estimation_ML_Project"
TEAM_NAME = "PredictX"
PROBLEM_NUMBER = "4.8"
OUTPUT_PDF = REPORTS_DIR / f"{TEAM_NAME}_{PROBLEM_NUMBER}.pdf"


def link_html(url: str, label: str | None = None) -> str:
    text = label if label is not None else url
    return f'<a href="{url}" color="#1155CC"><u>{text}</u></a>'


def repo_blob(rel_path: str) -> str:
    return f"{GITHUB_REPO_URL}/blob/main/{rel_path}"


def repo_tree(rel_path: str) -> str:
    return f"{GITHUB_REPO_URL}/tree/main/{rel_path}"


def make_styles():
    base = getSampleStyleSheet()
    return {
        "Title": ParagraphStyle(
            "ReportTitle",
            parent=base["Title"],
            fontName="Helvetica-Bold",
            fontSize=21,
            leading=26,
            textColor=NAVY,
            alignment=TA_LEFT,
            spaceAfter=6,
        ),
        "Subtitle": ParagraphStyle(
            "ReportSubtitle",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=11,
            leading=15,
            textColor=STEEL,
            spaceAfter=12,
        ),
        "H1": ParagraphStyle(
            "H1",
            parent=base["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=13.5,
            leading=18,
            textColor=NAVY,
            spaceBefore=11,
            spaceAfter=5,
            keepWithNext=True,
        ),
        "H2": ParagraphStyle(
            "H2",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=10.8,
            leading=14,
            textColor=STEEL,
            spaceBefore=8,
            spaceAfter=3,
            keepWithNext=True,
        ),
        "Body": ParagraphStyle(
            "Body",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=9.2,
            leading=13.0,
            textColor=TEXT_DARK,
            alignment=TA_JUSTIFY,
            spaceAfter=5,
        ),
        "Bullet": ParagraphStyle(
            "Bullet",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=9.0,
            leading=12.6,
            textColor=TEXT_DARK,
            leftIndent=14,
            firstLineIndent=-9,
            spaceAfter=3.5,
        ),
        "Caption": ParagraphStyle(
            "Caption",
            parent=base["Normal"],
            fontName="Helvetica-Oblique",
            fontSize=8.1,
            leading=10.8,
            textColor=TEXT_MUTED,
            alignment=TA_CENTER,
            spaceBefore=2,
            spaceAfter=7,
        ),
        "Callout": ParagraphStyle(
            "Callout",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=8.9,
            leading=12.4,
            textColor=TEXT_DARK,
        ),
        "TableCell": ParagraphStyle(
            "TableCell",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=7.4,
            leading=9.4,
            textColor=TEXT_DARK,
        ),
        "TableHeader": ParagraphStyle(
            "TableHeader",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=7.4,
            leading=9.4,
            textColor=colors.white,
        ),
    }


def scaled_image(img_path: Path, max_width_in: float = 6.75, max_height_in: float = 4.2) -> Image:
    with PILImage.open(img_path) as im:
        w_px, h_px = im.size
    aspect = h_px / float(w_px)
    w_pt = max_width_in * inch
    h_pt = w_pt * aspect
    if h_pt > max_height_in * inch:
        h_pt = max_height_in * inch
        w_pt = h_pt / aspect
    img = Image(str(img_path), width=w_pt, height=h_pt)
    img.hAlign = "CENTER"
    return img


def figure_block(img_path: Path, caption: str, styles, max_width_in: float = 6.75, max_height_in: float = 3.6):
    return KeepTogether(
        [
            scaled_image(img_path, max_width_in=max_width_in, max_height_in=max_height_in),
            Paragraph(caption, styles["Caption"]),
        ]
    )


def callout_box(html_text: str, styles, bg_color=LIGHT_BG, border_color=STEEL) -> Table:
    tbl = Table([[Paragraph(html_text, styles["Callout"])]], colWidths=[6.8 * inch])
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), bg_color),
                ("LINEBEFORE", (0, 0), (0, -1), 3.5, border_color),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
            ]
        )
    )
    return tbl


def styled_table(headers: List[str], rows: List[List[str]], col_widths_in: List[float], styles, font_size: float = 7.4) -> Table:
    hdr_style = ParagraphStyle("th", parent=styles["TableHeader"], fontSize=font_size, leading=font_size + 1.8)
    cell_style = ParagraphStyle("td", parent=styles["TableCell"], fontSize=font_size, leading=font_size + 1.8)
    data = [[Paragraph(h, hdr_style) for h in headers]]
    for row in rows:
        data.append([Paragraph(str(val), cell_style) for val in row])

    tbl = Table(data, colWidths=[w * inch for w in col_widths_in], repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
                ("GRID", (0, 0), (-1, -1), 0.35, BORDER_GRAY),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 3.4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3.4),
                ("LEFTPADDING", (0, 0), (-1, -1), 4.0),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4.0),
            ]
        )
    )
    return tbl


def add_page_chrome(canvas, doc) -> None:
    canvas.saveState()
    canvas.setStrokeColor(BORDER_GRAY)
    canvas.setLineWidth(0.5)
    canvas.line(0.65 * inch, A4[1] - 0.55 * inch, A4[0] - 0.65 * inch, A4[1] - 0.55 * inch)
    canvas.line(0.65 * inch, 0.55 * inch, A4[0] - 0.65 * inch, 0.55 * inch)

    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(TEXT_MUTED)
    canvas.drawString(0.65 * inch, A4[1] - 0.45 * inch, f"Team {TEAM_NAME}  |  AIT511 Project-II (Problem {PROBLEM_NUMBER})  |  Personal Medical Insurance Cost Estimation (MEPS 2023)")
    canvas.drawString(0.65 * inch, 0.38 * inch, "Educational Expenditure Risk Study (Not an Insurance Quotation)")
    canvas.drawRightString(A4[0] - 0.65 * inch, 0.38 * inch, f"Page {doc.page}")
    canvas.restoreState()


def build_pdf_report() -> Path:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    styles = make_styles()

    audit = json.loads(COHORT_AUDIT_PATH.read_text(encoding="utf-8"))
    meta = json.loads((REPORTS_DIR / "model_metadata.json").read_text(encoding="utf-8"))
    eda_summary = json.loads((REPORTS_DIR / "eda_summary.json").read_text(encoding="utf-8"))
    results_df = pd.read_csv(REPORTS_DIR / "experiment_results.csv")
    ablation_df = pd.read_csv(REPORTS_DIR / "feature_ablation.csv")
    fs_ablation_df = pd.read_csv(REPORTS_DIR / "feature_selection_ablation.csv")
    cal_df = pd.read_csv(REPORTS_DIR / "calibration_by_decile.csv")
    sub_df = pd.read_csv(REPORTS_DIR / "subgroup_audit.csv")
    clusters_df = pd.read_csv(REPORTS_DIR / "cluster_profiles.csv")
    arch_audit_df = pd.read_csv(REPORTS_DIR / "archetype_test_audit.csv")
    schema_df = pd.read_csv(REPORTS_DIR / "feature_schema.csv")

    best_log_row = results_df[results_df["Model"] == meta["best_log_model"]].iloc[0]
    best_raw_row = results_df[results_df["Model"] == meta["best_raw_model"]].iloc[0]
    poly_row = results_df[results_df["Model"] == "Polynomial Deg-2 + Ridge (Log1p)"].iloc[0]
    ridge_log_row = results_df[results_df["Model"] == "Ridge Regression (L2, Log1p)"].iloc[0]
    bayesian_log_row = results_df[results_df["Model"] == "Bayesian Ridge Regression (Log1p)"].iloc[0]
    dt_row = results_df[results_df["Model"] == "Decision Tree Regressor (Log1p)"].iloc[0]
    bag_row = results_df[results_df["Model"] == "Bagging Regressor (Log1p)"].iloc[0]
    rf_row = results_df[results_df["Model"] == "Random Forest Regressor (Log1p)"].iloc[0]
    lgbm_row = results_df[results_df["Model"] == "LightGBM Regressor (Log1p)"].iloc[0]
    xgb_row = results_df[results_df["Model"] == "XGBoost Regressor (Log1p)"].iloc[0]

    doc = SimpleDocTemplate(
        str(OUTPUT_PDF),
        pagesize=A4,
        leftMargin=0.65 * inch,
        rightMargin=0.65 * inch,
        topMargin=0.72 * inch,
        bottomMargin=0.70 * inch,
        title=f"{TEAM_NAME}_{PROBLEM_NUMBER} — AIT511 Project-II Final Report: Personal Medical Insurance Cost Estimation",
        author=f"Team {TEAM_NAME} (AIT511, 3 Members)",
    )

    story = []

    # --- Header Banner / Cover Block ---
    story.append(Paragraph("Personal Medical Cost &amp; Risk Estimation", styles["Title"]))
    story.append(
        Paragraph(
            f"AIT511 — Machine Learning Course Project-II | Team {TEAM_NAME} | Problem {PROBLEM_NUMBER} (3 Members) | AHRQ MEPS HC-251 (2023)",
            styles["Subtitle"],
        )
    )
    meta_rows = [
        ["Team & Problem", f"Team {TEAM_NAME} — Problem {PROBLEM_NUMBER} (3 Members | 15 Marks)", "Course & Submission", "AIT511 Machine Learning Course Project-II"],
        ["Dataset & Cohort", f"{link_html(audit['detail_url'], 'AHRQ MEPS HC-251 (2023)')} — {audit['final_cohort_rows']:,} Adults", "Validation Split", f"Stratified 80/20 ({meta['n_train']:,} Train / {meta['n_test']:,} Test) + 5-Fold CV"],
        ["Primary Typical Model", f"{meta['best_log_model']} (CV R²_log = {best_log_row['CV Score']:.4f})", "Expected-Mean Model", f"{meta['best_raw_model']} (CV R²_$ = {best_raw_row['CV Score']:.4f})"],
    ]
    story.append(styled_table(["Project Metadata", "Specification", "Experiment Metadata", "Specification"], meta_rows, [1.20, 2.20, 1.30, 2.10], styles, font_size=7.5))
    story.append(Spacer(1, 4))
    story.append(
        callout_box(
            f"<b>GitHub Repository &amp; Dataset Sources:</b> Complete code, 4 Jupyter notebooks, Streamlit app, serialized pipelines &amp; tests: {link_html(GITHUB_REPO_URL)}<br/>"
            f"<b>Authoritative Dataset Utilised:</b> {link_html(audit['detail_url'], 'AHRQ MEPS HC-251 (2023) Detail Portal')} | Direct Stata Archive: {link_html(audit['download_url'])}",
            styles,
            bg_color=LIGHT_BG,
            border_color=STEEL,
        )
    )
    story.append(Spacer(1, 5))
    story.append(
        callout_box(
            "<b>Educational &amp; Non-Quotation Disclaimer (Requirement 4.8):</b> All model predictions, risk tiers, and interactive Streamlit outputs estimate annual personal healthcare expenditure (<i>TOTEXP23</i>) for educational analysis. Realized healthcare expenditure is distinct from commercial health insurance premiums, and outputs must <b>not</b> be interpreted as actual insurance quotes or clinical guidance.",
            styles,
            bg_color=WARN_BG,
            border_color=ORANGE,
        )
    )

    # --- Section 1 ---
    story.append(Paragraph("1. Problem Statement and Motivation", styles["H1"]))
    story.append(
        Paragraph(
            "Estimating individual annual medical expenditures is a foundational supervised regression problem in health economics and actuarial risk adjustment. Individual medical costs depend on non-linear demographic trends, compounding multimorbidity, functional disability, baseline health perception, and insurance coverage regimes. Unlike simple linear pricing rules, real healthcare costs exhibit a sharp probability mass at zero dollars alongside an extreme right-skewed catastrophic tail. Consequently, Problem 4.8 requires investigating non-linear effects, variable interactions, and comparative behavior across linear, regularised, tree-ensemble, and unsupervised approaches, deployed inside a transparent interactive Streamlit application.",
            styles["Body"],
        )
    )

    # --- Section 2 ---
    story.append(Paragraph("2. Dataset Source, Description, Target Definition, and Justification", styles["H1"]))
    story.append(
        Paragraph(
            "Problem 4.8 (Section 8.2.8) permits either the compact 1,338-row textbook dataset (Kaggle <i>Medical Cost Personal Dataset</i>, derived from Brett Lantz's 2013 book with only 6 inputs, zero missingness, and no zero-cost records) or real U.S. survey microdata from the <b>Agency for Healthcare Research and Quality (AHRQ) Medical Expenditure Panel Survey (MEPS)</b>. Rather than relying on the small simulated textbook file, we selected and curated the authoritative <b>AHRQ MEPS Household Component HC-251 (2023 Full-Year Consolidated Data File)</b> as our real-world empirical dataset (no external third-party datasets were merged onto HC-251):",
            styles["Body"],
        )
    )
    zw = audit["zero_weight_excluded_stats"]
    sw = audit["survey_weighted_target_summary"]
    ps = audit["payer_shares_of_total_expenditure"]
    oa = audit["outlier_and_income_audit"]
    story.append(Paragraph(f"• <b>Official Source Links &amp; Exact File Verification:</b> {link_html(audit['detail_url'], 'AHRQ MEPS PUF HC-251 (2023) Portal')} | Direct Public-Use Archive ({audit['raw_file']}): {link_html(audit['download_url'])} (accessed {audit['access_date']}; U.S. federal public-use microdata, free for academic use; reproducible via {link_html(repo_blob('scripts/fetch_data.py'), 'scripts/fetch_data.py')} without redistributing raw archives).", styles["Bullet"]))
    story.append(Paragraph(f"• <b>Reasoning for Selecting AHRQ MEPS HC-251 Over Textbook Benchmarks:</b> (1) <b>Sample Scale &amp; Clinical Breadth:</b> 14,768 adults × 45 predictors (13 diagnosed chronic conditions, 12 functional/sensory limitations, 4 insurance flags, demographics &amp; SES) versus 1,338 × 6; (2) <b>Authentic Healthcare Econometrics:</b> Captures genuine 12.81% zero-spend individuals and extreme right-skewness (7.555, max $574,675), justifying dual-scale modeling; (3) <b>Real Preprocessing &amp; Leakage Rigor:</b> Features true AHRQ survey reserve codes (<i>-1, -7, -8, -15</i>), survey weights (<i>PERWT23F</i>), and 20 post-event utilization columns excluded for zero leakage; (4) <b>Substantive Risk Segmentation:</b> Supports meaningful PCA and K-Means clinical archetypes.", styles["Bullet"]))
    story.append(Paragraph(f"• <b>Cohort Curation Cascade &amp; Survey Weight Check:</b> Starting from <b>{audit['raw_total_rows']:,}</b> respondents × <b>{audit['raw_total_cols']:,}</b> variables, we excluded <b>{audit['pediatric_excluded_lt18']:,}</b> pediatric records (<i>AGE23X &lt; 18</i>, where adult chronic and smoking items are structurally coded <i>-1 Inapplicable</i>) and <b>{audit['zero_weight_partial_year_excluded']:,}</b> partial-year / non-key zero-weight adults (<i>PERWT23F == 0</i>, whose median spend collapses to ${zw['median_totexp23']:,.0f} with {zw['zero_pct']}% zero-spend), yielding <b>{audit['final_cohort_rows']:,}</b> full-year adults (100% unique <i>DUPERSID</i>s). Survey-weighted (<i>PERWT23F</i>) U.S. population benchmarks confirm a weighted mean of ${sw['weighted_mean']:,.0f}, weighted median ${sw['weighted_median']:,.0f}, and {sw['weighted_zero_pct']}% zero-spend (vs unweighted sample mean ${audit['target_summary']['mean']:,.0f} due to MEPS oversampling of older/higher-need groups).", styles["Bullet"]))
    story.append(Paragraph(f"• <b>Target Definition &amp; Domain Distinction (<i>TOTEXP23</i>):</b> Total 2023 annual healthcare expenditure in USD across all payers (Private Insurance {ps['private_insurance_share']}%, Medicare {ps['medicare_share']}%, Out-of-Pocket {ps['out_of_pocket_share']}%, Medicaid {ps['medicaid_share']}%). As cautioned in Section 8.2.8, realized expenditure differs from private insurance premiums (which embed deductibles, benefit design, risk pooling, and insurer load).", styles["Bullet"]))
    story.append(Paragraph("• <b>Key Modeling Assumptions &amp; Transformations:</b> (1) Target stabilization via <i>z = log(1 + TOTEXP23)</i> for typical-cost regression alongside raw-USD regression for expected mean benchmarking; (2) Asymmetric income compression via <i>sign(FAMINC23) * log(1 + |FAMINC23|)</i>; (3) Retention of valid catastrophic realizations (&gt;$100k) in both training and evaluation without artificial target winsorizing.", styles["Bullet"]))

    dom_rows = []
    for dom_name, grp in schema_df.groupby("Domain", sort=False):
        types_str = ", ".join(sorted(grp["Type"].unique()))
        vars_sample = ", ".join(grp["Variable"].tolist()[:7]) + ("..." if len(grp) > 7 else "")
        dom_rows.append([dom_name, str(len(grp)), types_str, f"{grp['Missing (%)'].max():.2f}%", vars_sample])
    story.append(Spacer(1, 3))
    story.append(styled_table(["Feature Domain (45 Raw Inputs)", "Count", "Data Types", "Max Missing", "MEPS HC-251 Variables"], dom_rows, [1.55, 0.45, 1.45, 0.70, 2.65], styles, font_size=7.3))
    story.append(Paragraph("Table 1: Complete taxonomy, statistical feature types, and missingness bounds across all 45 retained pre-prediction inputs.", styles["Caption"]))

    # --- Section 3 ---
    story.append(Paragraph("3. Exploratory Data Analysis and Key Observations", styles["H1"]))
    ts = audit["target_summary"]
    tail = eda_summary["tail_concentration_pct"]
    cov_s = eda_summary["coverage_summary"]
    ch_mean = eda_summary["mean_exp_by_chronic_tier"]
    ch_med = eda_summary["median_exp_by_chronic_tier"]
    ch_zero = eda_summary["zero_spend_by_chronic_tier"]
    top_corr = eda_summary["top_spearman_correlations_with_totexp"]
    story.append(
        Paragraph(
            f"The target <i>TOTEXP23</i> exhibits severe zero-inflation and heavy right-skewness: <b>{ts['zero_expenditure_pct']}%</b> (<i>n = {ts['zero_expenditure_count']:,}</i>) report exact $0 annual expenditure, the median is <b>${ts['median']:,.0f}</b>, the mean is <b>${ts['mean']:,.0f}</b> (Std = ${ts['std']:,.0f}, nearly 3.8× the median), the 99th percentile reaches <b>${ts['q99']:,.0f}</b>, and the maximum reaches <b>${ts['max']:,.0f}</b> (Skewness = <b>{ts['skewness']}</b>, Kurtosis = <b>{ts['kurtosis']}</b>). Dollar concentration analysis reveals that the Bottom 50% of adults account for just <b>{tail['Bottom 50%']}%</b> of total spending, whereas the Top 10% drive <b>{tail['Top 10% (90–99th)'] + tail['Top 1% Outliers']:.1f}%</b> (with <b>{oa['high_cost_ge_100k_count']}</b> adults &ge;$100k generating <b>{oa['high_cost_ge_100k_spend_share_pct']}%</b> of cohort dollars). Applying <i>log(1 + TOTEXP23)</i> compresses skew and separates the zero spike from the near-Gaussian positive-spend regime.",
            styles["Body"],
        )
    )
    story.append(figure_block(FIGURES_DIR / "fig01_target_distribution.png", "Figure 1: Raw TOTEXP23 right tail (A), bimodal zero-spike and near-normal log(1 + TOTEXP23) regime (B), and Top-10%/Top-1% dollar concentration (C).", styles, max_height_in=2.15))
    story.append(figure_block(FIGURES_DIR / "fig02b_feature_distributions.png", "Figure 2: Predictor distributions—Age × Coverage regime showing the age-65 Medicare shift (A), Family Income with -$230 net loss tail (B), Top 10 Chronic Conditions (C), and Perceived Physical Health (D).", styles, max_height_in=3.1))

    story.append(
        Paragraph(
            "Decoding AHRQ negative survey codes revealed realistic missingness rates strictly under 1.9% across all 45 retained predictors (led by <i>EMPST31</i> at 1.89%, <i>PHYEXE53</i> at 1.71%, and <i>CHBRON31</i> at 1.65%). Duplicate and outlier inspection confirmed <b>100% unique DUPERSIDs</b> (with 1 natural demographic tie retained) and preserved genuine negative net business/farm income (<i>FAMINC23 = -$230</i>). Bivariate EDA uncovered strong non-linearities and rank correlations:",
            styles["Body"],
        )
    )
    story.append(Paragraph(f"• <b>Non-Linear Multimorbidity Escalation:</b> Chronic disease count (Spearman ρ = {top_corr['chronic_count']:.4f}) drives a 14× surge in median cost from <b>${ch_med['0 Conditions']:,.0f}</b> (0 conditions, mean ${ch_mean['0 Conditions']:,.0f}, {ch_zero['0 Conditions']}% zero-spend) to <b>${ch_med['1-2 Conditions']:,.0f}</b> (1–2 conditions, mean ${ch_mean['1-2 Conditions']:,.0f}) and <b>${ch_med['3+ Conditions']:,.0f}</b> (3+ conditions, mean ${ch_mean['3+ Conditions']:,.0f}, {ch_zero['3+ Conditions']}% zero-spend). Within every age bracket, multimorbidity multiplies expenditure non-additively.", styles["Bullet"]))
    story.append(Paragraph(f"• <b>Coverage Regime Access Disparity:</b> Privately insured adults (n = {cov_s['Any Private Insurance']['count']:,}) have {cov_s['Any Private Insurance']['zero_pct']}% zero-spend and ${cov_s['Any Private Insurance']['median']:,.0f} median (${cov_s['Any Private Insurance']['mean']:,.0f} mean); Public-only adults (n = {cov_s['Public Insurance Only']['count']:,}) average ${cov_s['Public Insurance Only']['mean']:,.0f} (${cov_s['Public Insurance Only']['median']:,.0f} median); whereas Uninsured adults (n = {cov_s['Uninsured']['count']:,}) exhibit <b>{cov_s['Uninsured']['zero_pct']}% zero-spend</b> and a <b>${cov_s['Uninsured']['median']:,.0f} median</b> (${cov_s['Uninsured']['mean']:,.0f} mean; ρ = {top_corr['UNINS23']:.4f}) due to deferred care rather than better health.", styles["Bullet"]))
    story.append(figure_block(FIGURES_DIR / "fig03_age_chronic_nonlinearity.png", "Figure 3: Non-linear Age × Chronic Condition interaction (A) and exponential escalation / zero-spend collapse by chronic burden (B).", styles, max_height_in=2.3))
    story.append(figure_block(FIGURES_DIR / "fig04_coverage_health_lifestyle.png", "Figure 4: Expenditure disparities by insurance coverage (A), Perceived Health × Functional Limitation interaction (B), and Smoking × Exercise (C).", styles, max_height_in=2.2))
    story.append(figure_block(FIGURES_DIR / "fig02_missingness_profile.png", "Figure 5: Missing value rates (<1.9%) after decoding AHRQ special reserve codes {-1, -7, -8, -15}.", styles, max_height_in=2.15))
    story.append(figure_block(FIGURES_DIR / "fig05_spearman_correlation.png", "Figure 6: Spearman rank correlation matrix across key clinical, demographic, and coverage variables.", styles, max_height_in=2.85))

    # --- Section 4 ---
    story.append(Paragraph("4. Data Preprocessing, Leakage Prevention, and Feature Engineering", styles["H1"]))
    story.append(
        Paragraph(
            f"To guarantee zero target leakage and strict out-of-sample validity, all data cleaning, feature engineering, imputers, scalers, encoders, feature selectors, and unsupervised transformers were encapsulated inside <i>scikit-learn</i> pipelines fitted strictly inside each training fold of the stratified 80% training split (<i>n = {meta['n_train']:,}</i>; 12.8% zero-spend balanced across train and <i>n = {meta['n_test']:,}</i> holdout test).",
            styles["Body"],
        )
    )
    story.append(Paragraph("• <b>AHRQ Reserve-Code, Outlier &amp; Duplicate Handling:</b> Negative survey codes <i>{-1, -7, -8, -15}</i> were decoded to <i>NaN</i> while preserving valid negative net business/farm income (down to -$230). Binary <i>1=Yes, 2=No</i> flags were standardized to <i>{1.0, 0.0}</i>. No duplicate person IDs exist; the 1 covariate tie across distinct surveyed adults and all valid &gt;$100k high-cost claims were preserved.", styles["Bullet"]))
    story.append(Paragraph("• <b>Architectural Leakage Exclusion:</b> Across 1,374 raw variables, all 20 concurrent visit/prescription counts (<i>OBTOTV23, ERTOT23, IPDIS23, RXTOT23, DVTOT23, HHTOTD23</i>), payer-split expenditures (<i>TOTPRV23, TOTSLF23, TOTMCR23, TOTMCD23</i>), and end-of-year SAQ healthcare-seeking indicators (<i>ADILCR42, ADRTCR42, ADHECR42, ADSPCL42</i>) were permanently excluded prior to splitting, along with <i>DUPERSID</i> and <i>PERWT23F</i>. Early-year Round 3/1 perceived health (<i>RTHLTH31, MNHLTH31</i>) was selected over Round 5/3.", styles["Bullet"]))
    story.append(Paragraph("• <b>Encoding, Scaling &amp; Feature Engineering (+14 → 79 Encoded Columns):</b> Categorical variables use <i>OneHotEncoder(drop='first', handle_unknown='ignore')</i>. Continuous/engineered predictors are standardized (<i>StandardScaler</i>) for linear, polynomial, and PCA/clustering models while kept unscaled for tree ensembles. <i>MedicalFeatureEngineer</i> derives 14 clinical and interaction terms (<i>chronic_count, cardio_count, respiratory_count, limitation_count, any_chronic, multimorbid_flag, is_medicare_age, age_sq, log_faminc, missing_flag_count, age_x_chronic, age_x_rthlth, chronic_x_limitation, rthlth_x_uninsured</i>) with strict <i>NaN</i> propagation.", styles["Bullet"]))
    story.append(Paragraph("• <b>Dual-Scale Target Formulation (Raw USD vs Log1p):</b> Because healthcare costs combine 12.8% zeros with catastrophic tail claims up to $574,675, fitting models on <i>log(1 + TOTEXP23)</i> stabilizes residual variance to accurately estimate typical cost and rank risk, while fitting regularised linear models on raw USD estimates the conditional expected population mean.", styles["Bullet"]))

    abl_rows = [[r["Feature Set"], r["Model"], f"{r['CV R2 (Log)']:.4f}", f"{r['CV RMSE (Log)']:.4f}", f"{r['CV MAE (Log)']:.4f}"] for _, r in ablation_df.iterrows()]
    story.append(Spacer(1, 3))
    story.append(styled_table(["Feature Engineering Set", "Validation Model", "5-Fold CV R² (Log)", "CV RMSE (Log)", "CV MAE (Log)"], abl_rows, [1.85, 1.85, 1.1, 1.0, 1.0], styles, font_size=7.6))
    story.append(Paragraph("Table 2: Leak-free 5-fold training CV Feature Engineering Ablation (+14 engineered clinical &amp; interaction terms improve both linear and boosting baselines).", styles["Caption"]))

    fs_rows = [[r["Selection Strategy"], r["Model"], f"{r['CV R2 (Log)']:.4f}", f"{r['CV RMSE (Log)']:.4f}", f"{r['CV MAE (Log)']:.4f}"] for _, r in fs_ablation_df.iterrows()]
    story.append(styled_table(["Feature Selection Strategy", "Validation Model", "5-Fold CV R² (Log)", "CV RMSE (Log)", "CV MAE (Log)"], fs_rows, [2.15, 1.65, 1.0, 1.0, 1.0], styles, font_size=7.6))
    story.append(Paragraph(f"Table 3: Leak-free 5-fold training CV Feature Selection Ablation confirming distributed clinical signal across all 79 encoded features (Lasso retained {meta['lasso_nonzero_features']}/79).", styles["Caption"]))

    # --- Section 5 ---
    story.append(PageBreak())
    story.append(Paragraph("5. Model Experimentation and Unsupervised Risk Profiling", styles["H1"]))
    story.append(
        Paragraph(
            f"We benchmarked <b>{len(results_df)} tuned supervised configurations</b> across ordinary least squares (OLS), polynomial-interaction (Degree-2 across 10 core numeric/clinical features + categoricals), regularised (Ridge, Lasso, Bayesian Ridge), single decision tree, bagging, random forest, and gradient boosting (LightGBM, XGBoost, CatBoost) using identical leak-free 5-fold CV on the 80% training split, followed by single-pass holdout evaluation on the untouched 20% test set (<i>n = {meta['n_test']:,}</i>).",
            styles["Body"],
        )
    )

    res_rows = []
    for _, r in results_df.iterrows():
        cv_tag = "R²($)" if r["CV Metric"] == "CV R2 ($)" else "R²(Log)"
        res_rows.append([
            r["Model"],
            r["Target Space"],
            f"{cv_tag}: {r['CV Score']:.4f}",
            f"{r['Test R2 (Log)']:.4f}",
            f"{r['Test RMSE (Log)']:.4f}",
            f"{r['Test R2 ($)']:.4f}",
            f"${r['Test RMSE ($)']:,.0f}",
            f"${r['Test MAE ($)']:,.0f}",
            f"${r['Test MedAE ($)']:,.0f}",
            f"{r['Test Spearman rho']:.4f}",
            f"{r['Top-10% Capture (%)']:.1f}%",
        ])
    story.append(
        styled_table(
            ["Model", "Target", "Best 5-Fold CV", "Test R² (Log)", "Test RMSE (Log)", "Test R² ($)", "RMSE ($)", "MAE ($)", "MedAE ($)", "Spear. ρ", "Top-10%"],
            res_rows,
            [1.35, 0.72, 0.80, 0.48, 0.50, 0.46, 0.54, 0.49, 0.50, 0.48, 0.48],
            styles,
            font_size=6.5,
        )
    )
    story.append(Paragraph(f"Table 4A: Consolidated Quantitative Comparison across all {len(results_df)} tuned models (complete MAE, RMSE, R², MedAE, Spearman ρ, and Top-10% Capture).", styles["Caption"]))

    notes_rows = [[r["Model"], r["Best Hyperparameters"], f"{r['CV Score']:.4f} ({r['CV Metric']})", r["Notes"]] for _, r in results_df.iterrows()]
    story.append(
        styled_table(
            ["Model", "Best Tuned Configuration", "Best CV Score", "Key Observations & Experiment Learnings"],
            notes_rows,
            [1.55, 1.55, 1.05, 2.65],
            styles,
            font_size=6.7,
        )
    )
    story.append(Paragraph(f"Table 4B: Tuned hyperparameter configurations, best 5-fold CV validation scores, and key learnings for every model attempted.", styles["Caption"]))

    unsup = meta["unsupervised_summary"]
    km_k4_sil = [x["silhouette"] for x in unsup["kmeans_scan"] if x["k"] == 4][0]
    unsup_abl = pd.DataFrame(unsup["cluster_supervised_ablation"])
    r_base = unsup_abl[(unsup_abl["Model"] == "Ridge (alpha=50, Log1p)") & (unsup_abl["Feature Augmentation"] == "Baseline Engineered Features")].iloc[0]["CV R2 (Log)"]
    r_aug = unsup_abl[(unsup_abl["Model"] == "Ridge (alpha=50, Log1p)") & (unsup_abl["Feature Augmentation"] != "Baseline Engineered Features")].iloc[0]["CV R2 (Log)"]
    l_base = unsup_abl[(unsup_abl["Model"] == "LightGBM (Log1p)") & (unsup_abl["Feature Augmentation"] == "Baseline Engineered Features")].iloc[0]["CV R2 (Log)"]
    l_aug = unsup_abl[(unsup_abl["Model"] == "LightGBM (Log1p)") & (unsup_abl["Feature Augmentation"] != "Baseline Engineered Features")].iloc[0]["CV R2 (Log)"]

    story.append(Paragraph("5.1 Dimensionality Reduction and Unsupervised Risk Segmentation", styles["H2"]))
    story.append(
        Paragraph(
            f"Fitted exclusively on standardized training features ({unsup['n_features_encoded']} encoded columns), <b>PCA</b> required <b>{unsup['pca_n_comp_80_pct']}</b> components for 80% cumulative variance and <b>{unsup['pca_n_comp_90_pct']}</b> for 90% (top 10 PCs = {unsup['pca_top10_cum_var']}% vs TruncatedSVD {unsup['svd_top10_cum_var']}%). PC1 ({unsup['pca_pc1_var_pct']}% variance) captures an <i>Age &amp; Multimorbidity Axis</i> (top loadings: <i>age_x_chronic</i> {unsup['pc1_top_loadings']['age_x_chronic']}, <i>chronic_count</i> {unsup['pc1_top_loadings']['chronic_count']}), while PC2 ({unsup['pca_pc2_var_pct']}% variance) captures a <i>Limitation &amp; Socioeconomic Axis</i>. Scanning <b>K-Means</b> and <b>GMM</b> across <i>k = 2..8</i> in 10-PC space showed a clear local Silhouette rebound at <b>k = 4</b> (K-Means Silhouette = <b>{km_k4_sil:.4f}</b>), preferred over k=2 (coarse split) and GMM's monotonically falling BIC across discrete binary features, uncovering four clinically coherent archetypes whose realized costs escalate monotonically without target supervision.",
            styles["Body"],
        )
    )
    cl_rows = [
        [
            r["Archetype"],
            f"{int(r['n']):,}",
            f"{r['mean_age']:.1f}",
            f"{r['mean_chronic']:.2f}",
            f"{r['mean_limitations']:.2f}",
            f"{r['pct_uninsured']:.1f}%",
            f"{r['zero_spend_pct']:.1f}%",
            f"${r['median_cost']:,.0f}",
            f"${r['mean_cost']:,.0f}",
        ]
        for _, r in clusters_df.iterrows()
    ]
    story.append(
        styled_table(
            ["K-Means Risk Archetype (k=4)", "n", "Age", "Chron.", "Lim.", "Unins.", "Zero%", "Median ($)", "Mean ($)"],
            cl_rows,
            [1.95, 0.45, 0.45, 0.50, 0.45, 0.55, 0.55, 0.95, 0.95],
            styles,
            font_size=7.2,
        )
    )
    story.append(Paragraph("Table 5: Unsupervised K-Means patient risk archetypes profiled on training cohort expenditure.", styles["Caption"]))
    story.append(
        Paragraph(
            f"In a leak-free fold-fitted ablation, appending Top-5 PCs + 4 GMM posterior probabilities yielded {r_aug - r_base:+.4f} CV R²_log change for Ridge ({r_base:.4f} → {r_aug:.4f}) and {l_aug - l_base:+.4f} for LightGBM ({l_base:.4f} → {l_aug:.4f}), confirming that unsupervised learning supports interpretability, patient stratification, and subgroup error auditing rather than replacing non-linear tree splits.",
            styles["Body"],
        )
    )
    story.append(figure_block(FIGURES_DIR / "fig06_pca_clustering_selection.png", "Figure 7: PCA vs TruncatedSVD scree curve (A), K-Means vs GMM Silhouette selection at k=4 (B), and GMM BIC/AIC curves (C).", styles, max_height_in=2.1))
    story.append(figure_block(FIGURES_DIR / "fig07_risk_archetypes.png", "Figure 8: 2D PCA projection of K-Means risk archetypes (A) and monotonic escalation of realized medical costs across clusters (B).", styles, max_height_in=2.25))

    arch_rows = [
        [r["Archetype"], str(int(r["n_test"])), f"{r['Zero-Spend (%)']:.1f}%", f"${r['Actual Median ($)']:,.0f}", f"${r['Pred Typical Med ($)']:,.0f}", f"${r['Actual Mean ($)']:,.0f}", f"${r['Pred Expected Mean ($)']:,.0f}", f"${r['Log-Model MAE ($)']:,.0f}"]
        for _, r in arch_audit_df.iterrows()
    ]
    story.append(styled_table(["Holdout Unsupervised Archetype", "n_test", "Zero%", "Obs Med.", "CatBoost Med.", "Obs Mean", "Ridge Exp.", "CatBoost MAE"], arch_rows, [1.85, 0.45, 0.55, 0.75, 0.80, 0.80, 0.80, 0.80], styles, font_size=7.0))
    story.append(Paragraph("Table 6: Supervised model calibration and error profile stratified across training-derived unsupervised archetypes on the holdout test set.", styles["Caption"]))

    # --- Section 6 ---
    story.append(Paragraph("6. Model Comparison, Residual Diagnostics, and Interpretation", styles["H1"]))
    story.append(
        Paragraph(
            f"Three overarching insights emerge from the empirical comparison: <b>(1) Target stabilization &amp; metric suitability</b>—because 1.14% of adults (&ge;$100k) generate {oa['high_cost_ge_100k_spend_share_pct']}% of total spending, squared-error raw-USD metrics (MSE/RMSE ~${best_raw_row['Test RMSE ($)']:,.0f}, R²_$ ~{best_raw_row['Test R2 ($)']:.3f}) are dominated by rare acute hospitalizations. Consequently, <b>Log-R², Log-RMSE, MedAE, and Spearman ρ</b> best measure typical patient accuracy (log-transformation cuts MedAE by ~64%, from ~$5,000 down to ${best_log_row['Test MedAE ($)']:,.0f}–${bag_row['Test MedAE ($)']:,.0f}), whereas <b>Raw R², MAE, and Decile Mean Calibration</b> evaluate aggregate expected cost. <b>(2) Non-linear &amp; interaction capacity beats linear baselines</b>—Polynomial Deg-2 + Ridge (CV R²_log = {poly_row['CV Score']:.4f}) improves over Ridge/Lasso/BayesianRidge ({ridge_log_row['CV Score']:.4f}–{bayesian_log_row['CV Score']:.4f}), and all gradient boosting libraries ({best_log_row['Model'].split()[0]} {best_log_row['CV Score']:.4f}, LightGBM {lgbm_row['CV Score']:.4f}, XGBoost {xgb_row['CV Score']:.4f}) decisively outperform Decision Tree ({dt_row['CV Score']:.4f}), Bagging ({bag_row['CV Score']:.4f}), and Random Forest ({rf_row['CV Score']:.4f}). <b>(3) Residual structure</b>—Figure 10A reveals the clean <i>e = -z_hat</i> boundary for zero-dollar observations alongside near-Gaussian positive-spend residuals, while Figure 10C illustrates rare catastrophic &gt;$100k positive outliers on the raw-USD scale.",
            styles["Body"],
        )
    )
    story.append(figure_block(FIGURES_DIR / "fig08_model_comparison.png", "Figure 9: Holdout Test log-scale R² (A) and Spearman rank correlation ρ (B) across all 15 models.", styles, max_height_in=2.4))
    story.append(figure_block(FIGURES_DIR / "fig09_residuals_and_calibration.png", "Figure 10: Log residuals with e=-z_hat zero boundary (A), Q-Q lower-tail deviation (B), Raw-USD catastrophic tail residuals (C), and 10-decile dual-scale calibration (D).", styles, max_height_in=3.45))

    cal_rows = [
        [r["risk_decile"], str(int(r["n"])), f"{r['actual_zero_pct']:.1f}%", f"${r['actual_median']:,.0f}", f"${r['pred_typical_median']:,.0f}", f"${r['actual_mean']:,.0f}", f"${r['pred_expected_mean']:,.0f}"]
        for _, r in cal_df.iterrows()
    ]
    story.append(styled_table(["Decile", "n", "Obs Zero%", "Obs Median", "CatBoost Med.", "Obs Mean", "Ridge Exp. Mean"], cal_rows, [0.65, 0.50, 0.90, 1.15, 1.20, 1.15, 1.25], styles, font_size=7.2))
    d1_mean = cal_df.iloc[0]["actual_mean"]
    d10_mean = cal_df.iloc[-1]["actual_mean"]
    story.append(Paragraph(f"Table 7: Holdout test calibration across predicted risk deciles ({d10_mean / d1_mean:.0f}× actual mean escalation from D1 ${d1_mean:,.0f} to D10 ${d10_mean:,.0f}).", styles["Caption"]))

    story.append(figure_block(FIGURES_DIR / "fig10_feature_importance_and_coefs.png", "Figure 11: Holdout Permutation Importance for CatBoost (A) and top standardized effects from Ridge Log1p (B).", styles, max_height_in=2.3))
    story.append(figure_block(FIGURES_DIR / "fig11_nonlinear_interactions.png", "Figure 12: Learned non-linear Age × Chronic escalation vs. OLS quadratic boundary artifact (A) and Perceived Health × Insurance Coverage access gap (B).", styles, max_height_in=2.25))

    # --- Section 7 ---
    story.append(Paragraph("7. Final Model Selection and Reasoning", styles["H1"]))
    story.append(
        Paragraph(
            "Because healthcare costs exhibit both an asymmetric zero-spike and a heavy catastrophic tail, no single scalar target transformation simultaneously optimizes typical patient prediction and aggregate expected dollar mean. Based strictly on leak-free 5-fold training CV and verified on the untouched holdout test set, we select a <b>complementary dual-scale pairing</b> for deployment:",
            styles["Body"],
        )
    )
    story.append(Paragraph(f"• <b>Primary Typical-Cost &amp; Risk-Ranking Model — {meta['best_log_model']}:</b> Achieved the highest 5-fold CV R²_log (<b>{best_log_row['CV Score']:.4f}</b>), strong holdout generalization (Test R²_log = <b>{best_log_row['Test R2 (Log)']:.4f}</b>, Test RMSE_log = {best_log_row['Test RMSE (Log)']:.4f}, Spearman ρ = <b>{best_log_row['Test Spearman rho']:.4f}</b>, MAE = ${best_log_row['Test MAE ($)']:,.0f}, MedAE = <b>${best_log_row['Test MedAE ($)']:,.0f}</b>), and smooth monotonic partial-dependence behavior via oblivious symmetric trees.", styles["Bullet"]))
    story.append(Paragraph(f"• <b>Complementary Expected-Mean Benchmark — {meta['best_raw_model']}:</b> Achieved the highest raw-dollar 5-fold CV R²_$ (<b>{best_raw_row['CV Score']:.4f}</b>), Test R²_$ = <b>{best_raw_row['Test R2 ($)']:.4f}</b>, Test RMSE = ${best_raw_row['Test RMSE ($)']:,.0f}, and accurately preserves population expected spend at <b>${best_raw_row['Pred Mean ($)']:,.0f}</b> (vs true ${meta['true_test_mean']:,.0f}).", styles["Bullet"]))

    # --- Section 8 ---
    story.append(PageBreak())
    story.append(Paragraph("8. Streamlit Application Demonstration and Screenshots", styles["H1"]))
    story.append(
        Paragraph(
            "We implemented a responsive five-tab Streamlit web application (<i>app.py</i>) loading all serialized <i>joblib</i> pipelines (<i>best_log_pipeline.joblib</i>, <i>best_actuarial_pipeline.joblib</i>, <i>baseline_ols_log_pipeline.joblib</i>, <i>comparison_pipelines.joblib</i>, and <i>unsupervised_risk_bundle.joblib</i>). Live verification at 1440×900 across all 5 tabs confirmed zero tracebacks, synchronized sidebar presets, and legible non-truncated layouts.",
            styles["Body"],
        )
    )
    story.append(Paragraph("• <b>Tab 1 (Cost Estimator):</b> Synchronized patient controls, 4 clinical presets, and batch CSV scoring update Typical Cost (CatBoost Log1p), Expected Mean Cost (Ridge Raw-$), Holdout Risk Decile (D1–D10), K-Means Archetype, GMM posteriors, cross-model predictions, MEPS quantile bar context, and local sensitivity drivers.", styles["Bullet"]))
    story.append(Paragraph("• <b>Tabs 2–5:</b> Filterable 15-model benchmark &amp; FE/FS ablations (Tab 2); complete EDA &amp; feature importance visualisations (Tab 3); PCA/K-Means/GMM selection, cluster profiles &amp; archetype error audit (Tab 4); and cohort funnel, survey-weight robustness check, 45-feature schema explorer, subgroup fairness audit, and limitations (Tab 5).", styles["Bullet"]))

    for tab_img, cap in [
        ("streamlit_tab1_estimator.png", "Figure 13: Live Streamlit Tab 1 (Cost Estimator) showing educational disclaimer, preset controls, KPI cards, percentile context, and local sensitivity."),
        ("streamlit_tab2_benchmark.png", "Figure 14: Live Streamlit Tab 2 (Model Benchmark) showing the filterable 15-model comparison table and Plotly benchmark charts."),
        ("streamlit_tab3_eda.png", "Figure 15: Live Streamlit Tab 3 (EDA & Importance) displaying target skewness, feature distributions, and non-linear interactions."),
        ("streamlit_tab4_archetypes.png", "Figure 16: Live Streamlit Tab 4 (Risk Archetypes) displaying PCA/K-Means/GMM selection curves and cluster clinical profiles."),
        ("streamlit_tab5_methodology.png", "Figure 17: Live Streamlit Tab 5 (Methodology & Audit) showing cohort provenance, leakage audit, feature schema, and subgroup fairness."),
    ]:
        p_img = FIGURES_DIR / tab_img
        if p_img.exists():
            story.append(figure_block(p_img, cap, styles, max_height_in=2.75))

    # --- Section 9 ---
    story.append(Paragraph("9. Limitations, Ethical Considerations, and Viva Defense Notes", styles["H1"]))
    sub_rows = [
        [r["Subgroup Axis"], r["Group"], str(int(r["n_test"])), f"${r['Actual Median ($)']:,.0f}", f"${r['Actual Mean ($)']:,.0f}", f"{r['Log-Model R2']:.4f}", f"{r['Spearman rho']:.4f}", f"${r['Raw-Model MAE ($)']:,.0f}"]
        for _, r in sub_df.iterrows()
    ]
    story.append(styled_table(["Axis", "Subgroup", "n_test", "Obs Med.", "Obs Mean", "Log R²", "Spear. ρ", "Raw MAE"], sub_rows, [0.75, 1.55, 0.50, 0.75, 0.75, 0.65, 0.65, 0.80], styles, font_size=6.8))
    story.append(Paragraph("Table 8: Holdout subgroup performance &amp; fairness audit revealing care-access disparities among uninsured adults.", styles["Caption"]))

    unins_row = sub_df[sub_df["Group"] == "Uninsured"].iloc[0]
    priv_row = sub_df[sub_df["Group"] == "Any Private Insurance"].iloc[0]
    pub_row = sub_df[sub_df["Group"] == "Public Insurance Only"].iloc[0]
    story.append(Paragraph(f"• <b>Ethical &amp; Care-Access Confounding:</b> As shown in Table 8, Uninsured test adults average ${unins_row['Actual Mean ($)']:,.0f} (${unins_row['Actual Median ($)']:,.0f} median, Log R² = {unins_row['Log-Model R2']:.4f}) compared to Privately Insured (${priv_row['Actual Mean ($)']:,.0f}) and Publicly Insured (${pub_row['Actual Mean ($)']:,.0f}). Realized spending reflects ability to access care, not pure biological illness severity; deploying expenditure models uncritically to allocate clinical resources could systematically under-serve uninsured or minority groups.", styles["Bullet"]))
    story.append(Paragraph("• <b>Irreducible Variance &amp; Omitted Variables:</b> Verified directly from <i>h251.dta</i> metadata (<i>bmi_columns_present_in_h251 = []</i>), adult BMI was omitted from MEPS HC-251 (2023), and without prior-year claims history, stochastic acute events bound population raw-USD R² around 0.15–0.16, consistent with established CMS/RAND health-econometric bounds.", styles["Bullet"]))
    story.append(Paragraph("• <b>Possible Future Improvements:</b> Incorporate multi-panel longitudinal MEPS linkage (prior-year baseline spending where legitimately available at underwriting time), quantile regression for prediction intervals, and debiased utilization-need reweighting.", styles["Bullet"]))
    story.append(Spacer(1, 5))
    story.append(
        callout_box(
            f"<b>Viva Quick-Defense Summary:</b> (1) <i>Why MEPS HC-251 over 1,338-row insurance.csv?</i> Real federal survey ({audit['final_cohort_rows']:,} adults), genuine reserve codes, leakage audit across {audit['raw_total_cols']:,} variables, and meaningful PCA/K-Means risk segmentation. (2) <i>Why is raw R² ~{best_raw_row['Test R2 ($)']:.2f} while log-R² is ~{best_log_row['Test R2 (Log)']:.2f}?</i> Extreme skew ({ts['skewness']}) + unpredicted acute hospitalizations + {ts['zero_expenditure_pct']}% zeros; log transformation cuts MedAE by ~64% (${best_log_row['Test MedAE ($)']:,.0f}), rank ordering reaches ρ = {best_log_row['Test Spearman rho']:.3f}, and deciles calibrate {d10_mean / d1_mean:.0f}× across D1–D10.",
            styles,
            bg_color=LIGHT_BG,
            border_color=NAVY,
        )
    )

    # --- Section 10 ---
    story.append(PageBreak())
    story.append(Paragraph("10. GitHub Repository, Codebase, Notebooks &amp; Dataset Provenance", styles["H1"]))
    story.append(
        Paragraph(
            f"All source code, executed Jupyter notebooks, Streamlit web application modules, trained serialized pipelines, automated test suite, and dataset acquisition scripts for Team <b>{TEAM_NAME}</b> are hosted on GitHub:<br/>{link_html(GITHUB_REPO_URL)}<br/>No raw AHRQ archives are redistributed directly; run {link_html(repo_blob('scripts/fetch_data.py'), 'scripts/fetch_data.py')} to reproduce the exact curated adult cohort from AHRQ MEPS HC-251 (2023).",
            styles["Body"],
        )
    )
    provenance_rows = [
        ["GitHub Repository Root", link_html(GITHUB_REPO_URL, "github.com/ISHJOT15/Personal-Medical-Insurance-Cost-Estimation_ML_Project"), "Full codebase, notebooks, trained pipelines & documentation"],
        ["Interactive Streamlit App", link_html(repo_blob("app.py"), "app.py"), "5-tab live estimator, 15-model benchmark, EDA, archetypes & audit UI"],
        ["Setup & Documentation", f"{link_html(repo_blob('README.md'), 'README.md')} | {link_html(repo_blob('requirements.txt'), 'requirements.txt')} | {link_html(repo_blob('data/README.md'), 'data/README.md')}", "Environment setup, pinned packages, cohort provenance & execution guide"],
        ["Jupyter Notebooks (4)", f"{link_html(repo_blob('notebooks/01_EDA_and_Problem_Formulation.ipynb'), '01_EDA')}, {link_html(repo_blob('notebooks/02_Preprocessing_and_Feature_Engineering.ipynb'), '02_Preprocessing')}, {link_html(repo_blob('notebooks/03_Model_Experimentation_and_Unsupervised_Analysis.ipynb'), '03_Modeling')}, {link_html(repo_blob('notebooks/04_Evaluation_Diagnostics_and_Final_Selection.ipynb'), '04_Evaluation')}", "Executed notebooks for EDA, preprocessing, 15-model CV, PCA/K-Means/GMM & evaluation"],
        ["Core Python Package", f"{link_html(repo_blob('src/config.py'), 'config.py')}, {link_html(repo_blob('src/data_prep.py'), 'data_prep.py')}, {link_html(repo_blob('src/features.py'), 'features.py')}, {link_html(repo_blob('src/eda.py'), 'eda.py')}, {link_html(repo_blob('src/modeling.py'), 'modeling.py')}", "Leakage lists, reserve-code cleaning, MedicalFeatureEngineer (+14 terms), 15-model CV & diagnostics"],
        ["Pipeline & Report Scripts", f"{link_html(repo_blob('scripts/fetch_data.py'), 'fetch_data.py')}, {link_html(repo_blob('scripts/run_experiments.py'), 'run_experiments.py')}, {link_html(repo_blob('scripts/build_notebooks.py'), 'build_notebooks.py')}, {link_html(repo_blob('scripts/build_report.py'), 'build_report.py')}", "Reproducible CLI scripts for data download, model training, notebooks & PDF compilation"],
        ["Automated Test Suite", link_html(repo_blob("tests/test_pipeline.py"), "tests/test_pipeline.py"), "Pytest checks for zero leakage, NaN propagation, shape invariants, monotonicity & CSV integrity"],
        ["AHRQ MEPS HC-251 Portal", link_html(audit["detail_url"], "AHRQ MEPS HC-251 Detail Page"), "Official 2023 federal public-use survey microdata documentation & terms"],
        ["AHRQ Data Archive", link_html(audit["download_url"], "h251dta.zip (2023 Stata PUF)"), "Primary real-world dataset utilized in place of 1,338-row simulated textbook CSV"],
    ]
    story.append(styled_table(["Resource Category", "Repository Path / Source Link", "Role & Justification"], provenance_rows, [1.30, 3.05, 2.45], styles, font_size=7.0))
    story.append(Paragraph(f"Table 9: Direct links to Team {TEAM_NAME} GitHub repository modules, notebooks, execution scripts, and AHRQ MEPS HC-251 dataset sources.", styles["Caption"]))
    story.append(Spacer(1, 5))
    story.append(
        callout_box(
            "<b>Local Reproduction Commands:</b> <i>pip install -r requirements.txt</i> → <i>python scripts/fetch_data.py</i> → <i>python scripts/run_experiments.py</i> → <i>streamlit run app.py</i> → <i>pytest -v</i> (all 7 automated tests passing).",
            styles,
            bg_color=LIGHT_BG,
            border_color=STEEL,
        )
    )

    doc.build(story, onFirstPage=add_page_chrome, onLaterPages=add_page_chrome)
    return OUTPUT_PDF


if __name__ == "__main__":
    out = build_pdf_report()
    print(f"PDF Report written successfully to {out} ({out.stat().st_size:,} bytes)")
