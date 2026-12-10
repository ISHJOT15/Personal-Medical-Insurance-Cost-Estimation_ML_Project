"""Exploratory Data Analysis utilities and high-DPI figure generation for MEPS 2023."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import (
    CHRONIC_BINARY_COLS,
    FEATURE_DISPLAY_NAMES,
    FIGURES_DIR,
    LIMITATION_BINARY_COLS,
    REPORTS_DIR,
    TARGET_COL,
    VALUE_LABELS,
)

sns.set_theme(style="whitegrid", context="paper", font_scale=1.08)
PALETTE = ["#1f4e78", "#2e75b6", "#d95f02", "#7570b3", "#1b9e77", "#e7298a"]


def compute_eda_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create temporary derived analytical columns for EDA visualization (not fitted)."""
    eda = df.copy()
    eda["chronic_count"] = eda[CHRONIC_BINARY_COLS].fillna(0).sum(axis=1).astype(int)
    eda["limitation_count"] = eda[LIMITATION_BINARY_COLS].fillna(0).sum(axis=1).astype(int)
    eda["log1p_totexp"] = np.log1p(eda[TARGET_COL])
    eda["has_expenditure"] = (eda[TARGET_COL] > 0).astype(int)
    eda["age_group"] = pd.cut(
        eda["AGE23X"],
        bins=[17, 34, 49, 64, 120],
        labels=["18-34", "35-49", "50-64", "65+"],
    )
    eda["chronic_tier"] = pd.cut(
        eda["chronic_count"],
        bins=[-1, 0, 2, 20],
        labels=["0 Conditions", "1-2 Conditions", "3+ Conditions"],
    )
    return eda


def generate_eda_figures(df: pd.DataFrame, out_dir: Path | None = None) -> Dict:
    """Create all EDA figures and export structured EDA observations JSON."""
    if out_dir is None:
        out_dir = FIGURES_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    eda = compute_eda_features(df)

    # 1. Target Distribution (Raw vs Log1p vs Tail Concentration)
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5), dpi=300)
    raw_capped = eda[TARGET_COL].clip(upper=eda[TARGET_COL].quantile(0.99))
    sns.histplot(raw_capped, bins=50, kde=False, color=PALETTE[0], ax=axes[0], edgecolor="white", linewidth=0.4)
    axes[0].axvline(eda[TARGET_COL].median(), color="#d95f02", linestyle="--", linewidth=1.8, label=f"Median: ${eda[TARGET_COL].median():,.0f}")
    axes[0].axvline(eda[TARGET_COL].mean(), color="#1b9e77", linestyle="-.", linewidth=1.8, label=f"Mean: ${eda[TARGET_COL].mean():,.0f}")
    axes[0].set_title(f"A. Raw Expenditure (Capped 99th Pct=${eda[TARGET_COL].quantile(0.99)/1000:.1f}k)", fontweight="bold")
    axes[0].set_xlabel("Annual Medical Expenditure TOTEXP23 (USD)")
    axes[0].set_ylabel("Number of Adults")
    axes[0].legend(frameon=True, fontsize=8.2)

    pos_log = eda.loc[eda[TARGET_COL] > 0, "log1p_totexp"]
    sns.histplot(eda["log1p_totexp"], bins=45, stat="density", color=PALETTE[1], alpha=0.75, ax=axes[1], edgecolor="white", linewidth=0.4, label=f"All Adults (n={len(eda):,})")
    sns.kdeplot(pos_log, color="#d95f02", linewidth=2.2, ax=axes[1], label=f"Positive KDE ({(eda[TARGET_COL]>0).mean()*100:.1f}%)")
    axes[1].set_title("B. Log-Transformed log(1 + TOTEXP23)", fontweight="bold")
    axes[1].set_xlabel("log(1 + TOTEXP23)")
    axes[1].set_ylabel("Density")
    axes[1].annotate(
        f"Zero-Spend Spike\n{(eda[TARGET_COL]==0).mean()*100:.1f}% (n={(eda[TARGET_COL]==0).sum():,})",
        xy=(0.25, 0.36),
        xytext=(1.7, 0.35),
        arrowprops={"arrowstyle": "->", "color": "#c0392b", "lw": 1.4},
        fontsize=8.5,
        fontweight="bold",
        color="#c0392b",
    )
    axes[1].legend(frameon=True, fontsize=8.0)

    # Panel C: Expenditure Concentration by Cohort Percentile Tier (Outliers & Tail Risk)
    y_sorted = np.sort(eda[TARGET_COL].values)
    total_spend = y_sorted.sum()
    tiers = [
        ("Bottom 50%", y_sorted[: int(0.50 * len(y_sorted))].sum() / total_spend * 100),
        ("50th–90th Pct", y_sorted[int(0.50 * len(y_sorted)) : int(0.90 * len(y_sorted))].sum() / total_spend * 100),
        ("Top 10% (90–99th)", y_sorted[int(0.90 * len(y_sorted)) : int(0.99 * len(y_sorted))].sum() / total_spend * 100),
        ("Top 1% Outliers", y_sorted[int(0.99 * len(y_sorted)) :].sum() / total_spend * 100),
    ]
    t_names, t_shares = zip(*tiers)
    bars_c = axes[2].bar(t_names, t_shares, color=[PALETTE[4], PALETTE[1], PALETTE[2], "#c0392b"], edgecolor="white")
    for b, sh in zip(bars_c, t_shares):
        axes[2].text(b.get_x() + b.get_width() / 2, sh + 1.0, f"{sh:.1f}%", ha="center", fontsize=8.5, fontweight="bold")
    axes[2].set_ylim(0, max(t_shares) * 1.18)
    axes[2].set_title("C. Total Dollar Concentration (Catastrophic Tail)", fontweight="bold")
    axes[2].set_ylabel("Share of Total Cohort Spend (%)")
    axes[2].tick_params(axis="x", labelsize=8.2)

    fig.tight_layout()
    fig.savefig(out_dir / "fig01_target_distribution.png", bbox_inches="tight")
    plt.close(fig)

    # 2. AHRQ Reserve-Code Missingness
    miss_df = (
        df.isna().sum()
        .loc[lambda s: s > 0]
        .sort_values(ascending=True)
        .to_frame(name="missing_count")
    )
    miss_df["missing_pct"] = miss_df["missing_count"] / len(df) * 100
    top_miss = miss_df.tail(18)

    fig, ax = plt.subplots(figsize=(9.5, 5.0), dpi=300)
    bars = ax.barh(top_miss.index, top_miss["missing_pct"], color=PALETTE[1], edgecolor="white")
    for bar, cnt in zip(bars, top_miss["missing_count"]):
        w = bar.get_width()
        ax.text(w + 0.04, bar.get_y() + bar.get_height() / 2, f"{w:.2f}% ({cnt})", va="center", fontsize=8.5)
    ax.set_xlim(0, top_miss["missing_pct"].max() * 1.25)
    ax.set_xlabel("Missing Rate After Decoding AHRQ Reserve Codes {-1, -7, -8, -15} (%)")
    ax.set_title("Top Features with Missing Values (All < 1.9% After Adult Cohort Filtering)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "fig02_missingness_profile.png", bbox_inches="tight")
    plt.close(fig)

    # 2b. Core Predictor Feature Distributions (Demographics, Income, Chronic Conditions, Health)
    fig, axes = plt.subplots(2, 2, figsize=(13.4, 8.2), dpi=300)
    age_cov = eda.copy()
    age_cov["Coverage"] = age_cov["INSCOV23"].map(VALUE_LABELS["INSCOV23"])
    sns.histplot(
        data=age_cov,
        x="AGE23X",
        hue="Coverage",
        bins=28,
        multiple="stack",
        palette=[PALETTE[0], PALETTE[4], PALETTE[2]],
        edgecolor="white",
        linewidth=0.35,
        ax=axes[0, 0],
    )
    axes[0, 0].set_title("A. Adult Age Distribution by Insurance Regime", fontweight="bold")
    axes[0, 0].set_xlabel("Age (Years, AGE23X)")
    axes[0, 0].set_ylabel("Count of Adults")

    faminc_k = eda["FAMINC23"].clip(upper=eda["FAMINC23"].quantile(0.99)) / 1000.0
    sns.histplot(faminc_k, bins=38, color=PALETTE[1], edgecolor="white", linewidth=0.35, ax=axes[0, 1])
    axes[0, 1].axvline(eda["FAMINC23"].median() / 1000.0, color="#d95f02", linestyle="--", linewidth=1.8, label=f"Median: ${eda['FAMINC23'].median():,.0f}")
    axes[0, 1].set_title("B. Family Income Distribution (Capped 99th Pct; Min -$230)", fontweight="bold")
    axes[0, 1].set_xlabel("Family Income (Thousands USD)")
    axes[0, 1].set_ylabel("Count of Adults")
    axes[0, 1].legend(frameon=True)

    chron_prev = (eda[CHRONIC_BINARY_COLS].mean() * 100.0).sort_values(ascending=True).tail(10)
    chron_labels = [FEATURE_DISPLAY_NAMES.get(c, c) for c in chron_prev.index]
    bars_ch = axes[1, 0].barh(chron_labels, chron_prev.values, color=PALETTE[0], edgecolor="white")
    for b, val in zip(bars_ch, chron_prev.values):
        axes[1, 0].text(val + 0.5, b.get_y() + b.get_height() / 2, f"{val:.1f}%", va="center", fontsize=8.2)
    axes[1, 0].set_xlim(0, chron_prev.max() * 1.18)
    axes[1, 0].set_title("C. Prevalence of Top 10 Diagnosed Chronic Conditions", fontweight="bold")
    axes[1, 0].set_xlabel("Adult Cohort Prevalence (%)")

    rth_counts = eda["RTHLTH31"].dropna().astype(int).map(VALUE_LABELS["RTHLTH31"]).value_counts()
    rth_order = [VALUE_LABELS["RTHLTH31"][i] for i in [1, 2, 3, 4, 5]]
    rth_counts = rth_counts.reindex(rth_order)
    bars_r = axes[1, 1].bar(rth_counts.index, rth_counts.values / len(eda) * 100, color=[PALETTE[4], PALETTE[1], PALETTE[0], PALETTE[2], "#c0392b"], edgecolor="white")
    for b, val in zip(bars_r, rth_counts.values / len(eda) * 100):
        axes[1, 1].text(b.get_x() + b.get_width() / 2, val + 0.6, f"{val:.1f}%", ha="center", fontsize=8.3)
    axes[1, 1].set_ylim(0, (rth_counts.values / len(eda) * 100).max() * 1.18)
    axes[1, 1].set_title("D. Early-Year Perceived Physical Health (RTHLTH31)", fontweight="bold")
    axes[1, 1].set_ylabel("Share of Adults (%)")
    axes[1, 1].tick_params(axis="x", labelsize=8.3)

    fig.tight_layout()
    fig.savefig(out_dir / "fig02b_feature_distributions.png", bbox_inches="tight")
    plt.close(fig)

    # 3. Non-linear Age x Chronic Burden Interaction
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.8), dpi=300)
    age_chron = (
        eda.groupby(["age_group", "chronic_tier"], observed=True)[TARGET_COL]
        .agg(mean="mean", median="median", count="count")
        .reset_index()
    )
    for tier, color in zip(["0 Conditions", "1-2 Conditions", "3+ Conditions"], [PALETTE[4], PALETTE[1], PALETTE[2]]):
        sub = age_chron[age_chron["chronic_tier"] == tier]
        axes[0].plot(sub["age_group"].astype(str), sub["mean"], marker="o", linewidth=2.3, color=color, label=f"{tier} (Mean)")
        axes[0].plot(sub["age_group"].astype(str), sub["median"], marker="s", linestyle="--", linewidth=1.5, alpha=0.8, color=color, label=f"{tier} (Median)")
    axes[0].set_title("A. Non-Linear Cost Escalation: Age × Chronic Burden", fontweight="bold")
    axes[0].set_xlabel("Age Bracket (Years)")
    axes[0].set_ylabel("Annual Expenditure (USD)")
    axes[0].legend(fontsize=7.8, ncol=2, frameon=True)

    eda["chronic_capped"] = eda["chronic_count"].clip(upper=6)
    chron_grp = (
        eda.groupby("chronic_capped")
        .agg(mean_exp=(TARGET_COL, "mean"), median_exp=(TARGET_COL, "median"), zero_pct=("has_expenditure", lambda s: (1 - s.mean()) * 100), n=(TARGET_COL, "count"))
        .reset_index()
    )
    x_lbls = [f"{int(v)}" if v < 6 else "6+" for v in chron_grp["chronic_capped"]]
    axes[1].bar(x_lbls, chron_grp["mean_exp"], color=PALETTE[0], alpha=0.85, label="Mean Cost ($)")
    axes[1].plot(x_lbls, chron_grp["median_exp"], color="#d95f02", marker="o", linewidth=2.2, label="Median Cost ($)")
    ax2 = axes[1].twinx()
    ax2.plot(x_lbls, chron_grp["zero_pct"], color="#1b9e77", marker="^", linestyle=":", linewidth=2.0, label="Zero-Spend %")
    ax2.set_ylabel("Zero-Expenditure Share (%)", color="#1b9e77")
    ax2.set_ylim(-1, chron_grp["zero_pct"].max() * 1.18)
    ax2.grid(False)
    axes[1].set_title("B. Multimorbidity Escalation & Zero-Spend Collapse", fontweight="bold")
    axes[1].set_xlabel("Number of Diagnosed Chronic Conditions")
    axes[1].set_ylabel("Annual Expenditure (USD)")
    lines1, labels1 = axes[1].get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    axes[1].legend(lines1 + lines2, labels1 + labels2, loc="upper center", fontsize=8.3, frameon=True)
    fig.tight_layout()
    fig.savefig(out_dir / "fig03_age_chronic_nonlinearity.png", bbox_inches="tight")
    plt.close(fig)

    # 4. Insurance Coverage, Perceived Health x Limitation, Lifestyle
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.5), dpi=300)

    cov_df = eda.copy()
    cov_df["Coverage"] = cov_df["INSCOV23"].map(VALUE_LABELS["INSCOV23"])
    cov_stats = cov_df.groupby("Coverage")[TARGET_COL].agg(["mean", "median"]).reindex(["Any Private Insurance", "Public Insurance Only", "Uninsured"])
    x_pos = np.arange(len(cov_stats))
    axes[0].bar(x_pos - 0.18, cov_stats["mean"], width=0.35, color=PALETTE[0], label="Mean")
    axes[0].bar(x_pos + 0.18, cov_stats["median"], width=0.35, color=PALETTE[2], label="Median")
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(["Private", "Public Only", "Uninsured"], fontsize=9)
    axes[0].set_title("A. Expenditure by Coverage Regime", fontweight="bold")
    axes[0].set_ylabel("Annual Expenditure (USD)")
    axes[0].legend(fontsize=8.5)

    hlth_df = eda.dropna(subset=["RTHLTH31", "ANYLMI23"]).copy()
    hlth_df["Health"] = hlth_df["RTHLTH31"].astype(int).map({1: "1:Exc", 2: "2:VGood", 3: "3:Good", 4: "4:Fair", 5: "5:Poor"})
    hlth_df["AnyLim"] = hlth_df["ANYLMI23"].map({0.0: "No Functional Lim.", 1.0: "Has Functional Lim."})
    hlth_grp = hlth_df.groupby(["Health", "AnyLim"])[TARGET_COL].mean().unstack()
    hlth_grp.plot(kind="line", marker="o", linewidth=2.1, ax=axes[1], color=[PALETTE[1], PALETTE[2]])
    axes[1].set_title("B. Perceived Health × Functional Limit.", fontweight="bold")
    axes[1].set_xlabel("Early-Year Perceived Health (RTHLTH31)")
    axes[1].set_ylabel("Mean Expenditure (USD)")
    axes[1].legend(fontsize=8)

    life_df = eda.dropna(subset=["PHYEXE53", "OFTSMK53"]).copy()
    life_df["Exercise"] = life_df["PHYEXE53"].map({1.0: "Exercises 5x/wk", 0.0: "No 5x/wk Exercise"})
    life_df["Smoking"] = life_df["OFTSMK53"].astype(int).map({1: "Daily", 2: "Some Days", 3: "Non-Smoker"})
    life_grp = life_df.groupby(["Smoking", "Exercise"])[TARGET_COL].median().unstack().reindex(["Daily", "Some Days", "Non-Smoker"])
    life_grp.plot(kind="bar", ax=axes[2], color=[PALETTE[4], PALETTE[3]])
    axes[2].set_title("C. Median Cost: Smoking × Exercise", fontweight="bold")
    axes[2].set_xlabel("Smoking Status")
    axes[2].set_ylabel("Median Expenditure (USD)")
    axes[2].tick_params(axis="x", rotation=0)
    axes[2].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_dir / "fig04_coverage_health_lifestyle.png", bbox_inches="tight")
    plt.close(fig)

    # 5. Spearman Rank Correlation Heatmap
    corr_cols = [
        TARGET_COL,
        "log1p_totexp",
        "AGE23X",
        "chronic_count",
        "limitation_count",
        "RTHLTH31",
        "MNHLTH31",
        "HIBPDX",
        "CHOLDX",
        "DIABDX_M18",
        "ARTHDX",
        "MCREV23",
        "UNINS23",
        "PHYEXE53",
        "POVLEV23",
    ]
    corr_mat = eda[corr_cols].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(10.5, 8.2), dpi=300)
    mask = np.triu(np.ones_like(corr_mat, dtype=bool), k=1)
    sns.heatmap(
        corr_mat,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        vmin=-0.6,
        vmax=0.85,
        linewidths=0.4,
        annot_kws={"size": 7.8},
        ax=ax,
    )
    ax.set_title("Spearman Rank Correlation Matrix (Key Predictors & Target)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "fig05_spearman_correlation.png", bbox_inches="tight")
    plt.close(fig)

    # Save structured EDA summary JSON for Streamlit & report verification
    eda_summary = {
        "n_adults": int(len(eda)),
        "tail_concentration_pct": {name: round(float(val), 2) for name, val in tiers},
        "chronic_count_distribution": {str(int(k)): int(v) for k, v in eda["chronic_capped"].value_counts().sort_index().items()},
        "zero_spend_by_chronic_tier": {
            str(k): round(float((g[TARGET_COL] == 0).mean() * 100), 2)
            for k, g in eda.groupby("chronic_tier", observed=True)
        },
        "mean_exp_by_chronic_tier": {
            str(k): round(float(v), 2)
            for k, v in eda.groupby("chronic_tier", observed=True)[TARGET_COL].mean().items()
        },
        "median_exp_by_chronic_tier": {
            str(k): round(float(v), 2)
            for k, v in eda.groupby("chronic_tier", observed=True)[TARGET_COL].median().items()
        },
        "coverage_summary": {
            k: {
                "count": int(g[TARGET_COL].count()),
                "zero_pct": round(float((g[TARGET_COL] == 0).mean() * 100), 2),
                "median": round(float(g[TARGET_COL].median()), 2),
                "mean": round(float(g[TARGET_COL].mean()), 2),
            }
            for k, g in cov_df.groupby("Coverage")
        },
        "top_spearman_correlations_with_totexp": {
            col: round(float(val), 4)
            for col, val in corr_mat[TARGET_COL].drop([TARGET_COL, "log1p_totexp"]).sort_values(key=abs, ascending=False).items()
        },
    }
    (REPORTS_DIR / "eda_summary.json").write_text(json.dumps(eda_summary, indent=2), encoding="utf-8")
    return eda_summary


if __name__ == "__main__":
    from src.data_prep import load_curated_dataset

    data = load_curated_dataset()
    summary = generate_eda_figures(data)
    print("EDA complete. Summary keys:", list(summary.keys()))
    print(json.dumps(summary, indent=2))
