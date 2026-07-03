"""
eif5a_plots.py
--------------
Plot library for the hypusine-focused analysis pipeline.

All plots use log10(hypusine) on the y-axis. Color palette mirrors the
previous pipeline so existing report styling carries over.
"""

from __future__ import annotations
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl

from eif5a_cohorts import RISK_ALLELE_SNPS


# ---------------------------------------------------------------------------
# Global styling
# ---------------------------------------------------------------------------

mpl.rcParams.update({
    "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
    "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9,
    "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
    "axes.spines.top": False, "axes.spines.right": False,
})

CANCER_COLOR = "#C0392B"
CONTROL_COLOR = "#2980B9"
CARRIER_COLOR = "#C0392B"
NONCARRIER_COLOR = "#27AE60"
NEUTRAL = "#7F8C8D"
HIGH_COLOR = "#C0392B"
LOW_COLOR = "#27AE60"


# ---------------------------------------------------------------------------
# Phase 1: cases vs controls + distribution overview
# ---------------------------------------------------------------------------

def plot_cases_vs_controls(tier1_df, summary, output_path):
    """Two-panel: histogram + boxplot of log10(hypusine) by Class."""
    sub = tier1_df.dropna(subset=["log10_hypusine"]).copy()
    is_case = sub["Class"].str.contains("Cancer", case=False, na=False)
    cases = sub.loc[is_case, "log10_hypusine"].values
    controls = sub.loc[~is_case & sub["Class"].str.contains(
        "Control", case=False, na=False), "log10_hypusine"].values

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    ax = axes[0]
    bins = np.linspace(min(cases.min(), controls.min()),
                       max(cases.max(), controls.max()), 35)
    ax.hist(controls, bins=bins, alpha=0.55, color=CONTROL_COLOR,
            label=f"Controls (n={len(controls)})", edgecolor="white")
    ax.hist(cases, bins=bins, alpha=0.55, color=CANCER_COLOR,
            label=f"Cases (n={len(cases)})", edgecolor="white")
    ax.set_xlabel("log10(hypusine intensity)")
    ax.set_ylabel("count")
    ax.set_title("Distribution of plasma hypusine")
    ax.legend(frameon=False)

    ax = axes[1]
    bp = ax.boxplot([controls, cases], labels=["Controls", "Cases"],
                    widths=0.55, patch_artist=True, showfliers=False)
    for patch, color in zip(bp['boxes'], [CONTROL_COLOR, CANCER_COLOR]):
        patch.set_facecolor(color)
        patch.set_alpha(0.65)
    for med in bp['medians']:
        med.set_color('black')
    # Overlay jittered points
    for i, arr in enumerate([controls, cases], start=1):
        x = np.random.normal(i, 0.06, size=len(arr))
        ax.scatter(x, arr, alpha=0.4, s=10,
                   color=CONTROL_COLOR if i == 1 else CANCER_COLOR,
                   edgecolor='none')
    ax.set_ylabel("log10(hypusine intensity)")
    title = "Cases vs Controls"
    if summary is not None:
        title += (f"  ·  MW p = {summary['mannwhitney_p']:.2e}  "
                  f"δ = {summary['cliffs_delta']:+.2f} ({summary['effect']})")
    ax.set_title(title)

    plt.suptitle("Phase 1 · Plasma hypusine distribution", y=1.02, fontsize=12)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


# ---------------------------------------------------------------------------
# Phase 2: genotype × hypusine
# ---------------------------------------------------------------------------

def plot_any_carrier(tier1_df, any_carrier_df, output_path):
    """Boxplots of log10(hyp) for any-carrier vs non-carrier, faceted by cohort."""
    cohorts = ["all", "cases", "controls"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.5), sharey=True)

    for ax, cohort in zip(axes, cohorts):
        if cohort == "all":
            sub = tier1_df
        elif cohort == "cases":
            sub = tier1_df[tier1_df["Class"].str.contains("Cancer", case=False, na=False)]
        else:
            sub = tier1_df[tier1_df["Class"].str.contains("Control", case=False, na=False)]

        sub = sub.dropna(subset=["log10_hypusine", "any_carrier_3snp"])
        sub = sub[sub["any_carrier_3snp"].isin([0, 1])]
        carriers = sub.loc[sub["any_carrier_3snp"] == 1, "log10_hypusine"].values
        noncar = sub.loc[sub["any_carrier_3snp"] == 0, "log10_hypusine"].values

        bp = ax.boxplot([noncar, carriers],
                        labels=[f"Non-carrier\n(n={len(noncar)})",
                                f"Carrier\n(n={len(carriers)})"],
                        widths=0.55, patch_artist=True, showfliers=False)
        for patch, color in zip(bp['boxes'], [NONCARRIER_COLOR, CARRIER_COLOR]):
            patch.set_facecolor(color)
            patch.set_alpha(0.6)
        for med in bp['medians']:
            med.set_color('black')
        for i, arr in enumerate([noncar, carriers], start=1):
            if len(arr):
                x = np.random.normal(i, 0.07, size=len(arr))
                ax.scatter(x, arr, alpha=0.4, s=10,
                           color=NONCARRIER_COLOR if i == 1 else CARRIER_COLOR,
                           edgecolor='none')

        # Annotation from results DataFrame
        if any_carrier_df is not None and len(any_carrier_df) > 0:
            row = any_carrier_df[any_carrier_df["cohort"] == cohort]
            if len(row) > 0:
                r = row.iloc[0]
                ax.set_title(
                    f"{cohort.title()}  ·  MW p = {r['mannwhitney_p']:.2e}\n"
                    f"δ = {r['cliffs_delta']:+.2f} ({r['effect']})  "
                    f"fold = {r['median_fold_change_raw']:.2f}×"
                )
            else:
                ax.set_title(cohort.title())
        else:
            ax.set_title(cohort.title())
        ax.set_ylabel("log10(hypusine)" if cohort == "all" else "")

    plt.suptitle("Any-carrier (≥1 risk allele, 3-SNP) vs non-carrier",
                 y=1.02, fontsize=12)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def plot_per_snp_carrier(tier1_df, per_snp_df, output_path, cohort="cases"):
    """For one cohort, per-SNP carrier vs non-carrier boxplots in a row."""
    if cohort == "cases":
        sub_all = tier1_df[tier1_df["Class"].str.contains("Cancer", case=False, na=False)]
    elif cohort == "controls":
        sub_all = tier1_df[tier1_df["Class"].str.contains("Control", case=False, na=False)]
    else:
        sub_all = tier1_df

    fig, axes = plt.subplots(1, len(RISK_ALLELE_SNPS),
                             figsize=(3 * len(RISK_ALLELE_SNPS), 4.5),
                             sharey=True)
    if len(RISK_ALLELE_SNPS) == 1:
        axes = [axes]

    rows = (per_snp_df[per_snp_df["cohort"] == cohort]
            if per_snp_df is not None and len(per_snp_df) > 0
            else pd.DataFrame())

    for ax, snp in zip(axes, RISK_ALLELE_SNPS):
        cc = f"{snp}_carrier"
        if cc not in sub_all.columns:
            ax.set_title(f"{snp}\n(missing)")
            ax.axis('off')
            continue
        sub = sub_all.dropna(subset=["log10_hypusine", cc])
        sub = sub[sub[cc].isin([0, 1])]
        carriers = sub.loc[sub[cc] == 1, "log10_hypusine"].values
        noncar = sub.loc[sub[cc] == 0, "log10_hypusine"].values

        bp = ax.boxplot([noncar, carriers],
                        labels=[f"−\n(n={len(noncar)})",
                                f"+\n(n={len(carriers)})"],
                        widths=0.55, patch_artist=True, showfliers=False)
        for patch, color in zip(bp['boxes'], [NONCARRIER_COLOR, CARRIER_COLOR]):
            patch.set_facecolor(color)
            patch.set_alpha(0.6)
        for med in bp['medians']:
            med.set_color('black')

        title = snp
        if len(rows) > 0:
            r_match = rows[rows["snp"] == snp]
            if len(r_match) > 0:
                r = r_match.iloc[0]
                title = (f"{snp}\np = {r['mannwhitney_p']:.2e}  "
                         f"δ = {r['cliffs_delta']:+.2f}")
        ax.set_title(title, fontsize=10)
        ax.set_ylabel("log10(hypusine)" if snp == RISK_ALLELE_SNPS[0] else "")

    plt.suptitle(f"Per-SNP carrier vs non-carrier  ·  {cohort}",
                 y=1.02, fontsize=12)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def plot_dose_response(tier1_df, summary_df, grouped_df, output_path,
                        risk_col="risk_alleles_3snp", cohort="cases"):
    """Scatter (jittered) + grouped boxplot of log10(hyp) by risk allele count."""
    if cohort == "cases":
        sub_all = tier1_df[tier1_df["Class"].str.contains("Cancer", case=False, na=False)]
    elif cohort == "controls":
        sub_all = tier1_df[tier1_df["Class"].str.contains("Control", case=False, na=False)]
    else:
        sub_all = tier1_df

    sub = sub_all.dropna(subset=["log10_hypusine", risk_col])
    if len(sub) < 10:
        return

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    # Left: scatter with jitter + linear trend
    ax = axes[0]
    jitter = np.random.normal(0, 0.08, size=len(sub))
    ax.scatter(sub[risk_col] + jitter, sub["log10_hypusine"],
               alpha=0.45, color=CANCER_COLOR if cohort != "controls" else CONTROL_COLOR,
               edgecolor='none', s=18)
    # Trend line
    x = sub[risk_col].values.astype(float)
    y = sub["log10_hypusine"].values.astype(float)
    if len(x) > 5:
        m, b = np.polyfit(x, y, 1)
        xs = np.linspace(x.min(), x.max(), 50)
        ax.plot(xs, m * xs + b, color='black', alpha=0.5, lw=1.2)
    ax.set_xlabel(f"{risk_col} (risk allele count)")
    ax.set_ylabel("log10(hypusine)")

    title = f"Dose-response · {cohort}"
    if summary_df is not None and len(summary_df) > 0:
        r = summary_df[(summary_df["cohort"] == cohort) &
                       (summary_df["risk_col"] == risk_col)]
        if len(r) > 0:
            r = r.iloc[0]
            title += f"\nρ = {r['spearman_rho']:+.3f}  p = {r['spearman_p']:.2e}"
    ax.set_title(title)

    # Right: grouped boxplot 0 / 1 / 2 / 3+
    ax = axes[1]
    bins = [-0.5, 0.5, 1.5, 2.5, 100]
    labels = ["0", "1", "2", "3+"]
    sub = sub.copy()
    sub["risk_group"] = pd.cut(sub[risk_col], bins=bins, labels=labels)
    groups = [sub.loc[sub["risk_group"] == lab, "log10_hypusine"].values
              for lab in labels]
    bp = ax.boxplot(groups,
                    labels=[f"{lab}\n(n={len(g)})" for lab, g in zip(labels, groups)],
                    widths=0.55, patch_artist=True, showfliers=False)
    for patch in bp['boxes']:
        patch.set_facecolor(NEUTRAL)
        patch.set_alpha(0.5)
    for med in bp['medians']:
        med.set_color('black')
    for i, arr in enumerate(groups, start=1):
        if len(arr):
            x = np.random.normal(i, 0.07, size=len(arr))
            ax.scatter(x, arr, alpha=0.4, s=10, color=NEUTRAL, edgecolor='none')
    ax.set_xlabel("risk allele count")
    ax.set_ylabel("log10(hypusine)")

    title2 = "Grouped"
    if summary_df is not None and len(summary_df) > 0:
        r = summary_df[(summary_df["cohort"] == cohort) &
                       (summary_df["risk_col"] == risk_col)]
        if len(r) > 0:
            r = r.iloc[0]
            title2 += f"  ·  Kruskal p = {r['kruskal_p']:.2e}"
    ax.set_title(title2)

    plt.suptitle(f"Phase 2 · Risk allele dose-response ({risk_col})",
                 y=1.02, fontsize=12)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def plot_per_genotype(tier1_df, per_genotype_summary, per_genotype_tables,
                      output_path, cohort="cases"):
    """For each SNP, boxplot of log10(hyp) across 3 genotype calls."""
    if cohort == "cases":
        sub_all = tier1_df[tier1_df["Class"].str.contains("Cancer", case=False, na=False)]
    elif cohort == "controls":
        sub_all = tier1_df[tier1_df["Class"].str.contains("Control", case=False, na=False)]
    else:
        sub_all = tier1_df

    fig, axes = plt.subplots(1, len(RISK_ALLELE_SNPS),
                             figsize=(3 * len(RISK_ALLELE_SNPS), 4.5),
                             sharey=True)
    if len(RISK_ALLELE_SNPS) == 1:
        axes = [axes]

    for ax, snp in zip(axes, RISK_ALLELE_SNPS):
        call_col = f"{snp}_call"
        if call_col not in sub_all.columns:
            ax.set_title(f"{snp}\n(missing)")
            ax.axis('off')
            continue
        sub = sub_all.dropna(subset=["log10_hypusine", call_col]).copy()
        sub[call_col] = sub[call_col].astype(str).str.strip()
        sub = sub[sub[call_col] != ""]
        if len(sub) < 5:
            ax.set_title(f"{snp}\n(n<5)")
            ax.axis('off')
            continue

        genos = sorted(sub[call_col].unique())
        groups = [sub.loc[sub[call_col] == g, "log10_hypusine"].values for g in genos]
        bp = ax.boxplot(groups,
                        labels=[f"{g}\n(n={len(arr)})" for g, arr in zip(genos, groups)],
                        widths=0.55, patch_artist=True, showfliers=False)
        for patch in bp['boxes']:
            patch.set_facecolor(NEUTRAL)
            patch.set_alpha(0.5)
        for med in bp['medians']:
            med.set_color('black')
        for i, arr in enumerate(groups, start=1):
            if len(arr):
                x = np.random.normal(i, 0.07, size=len(arr))
                ax.scatter(x, arr, alpha=0.4, s=10, color=NEUTRAL, edgecolor='none')

        title = snp
        if per_genotype_summary is not None and len(per_genotype_summary) > 0:
            r_match = per_genotype_summary[
                (per_genotype_summary["cohort"] == cohort) &
                (per_genotype_summary["snp"] == snp)
            ]
            if len(r_match) > 0:
                r = r_match.iloc[0]
                title = f"{snp}\nKruskal p = {r['kruskal_p']:.2e}"
        ax.set_title(title, fontsize=10)
        ax.set_ylabel("log10(hypusine)" if snp == RISK_ALLELE_SNPS[0] else "")

    plt.suptitle(f"Per-genotype log10(hypusine)  ·  {cohort}",
                 y=1.02, fontsize=12)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


# ---------------------------------------------------------------------------
# Phase 3: hypusine × aggression
# ---------------------------------------------------------------------------

def plot_hyp_vs_continuous_aggression(tier2_df, corr_df, output_path):
    """Scatter panels of log10(hyp) vs each continuous aggression measure."""
    if corr_df is None or len(corr_df) == 0:
        return
    measures = corr_df["measure"].tolist()
    n = len(measures)
    cols = min(3, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 3.6 * rows),
                             squeeze=False)

    for i, measure in enumerate(measures):
        r, c = divmod(i, cols)
        ax = axes[r][c]
        if measure == "log10_psa_ngml":
            x = np.log10(pd.to_numeric(tier2_df["psa_ngml"], errors='coerce').where(
                pd.to_numeric(tier2_df["psa_ngml"], errors='coerce') > 0))
        else:
            x = pd.to_numeric(tier2_df[measure], errors='coerce') if measure in tier2_df.columns else None
        if x is None:
            ax.axis('off'); continue
        y = pd.to_numeric(tier2_df["log10_hypusine"], errors='coerce')
        mask = x.notna() & y.notna()
        if mask.sum() < 5:
            ax.set_title(f"{measure}\n(n<5)"); ax.axis('off'); continue

        ax.scatter(x[mask], y[mask], alpha=0.5, s=18,
                   color=CANCER_COLOR, edgecolor='none')
        # trend
        xs = np.linspace(x[mask].min(), x[mask].max(), 50)
        m, b = np.polyfit(x[mask].values, y[mask].values, 1)
        ax.plot(xs, m * xs + b, color='black', alpha=0.4, lw=1.0)

        row = corr_df[corr_df["measure"] == measure].iloc[0]
        ax.set_title(f"{measure}\nρ = {row['spearman_rho']:+.3f}  "
                     f"p = {row['spearman_p']:.2e}", fontsize=10)
        ax.set_xlabel(measure); ax.set_ylabel("log10(hypusine)")

    # Hide unused
    for i in range(n, rows * cols):
        r, c = divmod(i, cols)
        axes[r][c].axis('off')

    plt.suptitle("Phase 3 · log10(hypusine) vs continuous aggression measures",
                 y=1.02, fontsize=12)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def plot_hyp_by_binary_aggression(tier2_df, binary_df, output_path):
    """Boxplots of log10(hyp) split by each binary aggression marker."""
    if binary_df is None or len(binary_df) == 0:
        return
    markers = binary_df["marker"].tolist()
    n = len(markers)
    cols = min(4, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.8 * rows),
                             squeeze=False, sharey=True)

    for i, marker in enumerate(markers):
        r, c = divmod(i, cols)
        ax = axes[r][c]
        sub = tier2_df.dropna(subset=["log10_hypusine", marker])
        sub = sub[sub[marker].isin([0, 1])]
        high = sub.loc[sub[marker] == 1, "log10_hypusine"].values
        low = sub.loc[sub[marker] == 0, "log10_hypusine"].values

        bp = ax.boxplot([low, high],
                        labels=[f"low\n(n={len(low)})",
                                f"high\n(n={len(high)})"],
                        widths=0.55, patch_artist=True, showfliers=False)
        for patch, color in zip(bp['boxes'], [LOW_COLOR, HIGH_COLOR]):
            patch.set_facecolor(color); patch.set_alpha(0.6)
        for med in bp['medians']:
            med.set_color('black')
        for j, arr in enumerate([low, high], start=1):
            if len(arr):
                x = np.random.normal(j, 0.06, size=len(arr))
                ax.scatter(x, arr, alpha=0.35, s=8,
                           color=LOW_COLOR if j == 1 else HIGH_COLOR,
                           edgecolor='none')

        row = binary_df[binary_df["marker"] == marker].iloc[0]
        ax.set_title(f"{marker}\np = {row['mannwhitney_p']:.2e}  "
                     f"δ = {row['cliffs_delta']:+.2f}", fontsize=9)
        if c == 0:
            ax.set_ylabel("log10(hypusine)")

    for i in range(n, rows * cols):
        r, c = divmod(i, cols)
        axes[r][c].axis('off')

    plt.suptitle("Phase 3 · log10(hypusine) by binary aggression marker",
                 y=1.02, fontsize=12)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def plot_mediation(med, output_path):
    """Path diagram of mediation analysis: risk → log10(hyp) → outcome."""
    if med is None:
        return
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.axis('off')

    # Node positions
    ACCENT = "#34495E"
    nodes = {
        "Risk\nalleles": (0.1, 0.5),
        "log10\nhypusine": (0.5, 0.85),
        "Aggressive\ndisease": (0.9, 0.5),
    }
    for name, (x, y) in nodes.items():
        ax.scatter([x], [y], s=4500, color="#ECF0F1",
                   edgecolor=ACCENT, linewidth=1.5, zorder=2)
        ax.text(x, y, name, ha="center", va="center",
                fontsize=11, weight='bold', color=ACCENT, zorder=3)

    def arrow(ax, x0, y0, x1, y1, label, color="#34495E"):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="->", color=color, lw=1.6),
                    zorder=1)
        ax.text((x0 + x1) / 2, (y0 + y1) / 2 + 0.04, label,
                ha="center", fontsize=10, color=color, weight='bold')

    a = med['path_a_risk_to_hyp']
    b = med['path_b_hyp_to_outcome']
    c_total = med['path_c_total']
    c_direct = med['path_c_direct']
    arrow(ax, 0.18, 0.55, 0.42, 0.83, f"a = {a:+.3f}")
    arrow(ax, 0.58, 0.83, 0.82, 0.55, f"b = {b:+.3f}")
    arrow(ax, 0.18, 0.45, 0.82, 0.45,
          f"c = {c_total:+.3f}  (c' = {c_direct:+.3f})",
          color="#7F8C8D")

    indirect = med['indirect_effect']
    ci_lo, ci_hi = med['indirect_CI_low'], med['indirect_CI_high']
    prop_med = med['proportion_mediated']

    prop_str = (f"{prop_med*100:.1f}%"
                if not (isinstance(prop_med, float) and np.isnan(prop_med))
                else "n/a")
    summary = (
        f"Indirect effect (a × b): {indirect:+.4f}\n"
        f"95% bootstrap CI: [{ci_lo:+.4f}, {ci_hi:+.4f}]\n"
        f"Total effect (c): {med['path_c_total']:+.4f}\n"
        f"Direct effect (c'): {med['path_c_direct']:+.4f}\n"
        f"Proportion mediated: {prop_str}"
    )
    ax.text(0.5, 0.15, summary, ha="center", va="center", fontsize=10,
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#F4F6F7",
                      edgecolor=ACCENT))

    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    plt.suptitle(f"Mediation · risk → log10(hyp) → {med['outcome']}",
                 y=0.98, fontsize=12)
    plt.savefig(output_path)
    plt.close()
