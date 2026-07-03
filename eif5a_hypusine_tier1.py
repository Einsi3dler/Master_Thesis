"""
eif5a_hypusine_tier1.py
-----------------------
Tier 1 analyses: how do 8q24 risk alleles affect plasma hypusine concentration?

Operates on the Tier 1 cohort (metabolomics × genotype, n ≈ 263, cases + controls).

Four analytical cuts per cohort group (cases / controls / pooled):
    A. Any-carrier binary cut    — any risk allele anywhere vs none
    B. Per-SNP carrier cut       — each SNP: any risk allele on that SNP vs none
    C. Dose-response             — log10(hypusine) vs total risk allele count
    D. Per-genotype              — each SNP: 3 genotype groups, Kruskal-Wallis

All tests use log10(hypusine intensity) as the outcome. No pathway score, no Ψ.

REPORTED STATISTICS
    Mann-Whitney U + Cliff's δ      — robust to non-normality, scale-free effect size
    Spearman ρ                       — rank correlation for dose-response
    Kruskal-Wallis H                 — multi-group comparison
    Median fold-change (raw scale)   — back-transformed for biological interpretation
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from scipy import stats

from eif5a_cohorts import RISK_ALLELE_SNPS, log10_safe


# ---------------------------------------------------------------------------
# Effect-size helpers
# ---------------------------------------------------------------------------

def cliffs_delta(x, y):
    """Cliff's delta: non-parametric effect size in [-1, 1].

    > 0  → x tends to be larger than y
    < 0  → y tends to be larger than x
    |δ| <  0.147  → negligible
    |δ| <  0.330  → small
    |δ| <  0.474  → medium
    |δ| ≥ 0.474   → large
    """
    nx, ny = len(x), len(y)
    if nx == 0 or ny == 0:
        return np.nan
    combined = np.concatenate([np.asarray(x), np.asarray(y)])
    ranks = stats.rankdata(combined)
    u = ranks[:nx].sum() - nx * (nx + 1) / 2
    return float((2 * u) / (nx * ny) - 1)


def effect_label(d):
    """Map Cliff's δ to a verbal effect-size category."""
    if np.isnan(d):
        return "n/a"
    a = abs(d)
    if a < 0.147:
        return "negligible"
    if a < 0.330:
        return "small"
    if a < 0.474:
        return "medium"
    return "large"


def bh_adjust(pvals):
    """Benjamini-Hochberg FDR correction. Returns array of adjusted p-values."""
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    if n == 0:
        return p
    order = np.argsort(p)
    ranked = p[order]
    adj = ranked * n / (np.arange(n) + 1)
    # Enforce monotonicity (from the top down)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    out = np.empty_like(adj)
    out[order] = np.clip(adj, 0, 1)
    return out


# ---------------------------------------------------------------------------
# A. Any-carrier vs non-carrier
# ---------------------------------------------------------------------------

def analyze_any_carrier(df, group_label, carrier_col="any_carrier_3snp"):
    """Mann-Whitney between any-risk-allele carriers and non-carriers.

    Returns a one-row dict (stackable across cohorts).
    """
    sub = df.dropna(subset=["log10_hypusine", carrier_col])
    sub = sub[sub[carrier_col].isin([0, 1])]
    if len(sub) < 10:
        return None
    carriers = sub.loc[sub[carrier_col] == 1, "log10_hypusine"].values
    noncar = sub.loc[sub[carrier_col] == 0, "log10_hypusine"].values
    if len(carriers) < 3 or len(noncar) < 3:
        return None
    u, p = stats.mannwhitneyu(carriers, noncar, alternative="two-sided")
    d = cliffs_delta(carriers, noncar)
    return {
        "cohort": group_label,
        "test": carrier_col,
        "n_carriers": int(len(carriers)),
        "n_noncarriers": int(len(noncar)),
        "median_log10_carriers": float(np.median(carriers)),
        "median_log10_noncarriers": float(np.median(noncar)),
        "median_fold_change_raw": float(10 ** (np.median(carriers) - np.median(noncar))),
        "mannwhitney_U": float(u),
        "mannwhitney_p": float(p),
        "cliffs_delta": d,
        "effect": effect_label(d),
    }


# ---------------------------------------------------------------------------
# B. Per-SNP carrier cut
# ---------------------------------------------------------------------------

def analyze_per_snp_carrier(df, group_label):
    """For each SNP, carriers vs non-carriers of that SNP."""
    rows = []
    for snp in RISK_ALLELE_SNPS:
        cc = f"{snp}_carrier"
        if cc not in df.columns:
            continue
        row = analyze_any_carrier(df, group_label, carrier_col=cc)
        if row is not None:
            row["snp"] = snp
            rows.append(row)
    if not rows:
        return pd.DataFrame()
    out = pd.DataFrame(rows)
    # BH-adjusted p across the 4 SNP tests within this cohort
    out["mannwhitney_p_BH"] = bh_adjust(out["mannwhitney_p"].values)
    return out


# ---------------------------------------------------------------------------
# C. Dose-response
# ---------------------------------------------------------------------------

def analyze_dose_response(df, group_label, risk_col="risk_alleles_3snp"):
    """Spearman correlation + 0/1/2/3+ grouped Kruskal-Wallis."""
    sub = df.dropna(subset=["log10_hypusine", risk_col])
    if len(sub) < 10:
        return None, None

    rho_res = stats.spearmanr(sub[risk_col].values, sub["log10_hypusine"].values)
    rho = float(rho_res.statistic if hasattr(rho_res, "statistic") else rho_res[0])
    p_rho = float(rho_res.pvalue if hasattr(rho_res, "pvalue") else rho_res[1])

    bins = [-0.5, 0.5, 1.5, 2.5, 100]
    labels = ["0", "1", "2", "3+"]
    sub = sub.copy()
    sub["risk_group"] = pd.cut(sub[risk_col], bins=bins, labels=labels)
    grouped = sub.groupby("risk_group", observed=True)["log10_hypusine"].agg(
        n="count", median_log10="median", mean_log10="mean", std_log10="std",
    ).reset_index()
    grouped["median_raw"] = 10 ** grouped["median_log10"]
    grouped.insert(0, "cohort", group_label)
    grouped.insert(1, "risk_col", risk_col)

    groups_arrays = [g["log10_hypusine"].values
                     for _, g in sub.groupby("risk_group", observed=True)
                     if len(g) >= 3]
    if len(groups_arrays) >= 2:
        h, kw_p = stats.kruskal(*groups_arrays)
        h, kw_p = float(h), float(kw_p)
    else:
        h, kw_p = np.nan, np.nan

    summary = {
        "cohort": group_label,
        "risk_col": risk_col,
        "n": int(len(sub)),
        "spearman_rho": rho,
        "spearman_p": p_rho,
        "kruskal_h": h,
        "kruskal_p": kw_p,
    }
    return summary, grouped


# ---------------------------------------------------------------------------
# D. Per-genotype (3 groups per SNP)
# ---------------------------------------------------------------------------

def analyze_per_genotype(df, group_label):
    """For each SNP, compare log10(hypusine) across genotype calls."""
    rows = []
    grouped_tables = {}
    for snp in RISK_ALLELE_SNPS:
        call_col = f"{snp}_call"
        if call_col not in df.columns:
            continue
        sub = df.dropna(subset=["log10_hypusine", call_col]).copy()
        sub[call_col] = sub[call_col].astype(str).str.strip()
        sub = sub[sub[call_col] != ""]
        if len(sub) < 10:
            continue

        groups = [g["log10_hypusine"].values
                  for _, g in sub.groupby(call_col) if len(g) >= 3]
        if len(groups) < 2:
            continue
        h, p = stats.kruskal(*groups)

        g_table = sub.groupby(call_col)["log10_hypusine"].agg(
            n="count", median_log10="median", mean_log10="mean", std_log10="std"
        ).reset_index()
        g_table["median_raw"] = 10 ** g_table["median_log10"]
        g_table.insert(0, "cohort", group_label)
        g_table.insert(1, "snp", snp)
        grouped_tables[snp] = g_table

        rows.append({
            "cohort": group_label, "snp": snp, "n": int(len(sub)),
            "n_genotype_groups": int(sub[call_col].nunique()),
            "kruskal_h": float(h), "kruskal_p": float(p),
        })
    summary = pd.DataFrame(rows)
    if len(summary) > 0:
        summary["kruskal_p_BH"] = bh_adjust(summary["kruskal_p"].values)
    return summary, grouped_tables


# ---------------------------------------------------------------------------
# Cases vs controls (the headline group comparison)
# ---------------------------------------------------------------------------

def cases_vs_controls(tier1_df):
    """Direct cases vs controls comparison of log10(hypusine).

    This is the primary epidemiological question: is plasma hypusine
    different between cancer cases and controls in this Nigerian cohort?
    """
    sub = tier1_df.dropna(subset=["log10_hypusine"]).copy()
    is_case = sub["Class"].str.contains("Cancer", case=False, na=False)
    is_control = sub["Class"].str.contains("Control", case=False, na=False)

    cases = sub.loc[is_case, "log10_hypusine"].values
    controls = sub.loc[is_control, "log10_hypusine"].values
    if len(cases) < 3 or len(controls) < 3:
        return None
    u, p = stats.mannwhitneyu(cases, controls, alternative="two-sided")
    d = cliffs_delta(cases, controls)
    return {
        "n_cases": int(len(cases)),
        "n_controls": int(len(controls)),
        "median_log10_cases": float(np.median(cases)),
        "median_log10_controls": float(np.median(controls)),
        "median_fold_change_raw": float(10 ** (np.median(cases) - np.median(controls))),
        "mannwhitney_U": float(u),
        "mannwhitney_p": float(p),
        "cliffs_delta": d,
        "effect": effect_label(d),
    }


# ---------------------------------------------------------------------------
# Top-level orchestrator
# ---------------------------------------------------------------------------

def run_tier1(tier1_df):
    """Run the full Tier 1 analysis suite and return all results in a dict.

    Returns
    -------
    dict with keys:
        cases_vs_controls       : dict (one-row summary)
        any_carrier             : pd.DataFrame (one row per cohort group)
        per_snp_carrier         : pd.DataFrame (one row per cohort × SNP)
        dose_response_summary   : pd.DataFrame (one row per cohort × risk_col)
        dose_response_grouped   : pd.DataFrame (cohort × risk_col × group)
        per_genotype_summary    : pd.DataFrame (one row per cohort × SNP)
        per_genotype_tables     : dict[(cohort, snp)] = pd.DataFrame
    """
    cohorts = {
        "all":      tier1_df,
        "cases":    tier1_df[tier1_df["Class"].str.contains("Cancer", case=False, na=False)],
        "controls": tier1_df[tier1_df["Class"].str.contains("Control", case=False, na=False)],
    }

    results = {
        "cases_vs_controls": cases_vs_controls(tier1_df),
        "any_carrier": [],
        "per_snp_carrier": [],
        "dose_response_summary": [],
        "dose_response_grouped": [],
        "per_genotype_summary": [],
        "per_genotype_tables": {},
    }

    for label, sub in cohorts.items():
        # A. Any carrier (using the 3-SNP score)
        row = analyze_any_carrier(sub, label, carrier_col="any_carrier_3snp")
        if row is not None:
            results["any_carrier"].append(row)

        # B. Per-SNP carrier
        snp_df = analyze_per_snp_carrier(sub, label)
        if len(snp_df) > 0:
            results["per_snp_carrier"].append(snp_df)

        # C. Dose-response on 3-SNP and 4-SNP scores
        for risk_col in ["risk_alleles_3snp", "risk_alleles_4snp"]:
            summ, grouped = analyze_dose_response(sub, label, risk_col=risk_col)
            if summ is not None:
                results["dose_response_summary"].append(summ)
                results["dose_response_grouped"].append(grouped)

        # D. Per-genotype
        geno_summ, geno_tables = analyze_per_genotype(sub, label)
        if len(geno_summ) > 0:
            results["per_genotype_summary"].append(geno_summ)
            for snp, t in geno_tables.items():
                results["per_genotype_tables"][(label, snp)] = t

    # Coerce list-of-dicts/dfs to DataFrames
    results["any_carrier"] = pd.DataFrame(results["any_carrier"])
    if results["per_snp_carrier"]:
        results["per_snp_carrier"] = pd.concat(results["per_snp_carrier"], ignore_index=True)
    else:
        results["per_snp_carrier"] = pd.DataFrame()
    results["dose_response_summary"] = pd.DataFrame(results["dose_response_summary"])
    if results["dose_response_grouped"]:
        results["dose_response_grouped"] = pd.concat(results["dose_response_grouped"], ignore_index=True)
    else:
        results["dose_response_grouped"] = pd.DataFrame()
    if results["per_genotype_summary"]:
        results["per_genotype_summary"] = pd.concat(results["per_genotype_summary"], ignore_index=True)
    else:
        results["per_genotype_summary"] = pd.DataFrame()

    return results
