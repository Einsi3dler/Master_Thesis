"""
eif5a_subgroup_stratification.py
---------------------------------
Phase 0.5: Within the cancer cohort, split patients into "elevated hypusine"
vs "baseline hypusine" using the visible bimodality, then test whether any
available variable (demographics, treatment, SNPs, clinical scores) is
enriched in either group.

Answers the question: "What predicts which cancer patients are in the
elevated-hypusine subgroup?"
"""

from __future__ import annotations
import os
import warnings
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats

from eif5a_cohorts import RISK_ALLELE_SNPS


# ===========================================================================
# Cutoff selection from the bimodal distribution
# ===========================================================================

def find_bimodality_cutoff(log10_values, default=5.5, min_gap_width=0.3):
    """Find the valley between two modes via simple KDE-derived heuristic.

    Returns the log10 value at the lowest point between the two peaks.
    Falls back to `default` if the distribution doesn't look bimodal.
    """
    arr = np.asarray(log10_values)
    arr = arr[~np.isnan(arr)]
    if len(arr) < 30:
        return default

    # Build KDE on a fine grid
    from scipy.stats import gaussian_kde
    try:
        kde = gaussian_kde(arr, bw_method=0.15)
    except Exception:
        return default

    lo, hi = float(arr.min()), float(arr.max())
    grid = np.linspace(lo, hi, 500)
    density = kde(grid)

    # Find local minima between peaks
    # A point is a local min if density[i-1] > density[i] < density[i+1]
    is_min = (density[1:-1] < density[:-2]) & (density[1:-1] < density[2:])
    min_indices = np.where(is_min)[0] + 1

    if len(min_indices) == 0:
        return default

    # Want minima that sit between two substantial peaks (not just noise)
    # Score each candidate by depth of valley relative to neighbors
    candidates = []
    for idx in min_indices:
        left_max = density[:idx].max() if idx > 0 else 0
        right_max = density[idx:].max() if idx < len(density) - 1 else 0
        depth = min(left_max, right_max) - density[idx]
        if depth > 0.05 * max(left_max, right_max):
            candidates.append((depth, grid[idx]))

    if not candidates:
        return default

    # Pick the deepest valley between the two largest modes
    candidates.sort(reverse=True)
    cutoff = candidates[0][1]

    # Sanity check: cutoff should not be at extreme tails
    if cutoff < arr.min() + min_gap_width or cutoff > arr.max() - min_gap_width:
        return default

    return float(cutoff)


# ===========================================================================
# Stratification: high vs low hypusine within cancer
# ===========================================================================

@dataclass
class StratificationResult:
    cutoff_log10: float
    n_high: int
    n_low: int
    test_results: pd.DataFrame
    high_group_ids: pd.Series       # Gu_Lab_No values
    low_group_ids: pd.Series


def cliffs_delta(x, y):
    nx, ny = len(x), len(y)
    if nx == 0 or ny == 0:
        return np.nan
    combined = np.concatenate([np.asarray(x), np.asarray(y)])
    ranks = stats.rankdata(combined)
    u = ranks[:nx].sum() - nx * (nx + 1) / 2
    return float((2 * u) / (nx * ny) - 1)


def benjamini_hochberg(pvalues):
    """Return BH-adjusted q-values for a list of p-values."""
    p = np.asarray(pvalues, dtype=float)
    n = len(p)
    if n == 0:
        return p
    order = np.argsort(p)
    ranked = np.empty(n)
    sorted_p = p[order]
    # q_i = p_i * n / rank, then enforce monotonicity
    q_sorted = sorted_p * n / (np.arange(n) + 1)
    # Cumulative minimum from the end
    q_sorted = np.minimum.accumulate(q_sorted[::-1])[::-1]
    q_sorted = np.minimum(q_sorted, 1.0)
    q = np.empty(n)
    q[order] = q_sorted
    return q


def test_categorical(df, group_col, variable_col):
    """Fisher's exact / chi-square for a categorical variable across two groups.

    Returns dict with summary stats.
    """
    sub = df[[group_col, variable_col]].dropna()
    if len(sub) < 10:
        return None
    table = pd.crosstab(sub[variable_col], sub[group_col])
    if table.shape[0] < 2 or table.shape[1] < 2:
        return None
    # For 2x2 use Fisher; for larger use chi-square
    if table.shape == (2, 2):
        odds, p = stats.fisher_exact(table.values)
        test_name = "Fisher_exact"
        stat = float(odds)
    else:
        chi2, p, dof, _ = stats.chi2_contingency(table.values)
        test_name = f"Chi2_{int(dof)}df"
        stat = float(chi2)
    # Build a compact group summary
    high_counts = table[table.columns[table.columns.get_loc(
        table.columns.tolist()[-1])]] if 'high' in str(table.columns[-1]).lower() else table.iloc[:, -1]
    return {
        'test': test_name,
        'statistic': stat,
        'p_value': float(p),
        'n_total': int(table.values.sum()),
        'levels': table.shape[0],
        'crosstab': table.to_dict(),
    }


def test_continuous(df, group_col, variable_col):
    """Mann-Whitney U for a continuous variable across two groups."""
    sub = df[[group_col, variable_col]].dropna().copy()
    if len(sub) < 10:
        return None
    # Coerce to numeric, drop any rows that fail to convert
    sub[variable_col] = pd.to_numeric(sub[variable_col], errors='coerce')
    sub = sub.dropna(subset=[variable_col])
    if len(sub) < 10:
        return None
    grp_high = sub.loc[sub[group_col] == 'high', variable_col].astype(float).values
    grp_low = sub.loc[sub[group_col] == 'low', variable_col].astype(float).values
    if len(grp_high) < 3 or len(grp_low) < 3:
        return None
    u, p = stats.mannwhitneyu(grp_high, grp_low, alternative='two-sided')
    d = cliffs_delta(grp_high, grp_low)
    return {
        'test': 'MannWhitneyU',
        'statistic': float(u),
        'p_value': float(p),
        'n_high': len(grp_high),
        'n_low': len(grp_low),
        'median_high': float(np.median(grp_high)),
        'median_low': float(np.median(grp_low)),
        'mean_high': float(np.mean(grp_high)),
        'mean_low': float(np.mean(grp_low)),
        'cliffs_delta': d,
    }


def stratify_and_test(cancer_df,
                      hypusine_col='hypusine_raw',
                      id_col='Gu_Lab_No',
                      cutoff_log10=None,
                      categorical_vars=None,
                      continuous_vars=None):
    """Split cancer cohort by hypusine bimodality and test variable enrichment.

    cancer_df should be a per-patient frame for cancer cases only, containing
    `hypusine_col` plus any demographics, treatment flags, SNP columns, etc.

    Returns a StratificationResult.
    """
    df = cancer_df.copy()
    df['log10_hypusine'] = np.log10(
        pd.to_numeric(df[hypusine_col], errors='coerce').where(
            pd.to_numeric(df[hypusine_col], errors='coerce') > 0
        )
    )

    valid = df['log10_hypusine'].notna()
    if valid.sum() < 30:
        raise ValueError(f"Too few valid hypusine values ({valid.sum()}) to stratify.")

    if cutoff_log10 is None:
        cutoff_log10 = find_bimodality_cutoff(df.loc[valid, 'log10_hypusine'].values)

    df['hyp_group'] = pd.Series(
        np.where(df['log10_hypusine'] >= cutoff_log10, 'high', 'low'),
        index=df.index,
        dtype='object'
    )
    df.loc[df['log10_hypusine'].isna(), 'hyp_group'] = np.nan

    n_high = (df['hyp_group'] == 'high').sum()
    n_low = (df['hyp_group'] == 'low').sum()

    # Identify candidate variables to test if not specified
    if categorical_vars is None:
        categorical_vars = []
        for c in df.columns:
            if c in [id_col, hypusine_col, 'log10_hypusine', 'hyp_group',
                     'patient_id', 'pid_norm']:
                continue
            # Skip obviously numeric columns; we'll catch them in continuous_vars
            if pd.api.types.is_bool_dtype(df[c]):
                categorical_vars.append(c)
                continue
            if pd.api.types.is_object_dtype(df[c]):
                # Object dtype: check it has a reasonable number of levels
                n_unique = df[c].dropna().nunique()
                if 1 < n_unique <= 15:
                    categorical_vars.append(c)
    if continuous_vars is None:
        continuous_vars = []
        for c in df.columns:
            if c in [id_col, hypusine_col, 'log10_hypusine', 'hyp_group',
                     'patient_id', 'pid_norm']:
                continue
            if c in categorical_vars:
                continue
            if pd.api.types.is_numeric_dtype(df[c]):
                # Don't test variables with no variance
                if df[c].dropna().nunique() > 1:
                    continuous_vars.append(c)

    rows = []

    for v in categorical_vars:
        r = test_categorical(df, 'hyp_group', v)
        if r is None:
            continue
        # Compact group summary: count of "yes" or highest-level in each group
        try:
            sub = df[['hyp_group', v]].dropna()
            high_counts = sub.loc[sub['hyp_group'] == 'high', v].value_counts().to_dict()
            low_counts = sub.loc[sub['hyp_group'] == 'low', v].value_counts().to_dict()
            summary_high = ', '.join(f"{k}:{n}" for k, n in
                                     sorted(high_counts.items(),
                                            key=lambda x: -x[1])[:3])
            summary_low = ', '.join(f"{k}:{n}" for k, n in
                                    sorted(low_counts.items(),
                                           key=lambda x: -x[1])[:3])
        except Exception:
            summary_high = summary_low = ''
        rows.append({
            'variable': v,
            'type': 'categorical',
            'test': r['test'],
            'statistic': r['statistic'],
            'p_value': r['p_value'],
            'n_total': r['n_total'],
            'n_levels': r['levels'],
            'summary_high': summary_high,
            'summary_low': summary_low,
        })

    for v in continuous_vars:
        r = test_continuous(df, 'hyp_group', v)
        if r is None:
            continue
        rows.append({
            'variable': v,
            'type': 'continuous',
            'test': r['test'],
            'statistic': r['statistic'],
            'p_value': r['p_value'],
            'n_high': r['n_high'],
            'n_low': r['n_low'],
            'median_high': r['median_high'],
            'median_low': r['median_low'],
            'cliffs_delta': r['cliffs_delta'],
        })

    results_df = pd.DataFrame(rows)
    if len(results_df) > 0:
        results_df['q_value_BH'] = benjamini_hochberg(results_df['p_value'].values)
        results_df = results_df.sort_values('p_value').reset_index(drop=True)
        # Significance flag for readability
        results_df['flag'] = results_df['p_value'].apply(
            lambda p: '***' if p < 0.001
            else '**' if p < 0.01
            else '*' if p < 0.05
            else '.' if p < 0.1
            else ''
        )

    return StratificationResult(
        cutoff_log10=cutoff_log10,
        n_high=int(n_high),
        n_low=int(n_low),
        test_results=results_df,
        high_group_ids=df.loc[df['hyp_group'] == 'high', id_col],
        low_group_ids=df.loc[df['hyp_group'] == 'low', id_col],
    )


# ===========================================================================
# Plotting
# ===========================================================================

def generate_subgroup_plots(strat_result, cancer_df, output_dir,
                             hypusine_col='hypusine_raw',
                             id_col='Gu_Lab_No'):
    """Two plots: bimodality + cutoff overlay, and top variables by group."""
    import matplotlib.pyplot as plt
    import matplotlib as mpl
    mpl.rcParams.update({
        "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
        "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
        "axes.spines.top": False, "axes.spines.right": False,
    })
    os.makedirs(output_dir, exist_ok=True)
    paths = []

    HIGH_C = "#C0392B"
    LOW_C = "#27AE60"

    # --- Plot 1: bimodality with cutoff ------------------------------------
    df = cancer_df.copy()
    df['log10_hypusine'] = np.log10(
        pd.to_numeric(df[hypusine_col], errors='coerce').where(
            pd.to_numeric(df[hypusine_col], errors='coerce') > 0
        )
    )
    vals = df['log10_hypusine'].dropna()

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(vals, bins=40, color='#7F8C8D', alpha=0.55,
            edgecolor='white', linewidth=0.5)
    ax.axvline(strat_result.cutoff_log10, color='#E67E22', linestyle='--',
               linewidth=2, label=f"cutoff = {strat_result.cutoff_log10:.2f}")
    # Show high/low region tinting
    ymax = ax.get_ylim()[1]
    ax.axvspan(vals.min(), strat_result.cutoff_log10,
               ymin=0, ymax=0.04, color=LOW_C, alpha=0.6)
    ax.axvspan(strat_result.cutoff_log10, vals.max(),
               ymin=0, ymax=0.04, color=HIGH_C, alpha=0.6)
    ax.text(strat_result.cutoff_log10 - 0.1, ymax * 0.92,
            f"LOW\nn = {strat_result.n_low}",
            ha='right', va='top', color=LOW_C, fontweight='bold')
    ax.text(strat_result.cutoff_log10 + 0.1, ymax * 0.92,
            f"HIGH\nn = {strat_result.n_high}",
            ha='left', va='top', color=HIGH_C, fontweight='bold')
    ax.set_xlabel("log10(hypusine intensity)")
    ax.set_ylabel("count")
    ax.set_title("Cancer cohort: hypusine bimodality with subgroup cutoff")
    ax.legend(loc='upper right')
    fig.tight_layout()
    p = os.path.join(output_dir, "01_bimodality_cutoff.png")
    fig.savefig(p); plt.close(fig); paths.append(p)

    # --- Plot 2: top variables ranked by p-value --------------------------
    if len(strat_result.test_results) > 0:
        # Plot up to top 12
        top = strat_result.test_results.head(12).copy()
        # Build a clean -log10(p) bar plot
        top['neglogp'] = -np.log10(top['p_value'].clip(lower=1e-300))
        top['color'] = top['q_value_BH'].apply(
            lambda q: '#C0392B' if q < 0.05 else ('#E67E22' if q < 0.1 else '#7F8C8D')
        )

        fig, ax = plt.subplots(figsize=(10, max(5, 0.4 * len(top) + 2)))
        y_pos = np.arange(len(top))
        ax.barh(y_pos, top['neglogp'].values, color=top['color'].values,
                alpha=0.85, edgecolor='white', linewidth=0.5)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(top['variable'].values)
        ax.invert_yaxis()
        ax.axvline(-np.log10(0.05), color='#888', linestyle=':',
                   linewidth=1, label="p = 0.05")
        ax.axvline(-np.log10(0.01), color='#666', linestyle=':',
                   linewidth=1, label="p = 0.01")
        ax.set_xlabel("-log10(p-value)")
        ax.set_title(f"Variables ranked by enrichment in HIGH vs LOW hypusine cancer subgroups\n"
                     f"(red: q<0.05 BH-adjusted; orange: q<0.10; grey: n.s.)")
        # Annotate each bar with the raw p
        for i, (p_val, q_val) in enumerate(zip(top['p_value'], top['q_value_BH'])):
            ax.text(top['neglogp'].iloc[i] + 0.05, i,
                    f"p={p_val:.2g}, q={q_val:.2g}",
                    va='center', fontsize=8, color='#333')
        ax.legend(loc='lower right')
        fig.tight_layout()
        p = os.path.join(output_dir, "02_variable_enrichment.png")
        fig.savefig(p); plt.close(fig); paths.append(p)

    return paths


# ===========================================================================
# Top-level convenience: run on Tier 1 + Tier 2 merged cancer set
# ===========================================================================

def run_subgroup_analysis(tier1_df, tier2_df, output_tables_dir, output_plots_dir,
                          hypusine_col_metab='PR2026MAR1726'):
    """Run the subgroup stratification on cancer patients.

    Merges Tier 1 (which has SNPs and basic demographics) with Tier 2 (which
    has clinical aggression markers and treatment) on Gu_Lab_No. The merged
    set has all available per-patient variables for cancer cases.
    """
    # Keep only cancer rows from Tier 1
    t1_cancer = tier1_df[
        tier1_df['Class'].astype(str).str.contains('Cancer', case=False, na=False)
    ].copy()

    # Bring in Tier 2 variables (cases-only, no controls overlap concern)
    t2_keep_cols = ['Gu_Lab_No', 'site', 'age', 'gleason_sum', 'gleason_high',
                    'psa_ngml', 'psa_high', 'T_stage', 'T_advanced',
                    'N_positive', 'M_positive', 'ecog_poor',
                    'aggression_count', 'aggression_weighted',
                    'aggressive_binary',
                    'chemotherapy', 'radiotherapy', 'orchiectomy',
                    'radical_prostatectomy',
                    'duration_of_disease_symptoms', 'age_of_diagnosis']
    t2_keep_cols = [c for c in t2_keep_cols if c in tier2_df.columns]
    t2_sub = tier2_df[t2_keep_cols].copy()

    merged = t1_cancer.merge(t2_sub, on='Gu_Lab_No', how='left',
                              suffixes=('', '_t2'))

    # Rename the hypusine column for clarity
    merged = merged.rename(columns={hypusine_col_metab: 'hypusine_raw'})

    # Coerce treatment flags into clean binary
    for tx in ['chemotherapy', 'radiotherapy', 'orchiectomy', 'radical_prostatectomy']:
        if tx in merged.columns:
            merged[f'{tx}_yes'] = (
                merged[tx].astype(str).str.strip().str.lower()
                .isin(['yes', 'y', '1', 'true'])
            ).astype(int)

    # Build SNP carrier flags for testing
    for snp in RISK_ALLELE_SNPS:
        col = f'{snp}_risk_alleles'
        if col in merged.columns:
            merged[f'{snp}_carrier'] = (
                pd.to_numeric(merged[col], errors='coerce') >= 1
            ).astype('Int64')

    # Select variables to test (controlled list — better than auto-detection)
    categorical_vars = []
    for v in ['site', 'location']:
        if v in merged.columns:
            categorical_vars.append(v)
    for tx in ['chemotherapy_yes', 'radiotherapy_yes', 'orchiectomy_yes',
               'radical_prostatectomy_yes']:
        if tx in merged.columns:
            categorical_vars.append(tx)
    for snp in RISK_ALLELE_SNPS:
        c = f'{snp}_carrier'
        if c in merged.columns:
            categorical_vars.append(c)
    for binary in ['gleason_high', 'psa_high', 'T_advanced',
                   'N_positive', 'M_positive', 'ecog_poor', 'aggressive_binary']:
        if binary in merged.columns:
            categorical_vars.append(binary)

    continuous_vars = []
    for v in ['age', 'age_of_diagnosis', 'duration_of_disease_symptoms',
              'gleason_sum', 'psa_ngml', 'T_stage', 'ecog_score',
              'aggression_count', 'aggression_weighted',
              'risk_alleles_3snp', 'risk_alleles_4snp', 'snps_passed_qc']:
        if v in merged.columns:
            continuous_vars.append(v)

    # PSA gets log-transformed because it's heavy-tailed
    if 'psa_ngml' in merged.columns:
        merged['log_psa_ngml'] = np.log(
            pd.to_numeric(merged['psa_ngml'], errors='coerce').where(
                pd.to_numeric(merged['psa_ngml'], errors='coerce') > 0
            )
        )
        if 'psa_ngml' in continuous_vars:
            continuous_vars.remove('psa_ngml')
        continuous_vars.append('log_psa_ngml')

    result = stratify_and_test(
        merged,
        hypusine_col='hypusine_raw',
        id_col='Gu_Lab_No',
        categorical_vars=categorical_vars,
        continuous_vars=continuous_vars,
    )

    # Save outputs
    os.makedirs(output_tables_dir, exist_ok=True)
    result.test_results.to_csv(
        os.path.join(output_tables_dir, 'subgroup_test_results.csv'),
        index=False,
    )
    pd.DataFrame({
        'Gu_Lab_No': pd.concat([result.high_group_ids, result.low_group_ids]),
        'subgroup': ['high'] * len(result.high_group_ids)
                   + ['low'] * len(result.low_group_ids),
    }).to_csv(
        os.path.join(output_tables_dir, 'subgroup_assignments.csv'),
        index=False,
    )

    summary_df = pd.DataFrame([{
        'cutoff_log10_hypusine': result.cutoff_log10,
        'n_high': result.n_high,
        'n_low': result.n_low,
        'n_variables_tested': len(result.test_results),
        'n_significant_raw_p_lt_0.05': (result.test_results['p_value'] < 0.05).sum()
            if len(result.test_results) > 0 else 0,
        'n_significant_BH_q_lt_0.05': (result.test_results['q_value_BH'] < 0.05).sum()
            if len(result.test_results) > 0 else 0,
    }])
    summary_df.to_csv(
        os.path.join(output_tables_dir, 'subgroup_summary.csv'),
        index=False,
    )

    # Plots
    paths = generate_subgroup_plots(result, merged, output_plots_dir,
                                     hypusine_col='hypusine_raw',
                                     id_col='Gu_Lab_No')

    return result, merged, paths