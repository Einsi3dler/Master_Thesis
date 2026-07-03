"""
eif5a_hypusine_tier2.py
-----------------------
Tier 2 analyses: does plasma hypusine track disease aggression in cases?

Operates on the Tier 2 cohort (Tier 1 cases × questionnaire, n ≈ 169).
All tests use log10(hypusine) as the exposure / mediator. No pathway Ψ.

ANALYSIS SUITE

  1) Continuous-aggression correlations
        Spearman ρ of log10(hyp) vs:
            gleason_sum, psa_ngml (also log10 for the long tail), T_stage,
            ecog_score, aggression_count, aggression_weighted
        BH-adjusted across all tested measures.

  2) Binary-aggression group comparisons
        Mann-Whitney + Cliff's δ on log10(hyp) split by:
            gleason_high, psa_high, T_advanced, M_positive, N_positive,
            ecog_poor, aggressive_binary
        BH-adjusted across the panel.

  3) Adjusted logistic regression
        aggressive_binary ~ log10(hyp) + age + site
        (also a weighted-outcome variant: aggression_weighted ~ ... via OLS)

  4) Mediation: risk → log10(hyp) → aggression
        Baron-Kenny style, with bootstrap CI on the indirect effect.
        Replaces the previous risk → Ψ → aggression analysis with the
        single hypusine molecule as mediator.

REFERENCE: see eif5a_aggression.py for how each aggression variable
is defined and what cutoff makes a "high" flag.
"""

from __future__ import annotations
import warnings
import numpy as np
import pandas as pd
from scipy import stats

from eif5a_hypusine_tier1 import cliffs_delta, effect_label, bh_adjust


# ---------------------------------------------------------------------------
# 1. Continuous aggression × hypusine
# ---------------------------------------------------------------------------

CONTINUOUS_AGGRESSION_COLS = [
    'gleason_sum', 'psa_ngml', 'T_stage',
    'ecog_score', 'aggression_count', 'aggression_weighted',
]


def hyp_vs_continuous_aggression(tier2_df):
    """Spearman ρ of log10(hyp) vs each continuous aggression measure.

    Returns a DataFrame stacked across measures, BH-corrected within the panel.
    """
    rows = []
    for col in CONTINUOUS_AGGRESSION_COLS:
        if col not in tier2_df.columns:
            continue
        sub = tier2_df.dropna(subset=["log10_hypusine", col])
        x = pd.to_numeric(sub[col], errors="coerce")
        y = pd.to_numeric(sub["log10_hypusine"], errors="coerce")
        sub = sub[x.notna() & y.notna()]
        if len(sub) < 10:
            continue
        rho_res = stats.spearmanr(sub[col].values,
                                  sub["log10_hypusine"].values)
        rho = float(rho_res.statistic if hasattr(rho_res, "statistic") else rho_res[0])
        p = float(rho_res.pvalue if hasattr(rho_res, "pvalue") else rho_res[1])
        rows.append({
            "measure": col,
            "n": int(len(sub)),
            "spearman_rho": rho,
            "spearman_p": p,
        })

        # For PSA also include the log10-PSA correlation (heavy right tail)
        if col == "psa_ngml":
            log_psa = np.log10(sub["psa_ngml"].where(sub["psa_ngml"] > 0))
            mask = log_psa.notna()
            if mask.sum() >= 10:
                rho_res2 = stats.spearmanr(log_psa[mask].values,
                                           sub.loc[mask, "log10_hypusine"].values)
                rho2 = float(rho_res2.statistic if hasattr(rho_res2, "statistic") else rho_res2[0])
                p2 = float(rho_res2.pvalue if hasattr(rho_res2, "pvalue") else rho_res2[1])
                rows.append({
                    "measure": "log10_psa_ngml",
                    "n": int(mask.sum()),
                    "spearman_rho": rho2,
                    "spearman_p": p2,
                })

    out = pd.DataFrame(rows)
    if len(out) > 0:
        out["spearman_p_BH"] = bh_adjust(out["spearman_p"].values)
    return out


# ---------------------------------------------------------------------------
# 2. Binary aggression × hypusine
# ---------------------------------------------------------------------------

BINARY_AGGRESSION_COLS = [
    'gleason_high', 'psa_high', 'T_advanced', 'M_positive', 'N_positive',
    'ecog_poor', 'aggressive_binary',
]


def hyp_by_binary_aggression(tier2_df):
    """Mann-Whitney of log10(hyp) by each binary aggression marker.

    BH-corrected across the panel.
    """
    rows = []
    for col in BINARY_AGGRESSION_COLS:
        if col not in tier2_df.columns:
            continue
        sub = tier2_df.dropna(subset=["log10_hypusine", col])
        sub = sub[sub[col].isin([0, 1])]
        if len(sub) < 10:
            continue
        high = sub.loc[sub[col] == 1, "log10_hypusine"].values
        low = sub.loc[sub[col] == 0, "log10_hypusine"].values
        if len(high) < 3 or len(low) < 3:
            continue
        u, p = stats.mannwhitneyu(high, low, alternative="two-sided")
        d = cliffs_delta(high, low)
        rows.append({
            "marker": col,
            "n_high": int(len(high)),
            "n_low": int(len(low)),
            "median_log10_high": float(np.median(high)),
            "median_log10_low": float(np.median(low)),
            "median_fold_change_raw": float(
                10 ** (np.median(high) - np.median(low))
            ),
            "mannwhitney_U": float(u),
            "mannwhitney_p": float(p),
            "cliffs_delta": d,
            "effect": effect_label(d),
        })
    out = pd.DataFrame(rows)
    if len(out) > 0:
        out["mannwhitney_p_BH"] = bh_adjust(out["mannwhitney_p"].values)
    return out


# ---------------------------------------------------------------------------
# 3. Adjusted regression: aggression ~ log10(hyp) + covariates
# ---------------------------------------------------------------------------

def adjusted_hyp_vs_aggression(tier2_df,
                                outcome='aggressive_binary',
                                covariates=('age', 'site')):
    """Logistic (binary outcome) or linear (continuous) regression of
    aggression on log10(hyp), adjusted for covariates.

    Returns
    -------
    dict with keys:
        n            : sample size used
        outcome      : the outcome variable
        covariates   : the adjustment set
        pseudo_r2    : McFadden pseudo-R² (logistic) or R² (linear)
        coefficients : DataFrame with column, beta, se, z_or_t, p
    """
    import statsmodels.api as sm

    cols_needed = ['log10_hypusine', outcome] + [c for c in covariates if c]
    sub = tier2_df[cols_needed].copy()
    sub = sub.dropna(subset=['log10_hypusine', outcome])
    if 'age' in sub.columns:
        sub['age'] = pd.to_numeric(sub['age'], errors='coerce')

    # Site → one-hot (drop reference)
    if 'site' in sub.columns:
        site_dummies = pd.get_dummies(
            sub['site'].astype(str).str.strip(), prefix='site', drop_first=True
        )
        sub = pd.concat([sub.drop(columns=['site']), site_dummies], axis=1)

    sub = sub.dropna()
    if len(sub) < 20:
        return None

    is_binary = sub[outcome].dropna().nunique() == 2
    X_cols = [c for c in sub.columns if c != outcome]
    X = sm.add_constant(sub[X_cols].astype(float))
    y = sub[outcome].astype(float)

    try:
        if is_binary:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = sm.Logit(y.astype(int), X).fit(disp=False)
            pseudo_r2 = float(model.prsquared)
            stat_name = 'z'
        else:
            model = sm.OLS(y, X).fit()
            pseudo_r2 = float(model.rsquared)
            stat_name = 't'
    except Exception as e:
        return {'error': str(e), 'n': int(len(sub))}

    coef = pd.DataFrame({
        'variable': model.params.index,
        'beta': model.params.values,
        'se': model.bse.values,
        stat_name: (model.tvalues.values if not is_binary else model.tvalues.values),
        'p': model.pvalues.values,
    })

    return {
        'n': int(len(sub)),
        'outcome': outcome,
        'covariates': list(covariates),
        'is_binary_outcome': bool(is_binary),
        'pseudo_r2': pseudo_r2,
        'coefficients': coef,
    }


# ---------------------------------------------------------------------------
# 4. Mediation: risk → log10(hyp) → aggression
# ---------------------------------------------------------------------------

def mediation_risk_hyp_aggression(tier2_df,
                                  risk_col='risk_alleles_3snp',
                                  outcome='aggressive_binary',
                                  n_bootstrap=1000,
                                  random_state=0):
    """Baron-Kenny mediation: does log10(hyp) mediate risk → aggression?

    Paths estimated:
        a  : risk → log10(hyp)         (OLS, β coefficient)
        b  : log10(hyp) → outcome      (logistic, adjusted for risk)
        c  : risk → outcome (total)    (logistic)
        c' : risk → outcome (direct, adjusting for log10(hyp))
        indirect = a × b
        proportion_mediated = indirect / c   (only meaningful if same direction)

    Bootstrap CI for the indirect effect (default n=1000).

    Returns dict or None if too few samples.
    """
    import statsmodels.api as sm

    df = tier2_df[[risk_col, 'log10_hypusine', outcome]].dropna()
    df = df[df[outcome].isin([0, 1])]
    if len(df) < 30:
        return None

    # Path a: risk → log10(hyp)
    Xa = sm.add_constant(df[[risk_col]].astype(float))
    ma = sm.OLS(df['log10_hypusine'].astype(float), Xa).fit()
    a = float(ma.params[risk_col])
    a_p = float(ma.pvalues[risk_col])

    # Path b: log10(hyp) → outcome (adjusted for risk)
    Xb = sm.add_constant(df[[risk_col, 'log10_hypusine']].astype(float))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mb = sm.Logit(df[outcome].astype(int), Xb).fit(disp=False)
    b = float(mb.params['log10_hypusine'])
    b_p = float(mb.pvalues['log10_hypusine'])
    c_direct = float(mb.params[risk_col])

    # Path c (total): risk → outcome (unadjusted)
    Xc = sm.add_constant(df[[risk_col]].astype(float))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mc = sm.Logit(df[outcome].astype(int), Xc).fit(disp=False)
    c_total = float(mc.params[risk_col])
    c_total_p = float(mc.pvalues[risk_col])

    indirect = a * b

    # Bootstrap CI for indirect effect
    rng = np.random.default_rng(random_state)
    boot_indirect = []
    for _ in range(n_bootstrap):
        idx = rng.choice(len(df), size=len(df), replace=True)
        sub = df.iloc[idx]
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ma_b = sm.OLS(
                    sub['log10_hypusine'].astype(float),
                    sm.add_constant(sub[[risk_col]].astype(float)),
                ).fit()
                mb_b = sm.Logit(
                    sub[outcome].astype(int),
                    sm.add_constant(sub[[risk_col, 'log10_hypusine']].astype(float)),
                ).fit(disp=False)
            boot_indirect.append(
                float(ma_b.params[risk_col]) *
                float(mb_b.params['log10_hypusine'])
            )
        except Exception:
            continue
    boot_indirect = np.array(boot_indirect)
    if len(boot_indirect) > 100:
        ci_lo, ci_hi = np.percentile(boot_indirect, [2.5, 97.5])
    else:
        ci_lo, ci_hi = np.nan, np.nan

    prop_med = (indirect / c_total) if abs(c_total) > 1e-9 else np.nan

    return {
        'n': int(len(df)),
        'risk_col': risk_col,
        'mediator': 'log10_hypusine',
        'outcome': outcome,
        'path_a_risk_to_hyp': a,
        'path_a_p': a_p,
        'path_b_hyp_to_outcome': b,
        'path_b_p': b_p,
        'path_c_total': c_total,
        'path_c_total_p': c_total_p,
        'path_c_direct': c_direct,
        'indirect_effect': indirect,
        'indirect_CI_low': float(ci_lo),
        'indirect_CI_high': float(ci_hi),
        'proportion_mediated': float(prop_med) if not np.isnan(prop_med) else np.nan,
        'n_bootstrap_used': int(len(boot_indirect)),
    }


# ---------------------------------------------------------------------------
# Top-level orchestrator
# ---------------------------------------------------------------------------

def run_tier2(tier2_df, n_bootstrap=1000):
    """Run the full Tier 2 analysis suite. Returns a dict of result tables.

    Keys:
        continuous_corr   : DataFrame from hyp_vs_continuous_aggression
        binary_groups     : DataFrame from hyp_by_binary_aggression
        adjusted_binary   : dict from adjusted_hyp_vs_aggression (binary outcome)
        adjusted_weighted : dict from adjusted_hyp_vs_aggression (weighted outcome)
        mediation_binary  : dict from mediation_risk_hyp_aggression
    """
    results = {
        'continuous_corr':   hyp_vs_continuous_aggression(tier2_df),
        'binary_groups':     hyp_by_binary_aggression(tier2_df),
        'adjusted_binary':   adjusted_hyp_vs_aggression(
                                tier2_df,
                                outcome='aggressive_binary',
                                covariates=('age', 'site'),
                            ),
        'adjusted_weighted': adjusted_hyp_vs_aggression(
                                tier2_df,
                                outcome='aggression_weighted',
                                covariates=('age', 'site'),
                            ),
        'mediation_binary':  mediation_risk_hyp_aggression(
                                tier2_df,
                                risk_col='risk_alleles_3snp',
                                outcome='aggressive_binary',
                                n_bootstrap=n_bootstrap,
                            ),
    }
    return results
