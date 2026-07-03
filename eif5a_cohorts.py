"""
eif5a_cohorts.py
----------------
Build the integrated cohorts used by all downstream analyses.

Three data sources merge here:
    1. Plasma metabolomics  — keyed by Gu Lab No. (Plasma_XXX)
    2. Genotype calls       — keyed by patient_id (PK1, M42, PC6, CHUT-URO-X, …)
    3. Clinical questionnaire — keyed by study_id (same conventions as #2)

This module is pathway-Ψ-free. It only carries forward the single hypusine
metabolite (and risk-allele genotype) needed by the new analysis direction.

OUTPUT COHORTS
    tier1  — metabolomics × genotype, all patients (~263)
             cases + controls, used for Phase 0 + Phase 1
    tier2  — Tier 1 cases × questionnaire (~169)
             cases only, used for Phase 2 (hypusine vs aggression)

ID HARMONIZATION
    Site-specific patient ID conventions get normalized to a canonical form:
        Kano:    '01A',  '002B'   → '1A',  '2B'
        Ife:     'PC001I', 'PC1I' → 'PC1'         (trailing I, leading zeros)
        Generic: 'PK001', 'M042', 'G005' → 'PK1', 'M42', 'G5'
        CHUT/Captc/other composite IDs preserved as uppercase.
"""

from __future__ import annotations
import re
from dataclasses import dataclass
import numpy as np
import pandas as pd

from eif5a_aggression import compute_aggression_score


# ===========================================================================
# Constants
# ===========================================================================

# The hypusine column in the metabolomics spreadsheet
HYPUSINE_COL = "PR2026MAR1726"

# All 8q24 SNPs in the study
RISK_ALLELE_SNPS = ['rs1447295', 'rs6983267', 'rs16901979', 'rs72725854']

# The 3-SNP subset excluding rs6983267 (which is monomorphic in cases here)
THREE_SNP_SET = ['rs1447295', 'rs16901979', 'rs72725854']

# Threshold: "high-risk genotype" = ≥3 risk alleles across the 3-SNP set
HIGH_RISK_GENOTYPE_CUTOFF = 3


# ===========================================================================
# ID harmonization
# ===========================================================================

def harmonize_patient_id(s):
    """Normalize a patient ID to a canonical form. See module docstring."""
    if pd.isna(s):
        return ''
    s = str(s).strip().upper()
    if not s:
        return ''
    # Kano: digits + A/B
    m = re.match(r'^0*(\d+)([AB])$', s)
    if m:
        return f'{m.group(1)}{m.group(2)}'
    # Ife: PC then zeros+digits then optional trailing I
    m = re.match(r'^PC0*(\d+)I?$', s)
    if m:
        return f'PC{m.group(1)}'
    # Generic alpha + zeros + digits + optional trailing letter
    m = re.match(r'^([A-Z]+)0*(\d+)([A-Z]*)$', s)
    if m:
        return f'{m.group(1)}{m.group(2)}{m.group(3)}'
    return s  # CHUT-URO-XYZ etc.


# ===========================================================================
# Risk allele scoring
# ===========================================================================

def compute_risk_allele_scores(geno_df):
    """Add several variants of the risk-allele score to a genotype DataFrame.

    New columns:
        risk_alleles_3snp              — sum across the 3 polymorphic SNPs
        risk_alleles_4snp              — sum across all 4 SNPs
        snps_passed_qc                 — count of SNPs with status='pass'
        risk_alleles_per_passing_snp   — dosage normalized by QC pass count
        high_risk_genotype             — 1 if risk_alleles_3snp ≥ HIGH_RISK_GENOTYPE_CUTOFF
    """
    df = geno_df.copy()

    # Coerce risk_alleles columns to numeric
    for snp in RISK_ALLELE_SNPS:
        col = f'{snp}_risk_alleles'
        df[col] = pd.to_numeric(df.get(col, np.nan), errors='coerce')
        sc = f'{snp}_status'
        if sc in df.columns:
            df[sc] = df[sc].astype(str).str.strip().str.lower()

    df['risk_alleles_3snp'] = df[[f'{s}_risk_alleles' for s in THREE_SNP_SET]].sum(
        axis=1, skipna=True, min_count=1
    )
    df['risk_alleles_4snp'] = df[[f'{s}_risk_alleles' for s in RISK_ALLELE_SNPS]].sum(
        axis=1, skipna=True, min_count=1
    )

    pass_flags = pd.DataFrame({
        snp: (df.get(f'{snp}_status', pd.Series(dtype=str)) == 'pass').astype(int)
        for snp in RISK_ALLELE_SNPS
    })
    df['snps_passed_qc'] = pass_flags.sum(axis=1)

    df['risk_alleles_per_passing_snp'] = np.where(
        df['snps_passed_qc'] > 0,
        df['risk_alleles_4snp'] / df['snps_passed_qc'],
        np.nan,
    )

    df['high_risk_genotype'] = (
        df['risk_alleles_3snp'] >= HIGH_RISK_GENOTYPE_CUTOFF
    ).astype('Int64')

    return df


# ===========================================================================
# Hypusine quantification helpers (per-patient interpretability)
# ===========================================================================

def log10_safe(s):
    """log10 of a Series, dropping non-positive values."""
    arr = pd.to_numeric(s, errors="coerce")
    return np.log10(arr.where(arr > 0))


def add_hypusine_quant_columns(df, class_col='Class'):
    """Add per-patient hypusine interpretability columns.

    Adds:
        log10_hypusine          — log10 of raw intensity
        hyp_z_vs_controls       — z-score relative to control distribution
                                  (uses controls' median + MAD for robustness)
        hyp_percentile_in_cases — percentile rank within the cases subgroup
                                  (NaN for controls)

    These are NOT used for hypothesis tests directly — they're patient-level
    interpretability fields surfaced in the master CSV.
    """
    out = df.copy()
    if 'log10_hypusine' not in out.columns and 'hypusine_raw' in out.columns:
        out['log10_hypusine'] = log10_safe(out['hypusine_raw'])

    # Robust z-score using controls as the reference distribution
    is_control = out[class_col].astype(str).str.contains('Control', case=False, na=False)
    is_case = out[class_col].astype(str).str.contains('Cancer', case=False, na=False)
    ctrl_log = out.loc[is_control, 'log10_hypusine'].dropna()
    if len(ctrl_log) >= 5:
        ctrl_median = float(ctrl_log.median())
        ctrl_mad = float((ctrl_log - ctrl_median).abs().median())
        # 1.4826 converts MAD to a robust SD estimator for normal data
        ctrl_robust_sd = 1.4826 * ctrl_mad if ctrl_mad > 0 else float(ctrl_log.std())
        if ctrl_robust_sd > 0:
            out['hyp_z_vs_controls'] = (out['log10_hypusine'] - ctrl_median) / ctrl_robust_sd
        else:
            out['hyp_z_vs_controls'] = np.nan
    else:
        out['hyp_z_vs_controls'] = np.nan

    # Percentile rank within cases (0-100)
    out['hyp_percentile_in_cases'] = np.nan
    case_log = out.loc[is_case, 'log10_hypusine']
    if case_log.notna().sum() >= 5:
        ranks = case_log.rank(pct=True) * 100
        out.loc[is_case, 'hyp_percentile_in_cases'] = ranks

    return out


# ===========================================================================
# Cohort build
# ===========================================================================

@dataclass
class CohortBuildResult:
    tier1: pd.DataFrame              # metab × geno (all patients, ~263)
    tier2_cases: pd.DataFrame        # tier1 cases × questionnaire (~169)
    n_metab_only: int
    n_tier1: int
    n_tier2: int
    id_audit: pd.DataFrame


def build_integrated_cohorts(metab_df, geno_ref_xlsx_path, quest_xlsx_path,
                             metab_id_col='patient_id',
                             metab_class_col='Class',
                             hypusine_col=HYPUSINE_COL):
    """Construct Tier 1 and Tier 2 cohorts from the three data sources.

    Parameters
    ----------
    metab_df : pd.DataFrame
        Metabolomics spreadsheet. Must contain `metab_id_col` and `hypusine_col`.
    geno_ref_xlsx_path : str
        Path to Full_genotype_Reference.xlsx (sheets 'Metabolomic Reference'
        and 'Genotype Result').
    quest_xlsx_path : str
        Path to Questionaire.xlsx (sheets 'Cases' and 'Controls').
    metab_id_col : str
        Column in metab_df that holds the Plasma_XXX Gu Lab No.
    metab_class_col : str
        Column in metab_df holding Cancer/Control labels (used only for audit).
    hypusine_col : str
        Column in metab_df holding the hypusine intensity. Defaults to
        the study's PR2026MAR1726 ID.

    Returns
    -------
    CohortBuildResult
    """
    # --- Load sources ------------------------------------------------------
    ref = pd.read_excel(geno_ref_xlsx_path, sheet_name='Metabolomic Reference')
    geno = pd.read_excel(geno_ref_xlsx_path, sheet_name='Genotype Result')
    cases_q = pd.read_excel(quest_xlsx_path, sheet_name='Cases')
    controls_q = pd.read_excel(quest_xlsx_path, sheet_name='Controls')

    # --- Harmonize IDs across sources --------------------------------------
    ref['pid_norm'] = ref['patient_id'].apply(harmonize_patient_id)
    geno['pid_norm'] = geno['patient_id'].apply(harmonize_patient_id)
    cases_q['pid_norm'] = cases_q['study_id'].apply(harmonize_patient_id)
    controls_q['pid_norm'] = controls_q['study_id'].apply(harmonize_patient_id)

    # --- Risk allele scoring on full genotype table ------------------------
    geno = compute_risk_allele_scores(geno)

    # --- Aggression scoring on cases questionnaire -------------------------
    aggression = compute_aggression_score(cases_q)
    cases_q = pd.concat(
        [cases_q.reset_index(drop=True), aggression.reset_index(drop=True)],
        axis=1,
    )

    # --- Build Tier 1: metab × genotype ------------------------------------
    # The metabolomics reference sheet is the bridge between Gu Lab No.
    # (used in metab_df) and pid_norm (used in geno + quest).
    bridge = ref[['Gu Lab No.', 'patient_id', 'pid_norm', 'Location',
                  'sample group/treatment/condition', 'M/F']].rename(columns={
        'Gu Lab No.': 'Gu_Lab_No',
        'sample group/treatment/condition': 'class_ref',
        'Location': 'location',
        'M/F': 'sex',
    })

    geno_keep = ['pid_norm']
    for snp in RISK_ALLELE_SNPS:
        for suffix in ['call', 'risk_alleles', 'status']:
            col = f'{snp}_{suffix}'
            if col in geno.columns:
                geno_keep.append(col)
    geno_keep += ['risk_alleles_3snp', 'risk_alleles_4snp',
                  'snps_passed_qc', 'risk_alleles_per_passing_snp',
                  'high_risk_genotype']
    geno_subset = geno[[c for c in geno_keep if c in geno.columns]]

    mg = bridge.merge(geno_subset, on='pid_norm', how='inner')

    # Bring in just the hypusine column from metab_df (avoid pulling the
    # whole ~6000-feature matrix into the master CSV)
    if hypusine_col not in metab_df.columns:
        raise KeyError(
            f"Hypusine column '{hypusine_col}' not in metabolomics frame. "
            f"Available sample of columns: {list(metab_df.columns)[:8]}..."
        )
    metab_sub = metab_df[[metab_id_col, hypusine_col]].rename(columns={
        metab_id_col: 'Gu_Lab_No',
        hypusine_col: 'hypusine_raw',
    })

    tier1 = mg.merge(metab_sub, on='Gu_Lab_No', how='inner')
    tier1['Class'] = tier1['class_ref'].astype(str).str.strip()

    # Per-SNP carrier flags (≥1 risk allele on that SNP)
    for snp in RISK_ALLELE_SNPS:
        col = f'{snp}_risk_alleles'
        if col in tier1.columns:
            tier1[f'{snp}_carrier'] = (
                pd.to_numeric(tier1[col], errors='coerce') >= 1
            ).astype('Int64')

    # Any-carrier flags
    tier1['any_carrier_3snp'] = (
        tier1['risk_alleles_3snp'].fillna(0) >= 1
    ).astype('Int64')
    tier1['any_carrier_4snp'] = (
        tier1['risk_alleles_4snp'].fillna(0) >= 1
    ).astype('Int64')

    # Hypusine quantification columns
    tier1 = add_hypusine_quant_columns(tier1, class_col='Class')

    # --- Build Tier 2: Tier 1 cases × questionnaire ------------------------
    cases_keep = ['pid_norm', 'site', 'age', 'weight_kg', 'height_cm',
                  'chemotherapy', 'radiotherapy', 'orchiectomy',
                  'radical_prostatectomy', 'duration_of_disease_symptoms',
                  'age_of_diagnosis',
                  'gleason_sum', 'gleason_high', 'psa_ngml', 'psa_high',
                  'T_stage', 'T_advanced', 'N_positive', 'M_positive',
                  'ecog_score', 'ecog_poor',
                  'aggression_count', 'aggression_weighted', 'aggressive_binary',
                  'n_aggression_components_known']
    cases_subset = cases_q[[c for c in cases_keep if c in cases_q.columns]]

    tier1_cases = tier1[tier1['Class'].str.contains('Cancer', case=False, na=False)]
    tier2 = tier1_cases.merge(cases_subset, on='pid_norm', how='inner')

    # --- ID audit ----------------------------------------------------------
    audit = pd.DataFrame({
        'stage': ['metab_only', 'tier1 (metab × geno)', 'tier2 (cases × quest)'],
        'n': [len(metab_df), len(tier1), len(tier2)],
        'n_cancer': [
            int((metab_df[metab_class_col].astype(str).str.contains('Cancer',
                case=False, na=False)).sum()),
            int((tier1['Class'].str.contains('Cancer', case=False, na=False)).sum()),
            int(len(tier2)),
        ],
        'n_control': [
            int((metab_df[metab_class_col].astype(str).str.contains('Control',
                case=False, na=False)).sum()),
            int((tier1['Class'].str.contains('Control', case=False, na=False)).sum()),
            0,  # tier2 is cases-only
        ],
    })

    return CohortBuildResult(
        tier1=tier1,
        tier2_cases=tier2,
        n_metab_only=len(metab_df),
        n_tier1=len(tier1),
        n_tier2=len(tier2),
        id_audit=audit,
    )


# ===========================================================================
# HWE check (per-SNP, in controls)
# ===========================================================================

def hwe_check(tier1_df, snp):
    """Hardy-Weinberg equilibrium chi-square test in controls.

    Uses the textbook HWE chi² statistic with df=1 (three genotype bins minus
    one sum constraint minus one estimated allele frequency parameter).
    Returns dict, or None if too few controls / non-biallelic data.

    Notes
    -----
    The chi² approximation becomes unreliable when any expected genotype count
    is below ~5. We still report a p-value in that regime, but flag it with
    `chi2_reliable=False` so downstream code/users can downweight or ignore
    those SNPs. For sparse cells in small cohorts, an exact HWE test
    (Wigginton et al. 2005) is the right move.
    """
    from scipy.stats import chi2 as chi2_dist

    controls = tier1_df[
        tier1_df['Class'].str.contains('Control', case=False, na=False)
    ]
    call_col = f'{snp}_call'
    if call_col not in controls.columns:
        return None
    calls = controls[call_col].dropna().astype(str).str.strip()
    calls = calls[calls != '']
    if len(calls) < 20:
        return None

    geno_counts = calls.value_counts()
    if len(geno_counts) < 2 or len(geno_counts) > 3:
        return None

    # Identify the two alleles
    alleles_seen = set()
    for g in geno_counts.index:
        for token in re.split(r'[/|]', g):
            alleles_seen.add(token.strip())
    alleles_seen = sorted(alleles_seen)
    if len(alleles_seen) != 2:
        return None
    a, b = alleles_seen

    # Tally observed counts (handling both '/' and '|' and no-separator forms)
    aa = geno_counts.get(f'{a}/{a}', 0) + geno_counts.get(f'{a}{a}', 0)
    bb = geno_counts.get(f'{b}/{b}', 0) + geno_counts.get(f'{b}{b}', 0)
    ab = (geno_counts.get(f'{a}/{b}', 0) + geno_counts.get(f'{b}/{a}', 0)
          + geno_counts.get(f'{a}{b}', 0) + geno_counts.get(f'{b}{a}', 0))
    n = aa + bb + ab
    if n < 20:
        return None

    # Allele frequency from observed genotypes
    p = (2 * aa + ab) / (2 * n)
    q = 1 - p

    # Expected counts under HWE
    exp_aa = n * p * p
    exp_ab = n * 2 * p * q
    exp_bb = n * q * q

    # Manual chi² statistic — safe divide over any zero expected cells
    obs = np.array([aa, ab, bb], dtype=float)
    exp = np.array([exp_aa, exp_ab, exp_bb], dtype=float)
    with np.errstate(divide='ignore', invalid='ignore'):
        terms = np.where(exp > 0, (obs - exp) ** 2 / exp, 0.0)
    chi2_stat = float(terms.sum())

    # HWE has 1 degree of freedom
    p_val = float(chi2_dist.sf(chi2_stat, df=1))

    min_exp = float(min(exp_aa, exp_ab, exp_bb))

    return {
        'snp': snp,
        'n_controls': int(n),
        'obs_aa': int(aa), 'obs_ab': int(ab), 'obs_bb': int(bb),
        'exp_aa': float(exp_aa),
        'exp_ab': float(exp_ab),
        'exp_bb': float(exp_bb),
        'allele_freq_p': float(p),
        'chi2': chi2_stat,
        'p_value': p_val,
        'in_hwe': bool(p_val > 0.05),
        'min_expected_count': min_exp,
        'chi2_reliable': bool(min_exp >= 5),
    }