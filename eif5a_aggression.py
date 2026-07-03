"""
eif5a_aggression.py
-------------------
Clinical disease-aggression scoring for prostate cancer cases.

This module parses messy free-text questionnaire fields into clean, typed
variables, then assembles three composite aggression scores. It is the
ground-truth source for everything "aggression" downstream — Tier 2
analyses (hypusine × aggression), mediation (risk → hypusine → aggression),
and any ML / regression outcomes.

================================================================
REFERENCE: how each aggression component is derived and threshold
================================================================

INPUT FIELDS (from questionnaire `Cases` sheet)
    gleasons_score   — free text, e.g. "8 (4+4)", "4+4=8", "7", "47 (4+3)"
    psa_score        — free text, e.g. "145.44ng/ml", ">400ng/ml", "120,5ng/ml"
    tnm_staging      — free text, e.g. "T3N1M1b", "T?N?M0", "CTuNxMx"
    ecog_score       — numeric 0-4 (already clean in questionnaire)

DERIVED CLEAN VARIABLES
    gleason_sum      — int 4-10 (Gleason sum, primary + secondary pattern)
    psa_ngml         — float, PSA concentration in ng/mL
    T_stage          — int 1-4 (T-classification of TNM)
    N_positive       — 0/1 (any regional lymph node involvement)
    M_positive       — 0/1 (any distant metastasis)

BINARY HIGH-RISK FLAGS (thresholded per literature standards)
    gleason_high     — 1 if Gleason ≥ 8   (high-grade disease, ISUP grade group ≥ 4)
    psa_high         — 1 if PSA ≥ 20 ng/mL (NCCN high-risk PSA cutoff)
    T_advanced       — 1 if T ≥ 3          (T3 = extracapsular extension, T4 = adjacent invasion)
    M_positive       — 1 if M ≥ 1          (any distant mets — strongest single prognostic marker)
    ecog_poor        — 1 if ECOG ≥ 2       (symptomatic, < 50% in bed during day)

COMPOSITE OUTPUTS

  1) aggression_count            (range 0-5, unweighted)
        Plain sum of the 5 binary flags.
        Use: "how many high-risk features does this patient have"
        Tie-blind across components.

  2) aggression_weighted         (range 0-7, weighted)
        = 2 · gleason_high
        + 2 · M_positive
        + 1 · T_advanced
        + 1 · psa_high
        + 1 · ecog_poor

        Rationale: Gleason sum and metastatic status are the two strongest
        independent prognostic markers in prostate cancer mortality. They are
        given double weight to reflect their dominance in clinical decision-
        making (e.g. CAPRA, D'Amico classifications similarly privilege
        Gleason and stage).

  3) aggressive_binary           (0/1, coarse)
        = 1 if ANY of:
            gleason_high == 1
            M_positive   == 1
            psa_high     == 1
        else 0

        NOTE: T-stage and ECOG are intentionally excluded from the binary
        outcome. This matches a common high-risk definition used in trials
        (D'Amico high-risk: Gleason ≥ 8 OR PSA > 20 OR ≥ cT2c, simplified
        here to use M+ instead of cT2c so we capture metastatic disease).

MISSINGNESS POLICY
    - `aggression_count` uses `min_count=1`: at least one component must be
      observed; if all five are NaN, the result is NaN.
    - `aggression_weighted` treats NaN components as 0 in the sum, which
      means a patient with mostly-missing data will have an artificially low
      weighted score. We expose `n_aggression_components_known` so downstream
      code can filter on data completeness.
    - `aggressive_binary` uses `fillna(0)`: an unknown component does not
      flip the binary on. A patient must have at least one observed high
      marker to be flagged aggressive.

KNOWN PARSER QUIRKS
    - parse_gleason handles a known typo where "47 (4+3)" appears in the
      data (should be "7"). The two-digit leading number gets modulo-10'd.
    - parse_psa strips ">" / "<" operators and treats them as the threshold
      value; "240,5" (European decimal) becomes 240.5.
    - parse_tnm coerces a/b/c suffixes on M-stage to a single binary M+.
"""

from __future__ import annotations
import re
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Thresholds — change here if your study uses different cutoffs
# ---------------------------------------------------------------------------

GLEASON_HIGH_CUTOFF = 8       # ISUP grade group 4+ (Gleason 4+4 or higher)
PSA_HIGH_CUTOFF_NGML = 20.0   # NCCN high-risk PSA threshold
T_ADVANCED_CUTOFF = 3         # T3 = extracapsular extension
ECOG_POOR_CUTOFF = 2          # symptomatic but ambulatory


# ---------------------------------------------------------------------------
# Free-text parsers
# ---------------------------------------------------------------------------

def parse_gleason(s):
    """Extract Gleason sum from messy free-text. Returns int (4-10) or NaN.

    Handles known input shapes from the questionnaire:
        '8 (4+4)'      → 8
        '4+4=8'        → 8
        '4+4'          → 8
        '7(4+3)'       → 7
        '47 (4+3)'     → 7      (known typo, modulo-10)
        '5+4=9'        → 9
        'Grade 5'      → NaN    (single digit < 4)
        '10'           → 10
    """
    if pd.isna(s):
        return np.nan
    s = str(s).strip()
    if not s:
        return np.nan

    # First try: parenthesized score like '8 (4+4)' or '7(4+3)' — leading number is the sum
    m = re.match(r'^\s*(\d{1,2})\s*\(\s*\d+\s*\+\s*\d+\s*\)', s)
    if m:
        val = int(m.group(1))
        # Typo guard: '47 (4+3)' should be 7
        if val > 10:
            val = val % 10
        if 4 <= val <= 10:
            return val

    # Second try: 'X+Y=Z' explicit sum
    m = re.search(r'(\d+)\s*\+\s*(\d+)\s*=\s*(\d+)', s)
    if m:
        return int(m.group(3))

    # Third try: 'X+Y' — compute sum
    m = re.search(r'(\d+)\s*\+\s*(\d+)', s)
    if m:
        return int(m.group(1)) + int(m.group(2))

    # Fourth try: a single number that looks like a Gleason sum (4-10)
    m = re.search(r'\b(\d{1,2})\b', s)
    if m:
        val = int(m.group(1))
        if 4 <= val <= 10:
            return val

    return np.nan


def parse_psa(s):
    """Parse PSA from messy free-text. Returns float (ng/mL) or NaN.

    Handles:
        '145.44ng/ml'   → 145.44
        '>400ng/ml'     → 400.0      (treats > as the threshold value)
        '120,5ng/ml'    → 120.5      (European decimal comma)
        '42 ng/ml'      → 42.0
        '>14600ng/ml'   → 14600.0    (extreme but real)
    """
    if pd.isna(s):
        return np.nan
    s = str(s).strip()
    if not s:
        return np.nan
    # Normalize comma decimal separator
    s = s.replace(',', '.')
    # Strip > and < operators (treat as the threshold value)
    s = re.sub(r'^\s*[<>]=?\s*', '', s)
    # Extract first numeric (incl. decimal)
    m = re.search(r'\d+\.?\d*', s)
    if m:
        try:
            v = float(m.group(0))
            if v > 0 and v < 1_000_000:
                return v
        except ValueError:
            pass
    return np.nan


def parse_tnm(s):
    """Parse TNM staging. Returns dict with T_stage (1-4), N_positive, M_positive.

    Handles:
        'T3N1M1b'     → T=3, N=1, M=1
        'T?N?M1'      → T=NaN, N=NaN, M=1
        'T2N0M0'      → T=2, N=0, M=0
        'CTuNxMx'     → T=NaN, N=NaN, M=NaN   (all unknown)
        "'T2N0M0"     → T=2, N=0, M=0          (stray leading apostrophe from Excel)
    """
    out = {'T_stage': np.nan, 'N_positive': np.nan, 'M_positive': np.nan}
    if pd.isna(s):
        return out
    s = str(s).strip().upper().lstrip("'")
    if not s:
        return out

    # T stage (1c counts as 1; 'T?' or 'Tu' or 'Tx' → NaN)
    mt = re.search(r'T(\d)', s)
    if mt:
        out['T_stage'] = int(mt.group(1))

    # N status — 0 = no nodes, anything ≥1 (or x with digit) is positive
    mn = re.search(r'N(\d)', s)
    if mn:
        out['N_positive'] = 1 if int(mn.group(1)) >= 1 else 0

    # M status — 0 = no mets, ≥1 = mets (regardless of a/b/c suffix)
    mm = re.search(r'M(\d)', s)
    if mm:
        out['M_positive'] = 1 if int(mm.group(1)) >= 1 else 0

    return out


# ---------------------------------------------------------------------------
# Composite aggression score
# ---------------------------------------------------------------------------

def compute_aggression_score(quest_cases):
    """Build composite aggression scores for cases.

    Parameters
    ----------
    quest_cases : pd.DataFrame
        Questionnaire data for cases. Must contain columns:
            gleasons_score, psa_score, tnm_staging, ecog_score

    Returns
    -------
    pd.DataFrame
        Indexed same as `quest_cases`. New columns:
            gleason_sum, gleason_high
            psa_ngml, psa_high
            T_stage, T_advanced
            N_positive, M_positive
            ecog_poor
            aggression_count, aggression_weighted, aggressive_binary
            n_aggression_components_known

    Notes
    -----
    See module docstring for full reference on cutoffs, weighting rationale,
    and missingness handling.
    """
    df = pd.DataFrame(index=quest_cases.index)

    # --- Gleason -----------------------------------------------------------
    df['gleason_sum'] = quest_cases['gleasons_score'].apply(parse_gleason)
    df['gleason_high'] = (df['gleason_sum'] >= GLEASON_HIGH_CUTOFF).astype('Int64')

    # --- PSA ---------------------------------------------------------------
    df['psa_ngml'] = quest_cases['psa_score'].apply(parse_psa)
    df['psa_high'] = (df['psa_ngml'] >= PSA_HIGH_CUTOFF_NGML).astype('Int64')

    # --- TNM ---------------------------------------------------------------
    tnm = quest_cases['tnm_staging'].apply(parse_tnm).apply(pd.Series)
    df['T_stage'] = tnm['T_stage']
    df['T_advanced'] = (tnm['T_stage'] >= T_ADVANCED_CUTOFF).astype('Int64')
    df['N_positive'] = tnm['N_positive'].astype('Int64')
    df['M_positive'] = tnm['M_positive'].astype('Int64')

    # --- ECOG --------------------------------------------------------------
    ecog_raw = pd.to_numeric(quest_cases['ecog_score'], errors='coerce')
    df['ecog_poor'] = (ecog_raw >= ECOG_POOR_CUTOFF).astype('Int64')

    # --- Composite: unweighted count --------------------------------------
    components = ['gleason_high', 'psa_high', 'T_advanced', 'M_positive', 'ecog_poor']
    df['aggression_count'] = df[components].sum(axis=1, skipna=True, min_count=1)
    df['n_aggression_components_known'] = df[components].notna().sum(axis=1)

    # --- Composite: weighted (Gleason and M doubled) -----------------------
    df['aggression_weighted'] = (
        2 * df['gleason_high'].fillna(0)
        + 2 * df['M_positive'].fillna(0)
        + df['T_advanced'].fillna(0)
        + df['psa_high'].fillna(0)
        + df['ecog_poor'].fillna(0)
    )

    # --- Binary aggressive disease (D'Amico-style high-risk) --------------
    df['aggressive_binary'] = (
        (df['gleason_high'].fillna(0) == 1)
        | (df['M_positive'].fillna(0) == 1)
        | (df['psa_high'].fillna(0) == 1)
    ).astype('Int64')

    return df


# ---------------------------------------------------------------------------
# Reference table for reports
# ---------------------------------------------------------------------------

def aggression_reference_table():
    """Return a DataFrame describing each component of the aggression score.

    Useful for embedding in the PDF report so readers know exactly what
    "aggressive" means in this study.
    """
    return pd.DataFrame([
        {'component': 'Gleason sum',
         'source_field': 'gleasons_score',
         'clean_variable': 'gleason_sum',
         'high_flag': 'gleason_high',
         'cutoff': f'≥ {GLEASON_HIGH_CUTOFF}',
         'weight_in_weighted_score': 2,
         'in_binary_outcome': 'yes',
         'rationale': 'ISUP grade group 4+; major mortality predictor'},
        {'component': 'PSA',
         'source_field': 'psa_score',
         'clean_variable': 'psa_ngml',
         'high_flag': 'psa_high',
         'cutoff': f'≥ {PSA_HIGH_CUTOFF_NGML:g} ng/mL',
         'weight_in_weighted_score': 1,
         'in_binary_outcome': 'yes',
         'rationale': 'NCCN high-risk threshold'},
        {'component': 'T-stage',
         'source_field': 'tnm_staging',
         'clean_variable': 'T_stage',
         'high_flag': 'T_advanced',
         'cutoff': f'≥ T{T_ADVANCED_CUTOFF}',
         'weight_in_weighted_score': 1,
         'in_binary_outcome': 'no',
         'rationale': 'Extracapsular extension or adjacent invasion'},
        {'component': 'Metastasis',
         'source_field': 'tnm_staging',
         'clean_variable': 'M_positive',
         'high_flag': 'M_positive',
         'cutoff': 'M ≥ 1',
         'weight_in_weighted_score': 2,
         'in_binary_outcome': 'yes',
         'rationale': 'Distant disease; strongest single prognostic marker'},
        {'component': 'ECOG',
         'source_field': 'ecog_score',
         'clean_variable': 'ecog_score',
         'high_flag': 'ecog_poor',
         'cutoff': f'≥ {ECOG_POOR_CUTOFF}',
         'weight_in_weighted_score': 1,
         'in_binary_outcome': 'no',
         'rationale': 'Symptomatic; functional decline'},
    ])
