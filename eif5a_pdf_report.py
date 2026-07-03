"""
eif5a_pdf_report.py
-------------------
Compile the full hypusine-focused analysis pipeline into a single PDF.

Reads from a results root directory containing:
    phase1_cases_vs_controls/    tables/ plots/
    phase2_genotype_x_hypusine/  tables/ plots/
    phase3_aggression/           tables/ plots/
    phase0_5_subgroup/           tables/ plots/   (optional)

Top-level page flow:
    Cover + cohort summary
    Reference: aggression score construction
    Phase 1 (cases vs controls)
    Phase 2 (genotype × hypusine)
    Phase 3 (hypusine × aggression + mediation)
    Phase 0.5 (subgroup stratification, if present)
"""

from __future__ import annotations
import os
import pandas as pd
from datetime import datetime

from reportlab.lib.pagesizes import landscape, letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT, TA_CENTER
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle,
    PageBreak, KeepTogether,
)

from eif5a_aggression import aggression_reference_table


# ===========================================================================
# Styling
# ===========================================================================

PAGE_SIZE = landscape(letter)
PAGE_W, PAGE_H = PAGE_SIZE
MARGIN = 0.5 * inch
CONTENT_W = PAGE_W - 2 * MARGIN
CONTENT_H = PAGE_H - 2 * MARGIN

ACCENT = colors.HexColor("#34495E")
ACCENT_LIGHT = colors.HexColor("#7F8C8D")
HIGHLIGHT = colors.HexColor("#C0392B")
HIGHLIGHT_BG = colors.HexColor("#FADBD8")
ROW_ALT = colors.HexColor("#F4F6F7")


def make_styles():
    base = getSampleStyleSheet()
    return {
        'title': ParagraphStyle('title', parent=base['Title'],
            fontName='Helvetica-Bold', fontSize=22, leading=28,
            textColor=ACCENT, alignment=TA_CENTER, spaceAfter=14),
        'subtitle': ParagraphStyle('subtitle', parent=base['Normal'],
            fontName='Helvetica', fontSize=13, leading=17,
            textColor=ACCENT_LIGHT, alignment=TA_CENTER, spaceAfter=10),
        'h1': ParagraphStyle('h1', parent=base['Heading1'],
            fontName='Helvetica-Bold', fontSize=18, leading=22,
            textColor=ACCENT, spaceBefore=4, spaceAfter=10),
        'h2': ParagraphStyle('h2', parent=base['Heading2'],
            fontName='Helvetica-Bold', fontSize=13, leading=16,
            textColor=ACCENT, spaceBefore=8, spaceAfter=6),
        'body': ParagraphStyle('body', parent=base['Normal'],
            fontName='Helvetica', fontSize=10, leading=13,
            textColor=colors.HexColor("#2C3E50"),
            spaceAfter=4, alignment=TA_LEFT),
        'caption': ParagraphStyle('caption', parent=base['Normal'],
            fontName='Helvetica-Oblique', fontSize=9, leading=12,
            textColor=ACCENT_LIGHT, alignment=TA_CENTER, spaceAfter=8),
        'finding': ParagraphStyle('finding', parent=base['Normal'],
            fontName='Helvetica-Bold', fontSize=11, leading=15,
            textColor=HIGHLIGHT, spaceAfter=6, leftIndent=8,
            borderColor=HIGHLIGHT, borderWidth=0, borderPadding=4,
            backColor=HIGHLIGHT_BG),
    }


# ===========================================================================
# Helpers
# ===========================================================================

def page_footer(canv, doc):
    canv.saveState()
    canv.setFont("Helvetica", 8)
    canv.setFillColor(ACCENT_LIGHT)
    canv.drawString(MARGIN, 0.3 * inch,
                    f"eIF5A hypusine analysis · generated {datetime.now():%Y-%m-%d %H:%M}")
    canv.drawRightString(PAGE_W - MARGIN, 0.3 * inch, f"page {doc.page}")
    canv.restoreState()


def scaled_image(path, max_w=CONTENT_W, max_h=CONTENT_H - 1.4 * inch):
    if not os.path.exists(path):
        return Paragraph(f"<i>[missing image: {os.path.basename(path)}]</i>",
                         make_styles()['caption'])
    from PIL import Image as PILImage
    with PILImage.open(path) as im:
        w, h = im.size
    aspect = h / w
    tw = max_w
    th = tw * aspect
    if th > max_h:
        th = max_h
        tw = th / aspect
    return Image(path, width=tw, height=th)


def df_to_table(df, max_rows=15, highlight_p_col=None,
                column_subset=None, column_rename=None):
    if df is None or len(df) == 0:
        return Paragraph("<i>No data.</i>", make_styles()['caption'])
    df = df.head(max_rows).copy()
    if column_subset:
        df = df[[c for c in column_subset if c in df.columns]]
    elif len(df.columns) > 8:
        df = df.iloc[:, :8]

    for c in df.columns:
        if df[c].dtype == 'object':
            df[c] = df[c].astype(str).apply(
                lambda s: s[:21] + '…' if len(s) > 22 else s)
        elif pd.api.types.is_float_dtype(df[c]):
            df[c] = df[c].apply(lambda x:
                "" if pd.isna(x)
                else (f"{x:.3e}" if abs(x) > 1e4 or (0 < abs(x) < 1e-3)
                      else f"{x:.3f}"))

    headers = ([column_rename.get(str(c), str(c)) for c in df.columns]
               if column_rename else [str(c) for c in df.columns])
    data = [headers] + df.values.tolist()
    n_cols = len(headers)
    col_w = CONTENT_W / n_cols
    col_widths = [col_w] * n_cols

    style = [
        ('BACKGROUND', (0, 0), (-1, 0), ACCENT),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, 0), 8.5),
        ('FONTSIZE', (0, 1), (-1, -1), 7.5),
        ('FONTNAME', (0, 1), (-1, -1), 'Helvetica'),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('GRID', (0, 0), (-1, -1), 0.25, ACCENT_LIGHT),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 5),
        ('TOPPADDING', (0, 0), (-1, 0), 5),
        ('LEFTPADDING', (0, 0), (-1, -1), 3),
        ('RIGHTPADDING', (0, 0), (-1, -1), 3),
    ]
    for i in range(1, len(data)):
        if i % 2 == 0:
            style.append(('BACKGROUND', (0, i), (-1, i), ROW_ALT))

    if highlight_p_col and highlight_p_col in headers:
        idx = headers.index(highlight_p_col)
        for ri in range(1, len(data)):
            val_str = data[ri][idx]
            try:
                v = float(str(val_str).replace('e', 'E')) if val_str else None
                if v is not None and v < 0.05:
                    style.append(('BACKGROUND', (0, ri), (-1, ri), HIGHLIGHT_BG))
            except (ValueError, AttributeError):
                pass

    t = Table(data, colWidths=col_widths, repeatRows=1)
    t.setStyle(TableStyle(style))
    return t


def read_csv_safe(path):
    if not os.path.exists(path):
        return None
    try:
        return pd.read_csv(path)
    except Exception:
        return None


# ===========================================================================
# Page builders
# ===========================================================================

def page_cover(story, styles, results_root, cohort_audit_path=None):
    story.append(Spacer(1, 1.0 * inch))
    story.append(Paragraph(
        "Plasma hypusine, 8q24 risk genotype,<br/>and prostate cancer aggression",
        styles['title']))
    story.append(Paragraph(
        "Integrated analysis of metabolomics, genotype, and questionnaire data",
        styles['subtitle']))
    story.append(Spacer(1, 0.3 * inch))
    story.append(Paragraph(f"Generated {datetime.now():%B %d, %Y}",
                            styles['caption']))
    story.append(Spacer(1, 0.4 * inch))

    audit = None
    if cohort_audit_path and os.path.exists(cohort_audit_path):
        audit = read_csv_safe(cohort_audit_path)
    if audit is not None and len(audit) > 0:
        story.append(Paragraph("Cohort assembly", styles['h2']))
        story.append(df_to_table(audit))
        story.append(Spacer(1, 0.2 * inch))

    story.append(Paragraph("Report structure", styles['h2']))
    structure = [
        ("Reference", "How the disease-aggression score is constructed"),
        ("Phase 1", "Plasma hypusine: cases vs controls"),
        ("Phase 2", "Genotype × hypusine — 8q24 risk alleles vs concentration"),
        ("Phase 3", "Hypusine × aggression + mediation (risk → hyp → outcome)"),
        ("Phase 0.5", "Within-cancer subgroup stratification (optional)"),
    ]
    rows = pd.DataFrame(structure, columns=['Section', 'Content'])
    story.append(df_to_table(rows))
    story.append(PageBreak())


def page_reference_aggression(story, styles):
    story.append(Paragraph("Reference · disease aggression scoring",
                            styles['h1']))
    story.append(Paragraph(
        "Every aggression analysis below uses the composite scores defined "
        "in this reference table. The questionnaire fields are messy free-text; "
        "each row shows the clean variable derived from it, the high-risk "
        "threshold, and how it weights into the composites.",
        styles['body']))
    story.append(Spacer(1, 0.15 * inch))

    ref = aggression_reference_table()
    story.append(df_to_table(ref, column_rename={
        'source_field': 'source',
        'clean_variable': 'clean var',
        'high_flag': 'high flag',
        'weight_in_weighted_score': 'weight',
        'in_binary_outcome': 'in binary?',
    }))
    story.append(Spacer(1, 0.2 * inch))

    story.append(Paragraph("Composite scores", styles['h2']))
    composites = pd.DataFrame([
        {'score': 'aggression_count',
         'formula': 'sum of all 5 binary flags',
         'range': '0–5',
         'use': 'unweighted count of high-risk features'},
        {'score': 'aggression_weighted',
         'formula': '2·Gleason_high + 2·M+ + T_adv + PSA_high + ECOG_poor',
         'range': '0–7',
         'use': 'Gleason and metastasis double-weighted; continuous-ish severity'},
        {'score': 'aggressive_binary',
         'formula': 'Gleason≥8 OR M+ OR PSA≥20',
         'range': '0 / 1',
         'use': 'D\'Amico-style high-risk dichotomy (primary outcome)'},
    ])
    story.append(df_to_table(composites))
    story.append(PageBreak())


def page_section_intro(story, styles, title, subtitle,
                        key_finding=None, paragraphs=()):
    story.append(Spacer(1, 0.3 * inch))
    story.append(Paragraph(title, styles['h1']))
    story.append(Paragraph(subtitle, styles['subtitle']))
    story.append(Spacer(1, 0.15 * inch))
    for p in paragraphs:
        story.append(Paragraph(p, styles['body']))
    if key_finding:
        story.append(Spacer(1, 0.1 * inch))
        story.append(Paragraph(f"<b>Key finding:</b> {key_finding}",
                                styles['finding']))
    story.append(PageBreak())


def page_plot_with_table(story, styles, plot_path, plot_caption,
                          table_df, table_caption, page_title,
                          highlight_p_col=None):
    story.append(Paragraph(page_title, styles['h2']))
    story.append(scaled_image(plot_path, max_h=4.5 * inch))
    if plot_caption:
        story.append(Paragraph(plot_caption, styles['caption']))
    story.append(Spacer(1, 0.1 * inch))
    if table_df is not None and len(table_df) > 0:
        story.append(df_to_table(table_df, highlight_p_col=highlight_p_col))
        if table_caption:
            story.append(Paragraph(table_caption, styles['caption']))
    story.append(PageBreak())


def page_plot_only(story, styles, plot_path, caption, page_title):
    story.append(Paragraph(page_title, styles['h2']))
    story.append(scaled_image(plot_path, max_h=5.5 * inch))
    if caption:
        story.append(Paragraph(caption, styles['caption']))
    story.append(PageBreak())


def page_table_only(story, styles, table_df, page_title, table_caption=None,
                     highlight_p_col=None):
    story.append(Paragraph(page_title, styles['h2']))
    story.append(df_to_table(table_df, highlight_p_col=highlight_p_col,
                              max_rows=25))
    if table_caption:
        story.append(Paragraph(table_caption, styles['caption']))
    story.append(PageBreak())


# ===========================================================================
# Phase builders
# ===========================================================================

def build_phase1(story, styles, root):
    """Phase 1 — plasma hypusine: cases vs controls."""
    phase_dir = os.path.join(root, 'phase1_cases_vs_controls')
    tables = os.path.join(phase_dir, 'tables')
    plots = os.path.join(phase_dir, 'plots')

    summary = read_csv_safe(os.path.join(tables, 'cases_vs_controls.csv'))
    finding = "Plasma hypusine differs between cases and controls."
    if summary is not None and len(summary) > 0:
        r = summary.iloc[0]
        direction = "higher" if r['median_log10_cases'] > r['median_log10_controls'] else "lower"
        finding = (
            f"Plasma hypusine is {direction} in cases than controls "
            f"(median fold-change = {r['median_fold_change_raw']:.2f}×, "
            f"Mann-Whitney p = {r['mannwhitney_p']:.2e}, "
            f"Cliff's δ = {r['cliffs_delta']:+.2f} [{r['effect']}])."
        )

    page_section_intro(
        story, styles,
        "Phase 1 · Plasma hypusine, cases vs controls",
        "Does plasma hypusine concentration differ between prostate cancer cases and matched controls?",
        key_finding=finding,
        paragraphs=[
            "All analyses use log10-transformed LC-MS intensity for the hypusine "
            "metabolite (PR2026MAR1726). Group comparison is by Mann-Whitney U "
            "(robust to non-normality) with Cliff's δ as the effect-size measure.",
            "The fold-change reported is back-transformed from the median log10 "
            "difference, giving an intuitive multiplicative interpretation on the "
            "raw intensity scale.",
        ],
    )

    page_plot_with_table(
        story, styles,
        plot_path=os.path.join(plots, '01_cases_vs_controls.png'),
        plot_caption="Histogram (left) and boxplot (right) of log10(hypusine). "
                     "Cases shown in red, controls in blue.",
        table_df=summary,
        table_caption="Group comparison summary (Mann-Whitney + Cliff's δ).",
        page_title="Phase 1 · Hypusine distribution by class",
        highlight_p_col='mannwhitney_p',
    )


def build_phase2(story, styles, root):
    """Phase 2 — genotype × hypusine."""
    phase_dir = os.path.join(root, 'phase2_genotype_x_hypusine')
    tables = os.path.join(phase_dir, 'tables')
    plots = os.path.join(phase_dir, 'plots')

    any_carrier = read_csv_safe(os.path.join(tables, 'any_carrier.csv'))
    per_snp = read_csv_safe(os.path.join(tables, 'per_snp_carrier.csv'))
    dose_summary = read_csv_safe(os.path.join(tables, 'dose_response_summary.csv'))
    per_geno = read_csv_safe(os.path.join(tables, 'per_genotype_summary.csv'))
    hwe = read_csv_safe(os.path.join(tables, 'hwe_check.csv'))

    # Build the headline finding from any_carrier in cases
    finding = "Risk-allele carriage shows no significant effect on plasma hypusine."
    if any_carrier is not None and len(any_carrier) > 0:
        cases_row = any_carrier[any_carrier['cohort'] == 'cases']
        if len(cases_row) > 0:
            r = cases_row.iloc[0]
            sig = "no significant" if r['mannwhitney_p'] > 0.05 else "a significant"
            finding = (
                f"Among cases, carriers vs non-carriers (3-SNP score) show "
                f"{sig} difference in hypusine (p = {r['mannwhitney_p']:.2e}, "
                f"δ = {r['cliffs_delta']:+.2f}, fold = {r['median_fold_change_raw']:.2f}×)."
            )

    page_section_intro(
        story, styles,
        "Phase 2 · Genotype × hypusine",
        "Do 8q24 risk alleles affect plasma hypusine concentration?",
        key_finding=finding,
        paragraphs=[
            "Tier 1 cohort (metabolomics × genotype, cases + controls). Four "
            "analytical cuts run for each of three cohort subsets (all / cases / "
            "controls): any-carrier binary, per-SNP carrier, dose-response on "
            "risk allele count, and per-genotype 3-group comparison.",
            "BH-adjusted p-values reported within each panel of multiple tests. "
            "The 3-SNP risk score excludes rs6983267, which was monomorphic in "
            "cases in earlier QC.",
        ],
    )

    # A. Any carrier
    page_plot_with_table(
        story, styles,
        plot_path=os.path.join(plots, '01_any_carrier.png'),
        plot_caption="Carriers (≥1 risk allele on the 3-SNP set) vs non-carriers, "
                     "faceted by cohort (all / cases / controls).",
        table_df=any_carrier,
        table_caption="Any-carrier Mann-Whitney summary by cohort.",
        page_title="Phase 2A · Any-carrier vs non-carrier",
        highlight_p_col='mannwhitney_p',
    )

    # B. Per-SNP carrier
    page_plot_with_table(
        story, styles,
        plot_path=os.path.join(plots, '02_per_snp_cases.png'),
        plot_caption="Per-SNP carrier vs non-carrier (cases only). "
                     "Each panel is one SNP; +/− denote carrier status.",
        table_df=per_snp,
        table_caption="Per-SNP carrier comparison (BH-adjusted within each cohort).",
        page_title="Phase 2B · Per-SNP carrier comparison",
        highlight_p_col='mannwhitney_p_BH',
    )

    # C. Dose-response
    page_plot_with_table(
        story, styles,
        plot_path=os.path.join(plots, '03_dose_response_cases.png'),
        plot_caption="Risk allele count (3-SNP) vs log10(hypusine) in cases. "
                     "Scatter with linear trend (left); grouped 0/1/2/3+ boxplot (right).",
        table_df=dose_summary,
        table_caption="Dose-response summary across cohorts and risk scores.",
        page_title="Phase 2C · Dose-response",
        highlight_p_col='spearman_p',
    )

    # D. Per-genotype
    page_plot_with_table(
        story, styles,
        plot_path=os.path.join(plots, '04_per_genotype_cases.png'),
        plot_caption="Per-genotype log10(hypusine) (cases only), one panel per SNP. "
                     "Kruskal-Wallis across genotype groups.",
        table_df=per_geno,
        table_caption="Per-genotype Kruskal-Wallis summary by cohort.",
        page_title="Phase 2D · Per-genotype comparison",
        highlight_p_col='kruskal_p_BH',
    )

    # HWE
    if hwe is not None and len(hwe) > 0:
        page_table_only(
            story, styles,
            table_df=hwe,
            page_title="Phase 2 · Hardy-Weinberg equilibrium (controls)",
            table_caption="HWE chi-square test per SNP in controls. p > 0.05 = in HWE.",
            highlight_p_col='p_value',
        )


def build_phase3(story, styles, root):
    """Phase 3 — hypusine × aggression + mediation."""
    phase_dir = os.path.join(root, 'phase3_aggression')
    tables = os.path.join(phase_dir, 'tables')
    plots = os.path.join(phase_dir, 'plots')

    continuous = read_csv_safe(os.path.join(tables, 'continuous_corr.csv'))
    binary = read_csv_safe(os.path.join(tables, 'binary_groups.csv'))
    adj_binary = read_csv_safe(os.path.join(tables, 'adjusted_binary_coef.csv'))
    adj_weighted = read_csv_safe(os.path.join(tables, 'adjusted_weighted_coef.csv'))
    mediation = read_csv_safe(os.path.join(tables, 'mediation.csv'))

    # Build headline finding from binary panel
    finding = ("Plasma hypusine does not significantly differentiate aggressive "
               "from non-aggressive disease in this cohort.")
    if binary is not None and len(binary) > 0:
        agg_row = binary[binary['marker'] == 'aggressive_binary']
        if len(agg_row) > 0:
            r = agg_row.iloc[0]
            sig = "no significant" if r['mannwhitney_p'] > 0.05 else "a significant"
            finding = (
                f"Aggressive vs non-aggressive cases show {sig} difference in hypusine "
                f"(p = {r['mannwhitney_p']:.2e}, δ = {r['cliffs_delta']:+.2f}, "
                f"fold = {r['median_fold_change_raw']:.2f}×). "
                f"See reference table for how 'aggressive' is defined."
            )

    page_section_intro(
        story, styles,
        "Phase 3 · Hypusine × disease aggression",
        "Within cases, does plasma hypusine concentration track disease severity?",
        key_finding=finding,
        paragraphs=[
            "Tier 2 cohort (Tier 1 cases × questionnaire). The aggression "
            "variables here are defined in the Reference section: each binary "
            "marker has an explicit threshold, and the composites combine them "
            "with documented weights.",
            "Continuous measures tested with Spearman ρ; binary markers tested "
            "with Mann-Whitney U + Cliff's δ. Adjusted regression controls for "
            "age and site. Mediation tests whether hypusine sits on the causal "
            "path from risk genotype to aggressive disease.",
        ],
    )

    page_plot_with_table(
        story, styles,
        plot_path=os.path.join(plots, '01_continuous_aggression.png'),
        plot_caption="log10(hypusine) vs each continuous aggression measure. "
                     "Scatter with linear trend; Spearman ρ reported per panel.",
        table_df=continuous,
        table_caption="Spearman correlations with continuous aggression "
                      "(BH-adjusted across the panel).",
        page_title="Phase 3A · Continuous aggression correlations",
        highlight_p_col='spearman_p_BH',
    )

    page_plot_with_table(
        story, styles,
        plot_path=os.path.join(plots, '02_binary_aggression.png'),
        plot_caption="log10(hypusine) by each binary aggression marker.",
        table_df=binary,
        table_caption="Binary aggression marker comparisons (BH-adjusted).",
        page_title="Phase 3B · Binary aggression markers",
        highlight_p_col='mannwhitney_p_BH',
    )

    if adj_binary is not None and len(adj_binary) > 0:
        page_table_only(
            story, styles,
            table_df=adj_binary,
            page_title="Phase 3C · Adjusted logistic regression "
                       "(aggressive_binary ~ log10(hyp) + age + site)",
            table_caption="Coefficients from adjusted logistic model. "
                          "Highlighted rows have p < 0.05.",
            highlight_p_col='p',
        )

    if adj_weighted is not None and len(adj_weighted) > 0:
        page_table_only(
            story, styles,
            table_df=adj_weighted,
            page_title="Phase 3C · Adjusted linear regression "
                       "(aggression_weighted ~ log10(hyp) + age + site)",
            table_caption="Coefficients from adjusted OLS model.",
            highlight_p_col='p',
        )

    if mediation is not None and len(mediation) > 0:
        med_row = mediation.iloc[0].to_dict()
        med_finding = (
            f"Indirect effect (a×b) = {med_row.get('indirect_effect', float('nan')):+.4f}, "
            f"95% CI [{med_row.get('indirect_CI_low', float('nan')):+.4f}, "
            f"{med_row.get('indirect_CI_high', float('nan')):+.4f}]."
        )
        story.append(Paragraph("Phase 3D · Mediation analysis", styles['h2']))
        story.append(scaled_image(os.path.join(plots, '03_mediation.png'),
                                   max_h=4.8 * inch))
        story.append(Paragraph(
            "Baron-Kenny mediation with bootstrap CI (1000 resamples). "
            "Path a: risk → log10(hyp) [OLS]. Path b: log10(hyp) → outcome [logistic, "
            "adjusted for risk]. Indirect = a × b.",
            styles['caption']))
        story.append(Paragraph(med_finding, styles['finding']))
        story.append(PageBreak())


def build_phase0_5(story, styles, root):
    """Phase 0.5 — within-cancer subgroup stratification (optional)."""
    phase_dir = os.path.join(root, 'phase0_5_subgroup')
    if not os.path.isdir(phase_dir):
        return
    tables = os.path.join(phase_dir, 'tables')
    plots = os.path.join(phase_dir, 'plots')

    # Optional, just include if present
    cutoff_info = read_csv_safe(os.path.join(tables, 'bimodality_cutoff.csv'))
    associations = read_csv_safe(os.path.join(tables, 'subgroup_associations.csv'))

    page_section_intro(
        story, styles,
        "Phase 0.5 · Within-cancer subgroup stratification",
        "What predicts which cancer patients fall into the elevated-hypusine subgroup?",
        key_finding=(
            "Stratified by bimodality cutoff. See association tests for which "
            "demographic, treatment, genotype, or clinical variables enrich in each group."
        ),
        paragraphs=[
            "Cancer patients split into 'elevated' vs 'baseline' hypusine using "
            "the bimodality cutoff from the case distribution. Every available "
            "variable is then tested for enrichment in the elevated group "
            "(BH-corrected across the panel)."
        ],
    )

    if cutoff_info is not None:
        page_table_only(
            story, styles, table_df=cutoff_info,
            page_title="Phase 0.5 · Bimodality cutoff",
            table_caption="Cutoff selection summary for the elevated-hypusine subgroup.",
        )

    if associations is not None:
        page_table_only(
            story, styles, table_df=associations,
            page_title="Phase 0.5 · Variable enrichment in elevated subgroup",
            table_caption="Per-variable enrichment tests (BH-adjusted).",
            highlight_p_col='p_BH' if 'p_BH' in associations.columns else 'p',
        )


# ===========================================================================
# Top-level build
# ===========================================================================

def build_report(results_root, output_pdf,
                 cohort_audit_path=None,
                 include_subgroup=True):
    """Compile the full PDF report.

    Parameters
    ----------
    results_root : str
        Root directory containing phase1_*, phase2_*, phase3_*, phase0_5_* subdirs.
    output_pdf : str
        Output file path.
    cohort_audit_path : str, optional
        Path to a CSV with cohort assembly counts (shown on cover).
    include_subgroup : bool
        Whether to include the Phase 0.5 subgroup section if its folder exists.
    """
    styles = make_styles()
    story = []

    doc = SimpleDocTemplate(
        output_pdf, pagesize=PAGE_SIZE,
        leftMargin=MARGIN, rightMargin=MARGIN,
        topMargin=MARGIN, bottomMargin=MARGIN,
        title="eIF5A hypusine analysis report",
        author="hypusine pipeline",
    )

    page_cover(story, styles, results_root, cohort_audit_path=cohort_audit_path)
    page_reference_aggression(story, styles)
    build_phase1(story, styles, results_root)
    build_phase2(story, styles, results_root)
    build_phase3(story, styles, results_root)
    if include_subgroup:
        build_phase0_5(story, styles, results_root)

    doc.build(story, onFirstPage=page_footer, onLaterPages=page_footer)
    return output_pdf
