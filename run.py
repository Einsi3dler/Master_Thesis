#!/usr/bin/env python3
"""
run.py
------
Single entry point for the eif5a toolkit. Each subcommand calls one of the
modules in this folder. Run `python run.py` to list them, or
`python run.py <command> -h` for a command's options.

Commands
    qr         make a QR code PNG/SVG (for slides, papers, etc.)
    cohorts    build tier1 + tier2 cohorts from the three source files
    tier1      run tier1 analyses  -> phase1 + phase2 tables/plots
    tier2      run tier2 analyses  -> phase3 tables/plots   (needs statsmodels)
    subgroup   run within-cancer subgroup stratification -> phase0_5
    report     compile the results tree into one PDF
    pipeline   cohorts -> tier1 -> tier2 -> subgroup -> report
"""

from __future__ import annotations
import argparse
import os
import shutil
import sys


# --------------------------------------------------------------------------
# small IO helpers
# --------------------------------------------------------------------------

def _load_table(path):
    import pandas as pd
    ext = os.path.splitext(path)[1].lower()
    if ext in (".csv",):
        return pd.read_csv(path)
    if ext in (".tsv",):
        return pd.read_csv(path, sep="\t")
    return pd.read_excel(path)          # .xlsx / .xlsm / .xls / anything else


def _mk(*parts):
    d = os.path.join(*parts)
    os.makedirs(d, exist_ok=True)
    return d


def _save_df(df, path):
    if df is not None and len(df) > 0:
        df.to_csv(path, index=False)
        return True
    return False


def _save_row(d, path):
    import pandas as pd
    if d:
        pd.DataFrame([d]).to_csv(path, index=False)
        return True
    return False


# --------------------------------------------------------------------------
# commands
# --------------------------------------------------------------------------

def cmd_qr(args):
    from eif5a_qr import make_qr
    written = make_qr(
        args.data, out=args.out, box=args.box, border=args.border,
        dark=args.dark, light=args.light, error=args.ec, svg=args.svg,
    )
    print("Wrote:", *written)


def cmd_cohorts(args):
    from eif5a_cohorts import build_integrated_cohorts
    metab = _load_table(args.metab)
    res = build_integrated_cohorts(
        metab, args.geno_ref, args.quest,
        metab_id_col=args.metab_id_col,
        metab_class_col=args.metab_class_col,
        hypusine_col=args.hypusine_col,
    )
    out = args.out
    os.makedirs(out, exist_ok=True)
    res.tier1.to_csv(os.path.join(out, "tier1.csv"), index=False)
    res.tier2_cases.to_csv(os.path.join(out, "tier2.csv"), index=False)
    res.id_audit.to_csv(os.path.join(out, "cohort_audit.csv"), index=False)
    print(f"tier1 n={res.n_tier1}  tier2 n={res.n_tier2}")
    print(f"Wrote {out}/tier1.csv, tier2.csv, cohort_audit.csv")


def cmd_tier1(args):
    import pandas as pd
    from eif5a_hypusine_tier1 import run_tier1
    from eif5a_cohorts import hwe_check, RISK_ALLELE_SNPS
    import eif5a_plots as P

    t1 = pd.read_csv(args.tier1_csv)
    res = run_tier1(t1)
    root = args.results_root

    # Phase 1
    p1t = _mk(root, "phase1_cases_vs_controls", "tables")
    p1p = _mk(root, "phase1_cases_vs_controls", "plots")
    _save_row(res["cases_vs_controls"], os.path.join(p1t, "cases_vs_controls.csv"))
    P.plot_cases_vs_controls(t1, res["cases_vs_controls"],
                             os.path.join(p1p, "01_cases_vs_controls.png"))

    # Phase 2
    p2t = _mk(root, "phase2_genotype_x_hypusine", "tables")
    p2p = _mk(root, "phase2_genotype_x_hypusine", "plots")
    _save_df(res["any_carrier"], os.path.join(p2t, "any_carrier.csv"))
    _save_df(res["per_snp_carrier"], os.path.join(p2t, "per_snp_carrier.csv"))
    _save_df(res["dose_response_summary"], os.path.join(p2t, "dose_response_summary.csv"))
    _save_df(res["per_genotype_summary"], os.path.join(p2t, "per_genotype_summary.csv"))

    hwe_rows = [hwe_check(t1, s) for s in RISK_ALLELE_SNPS]
    hwe_rows = [r for r in hwe_rows if r]
    if hwe_rows:
        pd.DataFrame(hwe_rows).to_csv(os.path.join(p2t, "hwe_check.csv"), index=False)

    P.plot_any_carrier(t1, res["any_carrier"],
                       os.path.join(p2p, "01_any_carrier.png"))
    P.plot_per_snp_carrier(t1, res["per_snp_carrier"],
                           os.path.join(p2p, "02_per_snp_cases.png"), cohort="cases")
    P.plot_dose_response(t1, res["dose_response_summary"], res["dose_response_grouped"],
                         os.path.join(p2p, "03_dose_response_cases.png"),
                         risk_col="risk_alleles_3snp", cohort="cases")
    P.plot_per_genotype(t1, res["per_genotype_summary"], res["per_genotype_tables"],
                        os.path.join(p2p, "04_per_genotype_cases.png"), cohort="cases")
    print(f"Wrote phase1 + phase2 tables/plots under {root}")


def cmd_tier2(args):
    import pandas as pd
    from eif5a_hypusine_tier2 import run_tier2
    import eif5a_plots as P

    t2 = pd.read_csv(args.tier2_csv)
    res = run_tier2(t2, n_bootstrap=args.bootstrap)
    root = args.results_root
    p3t = _mk(root, "phase3_aggression", "tables")
    p3p = _mk(root, "phase3_aggression", "plots")

    _save_df(res["continuous_corr"], os.path.join(p3t, "continuous_corr.csv"))
    _save_df(res["binary_groups"], os.path.join(p3t, "binary_groups.csv"))

    ab = res.get("adjusted_binary")
    if isinstance(ab, dict) and "coefficients" in ab:
        ab["coefficients"].to_csv(os.path.join(p3t, "adjusted_binary_coef.csv"), index=False)
    aw = res.get("adjusted_weighted")
    if isinstance(aw, dict) and "coefficients" in aw:
        aw["coefficients"].to_csv(os.path.join(p3t, "adjusted_weighted_coef.csv"), index=False)

    med = res.get("mediation_binary")
    if med:
        _save_row(med, os.path.join(p3t, "mediation.csv"))

    P.plot_hyp_vs_continuous_aggression(t2, res["continuous_corr"],
                                        os.path.join(p3p, "01_continuous_aggression.png"))
    P.plot_hyp_by_binary_aggression(t2, res["binary_groups"],
                                    os.path.join(p3p, "02_binary_aggression.png"))
    if med:
        P.plot_mediation(med, os.path.join(p3p, "03_mediation.png"))
    print(f"Wrote phase3 tables/plots under {root}")


def cmd_subgroup(args):
    import pandas as pd
    from eif5a_subgroup_stratification import run_subgroup_analysis

    t1 = pd.read_csv(args.tier1_csv)
    t2 = pd.read_csv(args.tier2_csv)
    root = args.results_root
    p05t = _mk(root, "phase0_5_subgroup", "tables")
    p05p = _mk(root, "phase0_5_subgroup", "plots")

    run_subgroup_analysis(t1, t2, p05t, p05p, hypusine_col_metab=args.hypusine_col)

    # alias native outputs to the names the PDF report looks for
    for src, dst in (("subgroup_summary.csv", "bimodality_cutoff.csv"),
                     ("subgroup_test_results.csv", "subgroup_associations.csv")):
        s = os.path.join(p05t, src)
        if os.path.exists(s):
            shutil.copyfile(s, os.path.join(p05t, dst))
    print(f"Wrote phase0_5 tables/plots under {root}")


def cmd_report(args):
    from eif5a_pdf_report import build_report
    out = build_report(
        args.results_root, args.out,
        cohort_audit_path=args.audit,
        include_subgroup=not args.no_subgroup,
    )
    print("Wrote:", out)


def cmd_pipeline(args):
    # 1) cohorts
    cmd_cohorts(args)
    tier1_csv = os.path.join(args.out, "tier1.csv")
    tier2_csv = os.path.join(args.out, "tier2.csv")
    audit_csv = os.path.join(args.out, "cohort_audit.csv")

    # 2) tier1
    cmd_tier1(argparse.Namespace(tier1_csv=tier1_csv, results_root=args.out))

    # 3) tier2 (needs statsmodels; keep going if unavailable)
    try:
        cmd_tier2(argparse.Namespace(tier2_csv=tier2_csv, results_root=args.out,
                                     bootstrap=args.bootstrap))
    except Exception as e:
        print(f"[pipeline] tier2 skipped: {type(e).__name__}: {e}", file=sys.stderr)

    # 4) subgroup
    try:
        cmd_subgroup(argparse.Namespace(tier1_csv=tier1_csv, tier2_csv=tier2_csv,
                                        results_root=args.out,
                                        hypusine_col=args.subgroup_hypusine_col))
    except Exception as e:
        print(f"[pipeline] subgroup skipped: {type(e).__name__}: {e}", file=sys.stderr)

    # 5) report
    cmd_report(argparse.Namespace(results_root=args.out, out=args.report,
                                  audit=audit_csv, no_subgroup=False))


# --------------------------------------------------------------------------
# arg parsing
# --------------------------------------------------------------------------

def build_parser():
    p = argparse.ArgumentParser(
        prog="run.py",
        description="eif5a toolkit dispatcher. Pick a command below.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = p.add_subparsers(dest="command", metavar="<command>")

    # qr
    q = sub.add_parser("qr", help="make a QR code PNG/SVG")
    q.add_argument("data", help="URL or text to encode")
    q.add_argument("-o", "--out", default="qr.png")
    q.add_argument("--box", type=int, default=12, help="module size in px")
    q.add_argument("--border", type=int, default=4, help="quiet-zone modules")
    q.add_argument("--ec", default="M", choices=list("LMQH"))
    q.add_argument("--dark", default="#000000")
    q.add_argument("--light", default="#ffffff")
    q.add_argument("--svg", action="store_true", help="also write vector SVG")
    q.set_defaults(func=cmd_qr)

    # cohorts
    c = sub.add_parser("cohorts", help="build tier1 + tier2 cohorts")
    c.add_argument("--metab", required=True, help="metabolomics table (xlsx/csv)")
    c.add_argument("--geno-ref", required=True, help="Full_genotype_Reference.xlsx")
    c.add_argument("--quest", required=True, help="Questionaire.xlsx")
    c.add_argument("--out", default="results", help="output dir for cohort CSVs")
    c.add_argument("--metab-id-col", default="patient_id")
    c.add_argument("--metab-class-col", default="Class")
    c.add_argument("--hypusine-col", default="PR2026MAR1726")
    c.set_defaults(func=cmd_cohorts)

    # tier1
    t1 = sub.add_parser("tier1", help="tier1 analyses -> phase1 + phase2")
    t1.add_argument("--tier1-csv", required=True)
    t1.add_argument("--results-root", default="results")
    t1.set_defaults(func=cmd_tier1)

    # tier2
    t2 = sub.add_parser("tier2", help="tier2 analyses -> phase3 (needs statsmodels)")
    t2.add_argument("--tier2-csv", required=True)
    t2.add_argument("--results-root", default="results")
    t2.add_argument("--bootstrap", type=int, default=1000)
    t2.set_defaults(func=cmd_tier2)

    # subgroup
    sg = sub.add_parser("subgroup", help="within-cancer subgroup -> phase0_5")
    sg.add_argument("--tier1-csv", required=True)
    sg.add_argument("--tier2-csv", required=True)
    sg.add_argument("--results-root", default="results")
    sg.add_argument("--hypusine-col", default="PR2026MAR1726")
    sg.set_defaults(func=cmd_subgroup)

    # report
    r = sub.add_parser("report", help="compile results tree into a PDF")
    r.add_argument("--results-root", default="results")
    r.add_argument("-o", "--out", default="eif5a_report.pdf")
    r.add_argument("--audit", default=None, help="cohort_audit.csv for the cover")
    r.add_argument("--no-subgroup", action="store_true")
    r.set_defaults(func=cmd_report)

    # pipeline
    pl = sub.add_parser("pipeline", help="cohorts -> tier1 -> tier2 -> subgroup -> report")
    pl.add_argument("--metab", required=True)
    pl.add_argument("--geno-ref", required=True)
    pl.add_argument("--quest", required=True)
    pl.add_argument("--out", default="results")
    pl.add_argument("--report", default="eif5a_report.pdf")
    pl.add_argument("--bootstrap", type=int, default=1000)
    pl.add_argument("--metab-id-col", default="patient_id")
    pl.add_argument("--metab-class-col", default="Class")
    pl.add_argument("--hypusine-col", default="PR2026MAR1726")
    pl.add_argument("--subgroup-hypusine-col", default="PR2026MAR1726")
    pl.set_defaults(func=cmd_pipeline)

    return p


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "command", None):
        parser.print_help()
        return
    args.func(args)


if __name__ == "__main__":
    main()
