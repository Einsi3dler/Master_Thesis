# eif5a

Run everything through `run.py`. List commands:

```bash
python run.py
```

## QR code (for a presentation)

```bash
python run.py qr "https://your-link-here" -o slides_qr.png
python run.py qr "https://your-link-here" -o slides_qr.png --box 16 --ec H --svg
```

Or standalone: `python eif5a_qr.py "https://your-link-here" -o slides_qr.png`

Options: `--box` module size (px), `--border` quiet-zone modules, `--ec` L/M/Q/H,
`--dark`/`--light` hex colors, `--svg` also write a vector copy.

## Analysis

```bash
# 1. build cohorts from the three source files
python run.py cohorts --metab metab.xlsx --geno-ref Full_genotype_Reference.xlsx \
    --quest Questionaire.xlsx --out results

# 2. run analyses
python run.py tier1    --tier1-csv results/tier1.csv --results-root results
python run.py tier2    --tier2-csv results/tier2.csv --results-root results
python run.py subgroup --tier1-csv results/tier1.csv --tier2-csv results/tier2.csv \
    --results-root results

# 3. compile the PDF
python run.py report --results-root results -o eif5a_report.pdf --audit results/cohort_audit.csv
```

Everything end to end:

```bash
python run.py pipeline --metab metab.xlsx --geno-ref Full_genotype_Reference.xlsx \
    --quest Questionaire.xlsx --out results --report eif5a_report.pdf
```

Add `-h` to any command for its options.

## Requirements

`numpy pandas scipy matplotlib reportlab pillow` for everything except `tier2`,
which also needs `statsmodels`. `qr` needs only `reportlab` + `pillow`.
