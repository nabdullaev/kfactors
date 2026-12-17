# Report figures and tables

This folder builds a kit of figures (vector PDF) and LaTeX tables prepared for the project
report from the benchmark outputs in [`results/`](../results/RESULTS.md); the submitted report
draws its own figures. The generated files are committed
next to the scripts, so they can be compared after a re-run.

| file | what it is |
|---|---|
| `figures/make_report_figures.py` | writes `figures/fig1`-`fig6` (PDF), `figures/figure_numbers.json` and `figures/preview/*.png` |
| `tables/make_report_tables.py` | writes the five `tables/tab_*.tex` files (booktabs) |
| `references.bib` | BibTeX entries for the report; every journal entry was checked against its Crossref record |

## Rebuild

Run from the repository root, in the environment of the main README (step 1 of
"Reproduce the results"). No data download is needed: the scripts read only `results/`.

```bash
.venv/bin/python report/figures/make_report_figures.py   # about 2 s
.venv/bin/python report/tables/make_report_tables.py     # under 1 s
```

Options of both scripts: `--results <dir>` (default: `results/` of this repository) and
`--out <dir>` (default: the script's own folder). A re-run on the same machine with the same
library versions gives byte-identical files (no creation dates are written). On another machine
the PDF bytes can differ if a different serif font is installed (the figures use Times New Roman
and fall back to STIX or DejaVu Serif); the plotted numbers do not change.

## Which file each output reads

All paths are relative to `results/`.

| output | inputs |
|---|---|
| `fig1_eigenvalues_noise_vs_real.pdf` | (a) simulated inside the script: numpy `default_rng(125)`, n = 250, p = 125, standard normal, correlation matrix; (b) `real/french_100_daily/spectrum.json`, `real/french_100_daily/report_rules.csv` |
| `fig2_simulation_exact_k.pdf` | `leaderboard.csv`, cross-checked against `sim/raw.csv` |
| `fig3_pricing_kcurve.pdf` | `real/jkp_usa_monthly/experiments/tangency_w240/` (`summary.json`, `curve.csv`, `rules.csv`, `k_used.csv`) |
| `fig4_risk_trading_kcurves.pdf` | `real/french_100_daily/experiments/minvar_w126/` and `real/binance_top100/experiments/statarb_w90/` (the same files, plus `specs_summary.csv`) |
| `fig5_detect_vs_use.pdf` | `leaderboard.csv` and `real/jkp_usa_monthly/experiments/tangency_w240/` |
| `fig6_scaling.pdf` | `derived/scaling.csv` (written by `derived/scaling_benchmark.py`; RESULTS.md Section 8) |
| `figure_numbers.json` | every plotted number with its source file |
| `tab_tools_comparison.tex` | static; the evidence for every cell is in the file's comment block (library versions, source lines, the re-run of scikit-learn's `PCA("mle")`) |
| `tab_reference_checks.tex` | static; the test behind every row is named in the file's comment block (`tests/...`) |
| `tab_sim_leaderboard.tex` | `leaderboard.csv` (simulation section: pooled and per design family) |
| `tab_real_per_use.tex` | `summary.json`, `curve.csv` and `rules.csv` of `real/jkp_usa_monthly/experiments/tangency_w240/`, `real/french_100_daily/experiments/minvar_w126/` and `real/binance_top100/experiments/statarb_w90/` |
| `tab_h3.tex` | `derived/h3_useful.csv`, `derived/h3_useful_summary.csv` |

## Built-in checks

Each script stops with an error if a check fails, so a changed result file cannot silently
change a figure or a table.

* Figure 1: every pure-noise eigenvalue lies below the Marchenko-Pastur edge
  (1 + sqrt(p/(n - 1)))^2; the number of eigenvalues above each edge equals the k of the rules
  `mp` and `mp_market` in `report_rules.csv`.
* Figure 2: the exact-k share recomputed from `sim/raw.csv` equals `leaderboard.csv`.
* Figures 3-5: each rule's median k in `rules.csv` equals the median of its path in
  `k_used.csv`; the risk oracle k is the k with the lowest volatility.
* Figure 6: only scikit-learn's MLE has missing cells, and only where p > n; the headline times
  equal RESULTS.md Section 8.
* Tables: the headline values of RESULTS.md Sections 2.1-2.2, 3.2-3.4 and 5.3 are asserted.

## Using the files in LaTeX

The tables need `\usepackage{booktabs}`; the figures need `\usepackage{graphicx}`.

All five tables fit the NeurIPS text width of 5.5 in with the NeurIPS fonts (Times, 10 pt). The
tools and reference-check tables use `\small` and column widths given as fractions of
`\linewidth`. The three wide tables (`tab_sim_leaderboard`, `tab_real_per_use`, `tab_h3`; meant
for the appendix) set their font to 8 pt themselves (`\fontsize{8}{9.5}\selectfont`): the
NeurIPS style makes `\footnotesize` 9 pt, and at 9 pt these tables are wider than the text.

The figures are drawn for the same text width (the PDFs are 4.9-5.8 in wide after cropping),
so `\includegraphics[width=\linewidth]{...}` (Figure 5: `0.9\linewidth`) keeps the text close
to its drawn size of 7-8 pt.
