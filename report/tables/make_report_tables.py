#!/usr/bin/env python
"""LaTeX (booktabs) tables for the kfactors report.

    python report/tables/make_report_tables.py [--results <results dir>] [--out <dir>]

Run from the repository root with the kfactors environment. The default --results is the
repository's results/ folder (the parent of report/ holds it). Writes into --out (default: the
folder of this script):

  tab_tools_comparison.tex   kfactors vs existing Python tools (static, verified facts; sources in
                             the file's comments)
  tab_reference_checks.tex   accuracy checks against reference implementations and known answers
                             (static; one row per test in kfactors/tests, named in the comments)
  tab_sim_leaderboard.tex    simulation leaderboard: 17 rule configurations, exact %, MAE, bias,
                             exact % per design family (results/leaderboard.csv)
  tab_real_per_use.tex       real data, one column group per use: each rule's median k and its
                             regret with the paired 90% interval (results/real/*/experiments/*)
  tab_h3.tex                 H3: the rule recommended by report() vs the two textbook rules in the
                             seven real-data experiments (results/derived/h3_useful*.csv)

Numbers are formatted from the result files and cross-checked against RESULTS.md values that
are asserted below; the script stops if a file changed. Requires only pandas.
"""
import argparse
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
# Font of the three wide tables (simulation, real data, H3). \footnotesize is 9 pt in the NeurIPS
# style (8 pt in the article class), and at 9 pt these tables are wider than the 5.5 in NeurIPS
# text width, so they set 8 pt explicitly: the same size in both classes.
WIDE_FONT = r"\fontsize{8}{9.5}\selectfont"
WIDE_NOTE = "Font: 8 pt (set in the table), so it fits the 5.5 in NeurIPS text width."
# <repo>/report/tables -> <repo>/report -> <repo>; the benchmark outputs live in <repo>/results.
DEFAULT_RESULTS = HERE.parents[1] / "results"
RULES = ["variance_share", "kaiser", "mp", "mp_market", "gavish_donoho",
         "bai_ng", "ahn_horenstein", "onatski", "parallel"]
NAME = {"variance_share": "Variance share (90\\%)", "kaiser": "Kaiser",
        "mp": "Marchenko--Pastur edge", "mp_market": "Market-adjusted MP edge",
        "gavish_donoho": "Gavish--Donoho", "bai_ng": "Bai--Ng ($IC_{p2}$)",
        "ahn_horenstein": "Ahn--Horenstein (ER)", "onatski": "Onatski",
        "parallel": "Parallel analysis"}
CONFIG_NAME = {   # simulation leaderboard labels (default options unless shown)
    "onatski": "Onatski",
    "parallel(null=circular)": "Parallel analysis, circular-shift null",
    "parallel(devolatilize=true, null=circular)": "Parallel analysis, circular, de-volatilised",
    "parallel(null=block)": "Parallel analysis, block null",
    "mp_market": "Market-adjusted MP edge",
    "parallel": "Parallel analysis (permutation null)",
    "mp": "Marchenko--Pastur edge (mean noise)",
    "parallel(devolatilize=true)": "Parallel analysis, de-volatilised",
    "bai_ng(criterion=PC_p1)": "Bai--Ng $PC_{p1}$",
    "gavish_donoho": "Gavish--Donoho",
    "bai_ng(criterion=IC_p1)": "Bai--Ng $IC_{p1}$",
    "bai_ng": "Bai--Ng $IC_{p2}$",
    "ahn_horenstein(stat=GR)": "Ahn--Horenstein GR",
    "ahn_horenstein": "Ahn--Horenstein ER",
    "mp(noise=median)": "Marchenko--Pastur edge (median noise)",
    "kaiser": "Kaiser (eigenvalue $>$ 1)",
    "variance_share": "Variance share (90\\%)",
}


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def write(out: Path, name: str, header: list, body: str, written: list):
    text = "".join(f"% {line}\n" if line else "%\n" for line in header) + body
    (out / name).write_text(text)
    written.append(name)


def f(x, nd):
    s = f"{float(x):.{nd}f}"
    if s.startswith("-") and float(s) == 0:
        s = s[1:]                          # no "-0.00"
    return s.replace("-", "$-$")


def fs(x, nd):
    """Signed: +0.60 / $-$0.74."""
    v = float(x)
    s = f(v, nd)
    return s if s.startswith("$-$") or float(f"{v:.{nd}f}") == 0 else "+" + s


# ----------------------------------------------------------------------------- static tables

def ragged_rows(body: str) -> str:
    """Left-align the text in p{} columns without the array package: every cell starts with
    \\raggedright and rows end with \\tabularnewline (avoids stretched inter-word spaces)."""
    out = []
    for line in body.splitlines():
        t = line.strip()
        if "&" in t and t.endswith("\\\\"):
            indent = line[: len(line) - len(line.lstrip())]
            cells = [c.strip() for c in t[:-2].split(" & ")]
            line = indent + " & ".join("\\raggedright " + c for c in cells) + " \\tabularnewline"
        out.append(line)
    return "\n".join(out) + ("\n" if body.endswith("\n") else "")


def tab_tools_comparison(out: Path, written: list):
    header = [
        "Table: kfactors vs existing Python tools for choosing the number of PCA factors k.",
        "Generated by make_report_tables.py (static content). Sources of every cell:",
        "  scikit-learn 1.9.1, statsmodels 0.15.0, optht 0.2.0 = versions in the kfactors .venv;",
        "  sklearn PCA(n_components='mle') on a 50 x 100 matrix raises 'ValueError: n_components='mle'",
        "    is only supported if n_samples >= n_features' (re-run with scikit-learn 1.9.1);",
        "  statsmodels/multivariate/pca.py line 626: '# TODO: This needs careful testing, ...' above the",
        "    IC computation; PCA.ic is a table of IC_p1..IC_p3 values (no chosen k is returned); no file in",
        "    statsmodels/multivariate/tests references '.ic' (grep over the installed 0.15.0 test suite);",
        "  optht: optht(beta, sv, sigma) returns the number of kept singular values, raises ValueError",
        "    when none survives (kfactors/src/kfactors/baselines.py, optht_threshold);",
        "  horns 0.6.0 (PyPI metadata): requires numpy<2.0 and numba-stats; not seedable per",
        "    kfactors/src/kfactors/baselines.py (horns_parallel docstring); not installed in .venv;",
        "  skfolio DenoiseCovariance (GitHub main, src/skfolio/moments/covariance/_denoise_covariance.py):",
        "    the Marchenko-Pastur count n_facts is a local variable of fit(); fitted attributes are",
        "    covariance_, covariance_estimator_, n_features_in_, feature_names_in_;",
        "  arbitragelab PCAStrategy (GitHub master, arbitragelab/other_approaches/pca_approach.py):",
        "    __init__(self, n_components: int = 15), no automatic choice;",
        "  kfactors: README.md (Selection rules, Strategies and evaluation), docs/design.md.",
        "skfolio and arbitragelab are not kfactors dependencies, so their rows are not pinned to a version.",
        "Needs: \\usepackage{booktabs}.",
    ]
    body = r"""\begin{table}[t]
  \centering
  \caption{kfactors and existing Python tools for choosing the number of PCA factors $k$.}
  \label{tab:tools}
  \small
  \setlength{\tabcolsep}{4pt}
  \begin{tabular}{@{}p{0.2\linewidth}p{0.36\linewidth}p{0.38\linewidth}@{}}
    \toprule
    Tool & How $k$ is chosen & What it lacks for return panels (kfactors: what it adds) \\
    \midrule
    scikit-learn 1.9.1 & \texttt{PCA(n\_components=0.9)} (variance share) or \texttt{"mle"} (Minka) & \texttt{"mle"} raises an error when $n < p$; no rule from random matrix theory or econometrics \\
    statsmodels 0.15.0 & \texttt{PCA.ic}: Bai--Ng $IC_{p1}$--$IC_{p3}$ values & returns criterion values, not $k$; source marked ``needs careful testing''; no test covers \texttt{.ic} \\
    optht 0.2.0 & Gavish--Donoho optimal hard threshold & one rule; raises an error when no singular value survives \\
    horns 0.6.0 & Horn's parallel analysis & requires \texttt{numpy<2}; not seedable \\
    skfolio & Marchenko--Pastur count inside \texttt{DenoiseCovariance} & the count is internal to \texttt{fit} and not exposed \\
    arbitragelab & \texttt{PCAStrategy(n\_components=15)} & fixed default; no automatic choice \\
    \midrule
    kfactors & nine rules behind \texttt{select\_k(X, method)}, $p \ge n$ supported; \texttt{report(X)} bootstraps each rule's $k$ & adds walk-forward $k$-curves: what each $k$ costs for pricing, risk and trading \\
    \bottomrule
  \end{tabular}
\end{table}
"""
    write(out, "tab_tools_comparison.tex", header, ragged_rows(body), written)


def tab_reference_checks(out: Path, written: list):
    header = [
        "Table: accuracy checks against reference implementations and known answers.",
        "Generated by make_report_tables.py (static content). Every row is a test in kfactors/tests:",
        "  test_rules.py::test_bai_ng_matches_statsmodels (12 panels; IC_p1..3, normalize True/False;",
        "    same argmin, criteria equal up to the constant ln(np), rtol 1e-8)",
        "  test_rules.py::test_gavish_donoho_matches_optht (k_uncapped == optht k, >= 20 panel/scaling cases)",
        "  test_baselines.py::test_optht_agrees_with_kfactors_gavish_donoho, test_mle_matches_sklearn_directly",
        "  test_plots.py::test_mp_median_matches_optht (abs 5e-4), test_mp_median_monte_carlo (rel 1%),",
        "    test_rules.py::test_gd_constants (lambda*(1) = 4/sqrt(3), omega(1) = 2.858 +- 1e-3)",
        "  test_model.py::test_matches_sklearn_pca_up_to_sign (|v.c| = 1 within 1e-10, eigenvalues rtol 1e-10),",
        "    test_residual_returns_out_of_sample_matches_statsmodels (OLS betas rtol 1e-9, residuals atol 1e-14),",
        "    test_covariance_components_and_ledoit_wolf_cross_check (sklearn LedoitWolf, rtol 1e-10)",
        "  test_sklearn_api.py::test_sklearn_compatible (sklearn check_estimator suite),",
        "    test_selected_pca_matches_sklearn_pca (scores up to sign, atol 1e-8)",
        "  test_minvar.py::test_matches_closed_form_gmv (explicit inverse, rtol 1e-8), test_tiny_known_answer",
        "    (2 assets, S = [[4,1],[1,2]] -> w = [0.25, 0.75])",
        "  test_sdf.py::test_k1_closed_form (rtol 1e-10)",
        "  test_statarb.py::test_fit_ar1_matches_least_squares (abs 1e-10)",
        "  test_engine.py::test_timing_matches_reference (lag 0/1/2, rebalance 1/3, cost 0/25 bps, atol 1e-14),",
        "    test_drift_option_matches_buy_and_hold_reference (atol 1e-13),",
        "    test_leakage_corrupting_future_rows_leaves_weights_unchanged",
        "  test_metrics.py::test_cscv_matches_brute_force_and_custom_metric (rtol 1e-12),",
        "    test_sharpe_known_answer_and_nan_handling, test_max_drawdown_known_answers",
        "  test_report.py::TestCalibrate::test_matches_sklearn_on_noisy_multiclass (sklearn DecisionTreeClassifier)",
        "  test_loaders.py::test_jkp_known_answer, test_french_daily_known_answer_and_sentinels,",
        "    test_binance_panel_known_answer (offline fixtures in tests/fixtures)",
        "Needs: \\usepackage{booktabs}.",
    ]
    body = r"""\begin{table}[t]
  \centering
  \caption{Accuracy checks against reference implementations and known answers (all in the automated test suite).}
  \label{tab:refchecks}
  \small
  \setlength{\tabcolsep}{4pt}
  \begin{tabular}{@{}p{0.27\linewidth}p{0.36\linewidth}p{0.31\linewidth}@{}}
    \toprule
    kfactors component & Reference & Agreement \\
    \midrule
    \texttt{bai\_ng} rule & statsmodels \texttt{PCA.ic} & same $k$; criteria equal up to $\ln(np)$ (rel.\ $10^{-8}$) \\
    \texttt{gavish\_donoho} rule & optht & same $k$ on every test panel \\
    Marchenko--Pastur median & optht; Monte Carlo & $5\cdot10^{-4}$; 1\% \\
    \texttt{FactorModel} (PCA) & scikit-learn \texttt{PCA} & eigenvectors and eigenvalues to $10^{-10}$ \\
    Residual regression & statsmodels OLS & betas $10^{-9}$ (rel.), residuals $10^{-14}$ \\
    Ledoit--Wolf residual covariance & scikit-learn \texttt{LedoitWolf} & $10^{-10}$ (rel.) \\
    \texttt{SelectedPCA}, \texttt{FactorCountSelector} & scikit-learn \texttt{check\_estimator}; \texttt{PCA} & all checks pass; scores to $10^{-8}$ \\
    Minimum-variance weights & closed form $S^{-1}\mathbf{1}/\mathbf{1}^\top S^{-1}\mathbf{1}$; 2-asset case & $10^{-8}$ (rel.); exact $(0.25, 0.75)$ \\
    Tangency portfolio, $k=1$ & closed form & $10^{-10}$ (rel.) \\
    Stat-arb AR(1) fit & least squares & $10^{-10}$ \\
    Walk-forward engine & independent reference backtest & returns, costs, turnover to $10^{-14}$ \\
    No look-ahead & all rows after $t$ corrupted & weights at $t$ unchanged \\
    PBO (CSCV) & brute-force enumeration & $10^{-12}$ (rel.) \\
    Data loaders & hand-made fixture files & known panels reproduced \\
    \bottomrule
  \end{tabular}
\end{table}
"""
    write(out, "tab_reference_checks.tex", header, ragged_rows(body), written)


# ----------------------------------------------------------------------------- simulation

def tab_sim_leaderboard(results: Path, out: Path, written: list):
    path = results / "leaderboard.csv"
    lb = read_csv(path)
    sim = lb[lb["section"] == "sim"]
    ov = sim[sim["group"] == "overall"].copy()
    ov["rank"] = ov["rank"].astype(float).astype(int)
    ov = ov.sort_values("rank")
    if len(ov) != 17 or set(ov["rule"]) != set(CONFIG_NAME):
        raise RuntimeError("unexpected rule configurations in leaderboard.csv")
    fam = {g: sim[sim["group"] == f"family={g}"].set_index("rule") for g in
           ("market", "null", "pervasive", "spiked", "weak")}
    # values asserted from RESULTS.md, Sections 2.1-2.2
    o = ov.set_index("rule")
    assert f"{o.loc['onatski', 'mae']:.3f}" == "0.776" and f"{o.loc['mp_market', 'exact_pct']:.1f}" == "59.6"
    assert f"{fam['weak'].loc['mp(noise=median)', 'exact_pct']:.1f}" == "48.3"
    best_exact = ov["exact_pct"].astype(float).max()
    best_mae = ov["mae"].astype(float).min()
    best_fam = {g: fam[g]["exact_pct"].astype(float).max() for g in fam}
    n_fam = {g: int(float(fam[g]["n"].iloc[0])) for g in fam}
    n_all = int(float(ov["n"].iloc[0]))

    def bold_if(v, best, nd):
        s = f(v, nd)
        return f"\\textbf{{{s}}}" if abs(float(v) - best) < 1e-12 else s

    rows = []
    for _, r in ov.iterrows():
        cells = [str(r["rank"]), CONFIG_NAME[r["rule"]], bold_if(r["exact_pct"], best_exact, 1),
                 bold_if(r["mae"], best_mae, 3), fs(r["bias"], 3)]
        cells += [bold_if(fam[g].loc[r["rule"], "exact_pct"], best_fam[g], 1) for g in fam]
        rows.append("    " + " & ".join(cells) + " \\\\")
    header = [
        "Table: simulation leaderboard (H1).",
        f"Source: {path.relative_to(results.parent)} (section sim; groups overall and family=...),",
        "the same numbers as results/RESULTS.md Sections 2.1 and 2.2 and results/leaderboard.md.",
        "Generated by make_report_tables.py. Bold = best in the column.",
        WIDE_NOTE,
        "Needs: \\usepackage{booktabs}.",
    ]
    body = (r"""\begin{table}[t]
  \centering
  \caption{Simulation study: how often each rule finds the true number of factors. """
            + f"{n_all:,}" + r""" simulated panels per rule (111 designs $\times$ 20 replications, true $k = 4$, or $0$ in the null designs, $k_{\max} = 10$), ranked by mean absolute error (MAE) of $\hat k - k$. Exact = \% of panels with $\hat k = k$; bias = mean of $\hat k - k$. Bold: best in the column.}
  \label{tab:sim}
  """ + WIDE_FONT + r"""
  \setlength{\tabcolsep}{3.2pt}
  \begin{tabular}{@{}rlrrrrrrrr@{}}
    \toprule
    & & \multicolumn{3}{c}{All designs} & \multicolumn{5}{c}{Exact \% by design family} \\
    \cmidrule(lr){3-5} \cmidrule(l){6-10}
    & Rule configuration & Exact \% & MAE & Bias & Market & Null & Pervasive & Spiked & Weak \\
    & & & & & """ + " & ".join(f"({n_fam[g]})" for g in fam) + r""" \\
    \midrule
""" + "\n".join(rows) + r"""
    \bottomrule
  \end{tabular}
\end{table}
""")
    write(out, "tab_sim_leaderboard.tex", header, body, written)


# ----------------------------------------------------------------------------- real data

def _exp(results: Path, panel: str, name: str):
    exp = results / "real" / panel / "experiments" / name
    s = json.loads((exp / "summary.json").read_text())
    if s["status"] != "ok":
        raise RuntimeError(f"{panel}/{name}: status {s['status']}")
    curve = read_csv(exp / "curve.csv").set_index("k")
    rules = read_csv(exp / "rules.csv").set_index("rule")
    return exp, s, curve, rules


def _set_text(ks):
    ks = sorted(int(k) for k in ks)
    return "\\{" + ", ".join(str(k) for k in ks) + "\\}"


def tab_real_per_use(results: Path, out: Path, written: list):
    uses = [("pricing", "jkp_usa_monthly", "tangency_w240", 1.0, 3),
            ("risk", "french_100_daily", "minvar_w126", 100.0, 2),
            ("trading", "binance_top100", "statarb_w90", 1.0, 3)]
    data = {}
    for use, panel, name, scale, nd in uses:
        exp, s, curve, rules = _exp(results, panel, name)
        data[use] = dict(exp=exp, s=s, curve=curve, rules=rules, scale=scale, nd=nd)
    # values asserted from RESULTS.md, Sections 3.2-3.4
    p, r, t = data["pricing"], data["risk"], data["trading"]
    assert int(p["s"]["oracle_k"]) == 38 and f"{p['curve'].loc[38, 'metric']:.3f}" == "1.861"
    assert int(r["s"]["oracle_k"]) == 7 and f"{-100 * r['curve'].loc[7, 'metric']:.2f}" == "8.93"
    assert int(t["s"]["oracle_k"]) == 0 and f"{t['curve'].loc[0, 'metric']:.3f}" == "0.046"
    assert f"{p['rules'].loc['ahn_horenstein', 'regret']:.3f}" == "1.794"
    assert f"{100 * r['rules'].loc['ahn_horenstein', 'regret']:.2f}" == "2.84"
    assert f"{t['rules'].loc['kaiser', 'regret']:.3f}" == "2.091"

    def kcell(d, rule):
        k = float(d["rules"].loc[rule, "k_median"])
        ks = f"{k:g}"
        return f"\\textbf{{{ks}}}" if str(d["rules"].loc[rule, "in_set"]) == "True" else ks

    def rcell(d, rule):
        sc, nd = d["scale"], d["nd"]
        ru = d["rules"].loc[rule]
        return f"{f(sc * ru['regret'], nd)} [{f(sc * ru['regret_low'], nd)}, {f(sc * ru['regret_high'], nd)}]"

    rows = []
    for rule in RULES:
        cells = [NAME[rule]]
        for use in ("pricing", "risk", "trading"):
            cells += [kcell(data[use], rule), rcell(data[use], rule)]
        rows.append("    " + " & ".join(cells) + " \\\\")

    def oracle_line():
        pc, rc, tc = p["curve"], r["curve"], t["curve"]
        pk, rk, tk = int(p["s"]["oracle_k"]), int(r["s"]["oracle_k"]), int(t["s"]["oracle_k"])
        return ("    Best fixed $k$ in hindsight (oracle) & "
                f"{pk} & Sharpe {f(pc.loc[pk, 'metric'], 3)} & {rk} & vol.\\ {f(-100 * rc.loc[rk, 'metric'], 2)}\\% & "
                f"{tk} & Sharpe {f(tc.loc[tk, 'metric'], 3)} \\\\\n"
                "    Could-be-best (oracle) set & \\multicolumn{2}{l}{"
                f"{_set_text(p['s']['oracle_set'])}" "} & \\multicolumn{2}{l}{"
                f"{_set_text(r['s']['oracle_set'])}" "} & \\multicolumn{2}{l}{"
                f"{_set_text(t['s']['oracle_set'])}" "} \\\\")

    header = [
        "Table: real data, what each rule's k costs per use (H2).",
        "Sources (relative to kfactors/results):",
        "  pricing: real/jkp_usa_monthly/experiments/tangency_w240/{summary.json,curve.csv,rules.csv} (0 bps)",
        "  risk:    real/french_100_daily/experiments/minvar_w126/{summary.json,curve.csv,rules.csv}",
        "           (metric neg_vol; shown here as volatility points = 100 x regret)",
        "  trading: real/binance_top100/experiments/statarb_w90/{summary.json,curve.csv,rules.csv} (net of 10 bps)",
        "Same numbers as results/RESULTS.md Sections 3.2 (gross, window 240), 3.3 and 3.4 (window 90).",
        "Bold k = the rule's median k lies in the oracle set. Generated by make_report_tables.py.",
        WIDE_NOTE,
        "Needs: \\usepackage{booktabs}.",
    ]
    body = (r"""\begin{table}[t]
  \centering
  \caption{Real data: what each rule's choice of $k$ costs for three uses. $k$ = median over the walk-forward decisions (bold if it lies in the could-be-best set); regret = metric at the best fixed $k$ minus the rule's metric, with the paired 90\% stationary-bootstrap interval (1{,}000 draws). Pricing: JKP 153 US factors, tangency portfolio, 240-month window, 407 test months, Sharpe before costs. Risk: Ken French 100 daily portfolios, minimum variance, 126-day window, 15{,}792 test days, regret in annualised volatility points. Trading: Binance top 100, Avellaneda--Lee residual reversion, 90-day window, 1{,}459 test days, net Sharpe after 10\,bps.}
  \label{tab:real}
  """ + WIDE_FONT + r"""
  \setlength{\tabcolsep}{2.6pt}
  \begin{tabular}{@{}lrlrlrl@{}}
    \toprule
    & \multicolumn{2}{c}{Pricing (Sharpe)} & \multicolumn{2}{c}{Risk (volatility, \%)} & \multicolumn{2}{c}{Trading (net Sharpe)} \\
    \cmidrule(lr){2-3} \cmidrule(lr){4-5} \cmidrule(l){6-7}
    Rule & $k$ & regret [90\%] & $k$ & regret [90\%] & $k$ & regret [90\%] \\
    \midrule
""" + oracle_line() + r"""
    \midrule
""" + "\n".join(rows) + r"""
    \bottomrule
  \end{tabular}
\end{table}
""")
    write(out, "tab_real_per_use.tex", header, body, written)


# ----------------------------------------------------------------------------- H3

def tab_h3(results: Path, out: Path, written: list):
    path = results / "derived" / "h3_useful.csv"
    spath = results / "derived" / "h3_useful_summary.csv"
    h = read_csv(path)
    summ = read_csv(spath).set_index("use")
    order = [("pricing", "tangency_w240", "pricing, 240 months"), ("pricing", "tangency_w120", "pricing, 120 months"),
             ("pricing", "tangency_w240_cost10", "pricing, 240 months, 10 bps"),
             ("pricing", "tangency_w120_cost10", "pricing, 120 months, 10 bps"),
             ("risk", "minvar_w126", "risk, 126 days"),
             ("trading", "statarb_w90", "trading, 90 days"), ("trading", "statarb_w60", "trading, 60 days")]
    h = h.set_index("experiment")
    if set(h.index) != {e for _, e, _ in order} or set(h["recommended"]) != {"onatski"}:
        raise RuntimeError("unexpected rows in h3_useful.csv")
    # values asserted from RESULTS.md, Section 5.3
    assert f"{h.loc['tangency_w240', 'rec_regret']:.3f}" == "1.765"
    assert f"{h.loc['tangency_w120_cost10', 'kaiser_regret']:.3f}" == "0.070"
    assert int(summ["recommended_in_set"].sum()) == 0 and int(summ["kaiser_in_set"].sum()) == 2

    best_name = {"gavish_donoho": "Gavish--Donoho", "kaiser": "Kaiser", "mp": "Marchenko--Pastur",
                 "onatski": "Onatski"}

    def yn(v):
        return "yes" if str(v) == "True" else "no"

    def reg(use, v):
        return f(100 * float(v), 2) if use == "risk" else f(v, 3)

    rows = []
    for use, e, label in order:
        x = h.loc[e]
        cells = [label, f"{int(x['oracle_k'])}",
                 f"{float(x['rec_k_median']):g}", yn(x["rec_in_set"]), reg(use, x["rec_regret"]),
                 f"{float(x['kaiser_k_median']):g}", yn(x["kaiser_in_set"]), reg(use, x["kaiser_regret"]),
                 f"{float(x['variance_share_k_median']):g}", yn(x["variance_share_in_set"]),
                 reg(use, x["variance_share_regret"]),
                 f"{best_name[x['best_rule']]} ({reg(use, x['best_regret'])})"]
        rows.append("    " + " & ".join(cells) + " \\\\")
    n = int(summ["experiments"].sum())
    tot = ("    \\midrule\n    In the could-be-best set & & & "
           f"{int(summ['recommended_in_set'].sum())}/{n} & & & {int(summ['kaiser_in_set'].sum())}/{n} & & & "
           f"{int(summ['variance_share_in_set'].sum())}/{n} & & \\\\")
    header = [
        "Table: H3, does the rule recommended by report() pick a useful k?",
        f"Sources: {path.relative_to(results.parent)}, {spath.relative_to(results.parent)}",
        "(written by results/derived/h3_useful.py); same numbers as results/RESULTS.md Section 5.3.",
        "Regret: Sharpe units, risk row in annualised volatility points (100 x neg_vol regret).",
        WIDE_NOTE,
        "Generated by make_report_tables.py. Needs: \\usepackage{booktabs}.",
    ]
    body = (r"""\begin{table}[t]
  \centering
  \caption{H3: the rule that \texttt{report()} recommends on all three panels (Onatski) against the two textbook rules, in the seven real-data experiments. $k$ = median over the decisions; ``in set'' = $k$ lies in the could-be-best set; regret in Sharpe units (risk: volatility points). Best $k$ = best fixed $k$ in hindsight; the could-be-best sets are in Table~\ref{tab:real} and RESULTS.md.}
  \label{tab:h3}
  """ + WIDE_FONT + r"""
  \setlength{\tabcolsep}{2.4pt}
  \begin{tabular}{@{}llrlrrlrrlrl@{}}
    \toprule
    & & \multicolumn{3}{c}{Onatski} & \multicolumn{3}{c}{Kaiser} & \multicolumn{3}{c}{Variance share} & \\
    & & \multicolumn{3}{c}{(recommended)} & \multicolumn{3}{c}{(textbook)} & \multicolumn{3}{c}{(textbook)} & \\
    \cmidrule(lr){3-5} \cmidrule(lr){6-8} \cmidrule(lr){9-11}
    Experiment & Best $k$ & $k$ & in set & regret & $k$ & in set & regret & $k$ & in set & regret & Best rule (regret) \\
    \midrule
""" + "\n".join(rows) + "\n" + tot + r"""
    \bottomrule
  \end{tabular}
\end{table}
""")
    write(out, "tab_h3.tex", header, body, written)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    ap.add_argument("--out", type=Path, default=HERE)
    a = ap.parse_args(argv)
    results, out = a.results.resolve(), a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    written = []
    tab_tools_comparison(out, written)
    tab_reference_checks(out, written)
    tab_sim_leaderboard(results, out, written)
    tab_real_per_use(results, out, written)
    tab_h3(results, out, written)
    for name in written:
        print("wrote", name)


if __name__ == "__main__":
    main()
