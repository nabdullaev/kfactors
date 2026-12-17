#!/usr/bin/env python
"""Paper-style vector figures for the kfactors report (NeurIPS single-column layout).

    python report/figures/make_report_figures.py [--results <results dir>] [--out <dir>]

Run from the repository root with the kfactors environment (numpy, pandas, matplotlib). The
default --results is the repository's results/ folder (the parent of report/ holds it).

Every number drawn on a figure is read from the benchmark outputs in results/ (see
results/RESULTS.md); the only exception is the pure-noise panel of Figure 1, which is
simulated here with a fixed seed. The script writes, into --out (default: the folder of this
script):

  fig1_eigenvalues_noise_vs_real.pdf  (a) eigenvalues of one pure-noise correlation matrix
                                      (n = 250, p = 125) with the Marchenko-Pastur law and its
                                      upper edge; (b) top-25 eigenvalues of the Ken French 100
                                      panel (latest 126-day window) with the plain and the
                                      market-adjusted Marchenko-Pastur edges (rules mp, mp_market)
  fig2_simulation_exact_k.pdf         share of simulated panels where each of the nine default
                                      rules finds exactly the true k: pooled and per design family
  fig3_pricing_kcurve.pdf             JKP pricing test (tangency portfolio, 240-month window,
                                      before costs): Sharpe ratio vs k with 90% band, best k in
                                      hindsight, could-be-best (oracle) set; below, the k each rule
                                      chose (median and interquartile range over 407 decisions)
  fig4_risk_trading_kcurves.pdf       same layout for the risk test (Ken French 100, minimum
                                      variance, volatility vs k) and the trading test (Binance
                                      top 100, residual stat-arb, net Sharpe vs k, 90-day window)
  fig5_detect_vs_use.pdf              detect vs use: exact-k accuracy on simulated panels against
                                      the pricing regret (gap to the best k) of the same rule
  fig6_scaling.pdf                    runtime and scaling: median time per call of the nine rules,
                                      report() and the third-party baselines as the panel gets
                                      wider (n = 250, p grows) or longer (p = 250, n grows), from
                                      results/derived/scaling.csv (RESULTS.md Section 8)
  preview/<name>.png                 200-dpi previews for checking (not for the paper)
  figure_numbers.json                 every plotted number with its source file

Output is deterministic: PDF creation dates are not written, so a re-run gives identical files.
"""
import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

HERE = Path(__file__).resolve().parent
# <repo>/report/figures -> <repo>/report -> <repo>; the benchmark outputs live in <repo>/results.
DEFAULT_RESULTS = HERE.parents[1] / "results"
TEXTWIDTH = 5.5          # inches, NeurIPS single-column text width
PREVIEW_DPI = 200

# Colours. Ink and grid are neutral; the three rule families with colour use categorical slots
# 1-3 of the dataviz reference palette (validated all-pairs, light surface: worst CVD dE 12.6,
# worst normal-vision dE 23.0); the rules of thumb are a neutral grey. Every family also has its
# own marker shape and every rule is labelled by name, so identity never rests on colour alone.
INK, INK2, MUTED = "#1a1a1a", "#4a4a4a", "#8a8a8a"
GRID, AXIS = "#e3e3e3", "#9a9a9a"
BAND = "#cce3fd"         # 90% bootstrap band (sequential blue, step 100)
SETFILL = "#e9e9e9"      # columns of the could-be-best (oracle) set
BAR = "#257de0"
FAMILY = {
    "thumb": dict(color="#4d4d4d", marker="s", label="Rule of thumb"),
    "edge": dict(color="#257de0", marker="o", label="Random-matrix edge"),
    "test": dict(color="#f47230", marker="^", label="Econometric estimator"),
    "resampling": dict(color="#00b894", marker="D", label="Resampling"),
}
FAMILY_OF = {"variance_share": "thumb", "kaiser": "thumb",
             "mp": "edge", "mp_market": "edge", "gavish_donoho": "edge",
             "bai_ng": "test", "ahn_horenstein": "test", "onatski": "test",
             "parallel": "resampling"}
NAME = {"variance_share": "Variance share (90%)", "kaiser": "Kaiser (eigenvalue > 1)",
        "mp": "Marchenko–Pastur edge", "mp_market": "Market-adjusted MP edge",
        "gavish_donoho": "Gavish–Donoho", "bai_ng": "Bai–Ng ($IC_{p2}$)",
        "ahn_horenstein": "Ahn–Horenstein (ER)", "onatski": "Onatski",
        "parallel": "Parallel analysis"}
RULES = list(NAME)       # the nine default rules, in family order


def setup_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "STIX Two Text", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7,
        "ytick.labelsize": 7, "legend.fontsize": 7,
        "text.color": INK, "axes.labelcolor": INK, "axes.titlecolor": INK,
        "axes.titlelocation": "left", "axes.titlepad": 4,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.axisbelow": True,
        "grid.color": GRID, "grid.linewidth": 0.5,
        "xtick.color": AXIS, "ytick.color": AXIS, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "lines.linewidth": 1.2, "legend.frameon": False, "legend.handletextpad": 0.4,
        "legend.columnspacing": 1.0, "legend.borderaxespad": 0.2,
        "pdf.fonttype": 42, "ps.fonttype": 42,      # embed TrueType fonts, no Type 3
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
        "figure.facecolor": "white", "axes.facecolor": "white",
    })


def read_csv(path: Path) -> pd.DataFrame:
    # keep_default_na=False: the simulation family label "null" must not become NaN.
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def read_json(path: Path):
    return json.loads(path.read_text())


def rel(results: Path, path: Path) -> str:
    return "kfactors/results/" + str(path.relative_to(results))


def r6(x):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else round(float(x), 6)


def save(fig, out: Path, name: str, written: list):
    pdf = out / f"{name}.pdf"
    fig.savefig(pdf, metadata={"CreationDate": None, "Creator": None, "Producer": None})
    fig.savefig(out / "preview" / f"{name}.png", dpi=PREVIEW_DPI)
    plt.close(fig)
    written.append(pdf)


def minus(v, _pos=None):
    return f"{v:g}".replace("-", "−")


def mp_density(x, gamma):
    """Unit-variance Marchenko-Pastur density for ratio gamma <= 1."""
    a, b = (1 - math.sqrt(gamma)) ** 2, (1 + math.sqrt(gamma)) ** 2
    y = np.zeros_like(x)
    m = (x > a) & (x < b)
    y[m] = np.sqrt((b - x[m]) * (x[m] - a)) / (2 * math.pi * gamma * x[m])
    return y


def experiment(results: Path, panel: str, name: str):
    exp = results / "real" / panel / "experiments" / name
    s = read_json(exp / "summary.json")
    if s["status"] != "ok":
        raise RuntimeError(f"{panel}/{name}: status {s['status']}")
    curve = read_csv(exp / "curve.csv").set_index("k").sort_index()
    rules = read_csv(exp / "rules.csv").set_index("rule")
    k_used = read_csv(exp / "k_used.csv").set_index("date")
    for r in RULES:     # the median in rules.csv must be the median of the recorded k path
        if abs(float(k_used[r].median()) - float(rules.loc[r, "k_median"])) > 1e-9:
            raise RuntimeError(f"{panel}/{name}: k_median of {r} does not match k_used.csv")
    return exp, s, curve, rules, k_used


# ----------------------------------------------------------------------------- Figure 1

def fig1_eigenvalues(results: Path, out: Path, written: list, numbers: dict,
                     n=250, p=125, seed=125, panel="french_100_daily", top_n=25):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, p))
    ev_noise = np.sort(np.linalg.eigvalsh(np.corrcoef(X, rowvar=False)))[::-1]
    gamma = p / (n - 1)          # column-centred data: n - 1 degrees of freedom (kfactors convention)
    a, b = (1 - math.sqrt(gamma)) ** 2, (1 + math.sqrt(gamma)) ** 2
    lo_s, hi_s = float(ev_noise.min()), float(ev_noise.max())
    if hi_s >= b:
        raise RuntimeError("a pure-noise eigenvalue lies above the edge; histogram bins assume it does not")

    spec_path = results / "real" / panel / "spectrum.json"
    rules_path = results / "real" / panel / "report_rules.csv"
    d = read_json(spec_path)
    if not d["standardize"]:
        raise RuntimeError("expected a correlation-matrix spectrum")
    ev_all = np.asarray(d["eigenvalues_top"], dtype=float)
    rt = read_csv(rules_path).set_index("rule")
    edge_mp, k_mp = float(rt.loc["mp", "threshold"]), int(rt.loc["mp", "k"])
    edge_mk, k_mk = float(rt.loc["mp_market", "threshold"]), int(rt.loc["mp_market", "k"])
    gamma_r = d["p"] / (d["n"] - 1)
    if abs(edge_mp - (1 + math.sqrt(gamma_r)) ** 2) > 1e-6:
        raise RuntimeError("rule mp threshold is not (1 + sqrt(p/(n-1)))^2")
    if int((ev_all > edge_mp).sum()) != k_mp or int((ev_all > edge_mk).sum()) != k_mk:
        raise RuntimeError("count of eigenvalues above an edge differs from the rule's k")
    ev = ev_all[:top_n]
    share1 = float(ev[0] / d["p"])

    fig, (axl, axr) = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.15), gridspec_kw=dict(wspace=0.32))
    # (a) pure noise
    bins = np.linspace(0, b, 16)     # last bin ends exactly at the edge
    axl.hist(ev_noise, bins=bins, density=True, color=BAND, edgecolor="white", lw=0.6, zorder=2)
    xs = np.linspace(0.001, 3.4, 800)
    axl.plot(xs, mp_density(xs, gamma), color=BAR, lw=1.2, zorder=3)
    axl.axvline(1.0, color=INK, lw=0.9, zorder=4)
    axl.axvline(b, color=INK, lw=0.9, ls=(0, (4, 2)), zorder=4)
    ymax = 1.15
    axl.set_ylim(0, ymax)
    axl.set_xlim(0, 3.6)
    axl.text(1.05, ymax * 0.97, "population\neigenvalue = 1", ha="left", va="top", fontsize=7, color=INK)
    axl.text(b + 0.05, ymax * 0.97, f"MP edge\n$(1+\\sqrt{{\\gamma}})^2$\n= {b:.2f}", ha="left", va="top",
             fontsize=7, color=INK)
    axl.annotate("Marchenko–Pastur\ndensity", xy=(2.2, float(mp_density(np.array([2.2]), gamma)[0])),
                 xytext=(1.6, 0.50), fontsize=7, color=INK2, ha="left",
                 arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6, shrinkA=1, shrinkB=1))
    axl.set_xlabel("eigenvalue of the sample correlation matrix")
    axl.set_ylabel("density")
    axl.text(1.05, ymax * 0.78, f"sample eigenvalues\n{lo_s:.2f} to {hi_s:.2f}", ha="left", va="top", fontsize=7,
             color=INK2)
    axl.set_title(f"(a) Pure noise, n = {n}, p = {p}")
    axl.grid(False, axis="x")
    axl.xaxis.set_major_locator(FixedLocator([0, 1, 2, 3]))

    # (b) real panel
    ranks = np.arange(1, len(ev) + 1)
    above = ev > edge_mk
    axr.plot(ranks, ev, color=AXIS, lw=0.6, zorder=2)
    axr.plot(ranks[above], ev[above], ls="", marker="o", ms=3.6, color=INK, zorder=4)
    axr.plot(ranks[~above], ev[~above], ls="", marker="o", ms=3.4, mfc="white", mec=MUTED, mew=0.8, zorder=3)
    axr.axhline(edge_mp, color=INK, lw=0.9, ls=(0, (4, 2)), zorder=3)
    axr.axhline(edge_mk, color=BAR, lw=0.9, ls=(0, (1.5, 1.5)), zorder=3)
    axr.set_yscale("log")
    axr.set_ylim(0.4, 100)
    axr.set_xlim(0, len(ev) + 1)
    axr.yaxis.set_major_locator(FixedLocator([1, 10, 100]))
    axr.yaxis.set_major_formatter(FuncFormatter(minus))
    axr.yaxis.set_minor_locator(NullLocator())
    axr.xaxis.set_major_locator(FixedLocator([1, 5, 10, 15, 20, 25]))
    axr.grid(False, axis="x")
    axr.text(len(ev) + 0.6, edge_mp * 1.07, f"plain MP edge {edge_mp:.2f}: {k_mp} above", ha="right",
             va="bottom", fontsize=6.5, color=INK)
    axr.text(len(ev) + 0.6, edge_mk * 1.07, f"market-adjusted edge {edge_mk:.2f}: {k_mk} above", ha="right",
             va="bottom", fontsize=6.5, color=INK)
    axr.annotate(f"$\\lambda_1$ = {ev[0]:.1f} ({share1:.0%} of total variance)", xy=(1, ev[0]),
                 xytext=(3.0, ev[0] * 0.9), fontsize=7, color=INK, va="center",
                 arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6, shrinkA=1, shrinkB=3))
    axr.set_xlabel("eigenvalue rank")
    axr.set_ylabel("eigenvalue (log scale)")
    axr.set_title(f"(b) Ken French 100 portfolios, n = {d['n']}, p = {d['p']}")
    save(fig, out, "fig1_eigenvalues_noise_vs_real", written)

    numbers["fig1_eigenvalues_noise_vs_real"] = {
        "panel_a": {"source": "simulated in this script (numpy default_rng)", "seed": seed, "n": n, "p": p,
                    "matrix": "sample correlation matrix", "gamma_p_over_n_minus_1": r6(gamma),
                    "mp_support": [r6(a), r6(b)], "sample_min": r6(lo_s), "sample_max": r6(hi_s)},
        "panel_b": {"source": [rel(results, spec_path), rel(results, rules_path)],
                    "window": [d["window_start"][:10], d["window_end"][:10]], "n": d["n"], "p": d["p"],
                    "eigenvalues_shown": top_n, "lambda_1": r6(ev[0]), "lambda_1_share": r6(share1),
                    "plain_mp_edge": r6(edge_mp), "k_mp": k_mp,
                    "market_adjusted_edge": r6(edge_mk), "k_mp_market": k_mk},
    }


# ----------------------------------------------------------------------------- Figure 2

def fig2_simulation(results: Path, out: Path, written: list, numbers: dict):
    lb_path = results / "leaderboard.csv"
    raw_path = results / "sim" / "raw.csv"
    lb = read_csv(lb_path)
    lb = lb[(lb["section"] == "sim") & lb["rule"].isin(RULES)]
    groups = [("overall", "All designs"), ("family=market", "Market"), ("family=null", "Null (k = 0)"),
              ("family=pervasive", "Pervasive"), ("family=spiked", "Spiked"), ("family=weak", "Weak")]
    tab = {g: lb[lb["group"] == g].set_index("rule") for g, _ in groups}

    raw = read_csv(raw_path)        # cross-check: exact % = share of panels with k_hat == k_true
    raw = raw[raw["rule"].isin(RULES)]
    if raw["error"].notna().any():
        raise RuntimeError("sim/raw.csv has failed rule calls")
    hit = raw["k_hat"] == raw["k_true"]
    for g, _ in groups:
        sub = raw if g == "overall" else raw[raw["family"] == g.split("=")[1]]
        h = hit[sub.index].groupby(sub["rule"]).mean() * 100
        for r in RULES:
            if abs(h[r] - float(tab[g].loc[r, "exact_pct"])) > 1e-9:
                raise RuntimeError(f"exact % mismatch for {r} in {g}")

    order = tab["overall"]["exact_pct"].astype(float).sort_values(ascending=False, kind="stable").index.tolist()
    fig, axes = plt.subplots(1, len(groups), figsize=(TEXTWIDTH, 2.05), sharey=True,
                             gridspec_kw=dict(wspace=0.3))
    for ax, (g, title) in zip(axes, groups):
        vals = tab[g]["exact_pct"].astype(float)
        npan = int(float(tab[g]["n"].iloc[0]))
        for i, r in enumerate(order):
            v = float(vals[r])
            ax.barh(i, v, height=0.66, color=BAR if g != "overall" else INK2, lw=0, zorder=2)
            if g == "overall":
                ax.text(v + 3, i, f"{v:.1f}", ha="left", va="center", fontsize=6.5, color=INK)
        ax.set_xlim(0, 100)
        ax.set_ylim(len(order) - 0.5, -0.6)
        ax.xaxis.set_major_locator(FixedLocator([0, 50, 100]))
        ax.grid(True, axis="x")
        ax.grid(False, axis="y")
        ax.set_title(f"{title}\n({npan:,} panels)", fontsize=7, loc="left")
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(len(order)), [NAME[r] for r in order])
    fig.supxlabel("panels where the rule returns exactly the true k (%)", fontsize=8, y=-0.04)
    save(fig, out, "fig2_simulation_exact_k", written)

    numbers["fig2_simulation_exact_k"] = {
        "source": [rel(results, lb_path), rel(results, raw_path)],
        "definition": "exact % = share of simulated panels with k_hat == k_true (true k = 4, or 0 for null)",
        "verified_against_raw_csv": True, "order_shown": order,
        "exact_pct": {g: {r: r6(tab[g].loc[r, "exact_pct"]) for r in order} for g, _ in groups},
        "panels": {g: int(float(tab[g]["n"].iloc[0])) for g, _ in groups},
    }


# ----------------------------------------------------------------------------- k-curve helpers

def _set_columns(ax, oset, **kw):
    for k in oset:
        ax.axvspan(k - 0.5, k + 0.5, color=SETFILL, lw=0, zorder=0, **kw)


def _rule_strip(ax, rules: pd.DataFrame, k_used: pd.DataFrame, oset, xlim, label=True):
    """One row per rule: marker at the median k, line over the interquartile range of the k path."""
    _set_columns(ax, oset)
    rows = {}
    for i, r in enumerate(RULES):
        f = FAMILY[FAMILY_OF[r]]
        q1, q3 = float(k_used[r].quantile(0.25)), float(k_used[r].quantile(0.75))
        med = float(rules.loc[r, "k_median"])
        ax.plot([q1, q3], [i, i], color=f["color"], lw=1.6, solid_capstyle="butt", zorder=2, alpha=0.55)
        ms = 4.6 if f["marker"] != "D" else 3.8
        ax.plot([med], [i], ls="", marker=f["marker"], ms=ms, color=f["color"], mec="white", mew=0.5, zorder=3)
        rows[r] = {"k_median": r6(med), "k_q25": r6(q1), "k_q75": r6(q3), "k_mean": r6(rules.loc[r, "k_mean"]),
                   "median_in_oracle_set": bool(rules.loc[r, "in_set"] in (True, "True"))}
    ax.set_ylim(len(RULES) - 0.5, -0.6)
    ax.set_xlim(*xlim)
    ax.grid(False, axis="y")
    ax.grid(True, axis="x")
    ax.tick_params(axis="y", length=0)
    if label:
        ax.set_yticks(range(len(RULES)), [NAME[r] for r in RULES], fontsize=6.8)
    else:
        ax.set_yticks(range(len(RULES)), [""] * len(RULES))
    return rows


def _family_legend(fig, y=1.0, extra=()):
    handles = [Line2D([], [], ls="", marker=FAMILY[f]["marker"], ms=4.2, color=FAMILY[f]["color"],
                      label=FAMILY[f]["label"]) for f in FAMILY]
    handles += list(extra)
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, y), ncol=4,
               fontsize=6.8, handlelength=1.2)


def _common_extra():
    return [Patch(facecolor=SETFILL, edgecolor="none", label="could-be-best set"),
            Line2D([], [], ls="", marker="*", ms=7, color=INK, label="best k in hindsight"),
            Patch(facecolor=BAND, edgecolor="none", label="90% band")]


# ----------------------------------------------------------------------------- Figure 3

def fig3_pricing(results: Path, out: Path, written: list, numbers: dict, window=240):
    exp, s, curve, rules, k_used = experiment(results, "jkp_usa_monthly", f"tangency_w{window}")
    wf = s["walkforward"]
    if wf["cost_bps"] != 0 or wf["window"] != window or s["alpha"] != 0.1:
        raise RuntimeError("figure 3 expects the 240-month, zero-cost experiment with 90% intervals")
    ko, oset = int(s["oracle_k"]), [int(x) for x in s["oracle_set"]]
    k = curve.index.to_numpy()
    at_cap = {r: int((k_used[r] >= int(wf["kmax"])).sum()) for r in RULES}

    fig, (ax, axs) = plt.subplots(2, 1, figsize=(TEXTWIDTH, 3.55), sharex=True,
                                  gridspec_kw=dict(height_ratios=[1.25, 1.0], hspace=0.08))
    _set_columns(ax, oset)
    ax.fill_between(k, curve["low"], curve["high"], color=BAND, lw=0, zorder=1)
    ax.plot(k, curve["metric"], color=INK, lw=1.2, zorder=3)
    ax.axhline(0, color=AXIS, lw=0.6, zorder=1)
    ax.plot([ko], [curve.loc[ko, "metric"]], ls="", marker="*", ms=8, color=INK, mec="white", mew=0.4, zorder=5)
    ax.annotate(f"best k in hindsight = {ko}\nSharpe {curve.loc[ko, 'metric']:.2f}", xy=(ko, curve.loc[ko, "metric"]),
                xytext=(ko - 4.5, 0.55), ha="right", fontsize=7, color=INK,
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6, shrinkA=1, shrinkB=4))
    ax.set_ylabel("Sharpe ratio\n(annualised, out of sample)")
    ax.yaxis.set_major_formatter(FuncFormatter(minus))
    ax.grid(False, axis="x")
    strip = _rule_strip(axs, rules, k_used, oset, (0.3, 40.7))
    axs.set_xlabel("number of factors k")
    axs.xaxis.set_major_locator(FixedLocator([1, 5, 10, 15, 20, 25, 30, 35, 40]))
    axs.text(40.6, len(RULES) - 0.45, f"kmax = {wf['kmax']}", ha="right", va="bottom", fontsize=6.5, color=INK2)
    _family_legend(fig, y=0.895, extra=_common_extra())
    save(fig, out, "fig3_pricing_kcurve", written)

    numbers["fig3_pricing_kcurve"] = {
        "source": [rel(results, exp / f) for f in ("summary.json", "curve.csv", "rules.csv", "k_used.csv")],
        "panel": "jkp_usa_monthly", "experiment": f"tangency_w{window}", "cost_bps": wf["cost_bps"],
        "kmax": wf["kmax"], "n_oos_months": s["n_common"], "oos_period": [s["common_start"][:10], s["common_end"][:10]],
        "n_boot": s["n_boot"], "n_decisions": int(len(k_used)), "oracle_k": ko, "oracle_set": oset,
        "sharpe_at_oracle": r6(curve.loc[ko, "metric"]),
        "sharpe_at_oracle_90": [r6(curve.loc[ko, "low"]), r6(curve.loc[ko, "high"])],
        "sharpe_by_k": {int(kk): r6(curve.loc[kk, "metric"]) for kk in k},
        "rules_strip": strip, "decisions_at_kmax": at_cap,
        "rules_sharpe": {r: r6(rules.loc[r, "metric"]) for r in RULES},
        "rules_regret": {r: r6(rules.loc[r, "regret"]) for r in RULES},
        "rules_regret_90_paired": {r: [r6(rules.loc[r, "regret_low"]), r6(rules.loc[r, "regret_high"])] for r in RULES},
    }


# ----------------------------------------------------------------------------- Figure 4

def fig4_risk_trading(results: Path, out: Path, written: list, numbers: dict, risk_window=126, trade_window=90):
    rexp, rs, rc, rr, rk = experiment(results, "french_100_daily", f"minvar_w{risk_window}")
    texp, ts, tc, tr, tk = experiment(results, "binance_top100", f"statarb_w{trade_window}")
    if rs["metric"] != "neg_vol" or ts["metric"] != "sharpe_net" or rs["alpha"] != 0.1 or ts["alpha"] != 0.1:
        raise RuntimeError("figure 4 expects neg_vol (risk) and sharpe_net (trading) with 90% intervals")
    r_oset, t_oset = [int(x) for x in rs["oracle_set"]], [int(x) for x in ts["oracle_set"]]
    r_ko, t_ko = int(rs["oracle_k"]), int(ts["oracle_k"])
    kr, kt = rc.index.to_numpy(), tc.index.to_numpy()
    vol = -100.0 * rc["metric"]
    vol_lo, vol_hi = -100.0 * rc["high"], -100.0 * rc["low"]
    if int(vol.idxmin()) != r_ko:
        raise RuntimeError("risk: oracle k is not the lowest-volatility k")
    t_kmax = int(ts["walkforward"]["kmax"])

    fig, axes = plt.subplots(2, 2, figsize=(TEXTWIDTH, 3.7),
                             gridspec_kw=dict(height_ratios=[1.2, 1.0], hspace=0.08, wspace=0.08))
    (a1, a2), (s1, s2) = axes
    # risk
    _set_columns(a1, r_oset)
    a1.fill_between(kr, vol_lo, vol_hi, color=BAND, lw=0, zorder=1)
    a1.plot(kr, vol, color=INK, lw=1.2, zorder=3)
    a1.plot([r_ko], [vol.loc[r_ko]], ls="", marker="*", ms=8, color=INK, mec="white", mew=0.4, zorder=5)
    a1.annotate(f"best k = {r_ko}: {vol.loc[r_ko]:.2f}%", xy=(r_ko, vol.loc[r_ko]), xytext=(9.5, 13.0),
                fontsize=7, color=INK, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6, shrinkA=1, shrinkB=4))
    a1.set_ylabel("volatility (% per year)\nlower is better")
    a1.set_title("(a) Risk: minimum variance, Ken French 100")
    a1.set_ylim(7, 17.5)
    a1.set_xlim(-0.7, 20.7)
    a1.grid(False, axis="x")
    a1.tick_params(axis="x", labelbottom=False)
    r_strip = _rule_strip(s1, rr, rk, r_oset, (-0.7, 20.7), label=True)
    s1.set_xlabel("number of factors k")
    s1.xaxis.set_major_locator(FixedLocator([0, 5, 10, 15, 20]))
    a1.xaxis.set_major_locator(FixedLocator([0, 5, 10, 15, 20]))
    # trading
    _set_columns(a2, t_oset)
    a2.fill_between(kt, tc["low"], tc["high"], color=BAND, lw=0, zorder=1)
    a2.plot(kt, tc["metric"], color=INK, lw=1.2, zorder=3)
    a2.axhline(0, color=INK2, lw=0.6, zorder=2)
    a2.plot([t_ko], [tc.loc[t_ko, "metric"]], ls="", marker="*", ms=8, color=INK, mec="white", mew=0.4, zorder=5)
    a2.annotate(f"best k = {t_ko} (no hedge): {tc.loc[t_ko, 'metric']:.2f}", xy=(t_ko, tc.loc[t_ko, "metric"]),
                xytext=(2.0, 1.25), fontsize=7, color=INK,
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6, shrinkA=1, shrinkB=4))
    a2.text(20.5, -3.55, f"k-grid ends at {int(kt.max())}", ha="right", va="bottom", fontsize=6.5, color=INK2)
    a2.set_ylabel("net Sharpe ratio\n(after 10 bps costs)")
    a2.yaxis.set_label_position("right")
    a2.yaxis.tick_right()
    a2.yaxis.set_major_formatter(FuncFormatter(minus))
    a2.set_title("(b) Trading: stat-arb, Binance top 100")
    a2.set_ylim(-3.8, 1.8)
    a2.set_xlim(-0.7, 20.7)
    a2.grid(False, axis="x")
    a2.tick_params(axis="x", labelbottom=False)
    a2.xaxis.set_major_locator(FixedLocator([0, 5, 10, 15, 20]))
    t_strip = _rule_strip(s2, tr, tk, t_oset, (-0.7, 20.7), label=False)
    s2.set_xlabel("number of factors k")
    s2.xaxis.set_major_locator(FixedLocator([0, 5, 10, 15, 20]))
    _family_legend(fig, y=0.925, extra=_common_extra())
    save(fig, out, "fig4_risk_trading_kcurves", written)

    tsp = read_csv(texp / "specs_summary.csv").set_index("spec")
    numbers["fig4_risk_trading_kcurves"] = {
        "risk": {
            "source": [rel(results, rexp / f) for f in ("summary.json", "curve.csv", "rules.csv", "k_used.csv")],
            "metric": "annualised out-of-sample volatility in % (= -100 x neg_vol)",
            "window_days": risk_window, "rebalance_days": rs["walkforward"]["rebalance"],
            "cost_bps": rs["walkforward"]["cost_bps"], "kmax": rs["walkforward"]["kmax"],
            "n_test_days": rs["n_common"], "test_period": [rs["common_start"][:10], rs["common_end"][:10]],
            "n_decisions": int(len(rk)),
            "oracle_k": r_ko, "oracle_set": r_oset, "vol_pct_at_oracle": r6(vol.loc[r_ko]),
            "vol_pct_by_k": {int(kk): r6(vol.loc[kk]) for kk in kr},
            "rules_strip": r_strip,
            "rules_vol_pct": {r: r6(-100.0 * float(rr.loc[r, "metric"])) for r in RULES},
            "rules_regret_vol_pts": {r: r6(100.0 * float(rr.loc[r, "regret"])) for r in RULES},
        },
        "trading": {
            "source": [rel(results, texp / f) for f in ("summary.json", "curve.csv", "rules.csv", "k_used.csv",
                                                        "specs_summary.csv")],
            "metric": "annualised net Sharpe ratio (365 days a year), 10 bps per unit of turnover, lag 1",
            "window_days": trade_window, "kmax_rules": t_kmax, "k_grid_max": int(kt.max()),
            "n_test_days": ts["n_common"], "test_period": [ts["common_start"][:10], ts["common_end"][:10]],
            "n_decisions": int(len(tk)), "cost_bps": ts["walkforward"]["cost_bps"],
            "oracle_k": t_ko, "oracle_set": t_oset,
            "net_sharpe_by_k": {int(kk): r6(tc.loc[kk, "metric"]) for kk in kt},
            "net_sharpe_90_by_k": {int(kk): [r6(tc.loc[kk, "low"]), r6(tc.loc[kk, "high"])] for kk in kt},
            "gross_sharpe_by_k": {int(kk): r6(tsp.loc[f"k={kk}", "sharpe_gross"]) for kk in kt},
            "all_k_ge1_net_band_below_0": bool(all(float(tc.loc[kk, "high"]) < 0 for kk in kt if kk >= 1)),
            "rules_strip": t_strip,
            "rules_net_sharpe": {r: r6(tr.loc[r, "metric"]) for r in RULES},
            "rules_regret": {r: r6(tr.loc[r, "regret"]) for r in RULES},
        },
    }


# ----------------------------------------------------------------------------- Figure 5

LABEL_POS = {   # (dx, dy) in points from the marker, horizontal alignment
    "onatski": (6, 0, "left"), "ahn_horenstein": (-6, 0, "right"),
    "mp": (-6, 0, "right"), "parallel": (26, 30, "left"), "mp_market": (6, -1, "left"),
    "bai_ng": (-6, 2, "right"), "gavish_donoho": (6, 3, "left"),
}


def fig5_detect_vs_use(results: Path, out: Path, written: list, numbers: dict, window=240):
    lb_path = results / "leaderboard.csv"
    lb = read_csv(lb_path)
    ov = lb[(lb["section"] == "sim") & (lb["group"] == "overall")].set_index("rule")
    exact = {r: float(ov.loc[r, "exact_pct"]) for r in RULES}
    exp, s, curve, rules, k_used = experiment(results, "jkp_usa_monthly", f"tangency_w{window}")
    if s["walkforward"]["cost_bps"] != 0:
        raise RuntimeError("figure 5 uses the zero-cost pricing experiment")
    kmax = int(s["walkforward"]["kmax"])
    at_cap = {r: int((k_used[r] >= kmax).sum()) for r in RULES}
    capped = [r for r in RULES if at_cap[r] > 0]

    fig, ax = plt.subplots(figsize=(TEXTWIDTH * 0.78, 2.45))
    for r in RULES:
        f = FAMILY[FAMILY_OF[r]]
        x, y = exact[r], float(rules.loc[r, "regret"])
        lo, hi = float(rules.loc[r, "regret_low"]), float(rules.loc[r, "regret_high"])
        ax.plot([x, x], [lo, hi], color=f["color"], lw=0.8, alpha=0.6, zorder=2)
        ms = 5.2 if f["marker"] != "D" else 4.4
        if r in capped:
            ax.plot([x], [y], ls="", marker=f["marker"], ms=ms, mfc="white", mec=f["color"], mew=1.1, zorder=4)
        else:
            ax.plot([x], [y], ls="", marker=f["marker"], ms=ms, color=f["color"], mec="white", mew=0.5, zorder=4)
        if r in LABEL_POS:
            dx, dy, ha = LABEL_POS[r]
            leader = dict(arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.5, shrinkA=1, shrinkB=3)) \
                if abs(dx) > 10 else {}
            ax.annotate(NAME[r], xy=(x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center",
                        fontsize=6.8, color=INK, **leader)
    # the two rules of thumb sit on top of each other (0% exact, regret 0.27): one label
    yt = np.mean([float(rules.loc[r, "regret"]) for r in ("kaiser", "variance_share")])
    ax.annotate("Kaiser and variance share", xy=(0, yt), xytext=(6, 6), textcoords="offset points",
                ha="left", va="bottom", fontsize=6.8, color=INK)
    ax.set_xlim(-3, 72)
    ax.set_ylim(-0.15, 2.35)
    ax.axhline(0, color=AXIS, lw=0.6, zorder=1)
    ax.set_xlabel("simulations: panels where the rule finds the true k (%)  [higher = better detection]")
    ax.set_ylabel("pricing regret (Sharpe)\n[lower = more useful]")
    ax.yaxis.set_major_formatter(FuncFormatter(minus))
    handles = [Line2D([], [], ls="", marker=FAMILY[f]["marker"], ms=4.2, color=FAMILY[f]["color"],
                      label=FAMILY[f]["label"]) for f in FAMILY]
    handles.append(Line2D([], [], ls="", marker="o", ms=4.2, mfc="white", mec=INK2, mew=1.0,
                          label=f"hollow: k reaches the cap ({kmax})"))
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=6.8)
    save(fig, out, "fig5_detect_vs_use", written)

    numbers["fig5_detect_vs_use"] = {
        "source": [rel(results, lb_path)] + [rel(results, exp / f) for f in ("summary.json", "rules.csv", "k_used.csv")],
        "x": "pooled exact % over 2,220 simulated panels (leaderboard.csv, section sim, group overall)",
        "y": f"regret = Sharpe(oracle k) - Sharpe(rule), JKP tangency, {window}-month window, 0 bps; bars = 90% paired interval",
        "exact_pct": {r: r6(exact[r]) for r in RULES},
        "regret": {r: r6(rules.loc[r, "regret"]) for r in RULES},
        "regret_90_paired": {r: [r6(rules.loc[r, "regret_low"]), r6(rules.loc[r, "regret_high"])] for r in RULES},
        "decisions_at_kmax": at_cap, "n_decisions": int(len(k_used)), "drawn_hollow": capped,
    }


# ----------------------------------------------------------------------------- Figure 6

SPECTRUM_RULES = [r for r in RULES if r != "parallel"]    # the eight rules that read one spectrum
LIBS = {    # third-party baselines in kfactors.baselines: legend label, marker
    "sklearn_variance_share": ("sklearn variance share", "s"),
    "sklearn_mle": ("sklearn MLE (Minka)", "v"),
    "statsmodels_bai_ng": ("statsmodels Bai–Ng", "^"),
    "optht_threshold": ("optht (Gavish–Donoho)", "P"),
}
LIB_COLOR = "#7a7a7a"       # other libraries: neutral grey, dashed, one marker each
REPORT_COLOR = "#f47230"    # report(): categorical slot 2 (validated with slots 1 and 3 above)


def _time_label(v, _pos=None):
    return f"{v * 1e3:g} ms" if v < 1 else f"{v:g} s"


def fig6_scaling(results: Path, out: Path, written: list, numbers: dict):
    path = results / "derived" / "scaling.csv"
    df = read_csv(path)
    if set(df["method"]) != set(SPECTRUM_RULES) | {"parallel", "report"} | set(LIBS):
        raise RuntimeError("unexpected methods in scaling.csv")
    bad = df[df["status"] != "ok"]
    if (set(bad["status"]) - {"fails"} or set(bad["method"]) - {"sklearn_mle"}
            or not (bad["p"] > bad["n"]).all()):
        raise RuntimeError("scaling.csv: only sklearn_mle may fail, and only where p > n")
    ok = df[df["status"] == "ok"].copy()
    ok["median_s"] = ok["median_s"].astype(float)
    mle = ok[ok["method"] == "sklearn_mle"]
    if (mle["p"] > mle["n"]).any():
        raise RuntimeError("scaling.csv: sklearn_mle has a result where p > n")

    def cell(method, grid, n, p):
        v = ok[(ok.method == method) & (ok.grid == grid) & (ok.n == n) & (ok.p == p)]["median_s"]
        if len(v) != 1:
            raise RuntimeError(f"scaling.csv: no unique cell {method} {grid} {n} x {p}")
        return float(v.iloc[0])

    # headline values of RESULTS.md Section 8 (the script stops if scaling.csv changed)
    a_end = ok[(ok.grid == "A") & (ok.n == 250) & (ok.p == 2000) & ok.method.isin(SPECTRUM_RULES)]["median_s"]
    if len(a_end) != len(SPECTRUM_RULES) or (f"{a_end.min() * 1e3:.2f}", f"{a_end.max() * 1e3:.2f}") != ("2.83", "2.87"):
        raise RuntimeError("spectrum rules at 250 x 2000 differ from RESULTS.md Section 8")
    if (f"{cell('parallel', 'A', 250, 2000) * 1e3:.0f}", f"{cell('report', 'A', 250, 1000):.1f}",
            f"{cell('report', 'B', 1000, 250):.1f}") != ("523", "11.2", "17.4"):
        raise RuntimeError("parallel or report times differ from RESULTS.md Section 8")

    grids = [("A", "p", "n", "(a) n = {} rows, p grows", "number of series p (columns)"),
             ("B", "n", "p", "(b) p = {} columns, n grows", "number of observations n (rows)")]
    fig, axes = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.35), sharey=True, gridspec_kw=dict(wspace=0.07))
    rec = {}
    for ax, (grid, col, fixed, title, xlabel) in zip(axes, grids):
        g = ok[ok.grid == grid]
        fixed_val = int(df.loc[df.grid == grid, fixed].iloc[0])
        sizes = sorted(int(v) for v in df.loc[df.grid == grid, col].unique())
        lo_x, hi_x = sizes[0] / 1.35, sizes[-1] * 1.35
        # where p > n: wider than long in grid A, shorter than wide in grid B
        span = (fixed_val, hi_x) if grid == "A" else (lo_x, fixed_val)
        ax.axvspan(*span, color=SETFILL, lw=0, zorder=0)
        ax.text(math.sqrt(span[0] * span[1]), 1.6e-4, "p > n", ha="center", va="bottom", fontsize=6.8,
                color=INK2)
        band = g[g.method.isin(SPECTRUM_RULES)].groupby(col)["median_s"].agg(["min", "median", "max"])
        ax.fill_between(band.index, band["min"], band["max"], color=BAR, alpha=0.25, lw=0, zorder=2)
        ax.plot(band.index, band["median"], color=BAR, marker="o", ms=3.6, mec="white", mew=0.5, zorder=4,
                label="eight spectrum rules")
        series = {}
        for m, color, marker, label in (("parallel", FAMILY["resampling"]["color"], "D", "parallel analysis"),
                                        ("report", REPORT_COLOR, "*", "report()")):
            sm = g[g.method == m].sort_values(col)
            ax.plot(sm[col], sm["median_s"], color=color, marker=marker, ms=3.4 if marker == "D" else 5.6,
                    mec="white", mew=0.5, zorder=4, label=label)
            series[m] = {int(x): r6(y) for x, y in zip(sm[col], sm["median_s"])}
        for m, (label, marker) in LIBS.items():
            sm = g[g.method == m].sort_values(col)
            ax.plot(sm[col], sm["median_s"], color=LIB_COLOR, ls=(0, (3, 1.6)), lw=1.0, marker=marker,
                    ms=3.6, mec="white", mew=0.5, zorder=3, label=label)
            series[m] = {int(x): r6(y) for x, y in zip(sm[col], sm["median_s"])}
        if grid == "A":     # where the scikit-learn MLE line stops
            p_last = int(g[g.method == "sklearn_mle"][col].max())
            ax.annotate("sklearn MLE:\nno result for p > n", xy=(p_last, cell("sklearn_mle", "A", fixed_val, p_last)),
                        xytext=(5, 0), textcoords="offset points", ha="left", va="center", fontsize=6.8, color=INK)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(lo_x, hi_x)
        ax.xaxis.set_major_locator(FixedLocator(sizes))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:,.0f}"))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.grid(False, axis="x")
        ax.set_xlabel(xlabel)
        ax.set_title(title.format(fixed_val))
        rec[grid] = {"fixed": {fixed: fixed_val}, "varies": col, "sizes": sizes,
                     "spectrum_rules_min_median_max": {int(k): [r6(v["min"]), r6(v["median"]), r6(v["max"])]
                                                       for k, v in band.iterrows()},
                     "spectrum_rules_by_rule": {m: {int(x): r6(y) for x, y in
                                                    zip(g[g.method == m][col], g[g.method == m]["median_s"])}
                                                for m in SPECTRUM_RULES},
                     "median_s": series}
    ax0 = axes[0]
    ax0.set_ylim(1e-4, 60)
    ax0.yaxis.set_major_locator(FixedLocator([1e-4, 1e-3, 1e-2, 1e-1, 1, 10]))
    ax0.yaxis.set_major_formatter(FuncFormatter(_time_label))
    ax0.yaxis.set_minor_locator(NullLocator())
    ax0.set_ylabel("median time per call\n(log scale)")
    # legend: kfactors in the first row (solid lines), other libraries in the second (dashed);
    # matplotlib fills legend columns top to bottom, hence the interleaving and the empty slot
    h = dict(zip(*reversed(ax0.get_legend_handles_labels())))
    kf = ["eight spectrum rules", "parallel analysis", "report()", None]
    lib = [label for label, _ in LIBS.values()]
    order = [x for pair in zip(kf, lib) for x in pair]
    blank = Line2D([], [], ls="", label=" ")
    fig.legend([h[x] if x else blank for x in order], [x or " " for x in order], loc="lower center",
               bbox_to_anchor=(0.5, 0.955), ncol=4, fontsize=6.8, handlelength=2.2)
    save(fig, out, "fig6_scaling", written)

    numbers["fig6_scaling"] = {
        "source": rel(results, path),
        "value": "median wall-clock seconds per call (column median_s); spectrum-rule line = median of the "
                 "eight rules' medians, band = their min and max",
        "grid_A": rec["A"], "grid_B": rec["B"],
        "no_result": [{"method": r.method, "n": int(r.n), "p": int(r.p)} for r in bad.itertuples()],
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    ap.add_argument("--out", type=Path, default=HERE)
    a = ap.parse_args(argv)
    results, out = a.results.resolve(), a.out.resolve()
    (out / "preview").mkdir(parents=True, exist_ok=True)
    setup_style()
    written, numbers = [], {"results_dir": "kfactors/results",
                            "note": "values as plotted; regret in Sharpe units except risk (volatility points)"}
    fig1_eigenvalues(results, out, written, numbers)
    fig2_simulation(results, out, written, numbers)
    fig3_pricing(results, out, written, numbers)
    fig4_risk_trading(results, out, written, numbers)
    fig5_detect_vs_use(results, out, written, numbers)
    fig6_scaling(results, out, written, numbers)
    (out / "figure_numbers.json").write_text(json.dumps(numbers, indent=1, ensure_ascii=False) + "\n")
    for p in written:
        print("wrote", p.name)
    print("wrote figure_numbers.json and preview/*.png")


if __name__ == "__main__":
    main()
