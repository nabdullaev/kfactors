"""Forward test of choosing k from a k-curve: does the k that looked best on past data stay good?

Question
--------
The k-curves of RESULTS.md Sections 3-5 pick the best fixed k (the "oracle k") in hindsight, on
the same period on which it is scored. RESULTS.md Section 7 lists this as a limitation: no
experiment chose k from a k-curve on past data and then checked it on later data. This script
does that check with the saved walk-forward outputs only (no re-run of the benchmark):

* at every decision date, the *forward rule* picks the fixed k with the best metric on the
  fixed-k strategy returns realised up to that date (the past part of the k-curve);
* that k is used for the next holding period, i.e. the forward series earns, over those holding
  rows, the saved returns of the chosen fixed-k strategy;
* the forward series is scored out of sample and compared with every fixed k (and the oracle k
  of the scored rows), with the nine rules and with the rule that ``report()`` recommends.

Data
----
The seven real-data experiments of the H3 check (``results/derived/h3_useful.py``), read from
``<results>/real/<panel>/experiments/<experiment>/``: ``summary.json`` (walk-forward config,
metric, k grid, rules, bootstrap settings, full-sample oracle k and set), ``returns.csv`` (one
column per fixed k, ``k=..``, and per rule: the metric's return series by holding date) and
``k_used.csv`` (the executed decision dates). ``curve.csv`` and ``rules.csv`` are used only to
check that the metric is recomputed exactly as the bench did. ``report()``'s recommendation is
read from ``<results>/real/<panel>/report.json`` (it is ``onatski`` on all three panels).

Timing (docs/design.md, "Engine timing (leakage contract)")
-----------------------------------------------------------
A decision at panel row t sees rows <= t only, and its weights earn the returns of rows
t+1+lag .. t+rebalance+lag. No experiment skipped a decision, so the saved returns are the
contiguous panel rows from the first holding row t0+1+lag to the last panel row, and decision j
(0-based, in ``k_used.csv`` order, at panel row t_j = t0 + j*rebalance) maps to positions of
``returns.csv`` as follows:

* holding rows of decision j: positions ``j*rebalance .. min((j+1)*rebalance, N) - 1`` (returns
  row i is panel row t0+1+lag+i, so the lag shifts decisions and holding rows alike);
* rows known at decision j: positions ``0 .. j*rebalance - lag - 1``, i.e. the
  ``max(0, j*rebalance - lag)`` saved rows dated at or before the decision date (returns row i
  is known iff t0+1+lag+i <= t_j). The last known row is the decision row itself: its return is
  realised at the close of row t_j, which the decision sees.

:func:`holding_map` derives the known rows from the dates (``returns.csv`` rows dated <= the
decision date) and raises unless they equal the contract count above, unless the last known row
carries the decision date and unless every holding row is dated after its decision. Per
experiment (N = rows of ``returns.csv``, M = rows of ``k_used.csv``):

* JKP pricing (4 experiments), monthly, rebalance 1, lag 0, M = N = 407: decision 1992-01-31
  holds 1992-02-29 (row 0); decision j holds row j and knows rows 0 .. j-1 (j rows).
* French risk, daily, rebalance 21, lag 0, N = 15,792 = 21 * M, M = 752: decision 1963-12-31
  holds 1964-01-02 .. (rows 0 .. 20); decision j holds rows 21j .. 21j+20 and knows rows
  0 .. 21j-1 (21j rows).
* Binance trading (2 experiments), daily (calendar days), rebalance 1, lag 1, M = N = 1,459:
  decision 2022-01-01 holds 2022-01-03 (two rows later); decision j holds row j and knows rows
  0 .. j-2 (j-1 rows; row j-1 is dated the day after the decision and is not known).

The mapping is exact by the contract and the dates, so the primary specification uses all rows
dated <= the decision date. A conservative variant that drops the last known row
(``expanding_1row_less``) is reported with the robustness checks.

Pre-declared specification (fixed before seeing any result)
-----------------------------------------------------------
* Selection score: the experiment's own metric (``kfactors.evaluate.METRICS``: annualised
  Sharpe ratio of net returns for pricing and trading, minus annualised volatility for risk) on
  all known fixed-k returns from the first test row up to the decision (expanding window). Ties
  (exactly equal scores) -> smallest k. A non-finite score never wins.
* Warm-up: the forward rule starts at the first decision with at least 60 (pricing, months),
  252 (risk, days) or 180 (trading, days) known rows. All comparisons (forward rule, every fixed
  k, the oracle k of these rows, every rule, ``report()``'s pick) are scored on exactly the same
  rows: the holding rows of the forward decisions (from the first forward holding row to the
  last row).
* Robustness (secondary): trailing windows of the last 60 and 120 months (pricing), 252 and
  1,260 days (risk), 90 and 365 days (trading), using all known rows while fewer are known; and
  the expanding window minus the last known row. They start at the primary first decision, so
  every specification of an experiment is scored on the same rows.
* Uncertainty: the paired stationary bootstrap of the k-curves
  (``kfactors.metrics.stationary_bootstrap_indices``) with the experiment's ``n_boot``, ``seed``
  and ``alpha``; ``mean_block`` None means ``max(1, n ** (1/3))`` for the n scored rows (the
  default of ``kfactors.evaluate.curve_from_results``). One index matrix over the scored rows is
  shared by every series (fixed k, rules, forward variants). Intervals are the ``alpha/2`` and
  ``1 - alpha/2`` percentiles (90%); paired intervals are percentiles of per-draw differences.
* Reported per experiment and specification: the forward metric and its interval; the oracle k
  of the scored rows (best fixed k in hindsight; ties -> smallest k) and the regret
  metric(oracle) - metric(forward) with a paired interval; forward - rule for each of the nine
  rules (paired intervals), for ``report()``'s pick and for the best detection rule
  (``onatski``, ``mp``, ``mp_market``, ``parallel``, ``ahn_horenstein``; best point metric on
  the scored rows); the oracle confidence set of the scored rows computed
  (``kfactors.evaluate.bootstrap_argmax`` + ``oracle_confidence_set``) with the fixed-k series
  plus the forward series as an extra candidate: the forward rule is "in the set" (statistically
  indistinguishable from the best k) if that set contains it. The forward candidate gets the
  sentinel k = -1, so it wins exact ties (a draw in which it equals a fixed-k series).
* Chosen-k path: median and interquartile range (linear percentiles) of the chosen k over the
  forward decisions, the number of switches (decisions whose k differs from the previous
  forward decision's k) and the share of decisions whose k is in the full-sample oracle set.
* Switching costs: when the forward rule switches from k_a to k_b, the saved net return of k_b
  charges the turnover from k_b's own previous book, not from the k_a book the forward rule
  actually held. That difference is not in the saved returns (no weights are saved). For the
  experiments with costs (pricing at 10 bps, trading) the switches are counted; as a worst-case
  bound only (not an estimate), ``fwd_metric_worst_switch`` charges 2 * cost_bps / 1e4 on the
  first holding row of every switch: both strategies are normalised to sum |w| = 1, so the
  extra turnover of a switch, |w_b,t - w_a,t-1| - |w_b,t - w_b,t-1| <= |w_b,t-1 - w_a,t-1|, is
  at most 2.

Checks done on every run (the script stops on a mismatch): the full-sample metric of every fixed
k and rule recomputed from ``returns.csv`` equals ``curve.csv`` / ``rules.csv``, and the
full-sample oracle k and oracle set recomputed with the same bootstrap equal ``summary.json``.

Outputs (deterministic; a re-run gives byte-identical files)
-------------------------------------------------------------
* ``forward_k.csv``: one row per experiment x specification.
* ``forward_k_paths.csv``: one row per experiment x specification x forward decision (decision
  date, known rows, holding dates, chosen k).
* ``forward_k.md``: plain-English summary tables.

Usage (from the repository root):
    .venv/bin/python results/derived/forward_k.py [--results results] [--out results/derived]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from kfactors.evaluate import METRICS, bootstrap_argmax, oracle_confidence_set
from kfactors.metrics import stationary_bootstrap_indices

EXPERIMENTS = (("jkp_usa_monthly", "tangency_w240"), ("jkp_usa_monthly", "tangency_w120"),
               ("jkp_usa_monthly", "tangency_w240_cost10"),
               ("jkp_usa_monthly", "tangency_w120_cost10"),
               ("french_100_daily", "minvar_w126"),
               ("binance_top100", "statarb_w60"), ("binance_top100", "statarb_w90"))
USE = {"tangency": "pricing", "min_variance": "risk", "residual_reversion": "trading"}
WARMUP = {"pricing": 60, "risk": 252, "trading": 180}
TRAILING = {"pricing": (60, 120), "risk": (252, 1260), "trading": (90, 365)}
DETECTION = ("onatski", "mp", "mp_market", "parallel", "ahn_horenstein")
PRIMARY = "expanding"
FWD = -1                     # sentinel k of the forward series in the oracle-set computation
UNIT = {"pricing": "net Sharpe", "risk": "minus volatility", "trading": "net Sharpe"}
DIGITS = {"pricing": 3, "risk": 4, "trading": 3}


# --------------------------------------------------------------------------- timing


def holding_map(decisions, returns_index, rebalance: int, lag: int) -> pd.DataFrame:
    """Known rows and holding rows of every decision, checked against the timing contract.

    Parameters
    ----------
    decisions : DatetimeIndex
        Executed decision dates (``k_used.csv`` index), every ``rebalance`` panel rows.
    returns_index : DatetimeIndex
        Holding dates of the saved returns (``returns.csv`` index), contiguous panel rows from
        the first holding row to the last one.
    rebalance, lag : int
        Walk-forward settings.

    Returns
    -------
    pandas.DataFrame
        One row per decision: ``decision``, ``known`` (number of saved rows dated <= the
        decision date, i.e. realised when the decision is taken), ``hold_lo`` / ``hold_hi``
        (holding rows, half-open positions in ``returns_index``), ``hold_start`` / ``hold_end``.

    Raises
    ------
    ValueError
        If the dates do not follow the contract (a skipped decision, a gap, a wrong lag).
    """
    dec = pd.DatetimeIndex(decisions)
    ret = pd.DatetimeIndex(returns_index)
    n, m = len(ret), len(dec)
    if not (ret.is_monotonic_increasing and ret.is_unique and dec.is_monotonic_increasing
            and dec.is_unique):
        raise ValueError("dates must be strictly increasing")
    if m == 0 or m != -(-n // rebalance):
        raise ValueError(f"{m} decisions do not tile {n} holding rows with rebalance {rebalance}")
    lo = np.arange(m) * rebalance
    hi = np.minimum(lo + rebalance, n)
    known = ret.searchsorted(dec, side="right")
    expect = np.maximum(lo - lag, 0)
    if not np.array_equal(known, expect):
        bad = int(np.flatnonzero(known != expect)[0])
        raise ValueError(f"decision {dec[bad].date()}: {known[bad]} rows dated <= decision, "
                         f"contract says {expect[bad]} (rebalance {rebalance}, lag {lag})")
    ok = known > 0
    if not (ret[known[ok] - 1] == dec[ok]).all():
        raise ValueError("the last known row is not the decision row")
    if not (ret[lo] > dec).all():
        raise ValueError("a holding row is not after its decision")
    return pd.DataFrame({"decision": dec, "known": known, "hold_lo": lo, "hold_hi": hi,
                         "hold_start": ret[lo], "hold_end": ret[hi - 1]})


# --------------------------------------------------------------------------- forward rule


def choose_k(M: np.ndarray, ks, known, metric: str, ppy: int, window: int | None = None,
             drop: int = 0) -> np.ndarray:
    """k with the best metric on the known part of every fixed-k series, per decision.

    Parameters
    ----------
    M : ndarray (n_k, n)
        Fixed-k returns, rows in the order of ``ks`` (strictly increasing).
    ks : sequence of int
    known : sequence of int
        Number of known rows (columns ``0 .. known - 1`` of ``M``) at each decision.
    metric : str
        A key of ``kfactors.evaluate.METRICS`` (higher is better).
    ppy : int
        Periods per year.
    window : int, optional
        Use only the last ``window`` known rows (all of them while fewer are known).
    drop : int
        Ignore the last ``drop`` known rows (conservative timing check).

    Returns
    -------
    ndarray of int64
        The chosen k per decision; ties -> smallest k; non-finite scores never win.
    """
    ks = np.asarray(list(ks), dtype=np.int64)
    if ks.size != M.shape[0] or not np.all(np.diff(ks) > 0):
        raise ValueError("ks must be strictly increasing and match the rows of M")
    fn = METRICS[metric].fn
    out = np.empty(len(known), dtype=np.int64)
    for i, kn in enumerate(known):
        end = int(kn) - drop
        start = 0 if window is None else max(0, end - int(window))
        score = fn(M[:, start:max(end, 0)], ppy)
        score = np.where(np.isfinite(score), score, -np.inf)
        if not np.isfinite(score).any():
            raise ValueError(f"no finite score at decision {i} ({end} known rows)")
        out[i] = ks[int(np.argmax(score))]        # first maximum -> smallest k
    return out


def forward_series(M: np.ndarray, ks, chosen, hmap: pd.DataFrame) -> np.ndarray:
    """Returns of the forward rule on the holding rows of the decisions in ``hmap`` (in order):
    decision j earns the saved returns of its chosen fixed k on its own holding rows."""
    row = {int(k): i for i, k in enumerate(ks)}
    parts = [M[row[int(k)], lo:hi]
             for k, lo, hi in zip(chosen, hmap["hold_lo"], hmap["hold_hi"])]
    return np.concatenate(parts)


# --------------------------------------------------------------------------- scoring


def boot_draws(X: np.ndarray, idx: np.ndarray, metric: str, ppy: int) -> np.ndarray:
    """(n_series, n_boot) metric of every series on the shared bootstrap indices."""
    fn = METRICS[metric].fn
    n = X.shape[1]
    chunk = max(1, 2_000_000 // max(n, 1))
    out = np.empty((X.shape[0], idx.shape[0]))
    for i in range(X.shape[0]):
        for a in range(0, idx.shape[0], chunk):
            out[i, a:a + chunk] = fn(X[i][idx[a:a + chunk]], ppy)
    return out


def interval(d: np.ndarray, alpha: float) -> tuple[float, float]:
    """``alpha/2`` and ``1 - alpha/2`` percentiles of the finite values (NaN if none)."""
    f = d[np.isfinite(d)]
    if not f.size:
        return float("nan"), float("nan")
    lo, hi = np.quantile(f, [alpha / 2.0, 1.0 - alpha / 2.0])
    return float(lo), float(hi)


def best_index(point: np.ndarray) -> int:
    """Position of the largest finite value (first one on ties)."""
    return int(np.argmax(np.where(np.isfinite(point), point, -np.inf)))


def mean_block_for(n: int, mean_block) -> float:
    """``curve_from_results`` default: ``max(1, n ** (1/3))`` when ``mean_block`` is None."""
    return max(1.0, n ** (1.0 / 3.0)) if mean_block is None else float(mean_block)


# --------------------------------------------------------------------------- experiments


def load(results: Path, panel: str, exp: str) -> dict:
    """Saved outputs of one experiment (summary, returns, decision dates, curve, rules)."""
    edir = results / "real" / panel / "experiments" / exp
    s = json.loads((edir / "summary.json").read_text())
    if s.get("status") != "ok":
        raise ValueError(f"{panel}/{exp}: status {s.get('status')!r}")
    rec = json.loads((results / "real" / panel / "report.json").read_text())["recommended"]
    rets = pd.read_csv(edir / "returns.csv", index_col=0, parse_dates=True)
    k_used = pd.read_csv(edir / "k_used.csv", index_col=0, parse_dates=True)
    ks = [int(k) for k in s["k_grid"]]
    name = s.get("strategy_name", "")
    return {"panel": panel, "experiment": exp, "summary": s, "report_rule": rec["rule"],
            "use": next((u for key, u in USE.items() if key in name), name), "ks": ks,
            "rules": list(s["rules"]), "returns": rets, "decisions": k_used.index,
            "fixed": rets[[f"k={k}" for k in ks]].to_numpy(dtype=float).T,
            "curve": pd.read_csv(edir / "curve.csv", index_col=0),
            "rules_csv": pd.read_csv(edir / "rules.csv", index_col=0)}


def check_against_bench(e: dict) -> dict:
    """Recompute the full-sample metric, oracle k and oracle set exactly as the bench did."""
    s, metric, ppy = e["summary"], e["summary"]["metric"], int(e["summary"]["periods_per_year"])
    R = e["returns"]
    if R.isna().to_numpy().any() or len(R) != int(s["n_common"]):
        raise ValueError(f"{e['experiment']}: returns.csv is not the common range of the curve")
    fn = METRICS[metric].fn
    fixed = fn(e["fixed"], ppy)
    rules = fn(R[e["rules"]].to_numpy(dtype=float).T, ppy)
    d_fixed = float(np.max(np.abs(fixed - e["curve"].loc[e["ks"], "metric"].to_numpy())))
    d_rules = float(np.max(np.abs(rules - e["rules_csv"].loc[e["rules"], "metric"].to_numpy())))
    if d_fixed > 1e-10 or d_rules > 1e-10:
        raise ValueError(f"{e['experiment']}: metric differs from curve.csv/rules.csv "
                         f"({d_fixed:.2e}, {d_rules:.2e})")
    n = len(R)
    idx = stationary_bootstrap_indices(n, int(s["n_boot"]), mean_block_for(n, s["mean_block"]),
                                       s["seed"])
    oracle_k = e["ks"][best_index(fixed)]
    oset, _ = oracle_confidence_set(bootstrap_argmax(boot_draws(e["fixed"], idx, metric, ppy),
                                                     e["ks"]), float(s["alpha"]), oracle_k)
    if oracle_k != int(s["oracle_k"]) or oset != [int(k) for k in s["oracle_set"]]:
        raise ValueError(f"{e['experiment']}: oracle k/set {oracle_k} {oset} differ from "
                         f"summary.json {s['oracle_k']} {s['oracle_set']}")
    return {"max_abs_diff_fixed": d_fixed, "max_abs_diff_rules": d_rules}


def specs_for(use: str) -> list[tuple[str, int | None, int]]:
    """(name, trailing window or None, rows dropped) of every specification, primary first."""
    return ([(PRIMARY, None, 0)] + [(f"trailing_{w}", w, 0) for w in TRAILING[use]]
            + [("expanding_1row_less", None, 1)])


def run_experiment(e: dict) -> tuple[list[dict], pd.DataFrame, dict]:
    """Forward rule (every specification) of one experiment: summary rows, k paths, timing."""
    s, use = e["summary"], e["use"]
    metric, ppy, alpha = s["metric"], int(s["periods_per_year"]), float(s["alpha"])
    wf = s["walkforward"]
    rebalance, lag, cost = int(wf["rebalance"]), int(wf["lag"]), float(wf["cost_bps"])
    ks, rules, M, R = e["ks"], e["rules"], e["fixed"], e["returns"]
    if e["report_rule"] not in rules:
        raise ValueError(f"report() rule {e['report_rule']!r} not among the rules")
    hmap = holding_map(e["decisions"], R.index, rebalance, lag)
    j0 = int(np.flatnonzero(hmap["known"].to_numpy() >= WARMUP[use])[0])
    fwd_map = hmap.iloc[j0:].reset_index(drop=True)
    first, n_rows = int(fwd_map["hold_lo"].iloc[0]), len(R)
    rows = np.arange(first, n_rows)
    if not np.array_equal(np.concatenate([np.arange(lo, hi) for lo, hi in
                                          zip(fwd_map["hold_lo"], fwd_map["hold_hi"])]), rows):
        raise ValueError("forward holding rows are not the contiguous tail of the returns")

    specs = specs_for(use)
    chosen = {name: choose_k(M, ks, fwd_map["known"], metric, ppy, window, drop)
              for name, window, drop in specs}
    fwd = {name: forward_series(M, ks, chosen[name], fwd_map) for name, _, _ in specs}

    # one shared bootstrap index matrix over the scored rows for every series
    X = np.vstack([M[:, first:], R[rules].to_numpy(dtype=float)[first:].T,
                   np.vstack([fwd[name] for name, _, _ in specs])])
    nk, nr = len(ks), len(rules)
    mb = mean_block_for(len(rows), s["mean_block"])
    idx = stationary_bootstrap_indices(len(rows), int(s["n_boot"]), mb, s["seed"])
    fn = METRICS[metric].fn
    point = fn(X, ppy)
    draws = boot_draws(X, idx, metric, ppy)

    io = best_index(point[:nk])
    oracle_k = ks[io]
    full_set = [int(k) for k in s["oracle_set"]]
    set_scored, _ = oracle_confidence_set(bootstrap_argmax(draws[:nk], ks), alpha, oracle_k)
    rule_pos = {r: nk + i for i, r in enumerate(rules)}
    best_rule = rules[best_index(point[nk:nk + nr])]
    det = [r for r in DETECTION if r in rule_pos]
    best_det = det[best_index(np.array([point[rule_pos[r]] for r in det]))]

    out, paths = [], []
    for i, (name, window, drop) in enumerate(specs):
        f = nk + nr + i
        k = chosen[name]
        lo_reg, hi_reg = interval(draws[io] - draws[f], alpha)
        arg = bootstrap_argmax(np.vstack([draws[:nk], draws[f]]), list(ks) + [FWD])
        oset, freq = oracle_confidence_set(arg, alpha, oracle_k)
        in_range = [point[ks.index(kk)] for kk in set_scored]
        row = {
            "panel": e["panel"], "experiment": e["experiment"], "use": use, "metric": metric,
            "spec": name, "primary": name == PRIMARY,
            "trailing_window": window if window is not None else "",
            "rows_dropped": drop, "rebalance": rebalance, "lag": lag, "cost_bps": cost,
            "warmup_rows": WARMUP[use], "first_decision": hmap["decision"].iloc[j0].date(),
            "known_rows_first_decision": int(fwd_map["known"].iloc[0]),
            "n_decisions": len(fwd_map), "first_scored": R.index[first].date(),
            "last_scored": R.index[-1].date(), "n_scored": len(rows),
            "n_boot": int(idx.shape[0]), "mean_block": mb, "seed": s["seed"], "alpha": alpha,
            "fwd_metric": point[f], "fwd_low": interval(draws[f], alpha)[0],
            "fwd_high": interval(draws[f], alpha)[1],
            "oracle_k": oracle_k, "oracle_metric": point[io],
            "regret": point[io] - point[f], "regret_low": lo_reg, "regret_high": hi_reg,
            "oracle_set_scored": " ".join(map(str, set_scored)),
            "fullsample_oracle_k": int(s["oracle_k"]),
            "fullsample_oracle_set": " ".join(map(str, full_set)),
            "set_with_fwd": " ".join("fwd" if kk == FWD else str(kk) for kk in oset),
            "fwd_in_set": FWD in oset, "fwd_argmax_freq": float(freq.get(FWD, 0.0)),
            "fwd_within_set_metric_range": bool(min(in_range) <= point[f] <= max(in_range)),
            "fwd_identical_to_k": next((str(kk) for i, kk in enumerate(ks)
                                        if np.array_equal(X[i], X[f])), ""),
            "best_rule": best_rule, "best_rule_metric": point[rule_pos[best_rule]],
            "best_detection_rule": best_det,
            "best_detection_metric": point[rule_pos[best_det]],
            "report_rule": e["report_rule"],
            "report_metric": point[rule_pos[e["report_rule"]]],
        }
        for label, r in (("best_rule", best_rule), ("best_detection", best_det),
                         ("report", e["report_rule"])):
            row[f"fwd_minus_{label}"] = point[f] - point[rule_pos[r]]
            row[f"fwd_minus_{label}_low"], row[f"fwd_minus_{label}_high"] = interval(
                draws[f] - draws[rule_pos[r]], alpha)
        sw = np.flatnonzero(k[1:] != k[:-1]) + 1          # forward decisions that switch k
        row.update({
            "k_median": float(np.median(k)), "k_q25": float(np.percentile(k, 25)),
            "k_q75": float(np.percentile(k, 75)), "k_min": int(k.min()), "k_max": int(k.max()),
            "n_distinct_k": int(np.unique(k).size), "n_switches": int(sw.size),
            "share_in_fullsample_set": float(np.isin(k, full_set).mean()),
            "k_last": int(k[-1]),
        })
        if cost > 0:
            x = fwd[name].copy()
            x[fwd_map["hold_lo"].to_numpy()[sw] - first] -= 2.0 * cost / 1e4
            row["fwd_metric_worst_switch"] = float(fn(x[None, :], ppy)[0])
        else:
            row["fwd_metric_worst_switch"] = float("nan")
        for r in rules:
            row[f"{r}_metric"] = point[rule_pos[r]]
            row[f"fwd_minus_{r}"] = point[f] - point[rule_pos[r]]
            row[f"fwd_minus_{r}_low"], row[f"fwd_minus_{r}_high"] = interval(
                draws[f] - draws[rule_pos[r]], alpha)
        out.append(row)
        paths.append(pd.DataFrame({
            "panel": e["panel"], "experiment": e["experiment"], "spec": name,
            "decision": fwd_map["decision"].dt.date, "known_rows": fwd_map["known"],
            "hold_start": fwd_map["hold_start"].dt.date, "hold_end": fwd_map["hold_end"].dt.date,
            "k": k}))
    timing = {"experiment": e["experiment"], "rebalance": rebalance, "lag": lag,
              "n_decisions_all": len(hmap), "n_returns": n_rows,
              "decision0": hmap["decision"].iloc[0].date(),
              "hold0": hmap["hold_start"].iloc[0].date(),
              "first_decision": hmap["decision"].iloc[j0].date(),
              "known_first": int(fwd_map["known"].iloc[0]),
              "last_known_first": R.index[int(fwd_map["known"].iloc[0]) - 1].date(),
              "first_scored": R.index[first].date(), "last_scored": R.index[-1].date(),
              "n_scored": len(rows), "n_forward": len(fwd_map)}
    return out, pd.concat(paths, ignore_index=True), timing


# --------------------------------------------------------------------------- markdown


def _f(x: float, d: int, sign: bool = False) -> str:
    return f"{x:+.{d}f}" if sign else f"{x:.{d}f}"


def _ci(lo: float, hi: float, d: int, sign: bool = False) -> str:
    return f"[{_f(lo, d, sign)}, {_f(hi, d, sign)}]"


def _sig(lo: float, hi: float) -> str:
    return "excludes 0" if (lo > 0 or hi < 0) else "includes 0"


def _iqr(r) -> str:
    return f"{r['k_median']:g} [{r['k_q25']:g}, {r['k_q75']:g}]"


def _switches(r) -> str:
    return f"{r['n_switches']} of {r['n_decisions'] - 1}"


def write_markdown(df: pd.DataFrame, timing: list[dict], checks: dict, path: Path) -> None:
    P = df[df["primary"]].set_index("experiment")
    L = ["# Forward test: choosing k from the past part of the k-curve", "",
         "Generated by `results/derived/forward_k.py` from the saved walk-forward outputs in "
         "`results/real/<panel>/experiments/<experiment>/` (`returns.csv`, `k_used.csv`, "
         "`summary.json`); the benchmark was not re-run. Full tables: `forward_k.csv` (one row "
         "per experiment and specification) and `forward_k_paths.csv` (the chosen k at every "
         "decision).", "",
         "## What was tested", "",
         "* At every decision date the **forward rule** takes the fixed k with the best metric "
         "on the fixed-k strategy returns realised up to that date (expanding window from the "
         "first test row; exact ties go to the smaller k), holds that k for the next holding "
         "period, and earns the saved returns of that fixed-k strategy over it.",
         "* Metric: the experiment's own (net Sharpe ratio for pricing and trading, minus the "
         "annualised volatility for risk; higher is better).",
         "* Warm-up: the forward rule starts at the first decision with at least 60 months "
         "(pricing), 252 days (risk) or 180 days (trading) of known returns. Every comparison "
         "is on exactly the same rows: the forward rule's holding rows.",
         "* **Oracle k** below is the best fixed k *on these rows*, in hindsight. **Regret** = "
         "metric(oracle k) - metric(forward). **In set**: the forward series is in the 90% "
         "oracle confidence set computed with the fixed k plus the forward series as an extra "
         "candidate (i.e. statistically indistinguishable from the best k). The forward "
         "series wins exact ties in this set, so when it equals a fixed k on every row "
         "(statarb_w90: k = 0) membership is trivial; the paired regret interval is the more "
         "direct test.",
         "* Intervals: 90%, paired stationary bootstrap with one index matrix shared by all "
         "series (same construction as the k-curves).",
         "* The specification was fixed before the results were seen; the trailing windows "
         "and the one-row-less variant are secondary robustness checks.", "",
         "## Timing (no look-ahead)", "",
         "A decision at panel row t sees rows <= t; its weights earn rows t+1+lag .. "
         "t+rebalance+lag (docs/design.md). The known rows are the saved rows dated on or "
         "before the decision date; the script stops unless their count equals the contract "
         "count and the last known row carries the decision date.", "",
         "| experiment | rebalance, lag | first decision -> first holding row | first forward "
         "decision: known rows (last known date) | scored rows |",
         "|---|---|---|---|---|"]
    for t in timing:
        L.append(f"| {t['experiment']} | {t['rebalance']}, {t['lag']} | {t['decision0']} -> "
                 f"{t['hold0']} | {t['first_decision']}: {t['known_first']} "
                 f"({t['last_known_first']}) | {t['first_scored']} .. {t['last_scored']} "
                 f"({t['n_scored']} rows, {t['n_forward']} decisions) |")
    L += ["", "## Primary results (expanding window)", "",
          "Units: Sharpe ratio for pricing and trading; minus annualised volatility for risk "
          "(-0.0902 = 9.02% a year). Differences are forward minus the other series "
          "(positive = forward better). Switches: decisions whose k differs from the "
          "previous forward decision's k, out of the decision-to-decision transitions.", "",
          "| experiment | rows | forward [90%] | oracle k: metric | regret [90% paired] | "
          "onatski (report()) | forward - onatski [90%] | best detection rule: forward - it "
          "[90%] | best rule: metric | forward - best rule [90%] | in set | chosen k median "
          "[IQR] | switches |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for exp, r in P.iterrows():
        d = DIGITS[r["use"]]
        L.append(
            f"| {exp} | {r['n_scored']} | {_f(r['fwd_metric'], d)} "
            f"{_ci(r['fwd_low'], r['fwd_high'], d)} | {r['oracle_k']}: "
            f"{_f(r['oracle_metric'], d)} | {_f(r['regret'], d, True)} "
            f"{_ci(r['regret_low'], r['regret_high'], d, True)} | {_f(r['report_metric'], d)} | "
            f"{_f(r['fwd_minus_report'], d, True)} "
            f"{_ci(r['fwd_minus_report_low'], r['fwd_minus_report_high'], d, True)} | "
            f"{r['best_detection_rule']}: {_f(r['fwd_minus_best_detection'], d, True)} "
            f"{_ci(r['fwd_minus_best_detection_low'], r['fwd_minus_best_detection_high'], d, True)}"
            f" | {r['best_rule']}: {_f(r['best_rule_metric'], d)} | "
            f"{_f(r['fwd_minus_best_rule'], d, True)} "
            f"{_ci(r['fwd_minus_best_rule_low'], r['fwd_minus_best_rule_high'], d, True)} | "
            f"{'yes' if r['fwd_in_set'] else 'no'} | {_iqr(r)} | {_switches(r)} |")
    L += ["", "Reading (computed from the unrounded numbers):", ""]
    for exp, r in P.iterrows():
        d = DIGITS[r["use"]]
        same = (f" The forward series is identical to fixed k = {r['fwd_identical_to_k']} on "
                "every scored row." if r["fwd_identical_to_k"] != "" else "")
        L.append(
            f"* **{exp}** ({UNIT[r['use']]}): forward {_f(r['fwd_metric'], d)}, oracle k = "
            f"{r['oracle_k']}: {_f(r['oracle_metric'], d)}; the paired regret interval "
            f"{_sig(r['regret_low'], r['regret_high'])}; the forward series is "
            f"{'in' if r['fwd_in_set'] else 'not in'} the oracle set computed with it as a "
            f"candidate ({{{r['set_with_fwd']}}}), and its metric is "
            f"{'inside' if r['fwd_within_set_metric_range'] else 'outside'} the range of the "
            f"fixed-k oracle set of these rows ({{{r['oracle_set_scored']}}}). Forward - onatski "
            f"{_f(r['fwd_minus_report'], d, True)} (interval "
            f"{_sig(r['fwd_minus_report_low'], r['fwd_minus_report_high'])}); forward - best "
            f"detection rule ({r['best_detection_rule']}) "
            f"{_f(r['fwd_minus_best_detection'], d, True)} (interval "
            f"{_sig(r['fwd_minus_best_detection_low'], r['fwd_minus_best_detection_high'])}); "
            f"forward - best rule ({r['best_rule']}) {_f(r['fwd_minus_best_rule'], d, True)} "
            f"(interval {_sig(r['fwd_minus_best_rule_low'], r['fwd_minus_best_rule_high'])})."
            f"{same}")
    L += ["", "## Chosen k over time", "",
          "| experiment | median [IQR] | min - max | distinct k | switches | share "
          "of decisions in the full-sample oracle set | full-sample oracle k (set) | last k |",
          "|---|---|---|---|---|---|---|---|"]
    for exp, r in P.iterrows():
        L.append(f"| {exp} | {_iqr(r)} | {r['k_min']} - {r['k_max']} | {r['n_distinct_k']} | "
                 f"{_switches(r)} | {r['share_in_fullsample_set']:.3f} | "
                 f"{r['fullsample_oracle_k']} ({{{r['fullsample_oracle_set']}}}) | "
                 f"{r['k_last']} |")
    C = P[P["cost_bps"] > 0]
    L += ["", "## Switching costs are not in the saved returns", "",
          "When the forward rule switches from k_a to k_b, the saved net return of k_b charges "
          "the turnover from k_b's own previous book, not from the k_a book that was held. The "
          "weights are not saved, so this cost is not known. The last column is a worst-case "
          "bound, not an estimate: 2 x cost per switch (both strategies have sum |w| = 1, so a "
          "switch adds at most 2 units of turnover).", "",
          "| experiment | cost (bps) | switches | forward metric as saved | "
          "worst case with 2 x cost per switch |", "|---|---|---|---|---|"]
    for exp, r in C.iterrows():
        d = DIGITS[r["use"]]
        L.append(f"| {exp} | {r['cost_bps']:g} | {_switches(r)} | "
                 f"{_f(r['fwd_metric'], d)} | {_f(r['fwd_metric_worst_switch'], d)} |")
    L += ["", "## Robustness (secondary)", "",
          "Trailing windows use the last W known rows (all known rows while fewer are known); "
          "`expanding_1row_less` drops the last known row (a conservative timing check). Same "
          "scored rows as the primary specification.", "",
          "| experiment | specification | forward [90%] | regret [90% paired] | forward - "
          "onatski [90%] | in set | chosen k median [IQR] | switches |",
          "|---|---|---|---|---|---|---|---|"]
    for _, r in df.iterrows():
        d = DIGITS[r["use"]]
        L.append(f"| {r['experiment']} | {r['spec']} | {_f(r['fwd_metric'], d)} "
                 f"{_ci(r['fwd_low'], r['fwd_high'], d)} | {_f(r['regret'], d, True)} "
                 f"{_ci(r['regret_low'], r['regret_high'], d, True)} | "
                 f"{_f(r['fwd_minus_report'], d, True)} "
                 f"{_ci(r['fwd_minus_report_low'], r['fwd_minus_report_high'], d, True)} | "
                 f"{'yes' if r['fwd_in_set'] else 'no'} | {_iqr(r)} | {r['n_switches']} |")
    L += ["", "## Checks", "",
          "* For every experiment the full-sample metric of every fixed k and rule, recomputed "
          "from `returns.csv`, equals `curve.csv` / `rules.csv` (largest absolute difference "
          f"{max(c['max_abs_diff_fixed'] for c in checks.values()):.1e} for fixed k, "
          f"{max(c['max_abs_diff_rules'] for c in checks.values()):.1e} for rules), and the "
          "full-sample oracle k and oracle set recomputed with the same bootstrap equal "
          "`summary.json`.",
          "* The timing of every decision is checked against the dates (see Timing).",
          "* Caveats: the oracle k of the scored rows is chosen on those rows (winner's curse), "
          "so the regret is measured against an upward-biased benchmark; one sample per "
          "panel; the switching cost caveat above.",
          "* Not shown by this test: it removes look-ahead only from the choice of k. The JKP "
          "fixed-k returns still use factor signs known afterwards (RESULTS.md Section 7); the "
          "grids, kmax, windows, strategies and warm-up were chosen after the full-sample "
          "k-curves were seen; there is no multiple-testing correction across the 7 tests and "
          "9 rules; the forward rule does not beat the best rule picked in hindsight; and in "
          "trading it settles on k = 0, whose net Sharpe ratio is still negative.",
          "* `forward_k_paths.csv`: `known_rows` is the number of rows known at the decision; "
          "the `expanding_1row_less` specification uses one row fewer than that.", ""]
    path.write_text("\n".join(L), encoding="utf-8")


# --------------------------------------------------------------------------- main


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", default="results", type=Path,
                    help="results directory with real/<panel>/experiments (default: results)")
    ap.add_argument("--out", default=None, type=Path,
                    help="output directory (default: <results>/derived)")
    a = ap.parse_args(argv)
    out = a.out if a.out is not None else a.results / "derived"
    out.mkdir(parents=True, exist_ok=True)
    rows, paths, timing, checks = [], [], [], {}
    for panel, exp in EXPERIMENTS:
        e = load(a.results, panel, exp)
        checks[exp] = check_against_bench(e)
        r, p, t = run_experiment(e)
        rows += r
        paths.append(p)
        timing.append(t)
    df = pd.DataFrame(rows)
    df.to_csv(out / "forward_k.csv", index=False)
    pd.concat(paths, ignore_index=True).to_csv(out / "forward_k_paths.csv", index=False)
    write_markdown(df, timing, checks, out / "forward_k.md")
    pd.set_option("display.width", 250)
    cols = ["experiment", "spec", "n_scored", "fwd_metric", "fwd_low", "fwd_high", "oracle_k",
            "oracle_metric", "regret", "regret_low", "regret_high", "fwd_minus_report",
            "fwd_in_set", "k_median", "n_switches"]
    print(df[cols].to_string(index=False))


if __name__ == "__main__":
    main()
