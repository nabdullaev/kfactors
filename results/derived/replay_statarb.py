"""Independent replay of the Binance residual stat-arb k-curves in plain numpy.

The bench writes the daily net return (after the 10 bps cost) of every configuration to
``<results>/real/binance_top100/experiments/<exp>/returns.csv`` (columns ``k=0`` .. ``k=15``
and one column per selection rule). This script rebuilds those columns without the kfactors
engine, model or strategy code. kfactors is imported only to load the cached panel
(``load_binance``).

What is re-implemented (Avellaneda & Lee 2010 as documented in docs/design.md and the
strategy docstrings):

* walk-forward: a decision every day t from ``start``; the universe is the assets tradable at t
  with no missing return in rows t - window + 1 .. t and non-zero window variance; decisions
  with fewer than ``min_assets`` assets would be flat (none occur); the weights decided at t
  earn day t + 1 + lag; a missing return of a held asset counts as 0 (exit at the last price);
  costs ``cost_bps / 1e4 * sum |w_t - w_{t-1}|`` on the first holding day;
* PCA on the window correlation matrix (columns centred and scaled by the sd, ddof = 0; thin
  SVD; largest-magnitude loading of every eigenvector made positive), eigenportfolios
  Q = V / sd;
* on the last L = 60 rows: OLS of every asset on [1, X Q] (numpy lstsq), residuals cumulated,
  AR(1) fit X(t+1) = a + b X(t) + e per asset, OU parameters kappa = -ln b, m = a / (1 - b),
  sigma_eq = sqrt(var(e) / (1 - b^2)); an asset is eligible when 0 < b < 1, var(e) > 0 and
  1 / kappa < L / 2; m is centred over the eligible assets; s = (X(L) - m) / sigma_eq;
* bang-bang positions with the Avellaneda-Lee thresholds (open at |s| > 1.25, close a long at
  s > -0.50, close a short at s < 0.75), carried from one decision to the next by asset id;
* hedge h = q - Q (B' q) with the regression slopes B, scaled to sum |h| = 1.

Fixed k columns are rebuilt from scratch. Rule columns (optional, ``--rules``) are rebuilt from
the k path that the bench recorded in ``k_used.csv``. The annualised Sharpe ratio
(mean / sd(ddof = 1) * sqrt(365)) and the oracle k over the replayed fixed-k columns are
compared with ``curve.csv`` / ``summary.json``. For k = 0 the script also reports the mean net
exposure ``sum w`` of the book and the correlation of its daily gross return with the
equal-weighted return of the decision universe (k = 0 has no factor hedge).

Usage (from the repository root):
    .venv/bin/python results/derived/replay_statarb.py [--results DIR] [--out DIR]
        [--k 0 1 3 5 ...] [--rules] [experiment ...]
Defaults: results/, results/derived/, all k of the experiment grid, no rule columns,
experiments statarb_w60 and statarb_w90. Writes replay_statarb[_<tag>].csv.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

PANEL = "binance_top100"
L_EST = 60                                   # estimation_window of every configured experiment
S_OPEN, S_CLOSE_LONG, S_CLOSE_SHORT = 1.25, 0.50, 0.75


def load_panel(results: Path):
    """Cached Binance panel with the arguments recorded by the bench (only kfactors import)."""
    from kfactors.data import load_binance

    info = json.loads((results / "real" / PANEL / "panel.json").read_text())
    return load_binance(**info["args"]), info


def fingerprint(R, T, index, columns, freq, ppy) -> str:
    """Same recipe as the ``fingerprint`` field of panel.json (checks the data are identical)."""
    h = hashlib.sha256()
    A = R.copy()
    A[np.isnan(A)] = np.nan
    h.update(np.ascontiguousarray(A).tobytes())
    h.update(np.ascontiguousarray(T).tobytes())
    h.update(index.asi8.tobytes())
    h.update("\x1f".join(map(str, columns)).encode("utf-8"))
    h.update(f"{freq}|{ppy}".encode())
    return h.hexdigest()[:20]


def decisions(R, T, index, wf):
    """(t, universe columns, holding rows) of every decision; uses rows <= t only."""
    window, lag, reb = wf["window"], wf["lag"], wf["rebalance"]
    last = len(index) - 1
    if wf.get("end"):
        last = int(index.searchsorted(pd.Timestamp(wf["end"]), side="right")) - 1
    first = window - 1
    if wf.get("start"):
        first = max(first, int(index.searchsorted(pd.Timestamp(wf["start"]), side="left")))
    nan_count = np.vstack([np.zeros((1, R.shape[1]), dtype=np.int64),
                           np.cumsum(np.isnan(R), axis=0, dtype=np.int64)])
    out = []
    for t in range(first, last - lag, reb):
        s = t - window + 1
        cols = np.flatnonzero(T[t] & (nan_count[t + 1] - nan_count[s] == 0))
        if wf["standardize"] and cols.size:
            A = R[s:t + 1, cols]
            tol = 1e-12 * max(1.0, float(np.abs(A).max()))
            cols = cols[A.std(axis=0) > tol]
        out.append((t, cols, np.arange(t + 1 + lag, min(t + reb + lag, last) + 1)))
    return out


def pca_basis(X):
    """All right singular vectors of the standardised window (sign convention) and the sd."""
    Z = X - X.mean(axis=0)
    sd = Z.std(axis=0)
    _, _, Vt = np.linalg.svd(Z / sd, full_matrices=False)
    V = Vt.T.copy()
    pos = np.argmax(np.abs(V), axis=0)
    sign = np.sign(V[pos, np.arange(V.shape[1])])
    sign[sign == 0] = 1.0
    return V * sign, sd


def ou_scores(resid, max_tau):
    """s-score per asset (NaN when not eligible), Avellaneda-Lee modified (centred m)."""
    X = np.cumsum(resid, axis=0)
    p = X.shape[1]
    b_ = np.full(p, np.nan)
    m_ = np.full(p, np.nan)
    sig = np.full(p, np.nan)
    ok = np.zeros(p, dtype=bool)
    for i in range(p):
        x = X[:, i]
        x0, x1 = x[:-1], x[1:]
        if np.all(x0 == x0[0]):
            continue
        d0 = x0 - x0.mean()
        den = np.sum(d0 ** 2)
        if den == 0:
            continue
        b = float(np.sum(d0 * (x1 - x1.mean())) / den)
        a = float(x1.mean() - b * x0.mean())
        var_e = float(np.mean((x1 - (a + b * x0)) ** 2))
        b_[i] = b
        if 0 < b < 1:
            m_[i] = a / (1 - b)
            sig[i] = np.sqrt(var_e / (1 - b ** 2))
            ok[i] = var_e > 0 and (1 / -np.log(b)) < max_tau
    if ok.any():
        m_ = m_ - m_[ok].mean()
    s = np.full(p, np.nan)
    s[ok] = (X[-1, ok] - m_[ok]) / sig[ok]
    return s


def new_positions(s, prev):
    """Bang-bang rule; prev = previous positions aligned with s (0 when absent)."""
    q = np.zeros(len(s), dtype=int)
    for j, sc in enumerate(s):
        if not np.isfinite(sc):
            continue
        old = prev[j]
        if old == 0:
            q[j] = 1 if sc < -S_OPEN else -1 if sc > S_OPEN else 0
        elif old == 1:
            q[j] = -1 if sc > S_OPEN else 0 if sc > -S_CLOSE_LONG else 1
        else:
            q[j] = 1 if sc < -S_OPEN else 0 if sc < S_CLOSE_SHORT else -1
    return q


def replay(R, T, index, columns, wf, k_paths):
    """Net and gross returns plus k = 0 diagnostics for every spec in ``k_paths``."""
    plan = decisions(R, T, index, wf)
    n, p = R.shape
    cost = wf["cost_bps"] / 1e4
    net = {s: np.full(n, np.nan) for s in k_paths}
    gross = {s: np.full(n, np.nan) for s in k_paths}
    held = {s: np.zeros(p) for s in k_paths}
    pos = {s: {} for s in k_paths}             # asset id -> position, carried across decisions
    started = {s: False for s in k_paths}
    expo = {s: [] for s in k_paths}
    expo_rows = {s: np.full(n, np.nan) for s in k_paths}   # net exposure held on each day
    ew = np.full(n, np.nan)
    for t, cols, hold in plan:
        executed = cols.size >= wf["min_assets"]
        if executed:
            X = R[t - wf["window"] + 1:t + 1][:, cols]
            V, sd = pca_basis(X)
            rank = min(wf["window"] - 1, cols.size)
            L = min(L_EST, X.shape[0])
            A = X[-L:]
            ids = columns[cols]
            ew[hold] = np.nanmean(R[hold][:, cols], axis=1)
        Rh = R[hold]
        Rh = np.where(np.cumsum(np.isnan(Rh), axis=0) == 0, Rh, 0.0)
        for s, kp in k_paths.items():
            new = np.zeros(p)
            if not executed:
                if not started[s]:
                    continue
            else:
                k = min(kp if isinstance(kp, int) else int(kp[index[t]]), rank)
                Q = V[:, :k] / sd[:, None]
                design = np.column_stack([np.ones(L), A @ Q])
                coef = np.linalg.lstsq(design, A, rcond=None)[0]
                resid = A - design @ coef
                betas = coef[1:].T.copy()           # p x k slopes on the eigenportfolios
                score = ou_scores(resid, L / 2)
                prev = np.array([pos[s].get(a, 0) for a in ids])
                q = new_positions(score, prev)
                pos[s] = dict(zip(ids, q))
                qf = q.astype(float)
                h = qf - Q @ (betas.T @ qf)
                g = np.abs(h).sum()
                new[cols] = h / g if g > 1e-12 else 0.0
                started[s] = True
                expo[s].append(float(new.sum()))
            turnover = float(np.abs(new - held[s]).sum())
            r = Rh @ new
            expo_rows[s][hold] = new.sum()
            gross[s][hold] = r
            net[s][hold] = r
            net[s][hold[0]] -= cost * turnover
            held[s] = new
    keep = ~np.all(np.isnan(np.vstack(list(net.values()))), axis=0)
    to_df = lambda d: pd.DataFrame(d, index=index)[keep]  # noqa: E731
    return (to_df(net), to_df(gross), expo, to_df(expo_rows),
            pd.Series(ew, index=index)[keep])


def sharpe(x, ppy):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    return float(x.mean() / x.std(ddof=1) * math.sqrt(ppy))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("experiments", nargs="*", default=["statarb_w60", "statarb_w90"])
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="results/derived")
    ap.add_argument("--k", type=int, nargs="*", default=None,
                    help="fixed k values to replay (default: the whole grid of the experiment)")
    ap.add_argument("--rules", action="store_true",
                    help="also replay the rule columns from the recorded k paths (k_used.csv)")
    ap.add_argument("--tag", default="", help="suffix of the output file name")
    a = ap.parse_args()
    results = Path(a.results)
    panel, info = load_panel(results)
    R = panel.returns.to_numpy(dtype=float)
    T = panel.tradable.to_numpy(dtype=bool)
    index, columns = panel.returns.index, panel.returns.columns
    ppy = int(info["periods_per_year"])
    fp = fingerprint(R, T, index, columns, panel.freq, ppy)
    print(f"panel {PANEL}: {R.shape[0]} x {R.shape[1]}, fingerprint {fp} "
          f"(panel.json: {info['fingerprint']}, "
          f"{'same' if fp == info['fingerprint'] else 'DIFFERENT'})")
    rows = []
    for exp in a.experiments:
        edir = results / "real" / PANEL / "experiments" / exp
        summ = json.loads((edir / "summary.json").read_text())
        if summ["strategy_kwargs"].get("estimation_window", 60) != L_EST:
            raise SystemExit(f"{exp}: estimation_window differs from {L_EST}")
        wf = summ["walkforward"]
        bench = pd.read_csv(edir / "returns.csv", index_col="date", parse_dates=["date"])
        curve = pd.read_csv(edir / "curve.csv", index_col="k")
        rules_tab = pd.read_csv(edir / "rules.csv", index_col="rule")
        ssum = pd.read_csv(edir / "specs_summary.csv", index_col="spec")
        ks = summ["k_grid"] if a.k is None else a.k
        specs: dict = {f"k={k}": int(k) for k in ks}
        if a.rules:
            k_used = pd.read_csv(edir / "k_used.csv", index_col="date", parse_dates=["date"])
            for rule in k_used.columns:
                specs[rule] = dict(zip(k_used.index, k_used[rule].astype(int)))
        t0 = time.perf_counter()
        net, gross, expo, expo_rows, ew = replay(R, T, index, columns, wf, specs)
        secs = time.perf_counter() - t0
        same_dates = net.index.equals(bench.index)
        exp_rows = []
        for c in specs:
            d = (net[c] - bench[c]).abs()
            ref = float(curve.loc[int(c[2:]), "metric"] if c.startswith("k=")
                        else rules_tab.loc[c, "metric"])
            sh = sharpe(net[c], ppy)
            row = {"experiment": exp, "spec": c, "n_days": int(net[c].notna().sum()),
                   "max_abs_diff_returns": float(d.max()),
                   "n_days_diff_gt_1e-12": int((d > 1e-12).sum()),
                   "sharpe_net_replay": sh, "sharpe_net_bench": ref,
                   "abs_diff_sharpe_net": abs(sh - ref),
                   "sharpe_gross_replay": sharpe(gross[c], ppy),
                   "sharpe_gross_bench": float(ssum.loc[c, "sharpe_gross"]),
                   "mean_net_exposure": float(np.mean(expo[c])),
                   "mean_abs_net_exposure": float(np.mean(np.abs(expo[c]))),
                   "corr_gross_with_ew_universe": float(np.corrcoef(
                       gross[c].to_numpy(), ew.to_numpy())[0, 1]),
                   "corr_gross_with_exposure_x_ew": float(np.corrcoef(
                       gross[c].to_numpy(), (expo_rows[c] * ew).to_numpy())[0, 1]),
                   "ann_vol_gross_replay": float(np.nanstd(gross[c].to_numpy(), ddof=1)
                                                 * math.sqrt(ppy))}
            exp_rows.append(row)
        rows += exp_rows
        fixed = [r for r in exp_rows if r["spec"].startswith("k=")]
        oracle = ""
        if a.k is None:
            best = max(fixed, key=lambda r: r["sharpe_net_replay"])["spec"]
            oracle = f"; oracle k replay {best[2:]} vs bench {summ['oracle_k']}"
        print(f"{exp}: window {wf['window']}, lag {wf['lag']}, {len(net)} days "
              f"{net.index[0].date()} .. {net.index[-1].date()} (same dates as returns.csv: "
              f"{same_dates}); {len(specs)} columns; max |replay - returns.csv| = "
              f"{max(r['max_abs_diff_returns'] for r in exp_rows):.2e}; max |Sharpe diff| = "
              f"{max(r['abs_diff_sharpe_net'] for r in exp_rows):.2e}{oracle} ({secs:.0f} s)")
        k0 = next((r for r in exp_rows if r["spec"] == "k=0"), None)
        if k0:
            print(f"    k=0: mean net exposure {k0['mean_net_exposure']:+.3f} "
                  f"(mean |.| {k0['mean_abs_net_exposure']:.3f}); corr of its gross return with "
                  f"the equal-weighted universe return {k0['corr_gross_with_ew_universe']:+.3f}, "
                  f"with net exposure x that return "
                  f"{k0['corr_gross_with_exposure_x_ew']:+.3f}; gross vol "
                  f"{k0['ann_vol_gross_replay']:.3f}")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"replay_statarb{'_' + a.tag if a.tag else ''}.csv"
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    print(f"overall max |replay - returns.csv| = {df['max_abs_diff_returns'].max():.2e} over "
          f"{len(df)} columns; written {path}")


if __name__ == "__main__":
    main()
