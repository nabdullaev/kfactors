"""Independent replay of the JKP pricing k-curves (TangencyPCA walk-forward) in plain numpy.

The bench writes the monthly return of every configuration to
``results/real/jkp_usa_monthly/experiments/<exp>/returns.csv`` (columns ``k=1`` .. ``k=40`` and
one column per selection rule). This script rebuilds those columns without the kfactors engine,
model or strategy code. kfactors is imported only to load the cached panel (``load_jkp``).

What is re-implemented (conventions from docs/design.md and the strategy docstrings):

* decision rows: every month from the first month >= ``start`` (and >= ``window - 1``) to the
  second-to-last month; the weights decided at month t earn month t + 1 + lag (lag = 0 here);
* universe: tradable at t, no missing value in rows t - window + 1 .. t, non-zero window variance;
* PCA on the window correlation matrix: columns centred and divided by their sd (ddof = 0),
  thin SVD, leading k right singular vectors with the largest-magnitude entry made positive;
* tangency weights of the k eigenportfolios (Q = V / sd, F = X Q, b = Cov(F)^-1 mean(F),
  Cov with ddof = 0), w = Q b scaled to sum |w| = 1;
* costs: ``cost_bps / 1e4 * sum |w_t - w_{t-1}|`` subtracted from the first holding month.

Fixed k columns are rebuilt from scratch. Rule columns are rebuilt from the k path that the
bench recorded in ``k_used.csv`` (this checks the walk-forward and the strategy for that k path;
it does not re-run the selection rules). The annualised Sharpe ratio (mean / sd(ddof = 1) *
sqrt(12)) and the oracle k are recomputed from the replayed series and compared with
``curve.csv`` / ``summary.json``. The bootstrap intervals and the oracle set are not replayed.

Usage (from the repository root):
    .venv/bin/python results/derived/replay_jkp.py [results_dir] [out_dir] [experiment ...]
Defaults: results, results/derived, the four tangency experiments. Writes replay_jkp.csv.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PANEL = "jkp_usa_monthly"
DEFAULT_EXPS = ["tangency_w240", "tangency_w120", "tangency_w240_cost10", "tangency_w120_cost10"]


def load_panel(results: Path):
    """Cached JKP panel with the arguments recorded by the bench (the only kfactors import)."""
    from kfactors.data import load_jkp

    info = json.loads((results / "real" / PANEL / "panel.json").read_text())
    panel = load_jkp(**info["args"])
    return panel, info


def fingerprint(R: np.ndarray, T: np.ndarray, index: pd.DatetimeIndex, columns, freq: str,
                ppy: int) -> str:
    """SHA-256 (20 hex chars) of returns, tradable mask, dates, ids and frequency, the same
    recipe as the ``fingerprint`` field of panel.json (checks that the data are identical)."""
    h = hashlib.sha256()
    A = R.copy()
    A[np.isnan(A)] = np.nan
    h.update(np.ascontiguousarray(A).tobytes())
    h.update(np.ascontiguousarray(T).tobytes())
    h.update(index.asi8.tobytes())
    h.update("\x1f".join(map(str, columns)).encode("utf-8"))
    h.update(f"{freq}|{ppy}".encode())
    return h.hexdigest()[:20]


def decisions(R: np.ndarray, T: np.ndarray, index: pd.DatetimeIndex, wf: dict):
    """(t, universe columns, holding rows) of every decision, using rows <= t only."""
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
        hold = np.arange(t + 1 + lag, min(t + reb + lag, last) + 1)
        out.append((t, cols, hold))
    return out


def pca_basis(X: np.ndarray):
    """Window standardisation and all right singular vectors with the sign convention."""
    mean = X.mean(axis=0)
    Z = X - mean
    sd = Z.std(axis=0)
    Z = Z / sd
    _, _, Vt = np.linalg.svd(Z, full_matrices=False)
    V = Vt.T.copy()
    pos = np.argmax(np.abs(V), axis=0)
    sign = np.sign(V[pos, np.arange(V.shape[1])])
    sign[sign == 0] = 1.0
    return V * sign, sd


def tangency(X: np.ndarray, V: np.ndarray, sd: np.ndarray, k: int) -> np.ndarray:
    """Tangency weights of the first k eigenportfolios, sum |w| = 1 (zeros for k = 0)."""
    if k == 0:
        return np.zeros(X.shape[1])
    Q = V[:, :k] / sd[:, None]
    F = X @ Q
    mu = F.mean(axis=0)
    Fc = F - mu
    cov = Fc.T @ Fc / F.shape[0]
    if np.all(np.abs(mu) <= 1e-12 * np.sqrt(np.maximum(np.diag(cov), 0.0))):
        return np.zeros(X.shape[1])
    b = np.linalg.solve(0.5 * (cov + cov.T), mu)
    w = Q @ b
    gross = np.abs(w).sum()
    return w / gross if gross > 0 else np.zeros(X.shape[1])


def replay(R, T, index, wf, k_paths: dict) -> pd.DataFrame:
    """Net returns of every spec; ``k_paths[spec]`` is an int or a {decision date: k} dict."""
    plan = decisions(R, T, index, wf)
    n, p = R.shape
    cost = wf["cost_bps"] / 1e4
    out = {s: np.full(n, np.nan) for s in k_paths}
    held = {s: np.zeros(p) for s in k_paths}
    started = {s: False for s in k_paths}
    for t, cols, hold in plan:
        executed = cols.size >= wf["min_assets"]
        if executed:
            X = R[t - wf["window"] + 1:t + 1][:, cols]
            V, sd = pca_basis(X)
            rank = min(wf["window"] - 1, cols.size)
        Rh = R[hold]
        Rh = np.where(np.cumsum(np.isnan(Rh), axis=0) == 0, Rh, 0.0)
        for s, kp in k_paths.items():
            if not executed:
                if not started[s]:
                    continue
                new = np.zeros(p)
            else:
                k = kp if isinstance(kp, int) else int(kp[index[t]])
                new = np.zeros(p)
                new[cols] = tangency(X, V, sd, min(k, rank))
                started[s] = True
            turnover = float(np.abs(new - held[s]).sum())
            g = Rh @ new
            out[s][hold] = g
            out[s][hold[0]] -= cost * turnover
            held[s] = new
    df = pd.DataFrame(out, index=index)
    return df.dropna(how="all")


def sharpe(x: np.ndarray, ppy: int) -> float:
    x = x[~np.isnan(x)]
    return float(x.mean() / x.std(ddof=1) * math.sqrt(ppy))


def main(argv: list[str]) -> None:
    results = Path(argv[1]) if len(argv) > 1 else Path("results")
    outdir = Path(argv[2]) if len(argv) > 2 else Path("results/derived")
    exps = argv[3:] or DEFAULT_EXPS
    panel, info = load_panel(results)
    R = panel.returns.to_numpy(dtype=float)
    T = panel.tradable.to_numpy(dtype=bool)
    index = panel.returns.index
    ppy = int(info["periods_per_year"])
    fp = fingerprint(R, T, index, panel.returns.columns, panel.freq, ppy)
    print(f"panel {PANEL}: {R.shape[0]} x {R.shape[1]}, fingerprint {fp} "
          f"(panel.json: {info['fingerprint']}, {'same' if fp == info['fingerprint'] else 'DIFFERENT'})")
    rows = []
    for exp in exps:
        edir = results / "real" / PANEL / "experiments" / exp
        summ = json.loads((edir / "summary.json").read_text())
        wf = summ["walkforward"]
        bench = pd.read_csv(edir / "returns.csv", index_col="date", parse_dates=["date"])
        curve = pd.read_csv(edir / "curve.csv", index_col="k")
        rules_tab = pd.read_csv(edir / "rules.csv", index_col="rule")
        k_used = pd.read_csv(edir / "k_used.csv", index_col="date", parse_dates=["date"])
        specs: dict = {f"k={k}": int(k) for k in summ["k_grid"]}
        for rule in k_used.columns:
            specs[rule] = dict(zip(k_used.index, k_used[rule].astype(int)))
        t0 = time.perf_counter()
        rep = replay(R, T, index, wf, specs)
        secs = time.perf_counter() - t0
        rep.index.name = "date"
        same_dates = rep.index.equals(bench.index)
        diff = (rep[bench.columns] - bench).abs()
        sh_rep = {c: sharpe(rep[c].to_numpy(), ppy) for c in bench.columns}
        fixed = [c for c in bench.columns if c.startswith("k=")]
        oracle_rep = int(max(fixed, key=lambda c: sh_rep[c])[2:])
        exp_rows = []
        for c in bench.columns:
            ref = float(curve.loc[int(c[2:]), "metric"] if c.startswith("k=")
                        else rules_tab.loc[c, "metric"])
            exp_rows.append({"experiment": exp, "spec": c,
                             "n_months": int(rep[c].notna().sum()),
                             "max_abs_diff_returns": float(diff[c].max()),
                             "sharpe_replay": sh_rep[c], "sharpe_bench": ref,
                             "abs_diff_sharpe": abs(sh_rep[c] - ref)})
        rows += exp_rows
        print(f"{exp}: window {wf['window']}, cost {wf['cost_bps']} bps, {len(rep)} months "
              f"{rep.index[0].date()} .. {rep.index[-1].date()} (same dates as returns.csv: "
              f"{same_dates}); {len(bench.columns)} columns; max |replay - returns.csv| = "
              f"{diff.to_numpy().max():.2e}; max |Sharpe diff| = "
              f"{max(r['abs_diff_sharpe'] for r in exp_rows):.2e}; "
              f"oracle k replay {oracle_rep} vs bench {summ['oracle_k']} ({secs:.1f} s)")
    df = pd.DataFrame(rows)
    outdir.mkdir(parents=True, exist_ok=True)
    df.to_csv(outdir / "replay_jkp.csv", index=False)
    print(f"overall max |replay - returns.csv| = {df['max_abs_diff_returns'].max():.2e} over "
          f"{len(df)} columns; written {outdir / 'replay_jkp.csv'}")


if __name__ == "__main__":
    main(sys.argv)
