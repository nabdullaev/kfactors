"""Trading design check: residual stat-arb on Binance across PCA window and trade delay.

Reads the six experiments of configs/statarb_sensitivity.yaml (PCA window 60 / 90 / 252 days x
lag 0 / 1; all start on the same date) and tabulates, per design, the oracle k and set, the gross
and net (10 bps) annualised Sharpe ratio for a few fixed k, the best k >= 1, the daily turnover
and the gross-Sharpe change from trading at the signal close (lag 0) instead of the next day.

Usage: python trading_design_check.py <statarb_sensitivity results dir> <outdir>
Writes trading_design_check.csv (one row per design) and trading_design_check_lag.csv.
"""
import json
import sys
from pathlib import Path

import pandas as pd

KS = [0, 1, 2, 3, 5, 10, 15]

res = Path(sys.argv[1]) / "real" / "binance_top100" / "experiments"
outdir = Path(sys.argv[2])
outdir.mkdir(parents=True, exist_ok=True)
rows, gross_by = [], {}
for window in (60, 90, 252):
    for lag in (1, 0):
        exp = res / f"statarb_w{window}_lag{lag}"
        s = json.load(open(exp / "summary.json"))
        ss = pd.read_csv(exp / "specs_summary.csv").set_index("spec")
        fixed = ss[ss.index.str.startswith("k=")]
        ge1 = fixed.drop(index="k=0")
        row = {"design": f"w{window}_lag{lag}", "window": window, "lag": lag,
               "first_day": s["common_start"][:10], "last_day": s["common_end"][:10],
               "n_days": s["n_common"], "oracle_k": s["oracle_k"],
               "oracle_set": " ".join(map(str, s["oracle_set"]))}
        for k in KS:
            row[f"gross_k{k}"] = ss.loc[f"k={k}", "sharpe_gross"]
            row[f"net_k{k}"] = ss.loc[f"k={k}", "sharpe_net"]
        row["best_net_k_ge1"] = ge1["sharpe_net"].idxmax()
        row["best_net_ge1"] = ge1["sharpe_net"].max()
        row["best_gross_k_ge1"] = ge1["sharpe_gross"].idxmax()
        row["best_gross_ge1"] = ge1["sharpe_gross"].max()
        row["n_k_ge1_gross_positive"] = int((ge1["sharpe_gross"] > 0).sum())
        row["turnover_k0"] = ss.loc["k=0", "mean_turnover"]
        row["turnover_min_k_ge1"] = ge1["mean_turnover"].min()
        row["turnover_max_k_ge1"] = ge1["mean_turnover"].max()
        row["ann_vol_k0"] = ss.loc["k=0", "ann_vol"]
        rows.append(row)
        gross_by[(window, lag)] = ge1["sharpe_gross"]

df = pd.DataFrame(rows)
df.to_csv(outdir / "trading_design_check.csv", index=False)
lag_rows = []
for window in (60, 90, 252):
    d = gross_by[(window, 0)] - gross_by[(window, 1)]
    lag_rows.append({"window": window, "mean_gross_gain_lag0_k1_15": d.mean(),
                     "min_gain": d.min(), "max_gain": d.max(),
                     "n_k_with_gain": int((d > 0).sum()), "n_k": int(d.size)})
lag = pd.DataFrame(lag_rows)
lag.to_csv(outdir / "trading_design_check_lag.csv", index=False)
pd.set_option("display.width", 250)
print(df.round(3).T.to_string())
print()
print(lag.round(3).to_string(index=False))
