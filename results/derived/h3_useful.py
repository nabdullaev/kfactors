"""H3 / "useful" check: does the rule that ``report()`` recommends pick a useful k?

For every real-data experiment (pricing, risk, trading) this compares the rule that
``report()`` recommends for that panel with the textbook baselines (Kaiser, variance share) and
with the best of the nine rules. A rule is *in set* when its walk-forward median k lies in the
experiment's oracle set (the k values covering 90% of the bootstrap argmax draws); regret is
metric(oracle k) - metric(rule), in the units of the experiment's metric.

Usage: python h3_useful.py <outdir> <results_dir> [<results_dir> ...]
"""
import json
import sys
from pathlib import Path

import pandas as pd

USE = {"tangency": "pricing", "min_variance": "risk", "residual_reversion": "trading"}
BASELINES = ["kaiser", "variance_share"]

outdir = Path(sys.argv[1])
outdir.mkdir(parents=True, exist_ok=True)
rows = []
for res in map(Path, sys.argv[2:]):
    for panel in sorted(p for p in (res / "real").iterdir() if (p / "report.json").exists()):
        rec = json.load(open(panel / "report.json"))["recommended"]
        for exp in sorted((panel / "experiments").glob("*/summary.json")):
            s = json.load(open(exp))
            if s.get("status") != "ok":
                continue
            r = pd.read_csv(exp.parent / "rules.csv").set_index("rule")
            name = s.get("strategy_name", "")
            use = next((u for key, u in USE.items() if key in name), name)
            best = r.sort_values(["regret", "dist_to_oracle"]).index[0]
            row = {"results": res.name, "panel": panel.name, "experiment": s["experiment"],
                   "use": use, "metric": s["metric_name"], "oracle_k": s["oracle_k"],
                   "oracle_set": " ".join(map(str, s["oracle_set"])),
                   "recommended": rec["rule"], "rec_k_median": r.loc[rec["rule"], "k_median"],
                   "rec_in_set": bool(r.loc[rec["rule"], "in_set"]),
                   "rec_regret": r.loc[rec["rule"], "regret"],
                   "best_rule": best, "best_regret": r.loc[best, "regret"]}
            for b in BASELINES:
                row[f"{b}_k_median"] = r.loc[b, "k_median"]
                row[f"{b}_in_set"] = bool(r.loc[b, "in_set"])
                row[f"{b}_regret"] = r.loc[b, "regret"]
            rows.append(row)

df = pd.DataFrame(rows)
df.to_csv(outdir / "h3_useful.csv", index=False)
pd.set_option("display.width", 250)
print(df.round(3).to_string(index=False))

summary = []
for use, g in df.groupby("use", sort=False):
    line = {"use": use, "experiments": len(g), "recommended_in_set": int(g["rec_in_set"].sum())}
    for b in BASELINES:
        line[f"{b}_in_set"] = int(g[f"{b}_in_set"].sum())
    line["rec_beats_both_baselines_on_regret"] = int(
        (g["rec_regret"] < g[[f"{b}_regret" for b in BASELINES]].min(axis=1)).sum())
    summary.append(line)
summ = pd.DataFrame(summary)
summ.to_csv(outdir / "h3_useful_summary.csv", index=False)
print()
print(summ.to_string(index=False))
