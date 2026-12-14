"""Ken French robustness example: run the benchmark, then summarise it and plot a heatmap.

The script first runs ``python -m kfactors.bench real`` on ``configs/french_robustness.yaml``
(the same as the command line in the docs page), writing to ``results/examples/french/`` in
the repository (ignored by git, so the committed benchmark results in ``results/`` are not
touched). Re-runs reuse the benchmark cache in ``results/examples/french/cache/``. It then reads
the files the benchmark wrote and builds a summary table and a heatmap.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from kfactors.bench.__main__ import main as bench_main
from kfactors.plots import plot_heatmap

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "french_robustness.yaml"
OUT = ROOT / "results" / "examples" / "french"

# (panel, experiment, gamma) as in configs/french_robustness.yaml
EXPERIMENTS = [
    ("french_100_daily", "tangency_gamma_0", 0.0),
    ("french_100_daily", "tangency_gamma_01", 0.1),
]


def run_benchmark() -> None:
    """Run the real-data benchmark for the French config into OUT."""
    status = bench_main(["real", "--config", str(CONFIG), "--out", str(OUT)])
    if status != 0:
        raise SystemExit(f"benchmark failed with exit status {status}; see {OUT / 'bench.log'}")


def collect_results() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-design summary (oracle) and per-rule results of both experiments."""
    designs, records = [], []

    for panel, experiment, gamma in EXPERIMENTS:
        folder = OUT / "real" / panel / "experiments" / experiment

        with (folder / "summary.json").open(encoding="utf-8") as file:
            summary = json.load(file)

        curve = pd.read_csv(folder / "curve.csv", index_col="k")
        rules = pd.read_csv(folder / "rules.csv")
        design = f"{panel} / gamma={gamma}"
        oracle_k = summary["oracle_k"]
        k_lo, k_hi = min(summary["k_grid"]), max(summary["k_grid"])

        designs.append(
            {
                "design": design,
                "n_obs": summary["n_common"],
                "k_grid": f"{k_lo}..{k_hi}",
                "oracle_k": oracle_k,
                "oracle_at_grid_edge": oracle_k in (k_lo, k_hi),
                "oracle_metric": curve.loc[oracle_k, "metric"],
                "oracle_set": summary["oracle_set"],
            }
        )

        for _, row in rules.iterrows():
            records.append(
                {
                    "panel": panel,
                    "experiment": experiment,
                    "design": design,
                    "gamma": gamma,
                    "rule": row["rule"],
                    "k_median": row["k_median"],
                    "k_mean": row["k_mean"],
                    "metric": row["metric"],
                    "in_set": row["in_set"],
                    "regret": row["regret"],
                    "oracle_k": oracle_k,
                    "oracle_set": summary["oracle_set"],
                }
            )

    return pd.DataFrame(designs), pd.DataFrame(records)


def main_example() -> None:
    """Run the benchmark, then write the summary table and the heatmap."""
    OUT.mkdir(parents=True, exist_ok=True)
    run_benchmark()
    designs, results = collect_results()

    results.to_csv(
        OUT / "french_robustness_summary.csv",
        index=False,
    )

    heatmap_data = results[["rule", "design", "k_median"]].rename(columns={"k_median": "value"})

    fig, ax = plt.subplots(figsize=(12, 6))
    plot_heatmap(
        heatmap_data,
        ax=ax,
        value="value",
        title="Median number of factors by rule and design",
        fmt=".1f",
    )
    fig.tight_layout()
    fig.savefig(OUT / "french_robustness_heatmap.png", dpi=200)
    plt.close(fig)

    rule_k = results.pivot(index="rule", columns="design", values="k_median")
    in_set = results.pivot(index="rule", columns="design", values="in_set")
    regret = results.pivot(index="rule", columns="design", values="regret")

    print("\nOracle by design:")
    print(designs.to_string(index=False))
    print("\nMedian k by rule and design:")
    print(rule_k.to_string())
    print("\nMedian k in the oracle set:")
    print(in_set.to_string())
    print("\nRegret (Sharpe at the oracle k minus Sharpe of the rule):")
    print(regret.round(3).to_string())
    print(f"\nSummary saved to: {OUT / 'french_robustness_summary.csv'}")
    print(f"Heatmap saved to: {OUT / 'french_robustness_heatmap.png'}")
    print(f"k-curves saved to: {OUT / 'real'}/<panel>/experiments/<experiment>/kcurve.png")


if __name__ == "__main__":
    main_example()
