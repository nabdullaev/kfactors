"""Crypto residual statistical-arbitrage example (Avellaneda-Lee s-score strategy on Binance).

The settings are those of the ``statarb_w90`` experiment of the ``binance_top100`` panel in
``configs/default.yaml``: top 100 coins, daily decisions, a 90-day PCA window, a 60-day
residual (OU) fit, a one-day execution lag and 10 bps per unit of turnover.

Run from any directory; outputs go to ``results/examples/`` in the repository (ignored by git,
so the committed benchmark results in ``results/`` are not touched). The first full run
downloads Binance Vision archives and can take 10-30 minutes; later runs reuse the cache.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from kfactors import RULES
from kfactors.data import load_binance
from kfactors.engine import WalkForward, WalkForwardConfig
from kfactors.evaluate import curve_from_results, k_curve
from kfactors.strategies.statarb import ResidualReversion

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "examples"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--quick",
        action="store_true",
        help="use a smaller one-year (2024) panel for a quick smoke test",
    )
    parser.add_argument(
        "--n-boot",
        type=int,
        default=1000,
        help="number of stationary-bootstrap draws (default: 1000)",
    )
    return parser.parse_args()


def save_curve(result, path: Path) -> None:
    """Save a k-curve table and its plot with a shared filename prefix."""
    result.to_frame().to_csv(path.with_suffix(".csv"), index=False)
    ax = result.plot()
    ax.figure.savefig(path.with_suffix(".png"), dpi=150, bbox_inches="tight")


def main() -> None:
    args = parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    # Same universe as binance_top100 in configs/default.yaml. The quick mode is a smoke test.
    load_kwargs = dict(
        top=100,
        start="2022-01-01",
        end="2025-12-31",
        history_start="2021-06-01",
        n_jobs=32,
    )
    if args.quick:
        load_kwargs.update(top=30, start="2024-01-01", end="2024-12-31", max_symbols=60)
    panel = load_binance(**load_kwargs)

    # Daily decisions (rebalance=1 on daily data), a 90-day PCA window, signals at the close of
    # day t first earn the return of day t + 2 (lag=1), 10 bps per unit of one-way turnover.
    config = WalkForwardConfig(
        window=90,
        rebalance=1,
        lag=1,
        cost_bps=10,
        min_assets=30,
        start="2022-01-01",
    )
    # The s-scores use the last 60 days of each window (Avellaneda and Lee's choice).
    strategy = ResidualReversion(estimation_window=60)
    engine = WalkForward(panel, strategy, config)
    grid = range(0, 16)

    # Run all backtests once (every fixed k and every rule). Re-score the same results gross
    # of costs, avoiding a second run.
    net = k_curve(
        engine,
        k_grid=grid,
        rules=sorted(RULES),
        metric="sharpe_net",
        n_boot=args.n_boot,
        n_jobs=-1,
    )
    gross = curve_from_results(
        net.results,
        k_grid=grid,
        rules=net.rules.index,
        metric="sharpe_gross",
        n_boot=args.n_boot,
    )
    save_curve(net, OUT / "crypto_statarb_net_curve")
    save_curve(gross, OUT / "crypto_statarb_gross_curve")

    fixed_turnover = pd.Series(
        {
            f"k={k}": result.summary()["mean_turnover"]
            for k, result in net.results.items()
            if isinstance(k, int)
        },
        name="mean_turnover",
    )
    fixed_turnover.to_csv(OUT / "crypto_statarb_turnover.csv")

    meta = net.meta
    print(
        f"Evaluation period: {meta['common_start']:%Y-%m-%d} .. {meta['common_end']:%Y-%m-%d} "
        f"({meta['n_common']} days)"
    )
    print("Net oracle k:", net.oracle_k)
    print("Net oracle set:", net.oracle_set)
    print("Gross oracle k:", gross.oracle_k)
    print("Gross oracle set:", gross.oracle_set)
    print("\nNet k-curve (fixed k):")
    print(net.curve[["metric", "low", "high"]].to_string())
    print("\nGross k-curve (fixed k):")
    print(gross.curve[["metric", "low", "high"]].to_string())
    print("\nNet rule comparison:")
    print(net.rules.to_string())
    print("\nMean turnover by fixed k:")
    print(fixed_turnover.to_string())
    print("\nResults saved to:", OUT)


if __name__ == "__main__":
    main()
