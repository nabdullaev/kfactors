# Crypto Statistical Arbitrage

This example is the trading test of kfactors: the Avellaneda and Lee (2010) residual
statistical-arbitrage strategy (`ResidualReversion`) on Binance spot coins, with its net Sharpe
ratio as a function of `k`. PCA first removes `k` common factors of the crypto market. The
strategy then trades only the residual movement of each coin when it is far from its estimated
equilibrium.

The settings are those of the `statarb_w90` experiment of the `binance_top100` panel in
`configs/default.yaml`, so the example reproduces that experiment of the main benchmark through
the Python API. The config also has a `statarb_w60` variant with a 60-day PCA window, which this
example does not run.

## 1. Loading the Data

Load the Binance panel:

```python
from kfactors.data import load_binance

panel = load_binance(
    top=100,
    start="2022-01-01",
    end="2025-12-31",
    history_start="2021-06-01",
    n_jobs=32,
)
```

Returns are daily UTC close-to-close returns (365 periods per year). The universe is point in
time: on each day it holds the 100 coins with the highest trailing 30-day median quote volume,
using only data up to that day. Stablecoins, leveraged tokens and wrapped or staked duplicates
are excluded. The rows from `history_start` to `start` only provide estimation history; no coin
is tradable there.

## 2. Configuring the Backtest

```python
from kfactors.engine import WalkForwardConfig

config = WalkForwardConfig(
    window=90,
    rebalance=1,
    lag=1,
    cost_bps=10,
    min_assets=30,
    start="2022-01-01",
)
```

* `rebalance=1` on daily data means a new decision **every day** (daily rebalancing).
* `window=90`: the PCA factor model is fitted on the last 90 days (correlation matrix, the
  default `standardize=True`).
* `lag=1`: a one-day execution lag. Weights decided at the close of day `t` first earn the
  return of day `t + 2`. This is the conservative choice for a market that trades around the
  clock.
* `cost_bps=10`: 10 basis points per unit of one-way turnover (`sum |w_t - w_prev|`), charged
  on the first holding day of each decision.
* `min_assets=30`: on days with fewer than 30 eligible coins the book is flat.
* The selection rules may choose up to `kmax = 20` factors (the default).

## 3. Running Residual Statistical Arbitrage

```python
from kfactors.engine import WalkForward
from kfactors.strategies.statarb import ResidualReversion

strategy = ResidualReversion(estimation_window=60)
backtest = WalkForward(panel, strategy, config)
```

On every decision day `ResidualReversion` does the following:

1. Regress each coin's returns over the last 60 days of the window on the returns of the `k`
   PCA eigenportfolios (with an intercept).
2. Model the cumulative residual of each coin as a mean-reverting (Ornstein-Uhlenbeck) process,
   fitted as an AR(1), and compute its s-score: how far it is from its equilibrium, in
   equilibrium standard deviations (the modified s-score of Avellaneda and Lee, with the
   equilibrium means centred across coins).
3. Trade only coins whose mean-reversion time is below 30 days (half the 60-day fit).
4. Open a long position when the s-score falls below -1.25 and a short one when it rises above
   +1.25. Close a long when the s-score rises above -0.50 and a short when it falls below
   +0.75.
5. Hedge every position with the eigenportfolios, so the book has zero estimated exposure to
   each of the `k` factors over the 60-day regression window, and scale it to a gross exposure
   of 1.

With `k = 0` there is nothing to remove or hedge: the strategy trades each coin's own
cumulative return, common market moves included.

## 4. Evaluating the Results

```python
from kfactors import RULES
from kfactors.evaluate import k_curve

result = k_curve(
    backtest,
    k_grid=range(0, 16),
    rules=sorted(RULES),
    metric="sharpe_net",
    n_boot=1000,
    n_jobs=-1,
)

result.plot()
```

`rules=sorted(RULES)` evaluates all nine registered rules, as the benchmark does. `n_jobs=-1`
runs the backtests in parallel; the results are the same as with `n_jobs=1`.

The complete example also scores the same backtests gross of costs
(`curve_from_results(..., metric="sharpe_gross")`), which shows the drag from turnover and
transaction costs, and saves the mean daily turnover for each fixed `k`.

## 5. Running the Complete Example

From the repository root:

```bash
python examples/02_crypto_statarb.py
```

The first run downloads Binance Vision daily archives (about 19,000 small monthly files) and
can take 10-30 minutes. Data are cached outside the repository, so later runs only take a few
minutes. For a small smoke test first, use:

```bash
python examples/02_crypto_statarb.py --quick --n-boot 100
```

The quick mode uses a smaller universe (the top 30 among the first 60 symbols in alphabetical
order) and only 2024; its numbers are not the ones below.

The script writes the following regenerated outputs to `results/examples/`. That directory is
ignored by git and is separate from the committed benchmark results in `results/`.

| File | Description |
|---|---|
| `crypto_statarb_net_curve.csv` / `.png` | Net-of-cost Sharpe k-curve with bootstrap intervals |
| `crypto_statarb_gross_curve.csv` / `.png` | Gross Sharpe k-curve using the same backtests |
| `crypto_statarb_turnover.csv` | Mean daily turnover for each fixed k |

## 6. Results

The evaluation period runs from 2022-01-03 to 2025-12-31 (1459 days).

![Net Sharpe ratio versus k for the Binance residual stat-arb, with bootstrap bands, the oracle set and the rule choices](img/crypto_statarb_net_curve.png)

The best fixed k in hindsight is **k = 0**, with a net Sharpe ratio of 0.046 (90% bootstrap
interval [-0.753, 0.877]). The oracle set is **{0}**. Every k from 1 to 15 has a negative net
Sharpe ratio, from -1.213 at k = 1 to -2.516 at k = 15, and all their 90% intervals lie below
zero.

| Rule | Median k | In oracle set | Net Sharpe | Regret vs oracle |
|---|---:|:---:|---:|---:|
| Oracle (best fixed k) | 0 | yes | 0.046 | 0 |
| MP | 1 | no | -1.007 | 1.053 |
| Parallel analysis | 1 | no | -1.066 | 1.112 |
| Bai–Ng | 1 | no | -1.087 | 1.133 |
| Onatski | 1 | no | -1.109 | 1.155 |
| Ahn–Horenstein | 1 | no | -1.213 | 1.259 |
| Variance share | 20 | no | -1.560 | 1.607 |
| MP market | 6 | no | -1.757 | 1.803 |
| Gavish–Donoho | 7 | no | -1.783 | 1.829 |
| Kaiser | 14 | no | -2.044 | 2.091 |

Variance share chooses more factors than the k grid holds, because the rules are capped by
`kmax = 20`, not by the grid.

Gross of costs the oracle is also k = 0 (Sharpe 0.259, interval [-0.513, 1.076]), and the gross
oracle set is {0, 12}. Mean daily turnover rises with k, from 0.302 at k = 0 and 0.295 at k = 1
to 0.471 at k = 15, so the gap between gross and net Sharpe grows with k: 0.259 against 0.046
at k = 0, and -1.038 against -2.516 at k = 15.

## 7. Interpretation

The key question is whether a statistical rule such as Onatski or Bai–Ng chooses a median `k`
inside the oracle confidence set. Here none does. The five rules that choose one factor lose
the least among the rules, but every rule's choice has a clearly negative net Sharpe ratio. The
oracle is only a hindsight benchmark: it identifies the best realised `k` in this experiment
and cannot be known in advance.

On a synthetic panel with one market factor (used in the package tests), `k = 1` earns a much
higher Sharpe ratio than `k = 0`, because at `k = 0` the residuals still contain the market
moves. These real data do not show that contrast. The best point is `k = 0`, but its Sharpe
ratio is not distinguishable from zero. Removing one or more factors makes the net Sharpe ratio
clearly negative; before costs the point estimates are negative too, although most gross
intervals include zero. With these settings (90-day PCA window, 60-day fit, one-day lag,
10 bps) the residual reversion strategy shows no positive edge on this panel for any `k`.
Cryptocurrency returns have high volatility and changing correlations, so conclusions should
rest on the full curve and its bootstrap bands rather than on one visually best point.

## References

* M. Avellaneda, J.-H. Lee (2010), "Statistical arbitrage in the US equities market",
  *Quantitative Finance* 10(7), 761-782. The s-score residual strategy, adapted here to the
  Binance panel.
* Binance Vision public data ([data.binance.vision](https://data.binance.vision)), daily spot
  klines, the source of the crypto panel.
* J. Bai, S. Ng (2002), "Determining the number of factors in approximate factor models",
  *Econometrica* 70(1), 191-221.
* A. Onatski (2010), "Determining the number of factors from empirical distribution of
  eigenvalues", *Review of Economics and Statistics* 92(4), 1004-1016.
