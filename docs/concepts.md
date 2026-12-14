# Core concepts

## Factor models

A factor model describes the returns of many assets with a small number of common factors:

$$
R_{it} = \alpha_i + \beta_i^\top f_t + \varepsilon_{it}
$$

where:

- $R_{it}$ is the return of asset $i$ at time $t$;
- $\alpha_i$ is the asset-specific intercept;
- $\beta_i$ is the vector of the asset's factor loadings;
- $f_t$ is the vector of the $k$ common factors at time $t$;
- $\varepsilon_{it}$ is the idiosyncratic component.

The covariance matrix of the returns then splits into a low-rank common part and an
idiosyncratic part, $\Sigma = B \operatorname{Cov}(f) B^\top + D$, where $B$ stacks the loadings
$\beta_i^\top$ of all assets and $D$ is the covariance matrix of the idiosyncratic components.
kfactors uses statistical factors: both $f_t$ and $\beta_i$ are estimated from the returns by
principal component analysis, so the key modelling choice is the number of factors $k$.

## Principal component analysis

A return panel is an $n \times p$ matrix: $n$ periods (rows) and $p$ assets (columns). kfactors
centres every column and, by default, standardises it, so PCA runs on the correlation matrix
(`standardize=False` uses the covariance matrix). The eigenvalues
$\lambda_1 \ge \lambda_2 \ge \dots$ of $S = Z^\top Z / n$, where $Z$ is the pre-processed panel,
measure the variance explained by each principal component. The first $k$ components are the
factors, and their eigenvectors give the loadings.

Centring removes one degree of freedom, so only $m = \min(n - 1, p)$ eigenvalues are
non-trivial. When $p \ge n$, as is common with many assets and short windows, the sample
covariance matrix is singular. This is the regime kfactors targets.

## Number of factors

With too few factors, common variation stays in the residuals: a risk model misses part of the
covariance, and a residual strategy trades common factor moves that do not mean-revert. With
too many factors, components that are mostly estimation noise are treated as structure, and a
residual strategy loses the idiosyncratic moves it wants to trade.

## Selection rules

A selection rule chooses $k$ from the data alone. kfactors offers nine rules behind one
function, `select_k(X, method)`. They fall into four families:

- **Simple baselines**: `variance_share` (share of total variance) and `kaiser` (eigenvalues
  above their mean).
- **Random matrix theory**: `mp`, `mp_market` and `gavish_donoho` count the eigenvalues (or
  singular values) above a threshold derived from the spectrum of pure noise.
- **Econometric estimators**: `bai_ng` (information criteria), `ahn_horenstein` (eigenvalue
  ratios) and `onatski` (eigenvalue differences).
- **Permutation**: `parallel` compares the eigenvalues with those of resampled data without
  cross-sectional dependence.

Different rules often give different $k$ on the same panel. [Choosing a rule](rules.md) explains
the differences and how the rules perform in simulations.

## Walk-forward evaluation

The walk-forward engine (`kfactors.engine.WalkForward`) measures what a choice of $k$ costs a
strategy out of sample. It uses a rolling window of fixed length (`window` rows). At every
decision row $t$, taken every `rebalance` rows:

1. The universe is the set of assets tradable at $t$ with no missing return in the window.
2. A factor model with $k$ factors is fitted on rows $t - \text{window} + 1, \dots, t$. Here $k$
   is fixed, or chosen by a selection rule inside the window.
3. The strategy turns the window and the model into portfolio weights.
4. The weights earn the returns of the following `rebalance` rows (after an optional execution
   `lag`). Trading costs are linear in turnover (`cost_bps`).

The strategy never sees rows after $t$, so there is no look-ahead bias inside the engine. A test
corrupts every row after $t$ and checks that the weights at $t$ do not change. Choosing the asset
universe or $k$ outside the engine with full-sample statistics would still leak future
information.

## The k-curve and the oracle

`kfactors.evaluate.k_curve` runs the walk-forward backtest for every $k$ in a grid and for each
selection rule. It reports:

- **The k-curve**: an out-of-sample metric for every fixed $k$, with bootstrap percentile
  intervals (90% by default). The metrics are `sharpe_net` and `sharpe_gross` (annualised Sharpe
  ratio after and before costs) and `neg_vol` (minus the annualised volatility, for risk
  strategies). Higher is always better.
- **The oracle $k$**: the $k$ with the best metric in hindsight.
- **The oracle set**: the smallest set of $k$ that contains the best $k$ in at least 90% of the
  bootstrap draws (with the default `alpha=0.10`). It shows how uncertain the best $k$ is.
- **For every rule**: the median $k$ it chose across the windows, whether that $k$ is in the
  oracle set, and its regret, the metric lost against the oracle $k$.

The oracle uses the whole evaluation period, so it is a benchmark and not a rule you could use in
real time.

## Portfolio strategies

Each strategy measures a different cost of $k$:

| Strategy | What it does | Cost measured | Metric |
|---|---|---|---|
| `TangencyPCA` (`kfactors.strategies.sdf`) | Tangency (maximum-Sharpe) portfolio of the first $k$ principal component portfolios, following Kozak, Nagel and Santosh (2020) | pricing | `sharpe_net` |
| `MinVariance` (`kfactors.strategies.minvar`) | Global minimum-variance portfolio on the $k$-factor covariance matrix | risk | `neg_vol` |
| `ResidualReversion` (`kfactors.strategies.statarb`) | Avellaneda and Lee (2010) mean-reversion trading on the PCA residuals, hedged with the factor portfolios | trading | `sharpe_net` |

To add a strategy, subclass `kfactors.strategy.Strategy` and implement
`weights(window, model, context)`; see the [API reference](api/strategy.md).

## References

- S. Kozak, S. Nagel, S. Santosh (2020). Shrinking the cross-section. *Journal of Financial
  Economics* 135(2), 271-292.
- M. Avellaneda, J.-H. Lee (2010). Statistical arbitrage in the US equities market.
  *Quantitative Finance* 10(7), 761-782.

The papers behind the selection rules are listed in [Choosing a rule](rules.md#references).
