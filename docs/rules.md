# Choosing the number of factors

kfactors has nine rules for choosing the number of factors k. They make different assumptions
about the noise, so they often disagree on the same panel. This page describes the rules,
summarises how they perform in the simulation benchmark and gives the papers behind them.

## Available rules

### Simple baselines

These two rules are included because practitioners use them. Neither comes with a consistency
guarantee for the number of factors.

- **`variance_share`**: the smallest k whose components explain a share of the total variance
  (`share=0.9` by default).
- **`kaiser`**: the number of eigenvalues above their mean, i.e. "eigenvalue greater than one"
  on a correlation matrix.

### Econometric estimators

- **`bai_ng`**: minimises one of the Bai-Ng information criteria (`criterion="IC_p2"` by
  default; `IC_p1..3` and `PC_p1..3` are available).
- **`ahn_horenstein`**: maximises the ratio of adjacent eigenvalues (`stat="ER"`, default) or
  the growth ratio of the residual variance (`stat="GR"`).
- **`onatski`**: the edge-distribution estimator, a test on the differences between adjacent
  eigenvalues with a calibrated threshold. It is the default method of `select_k`.

### Random matrix theory

- **`mp`**: counts the eigenvalues above the Marchenko-Pastur upper edge of the noise spectrum.
  `noise="mean"` (default) uses the average variance as the noise level. `noise="median"`
  (opt-in) matches the median eigenvalue instead; it over-counts badly on return-like panels.
- **`mp_market`**: the same edge, with the market (first) eigenvalue removed from the noise
  variance. With `market="auto"` (default) it is removed only if it is above the plain edge.
- **`gavish_donoho`**: the optimal hard threshold for singular values when the noise level is
  unknown.

### Permutation

- **`parallel`**: Horn's parallel analysis. It counts the leading eigenvalues that exceed the
  95th percentile of the same-rank eigenvalues of null panels, in which every column is
  resampled independently (no cross-sectional dependence). The null is a column-wise permutation
  (`null="iid"`, default), an independent circular shift of each column (`null="circular"`,
  keeps each series' autocorrelation) or a moving-block bootstrap (`null="block"`).
  `devolatilize=True` first divides every row by its cross-sectional root mean square, to remove
  volatility clustering shared by all series. This is the only stochastic rule; fix
  `random_state` to make it reproducible.

## Using `select_k`

All rules run through one function:

```python
from kfactors import select_k
from kfactors.sim import SimSpec, simulate

X = simulate(SimSpec(n=250, p=400, k=4, noise="t", df=3.0), random_state=0).X

res = select_k(X, method="onatski", kmax=20, standardize=True)
print(res.k)  # 4
```

- `X` is an `n x p` array or DataFrame without missing values (rows = time, columns = assets).
- `method` is the rule name. Rule options are passed as keywords, for example
  `select_k(X, "parallel", null="circular", random_state=0)`.
- `kmax` is the largest k considered. It is clipped to what the panel supports, and every rule
  returns `0 <= k <= res.info["kmax_effective"]`.
- `standardize=True` (default) uses the correlation matrix; `False` uses the covariance matrix.

The result is a `KResult` with the chosen `k`, the eigenvalues, the rule's criterion path, its
threshold and diagnostics in `info`.

To run every rule on your panel, see how stable each rule's k is under a bootstrap and get a
recommendation, use `kfactors.report.report(X)` (see the [Quick start](quickstart.md)). The
recommendation comes from a small decision table on panel diagnostics such as serial
correlation and the size of the first eigenvalue. The table is hand-written from the literature
and small simulation checks; it is not calibrated on the full benchmark.

## How the rules perform in simulations

The benchmark (`python -m kfactors.bench sim`) applies every rule to simulated panels with a
known number of factors: 111 designs x 20 replications = 2220 panels, `kmax = 10`. The designs
cover pervasive and spiked factors, a market factor, weak factors, null panels (k = 0), and
Gaussian, Student-t, AR(1), GARCH and heteroskedastic noise. The full results are in
[`results/leaderboard.md`](https://github.com/nabdullaev/kfactors/blob/main/results/leaderboard.md).

Selected configurations (default options unless shown), ranked by mean absolute error:

| Rule | Exact k (%) | Mean absolute error | Mean error (bias) |
|---|---|---|---|
| `onatski` | 55.3 | 0.776 | -0.743 |
| `parallel(null=circular)` | 56.8 | 0.801 | -0.073 |
| `parallel(devolatilize=true, null=circular)` | 59.2 | 0.833 | +0.034 |
| `mp_market` | 59.6 | 1.046 | +0.601 |
| `parallel` | 56.0 | 1.101 | +0.489 |
| `mp` | 43.8 | 1.125 | +0.088 |
| `gavish_donoho` | 42.2 | 1.670 | +0.572 |
| `bai_ng` | 36.4 | 1.903 | -0.606 |
| `ahn_horenstein` | 32.0 | 2.110 | -2.104 |
| `kaiser` | 0.0 | 6.156 | +6.156 |
| `variance_share` | 0.0 | 6.324 | +6.324 |

What the benchmark shows:

- No rule is best everywhere. The best rule finds the exact k in fewer than 60% of the panels.
- `onatski` has the lowest mean absolute error, but it tends to under-count. It finds only 28.2%
  of the spiked designs and 16.2% of the weak-factor designs exactly.
- `mp_market` finds the exact k most often (59.6%), and most often on market-factor designs
  (85.0%), but it over-counts on average. Outside the grid it also over-counts when market betas
  or idiosyncratic volatilities are dispersed (one market factor at 250 x 300 gave 3 to 6), which
  is why `report()` does not recommend it.
- `parallel` with the circular-shift null is almost unbiased and close to `onatski` in mean
  absolute error. Use `null="circular"` for serially dependent returns and add
  `devolatilize=True` when all series share volatility clustering. With `p > 2n` columns share
  shifts and the rule warns.
- `bai_ng` and `ahn_horenstein` are always right on null panels and find 63.2% and 53.1% of the
  pervasive designs exactly, but under 1% of the spiked designs and none of the weak-factor
  designs.
- `gavish_donoho` over-counts badly when the noise is autocorrelated (mean error +4.35 with
  AR(1) coefficient 0.5 and +6.0 with 0.9) and under-counts by less than one factor on
  average with the other noise types. It finds only 11.4% of the spiked designs exactly.
- With strongly autocorrelated noise (AR(1) with coefficient 0.9) no rule finds the exact k in
  more than 11.2% of the panels.
- `kaiser` and `variance_share` never found the exact k and over-count by about 6 factors on
  average. Use them only as reference points.

## Which rule when

| Situation | Rules to consider |
|---|---|
| A single default | `onatski`, keeping in mind that it can miss weak factors |
| Dominant market factor | `onatski`; `mp_market` only when betas and idiosyncratic volatilities are similar across assets |
| Serially dependent returns or shared volatility clustering | `parallel` with `null="circular"` and `devolatilize=True` |
| Unsure which assumptions hold | `report(X)`, and compare several rules |
| Reference points only | `variance_share`, `kaiser` |

A rule estimates how many factors are statistically detectable. That is not always the k a
strategy needs. In the [Quick start](quickstart.md), the tangency portfolio of the JKP factors
works best with 18 principal components, while `onatski` picks 2. Use `kfactors.evaluate.k_curve`
to measure what each choice of k costs for your strategy.

## References

- J. Bai, S. Ng (2002). Determining the number of factors in approximate factor models.
  *Econometrica* 70(1), 191-221. (`bai_ng`)
- S. C. Ahn, A. R. Horenstein (2013). Eigenvalue ratio test for the number of factors.
  *Econometrica* 81(3), 1203-1227. (`ahn_horenstein`)
- A. Onatski (2010). Determining the number of factors from empirical distribution of
  eigenvalues. *Review of Economics and Statistics* 92(4), 1004-1016. (`onatski`)
- V. A. Marchenko, L. A. Pastur (1967). Distribution of eigenvalues for some sets of random
  matrices. *Mathematics of the USSR-Sbornik* 1(4), 457-483. (`mp`)
- L. Laloux, P. Cizeau, J.-P. Bouchaud, M. Potters (1999). Noise dressing of financial
  correlation matrices. *Physical Review Letters* 83(7), 1467-1470. (`mp_market`)
- M. Gavish, D. L. Donoho (2014). The optimal hard threshold for singular values is
  $4/\sqrt{3}$. *IEEE Transactions on Information Theory* 60(8), 5040-5053. (`gavish_donoho`)
- J. L. Horn (1965). A rationale and test for the number of factors in factor analysis.
  *Psychometrika* 30(2), 179-185. (`parallel`)
- A. Buja, N. Eyuboglu (1992). Remarks on parallel analysis. *Multivariate Behavioral Research*
  27(4), 509-540. (`parallel`, permutation null)
- H. R. Künsch (1989). The jackknife and the bootstrap for general stationary observations.
  *Annals of Statistics* 17(3), 1217-1241. (`parallel`, block null)
- H. F. Kaiser (1960). The application of electronic computers to factor analysis.
  *Educational and Psychological Measurement* 20(1), 141-151. (`kaiser`)
- I. T. Jolliffe (2002). *Principal Component Analysis*, 2nd ed., Springer, Sec. 6.1.1.
  (`variance_share`)

See the [API reference](api/rules.md) for every function and its parameters.
