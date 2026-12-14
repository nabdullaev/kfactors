# Ken French Robustness Experiments

This example repeats the k-curve analysis on classic, long, public data from the Ken French
Data Library. It compares the factor-selection rules with the best `k` in hindsight (the
oracle) for the Tangency PCA strategy, the factor-zoo SDF of Kozak, Nagel and Santosh (2020),
on the daily 100 size and book-to-market portfolios, with two values of the strategy's ridge
penalty `gamma`.

## Experimental setup

The data are the **100 Size-BM portfolios (daily, value-weighted)** from
`configs/french_robustness.yaml`: data from 1963-07, decisions from 1970, a 252-day estimation
window, rebalancing every 21 trading days and at least 50 assets. The runs use no transaction costs, no execution lag and PCA on the correlation matrix of each
window. The candidate number of factors runs from 0 to 20 (`k_grid: "0..20"`), and the rules
may also choose at most 20 factors (`kmax: 20`). With `k = 0` the strategy holds no position,
so that point has no Sharpe ratio.

The experiment compares nine factor-selection rules:

- Variance Share
- Kaiser
- Bai–Ng
- Ahn–Horenstein
- Onatski
- Parallel Analysis
- Marchenko–Pastur (MP)
- Market-adjusted MP
- Gavish–Donoho

The Tangency PCA strategy is evaluated with two settings of its ridge
penalty, `gamma = 0.0` and `gamma = 0.1`. `gamma` is added to the covariance matrix of the `k`
factor portfolios before the tangency weights are computed (in correlation units here).

The benchmark uses 200 bootstrap replications, a 90% oracle set (`alpha = 0.10`) and random
seed 42.

## Running the example

Run the example from the repository root:

```bash
python examples/03_french_robustness.py
```

The script first runs the benchmark itself, from Python:

```python
from kfactors.bench.__main__ import main

main(["real", "--config", "configs/french_robustness.yaml", "--out", "results/examples/french"])
```

This is the same as the command line

```bash
python -m kfactors.bench real --config configs/french_robustness.yaml --out results/examples/french
```

So the example works on a clean clone: the first run downloads the French daily file into the
data cache (the main benchmark uses the same file). It then reads the files the benchmark wrote and builds a summary table and a
heatmap. Re-runs reuse the benchmark cache in `results/examples/french/cache/` and are fast.

All outputs go to `results/examples/french/`. That directory is ignored by git and is separate
from the committed benchmark results in `results/`, so the example does not overwrite them.

- `results/examples/french/french_robustness_summary.csv`: one row per rule and design
- `results/examples/french/french_robustness_heatmap.png`: median k by rule and design
- `results/examples/french/real/<panel>/experiments/<experiment>/`: the k-curve of each
  configuration (`kcurve.png`, `curve.csv`, `rules.csv`, `summary.json`, ...)

## Results

The first table lists the oracle of each configuration: the number of out-of-sample
observations, the best fixed k, its net Sharpe ratio and the 90% oracle set (a set of k values,
not an interval).

| Dataset | Gamma | Observations | Oracle k | Sharpe at oracle | Oracle set |
|---|---:|---:|---:|---:|---|
| 100 Size-BM, daily | 0.0 | 14,307 | 20 | 1.378 | {17, 20} |
| 100 Size-BM, daily | 0.1 | 14,307 | 20 | 1.348 | {17, 20} |

![Net Sharpe ratio versus k for the daily 100 Size-BM portfolios with gamma = 0, with bootstrap bands, the oracle set and the rule choices](img/french_100_daily_gamma0_kcurve.png)

The figure shows the daily k-curve with `gamma = 0`. The next tables compare each rule's median
k with the oracle. The median k of a rule is the same for both values of `gamma` (see the
interpretation below); the regret is the Sharpe ratio at the oracle k minus the Sharpe ratio of
the rule.

**100 Size-BM, daily** (oracle k = 20, oracle set {17, 20} for both values of `gamma`):

| Rule | Median k | In oracle set | Regret, gamma = 0.0 | Regret, gamma = 0.1 |
|---|---:|:---:|---:|---:|
| Variance Share | 20 | yes | 0.582 | 0.539 |
| Kaiser | 5 | no | 0.554 | 0.528 |
| Bai–Ng | 3 | no | 0.595 | 0.567 |
| Ahn–Horenstein | 1 | no | 0.964 | 0.935 |
| Onatski | 3 | no | 0.725 | 0.696 |
| Parallel Analysis | 2 | no | 0.979 | 0.946 |
| MP | 2 | no | 0.938 | 0.906 |
| MP Market | 6 | no | 0.191 | 0.176 |
| Gavish–Donoho | 7 | no | 0.140 | 0.135 |

The heatmap in `french_robustness_heatmap.png` shows the median k of every rule in both
configurations.

## Interpretation

**The rules' k does not depend on `gamma`, by construction.** A rule chooses k from the
returns of the estimation window only; `gamma` enters only the portfolio weights computed after
k is chosen. The identical median k for `gamma = 0.0` and `gamma = 0.1` is therefore not a
robustness finding. What `gamma` can change is the k-curve, and with it the oracle and the
regrets. On the daily panel it changes the Sharpe ratios a little (1.378 against 1.348 at the
oracle) and the regrets, but leaves the oracle k and the oracle set unchanged, so the same rule
lands in the oracle set for both values.

**The daily oracle sits at the edge of the k grid.** The daily oracle k is 20, the largest k in
the grid (`0..20`) and the cap of the rules (`kmax: 20`). The daily curve is still rising at
k = 20, so the best k may lie above 20; a wider grid would be needed to locate it. Variance Share
lands in the oracle set only because its median k is 20, the cap. Its k changes over time, and
its regret (0.582 with `gamma = 0`) is close to that of Kaiser and Bai–Ng, which are outside the
set. Gavish–Donoho and MP Market have the smallest regrets on the daily data (0.140 and 0.191
with `gamma = 0`) although their median k (7 and 6) is outside the oracle set.

The oracle set is the smallest set of k values that together are the best k in at least 90% of
the bootstrap draws. With `gamma = 0`, k = 20 is the best k in 89% of the draws and k = 17 in 4%,
so the set is {17, 20}; k = 18 and k = 19 are outside it although their Sharpe ratios (1.327 and
1.332) lie between those of k = 17 (1.325) and k = 20. Being outside the set therefore does not
mean a poor Sharpe ratio: a rule whose k lies outside the set can still come close to the best,
as Gavish–Donoho and MP Market show here.

## Notes

French files are in percent; the loader converts them to decimal returns.

The `100_size_bm` dataset has whole formation years missing for some portfolios; for example,
in the sample used here (from 1963-07), ME10-BM8 has no returns in the formation years
1975-07..1976-06 and 1999-07..2000-06. The engine therefore drops incomplete assets window by
window, so the number of assets varies over time. That is expected, not a bug.

The benchmark uses 252 periods per year to annualize the daily performance metrics.

## References

* E. F. Fama, K. R. French (1993), "Common risk factors in the returns on stocks and bonds",
  *Journal of Financial Economics* 33(1), 3-56. The size and book-to-market portfolios.
* Kenneth R. French Data Library,
  [mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html).
  The source of the data.
* S. Kozak, S. Nagel, S. Santosh (2020), "Shrinking the cross-section", *Journal of Financial
  Economics* 135(2). The tangency SDF of the leading PCs and its L2 (ridge) penalty.
