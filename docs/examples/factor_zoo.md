# Factor Zoo: Portfolio Performance and Factor Selection

This example asks how many principal components (PCs) of the 153 JKP anomaly factors a
mean-variance investor needs. The strategy is the tangency portfolio of the first `k` PC
portfolios, the factor-zoo SDF of Kozak, Nagel and Santosh (2020). For every `k` it measures
the out-of-sample Sharpe ratio, finds the best `k` in hindsight (the oracle), and checks which
factor-selection rules land close to it.

The experiment uses a walk-forward evaluation procedure to avoid look-ahead bias. It also runs
diagnostics on the last complete observation window.

## 1. Loading the Data

The example uses the monthly US JKP factor panel (Jensen, Kelly and Pedersen, 2023):

```python
from kfactors.data import load_jkp

panel = load_jkp("usa", "monthly")
```

## 2. Configuring the Backtest

The backtest uses a rolling window of 120 months, monthly rebalancing, a minimum of 50 assets
and decisions from January 1985 on. The returns are factor (portfolio) returns, so no
transaction cost is charged (`cost_bps` keeps its default of 0).

```python
from kfactors.engine import WalkForwardConfig

config = WalkForwardConfig(
    window=120,
    rebalance=1,
    min_assets=50,
    start="1985-01-01",
)
```

`kmax`, the cap on the `k` that the selection rules may choose, keeps its default of 20.

## 3. Running the Tangency PCA Strategy

Create a Tangency PCA strategy and run the walk-forward backtest:

```python
from kfactors.engine import WalkForward
from kfactors.strategies.sdf import TangencyPCA

strategy = TangencyPCA(gamma=0.0)
backtest = WalkForward(panel, strategy, config)
```

Evaluate portfolio performance for different numbers of principal components:

```python
from kfactors.evaluate import k_curve

result = k_curve(
    backtest,
    k_grid=range(0, 21),
    metric="sharpe_net",
    n_boot=1000,
)
```

With `k = 0` the strategy holds no position, so that point has no Sharpe ratio.

## 4. Visualizing Portfolio Performance

Plot the performance curve:

```python
result.plot()
```

The curve shows how portfolio performance changes with the number of principal components.
Bootstrap confidence bands help assess uncertainty in the estimated performance.

The result also provides the oracle number of factors, its confidence set, and the performance
of different factor-selection rules.

## 5. Factor Diagnostics

The example also examines the last 120 complete observations:

```python
from kfactors.report import report

diagnostic_panel = panel.window(
    end=-1,
    length=120,
    complete=True,
)

diagnostic = report(
    diagnostic_panel.returns,
    kmax=20,
    n_boot=200,
    standardize=True,
    random_state=0,
)
```

The report includes factor-selection results, bootstrap information, and diagnostic plots.

The eigenvalue spectrum can also be examined:

```python
from kfactors.plots import plot_spectrum
from kfactors.utils import eigvals_desc, preprocess

Z, _, _ = preprocess(
    diagnostic_panel.returns,
    standardize=True,
)

eigenvalues = eigvals_desc(Z)

plot_spectrum(
    eigenvalues,
    n=Z.shape[0],
    p=Z.shape[1],
)
```

## 6. Running the Complete Example

The complete, reproducible script is available at `examples/01_factor_zoo.py`.

Run it from the repository root:

```bash
python examples/01_factor_zoo.py
```

It runs from a clean clone: the first run downloads the JKP file into the data cache, and the
script creates its output directory. It saves the results to `results/examples/`. That
directory is ignored by git and is separate from the committed benchmark results in
`results/`, so running the example does not overwrite them.

| File | Description |
|---|---|
| `factor_zoo_curve.csv` | Performance curve and bootstrap intervals |
| `factor_zoo_rules.csv` | Factor-selection rule results |
| `factor_zoo_k_curve.png` | Portfolio performance versus k |
| `factor_zoo_report.md` | Diagnostic report |
| `factor_zoo_diagnostics.png` | Diagnostic plots |
| `factor_zoo_spectrum.png` | Eigenvalue spectrum |

## 7. Experimental Results

![Net Sharpe ratio versus k for the JKP factor zoo, with bootstrap bands, the oracle set and the rule choices](img/factor_zoo_k_curve.png)

The out-of-sample evaluation period runs from 1985-02 to 2025-12 (491 months). The
walk-forward experiment gave an oracle k of **18** (net Sharpe ratio 1.813, 90% bootstrap
interval [1.514, 2.151]) and an oracle set of **{15, 17, 18, 19, 20}**. The table compares each
rule's median k with this best k.

| Rule | Median k | In oracle set | Net Sharpe | Regret vs oracle |
|---|---:|:---:|---:|---:|
| Oracle (best fixed k) | 18 | yes | 1.813 | 0 |
| Gavish–Donoho | 20 | yes | 1.787 | 0.026 |
| Bai–Ng | 16 | no | 1.688 | 0.125 |
| Parallel analysis | 7 | no | 1.152 | 0.661 |
| MP market | 8 | no | 1.094 | 0.718 |
| MP | 6 | no | 1.089 | 0.724 |
| Onatski | 2 | no | 0.282 | 1.531 |
| Ahn–Horenstein | 1 | no | 0.124 | 1.688 |

The Sharpe ratio rises from 0.075 at k = 1 to 1.177 at k = 6 and 1.635 at k = 12, and stays
between 1.723 and 1.813 from k = 14 to k = 20.

The diagnostic report for the last 120-month window recommended the Onatski rule with k = 2.
Its bootstrap probability of selecting the same value was 0.865.

These results are not contradictory. The walk-forward k-curve evaluates portfolio performance
across many evaluation windows, while the diagnostic report examines the factor structure of
one particular window.

### Caveat: the k grid and kmax stop at 20

In this example both the k grid and `kmax` (the cap of the selection rules) end at 20.
Gavish–Donoho chose k = 20 in every window, so it sits at that cap, and its place in the
oracle set partly reflects the cap. The oracle set also contains 20, the top of the grid, so
the best k may lie above it. The main benchmark (`configs/default.yaml`) uses a k grid of 1..40
and `kmax: 40` for JKP, with decisions from 1992 and 240- and 120-month windows. There the
oracle k is higher: 38 with the 240-month window and 33 with the 120-month window, without
costs (see `results/RESULTS.md`).

## 8. Interpretation

The experiment shows that the number of factors maximizing portfolio performance does not
have to match the number suggested by statistical factor-selection rules. The rules that look
for strong structure in the eigenvalues (Onatski, Ahn–Horenstein) choose one or two factors,
which leaves most of the achievable Sharpe ratio unused here. The rules that keep more factors
(Bai–Ng, Gavish–Donoho) come much closer to the oracle.

The oracle value is an empirical benchmark, not a factor-selection rule that can be used
without knowledge of the evaluation results. Comparing the rules with the oracle set helps
assess how much portfolio performance is lost when using an estimated number of factors.

Results may vary with the dataset version, preprocessing choices, and bootstrap settings.

## References

* S. Kozak, S. Nagel, S. Santosh (2020), "Shrinking the cross-section", *Journal of Financial
  Economics* 135(2). The factor-zoo SDF motivation for the tangency portfolio of the leading PCs.
* T. I. Jensen, B. Kelly, L. H. Pedersen (2023), "Is there a replication crisis in finance?",
  *Journal of Finance* 78(5). The source of the JKP factors ([jkpfactors.com](https://jkpfactors.com)).
* J. Bai, S. Ng (2002), "Determining the number of factors in approximate factor models",
  *Econometrica* 70(1), 191-221.
* A. Onatski (2010), "Determining the number of factors from empirical distribution of
  eigenvalues", *Review of Economics and Statistics* 92(4), 1004-1016.
* S. C. Ahn, A. R. Horenstein (2013), "Eigenvalue ratio test for the number of factors",
  *Econometrica* 81(3), 1203-1227.
* M. Gavish, D. L. Donoho (2014), "The optimal hard threshold for singular values is
  4/sqrt(3)", *IEEE Transactions on Information Theory* 60(8), 5040-5053.
