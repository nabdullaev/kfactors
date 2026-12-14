# kfactors

**kfactors** is a Python library for choosing k, the number of principal components (factors)
in high-dimensional financial return panels, and for measuring what the choice of k costs.

With many assets and relatively few observations (`p >= n`), PCA on returns is the standard way
to build a statistical factor model. Its key parameter is k, the number of components treated
as real structure. kfactors provides:

- **Nine selection rules** behind one entry point, `select_k(X, method)`, and `report(X)`,
  which runs every rule, bootstraps each rule's k and recommends one rule for the panel.
- **A leakage-safe walk-forward engine** (`WalkForward`) and **k-curves** (`k_curve`). For a
  strategy they report an out-of-sample metric for every k with bootstrap intervals, the best k
  in hindsight (the oracle), its confidence set, and whether each rule's k lands in that set.
- **Three strategies** that measure the cost of k for pricing (`TangencyPCA`), risk
  (`MinVariance`) and trading (`ResidualReversion`, Avellaneda-Lee stat-arb).
- **Public data loaders** for the JKP factor zoo, Ken French portfolios and Binance spot prices,
  with a download cache and point-in-time tradability masks.
- **Baselines** from scikit-learn, statsmodels and optht (and horns, if installed) for
  comparison.

## Getting started

Follow the [Installation](install.md) and [Quick start](quickstart.md) guides.

## Documentation

- [Concepts](concepts.md): factor models, PCA, the k-curve and the oracle.
- [Choosing a rule](rules.md): the selection rules and when to use them.
- [Examples](examples/factor_zoo.md): worked analyses on real data.
- [API reference](api/rules.md): generated from the docstrings.

## Project

See the [Contributing guide](contributing.md) to contribute to the project.
