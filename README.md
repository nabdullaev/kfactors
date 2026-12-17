# kfactors

![python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue)
![licence](https://img.shields.io/badge/licence-MIT-green)

**Choose the number of factors *k* in high-dimensional financial return panels, and measure what
the choice costs.**

Documentation: [nabdullaev.github.io/kfactors](https://nabdullaev.github.io/kfactors/)

kfactors targets panels where the textbook assumptions fail: more series than observations
(`p >= n`), heavy tails, serial dependence and one dominant market factor. It provides

1. **Nine selection rules** behind one entry point, `select_k(X, method)`. Each returns the
   chosen `k` together with the eigenvalues, the criterion path, the threshold and diagnostics.
2. **`report(X)`**: runs every rule and bootstraps the sampling distribution of each rule's `k`.
   It also measures the panel properties that break particular rules and recommends one rule,
   with a written reason.
3. **A leakage-safe walk-forward engine** (`WalkForward`) and **economic k-curves**
   (`k_curve`). For a strategy (SDF / tangency, minimum variance, stat-arb) they report the
   out-of-sample Sharpe ratio or volatility as a function of `k`, with marginal percentile
   intervals per configuration plus paired (shared-index) block-bootstrap intervals for the
   regret against the oracle. They also give the best `k` in hindsight (the *oracle*), its
   confidence set, and whether each rule's `k` lands in that set.
4. **Reproducible public data** (JKP factor zoo, Ken French portfolios, Binance spot klines) with
   a hashed download cache and point-in-time tradability masks.

HDDA course project (industrial track), 2026:
Nursultan Abdullaev, Kamilla Farzalieva, Adel Bariev.

---

## Why

PCA is the standard way to build a statistical factor model of returns. Its key parameter is the
number of components treated as real structure. The tools people actually use either cannot
choose it in the `p >= n` regime or hide the choice:

| Library | What happens | Evidence |
|---|---|---|
| scikit-learn 1.9.1 | The only automatic choices are a variance share and `PCA(n_components="mle")`. `"mle"` raises `ValueError: n_components='mle' is only supported if n_samples >= n_features`, which rules out exactly the `p > n` regime. | Reproduced with scikit-learn 1.9.1 on a 50 x 100 matrix. |
| statsmodels 0.15.0 | `PCA.ic` (the Bai-Ng criteria) sits under the source comment `# TODO: This needs careful testing`. No file in `statsmodels/multivariate/tests/` references `.ic`, and nothing returns the chosen `k`. | Checked in the source and test suite of statsmodels 0.15.0. |
| skfolio, arbitragelab | skfolio's `DenoiseCovariance` computes a Marchenko-Pastur count internally but never exposes it. arbitragelab's `PCAStrategy` hard-codes `n_components=15`. | From a review of both packages' source code. Neither package is a kfactors dependency, so this row is not tied to a pinned version. |

The choice also matters economically, and the best k differed across the three uses tested
(each on its own panel). In the benchmark below, pricing anomaly factors needed 18-38 PCs while
the five spectrum-based detection rules (Ahn-Horenstein, Onatski, Marchenko-Pastur plain and
market-adjusted, parallel analysis) picked 1-11, and a minimum-variance portfolio was best with
7. In the crypto stat-arb test no k >= 1 was profitable after costs, while k = 0 (no hedge) had
a net Sharpe ratio of about 0.05, indistinguishable from zero (see [Results](#results)).
kfactors makes that gap measurable instead of anecdotal ("detectable vs useful").

## Install

Requires Python >= 3.11.

```bash
git clone https://github.com/nabdullaev/kfactors.git && cd kfactors   # or: unzip kfactors_Code.zip && cd kfactors
python -m venv .venv
.venv/bin/python -m pip install -e ".[dev]"     # dev = pytest, pytest-cov, ruff, statsmodels, optht
.venv/bin/python -m pytest -q                    # offline suite; network/slow tests are excluded
```

Runtime dependencies: numpy, pandas, scipy, scikit-learn, joblib, matplotlib, pyyaml, requests.
To rebuild `results/` with the exact library versions used for it, install from
`requirements.txt` instead (see [Reproduce the results](#reproduce-the-results)).

## 30-second quickstart

```python
from kfactors import select_k
from kfactors.sim import SimSpec, simulate

# A p > n panel (250 x 400) with 4 planted factors and Student-t(3) noise.
X = simulate(SimSpec(n=250, p=400, k=4, noise="t", df=3.0), random_state=0).X

res = select_k(X, "onatski", kmax=20)       # default method is "onatski"
res.k                                       # 4
res.eigenvalues[:6], res.info["kmax_effective"]   # spectrum of S; kmax after clipping (20)
# res.threshold is rule-specific: for onatski it is the calibrated delta (an eigenvalue-gap
# size, 0.43 here), not an eigenvalue cut-off; mp/mp_market/kaiser/... return eigenvalue units.

for rule in ["bai_ng", "ahn_horenstein", "mp", "mp_market", "gavish_donoho", "parallel"]:
    print(rule, select_k(X, rule, random_state=0).k)     # all 4 on this panel
```

**Which rule should I trust on *my* data?** `report` diagnoses the panel, runs every rule,
bootstraps `k` and recommends a rule:

```python
from kfactors.report import report

rep = report(X, n_boot=50, random_state=0)
rep.recommended["label"], rep.recommended["k"]   # ('onatski', 4): spike_share > 0.3 (market branch)
rep.rules[["k", "boot_median", "boot_q05", "boot_q95", "boot_p_same"]]
# On this panel variance_share and kaiser hit kmax = 20; the other seven rules return 4 in
# every bootstrap draw (mp(noise="median"), not run by report, would give 18).
print(rep.to_markdown())                         # recommendation + reason + diagnostics
rep.plot()                                       # spectrum and per-rule k distributions
```

**Factor model for a given k** (thin SVD; it never forms the `p x p` Gram matrix):

```python
from kfactors.model import FactorModel

fm = FactorModel(k=res.k).fit(X)
fm.loadings_, fm.factors_, fm.idio_var_
Sigma = fm.covariance("ledoit_wolf")             # p x p, full rank even when p > n
W = fm.eigenportfolios()                         # Avellaneda-Lee eigenportfolios v_j / sigma_i
```

**What does k cost?** Run a walk-forward backtest for every `k` and every rule, then read off
the oracle and its confidence set:

```python
import pandas as pd
from kfactors.data import Panel
from kfactors.engine import WalkForward, WalkForwardConfig
from kfactors.evaluate import k_curve
from kfactors.strategies import TangencyPCA

sim = simulate(SimSpec(n=1500, p=60, k=3), random_state=1)
Xr = (sim.F + 0.1) @ sim.L.T + sim.E                     # the 3 factors earn a premium
dates = pd.bdate_range("2019-01-01", periods=len(Xr))
R = pd.DataFrame(0.01 * Xr, index=dates, columns=[f"asset{j}" for j in range(Xr.shape[1])])
panel = Panel(returns=R, tradable=R.notna(), name="toy", freq="D")

wf = WalkForward(panel, TangencyPCA(),
                 WalkForwardConfig(window=250, rebalance=21, cost_bps=5))
kc = k_curve(wf, k_grid=range(1, 11), rules=["onatski", "bai_ng", "mp_market"], n_boot=200)
kc.oracle_k, kc.oracle_set                    # (3, [1, 2, 3])
kc.curve[["metric", "low", "high"]]           # net Sharpe by k, 90% bootstrap interval
kc.rules[["k_median", "metric", "in_set", "regret", "regret_low", "regret_high"]]
kc.plot()
```

The numbers in the comments come from running these snippets with the pinned seeds (whole
script about 5 s on a laptop). On real data, load a panel instead of simulating one:
`load_jkp()`, `load_french("49_industries", "monthly")` or `load_binance(top=100)`.

There is also a scikit-learn interface: `kfactors.sklearn_api.FactorCountSelector` and
`SelectedPCA` (a PCA whose `n_components` is chosen by a rule; it works inside `Pipeline`). Both
pass `sklearn.utils.estimator_checks.check_estimator`.

## Selection rules

`select_k(X, method, *, kmax=20, standardize=True, random_state=None, **options)`. `X` is
centred and, by default, standardised (correlation matrix). Eigenvalues are those of
`S = Z'Z / n`. Because of centring only `m = min(n - 1, p)` of them are non-trivial. `kmax` is
clipped to `max(1, min(kmax, m - 2))`, and every rule returns `0 <= k <= kmax_effective`.
`res.threshold` is in eigenvalue units of `S` for `kaiser`, `mp`, `mp_market`, `gavish_donoho`
and `parallel` (de-volatilised units with `devolatilize=True`), a share for `variance_share`,
Onatski's delta (an eigenvalue-gap size) for `onatski`, and `None` for `bai_ng`,
`ahn_horenstein` and degenerate panels.

| `method` | Rule | Options | Reference |
|---|---|---|---|
| `variance_share` | Smallest k explaining `share` of the variance (what `PCA(n_components=0.9)` does) | `share=0.9` | Jolliffe (2002), *Principal Component Analysis*, Sec. 6.1.1 |
| `kaiser` | Eigenvalues above their mean ("eigenvalue > 1" on a correlation matrix) | none | Kaiser (1960), *Educ. Psychol. Meas.* 20, 141-151 |
| `mp` | Eigenvalues above the Marchenko-Pastur bulk edge `sigma^2 (1 + sqrt(p/(n-1)))^2` | `noise="mean"` (default; average variance, the classic correlation edge) or `"median"` (iterated median matching, opt-in) | Marchenko & Pastur (1967), *Math. USSR-Sbornik* 1(4) |
| `mp_market` | MP edge with the market eigenvalue removed from the noise variance | `market="auto"` (default: remove `lambda_1` only if it is above the plain MP edge) or `"always"` (Laloux et al. as written) | Laloux, Cizeau, Bouchaud & Potters (1999), *PRL* 83(7) |
| `gavish_donoho` | Optimal hard threshold for singular values, unknown noise level | none | Gavish & Donoho (2014), *IEEE Trans. Inf. Theory* 60(8) |
| `bai_ng` | Information criteria `IC_p1..3`, `PC_p1..3`, searched over `k <= kmax_bn = min(kmax_effective, max(1, m // 2))` (`info["kmax_bn"]`) | `criterion="IC_p2"` | Bai & Ng (2002), *Econometrica* 70(1) |
| `ahn_horenstein` | Eigenvalue ratio / growth ratio | `stat="ER"` or `"GR"` | Ahn & Horenstein (2013), *Econometrica* 81(3) |
| `onatski` (default) | Edge distribution: eigenvalue-difference test with calibrated delta | `max_iter=20` | Onatski (2010), *Rev. Econ. Stat.* 92(4) |
| `parallel` | Parallel analysis against a permutation / circular-shift (random shift plus random time reversal) / moving-block null | `null="iid"`, `"circular"` or `"block"`; `n_perm=100`, `quantile=0.95`, `block_size=None` (= `ceil(sqrt(n))`), `devolatilize=False` (divide rows by their cross-sectional RMS first, against market-wide volatility clustering) | Horn (1965), *Psychometrika* 30(2); Buja & Eyuboglu (1992); Kunsch (1989) |

Known behaviour, documented and tested:

* `mp(noise="median")` is opt-in and exact only for homoskedastic, light-tailed, serially
  independent noise. It over-counts badly on return-like panels (heterogeneous idiosyncratic
  variance, heavy tails, AR noise). The default `noise="mean"` is the classic correlation edge.
* `mp_market(market="auto")` (default) removes `lambda_1` only when it exceeds the plain MP
  edge; on pure noise it then returns 0 in >= 90% of cases even for small `p`.
  `market="always"` (Laloux as written) can return 2-4 for `p` below about 30.
* `mp_market` over-counts with dispersed market betas or idiosyncratic volatilities (one market
  factor at 250 x 300: 3-6 instead of 1), so `report()` no longer recommends it.
  `gavish_donoho` over-counts with heterogeneous idiosyncratic variance: at 250 x 300 with
  lognormal(0, 0.5) idiosyncratic sd it hit `kmax` on the covariance (`standardize=False`) and
  gave 7-12 instead of 3 on the correlation matrix.
* `onatski` needs `m >= 6`; `bai_ng` and `ahn_horenstein` need `m >= 3`. On smaller panels they
  return `k = 0` with a `RuleWarning` and set `info["degenerate"]`.
* `parallel` is the only stochastic rule; it is deterministic for a fixed `random_state`.
  `null="circular"` emits a `RuleWarning` (`info["max_shared"]`) when `p > 2n`, because columns
  then share shifts. `null="block"` is unreliable for `p >= n`; prefer `"circular"` there.
  None of the nulls preserves a volatility path shared by all series; use `devolatilize=True`.

`kfactors.baselines` wraps the library baselines for comparison: the sklearn variance share and
`'mle'`, statsmodels `PCA.ic`, `horns` and `optht`.

## Strategies and evaluation

| Strategy | Module | Loss it measures |
|---|---|---|
| `TangencyPCA(gamma=0)`: tangency portfolio of the first k PC portfolios (Kozak, Nagel & Santosh 2018, 2020) | `kfactors.strategies.sdf` | pricing: net Sharpe of the SDF |
| `MinVariance(residual="diag")`: global minimum variance with the k-factor covariance | `kfactors.strategies.minvar` | risk: `metric="neg_vol"` |
| `ResidualReversion(...)`: Avellaneda & Lee (2010) s-score stat-arb on PCA residuals | `kfactors.strategies.statarb` | trading: net Sharpe |
| `EqualWeight`: minimal plug-in template | `kfactors.strategies._template` | none (template) |

Engine timing (the leakage contract): at decision row `t` the universe is the set of assets
tradable at `t` with a complete window. The strategy sees only rows `t-window+1 .. t`. The
weights earn rows `t+1+lag .. t+rebalance+lag`, and costs are linear in turnover. By default
(`drift=False`) weights are held constant, so intra-period re-balancing is not charged and net
results with `rebalance > 1` are optimistic; `drift=True` gives buy-and-hold inside the period.
A held asset with a NaN return is exited at its last price (counted in `info["n_nan_exits"]`;
no delisting haircut). The strategy window's `meta` carries only static descriptors
(`engine.WINDOW_META_KEYS`). A test corrupts every row after `t` and checks that `w_t` does not
change. `kfactors.metrics` adds the Sharpe
ratio, the stationary bootstrap, Sharpe-difference CIs, PSR/DSR (Bailey & Lopez de Prado) and
PBO via CSCV.

## Data sources

All loaders return a `Panel` (returns in decimals plus a point-in-time `tradable` mask). Raw
files are cached under `$KFACTORS_DATA` (default `~/.cache/kfactors`) with a `manifest.json` of
URL, SHA-256, size and download time. Provenance and licence are copied into `Panel.meta`.
Nothing is redistributed in this repository except tiny synthetic test fixtures.

| Loader | Source | Licence / terms |
|---|---|---|
| `load_jkp(region="usa", freq="monthly", weighting="vw_cap")` | JKP Global Factor Data, 153 anomaly factors (Jensen, Kelly & Pedersen 2023, *J. Finance* 78(5)), [jkpfactors.com](https://jkpfactors.com) | **CC BY-NC 4.0** (stated on jkpfactors.com) |
| `load_french(dataset="100_size_bm" \| "25_size_bm" \| "49_industries", freq="daily" \| "monthly", weighting="vw" \| "ew")` | Kenneth R. French Data Library, [mba.tuck.dartmouth.edu](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html) | No formal licence; free for research use, cite the source |
| `load_binance(top=100, start, end, ...)` | Binance Vision daily spot klines (USDT pairs), [data.binance.vision](https://data.binance.vision); top-`top` universe by trailing median quote volume. Stablecoins, leveraged tokens and (by default) wrapped/staked duplicates (WBTC, WBETH, BETH, BNSOL; `DERIVATIVE_BASES`) are excluded. A reused ticker becomes `<BASE>_2` after a gap > `max_gap` days or a gap with a price jump > `max_jump` (LUNA -> LUNA_2 from 2022-05-31) | **CC BY-NC-SA 4.0** (Binance Vision Dataset Terms v1.0, Aug. 2026). Commercial use needs a separate licence from Binance. |

Data quirks worth knowing:

* JKP is complete only from 1971-11 (use `start="1972-01-01"`).
* Some French 100 size/B-M portfolios are empty for whole formation years, so walk-forward runs
  on that panel rely on the window completeness filter.
* Use `start >= 1963-07` for French daily `100_size_bm` / `49_industries` (thin-portfolio
  artefacts before).
* A cold `load_binance(top=100)` download is about 19k monthly files; pass `n_jobs=32`.
* Binance ticker renames/migrations (MATIC->POL, RNDR->RENDER, FTM->S, EOS->A, MKR->SKY,
  BTT->BTTC, TOMO->VIC) are not chained; the successor is a new asset that enters the universe
  after `volume_window` days and the walk-forward after `window` days.
* Binance bars shorter than 24 h (delisting / migration last bars) keep their return but are
  not tradable (`meta["partial_bars"]`).
* For Binance, `lag=1` is the conservative execution assumption (`lag=0` trades at the signal
  close); `configs/default.yaml` uses `lag: 1` for the Binance panel.

## Benchmark

One command runs the simulation study, the real-data k-curves and the leaderboard:

```bash
python -m kfactors.bench all --config configs/default.yaml --out results/ --n-jobs -1
# tiny offline run (synthetic panels only, no downloads), as used by the tests
python -m kfactors.bench all --config configs/ci.yaml --out /tmp/kfactors_ci
# the console script is equivalent
kfactors-bench {sim,real,all,leaderboard} --config ... --out ...
```

The exact commands behind `results/` (including `--calibrate` and the trading design check) are
in [`results/RESULTS.md`](results/RESULTS.md), Section 1.2, and step by step in
[Reproduce the results](#reproduce-the-results) below.

* `sim` applies every rule to every design of `kfactors.sim.design_grid("default")` and every
  replication. The grid has 111 designs:
  * pervasive or spiked factors;
  * Gaussian, t(3), AR(1), GARCH or heteroskedastic noise;
  * a market factor;
  * weak factors around the BBP threshold;
  * null panels.

  Outputs go to `<out>/sim/` (`raw.csv`, `accuracy.csv`, heatmaps, timings). With
  `--calibrate` it also learns a decision table for `report()`, written to
  `<out>/sim/decision_table.json`; the packaged table is never overwritten.
* `real` handles each configured panel (JKP, French, Binance, a CSV or synthetic data). It
  writes the spectrum, the rolling `k_t` of every rule, a `report()` on the latest window and
  the k-curve of every configured strategy.
* `all` = `sim` then `real`. Every command rebuilds `<out>/leaderboard.csv` and
  `leaderboard.md`.

Runs are deterministic given `seed` (per-design seeds do not depend on `--n-jobs` or on design
filters), and intermediate results are cached under `<out>/cache/`. The configs are not part of
the installed package: `kfactors-bench` needs a repository checkout (or your own YAML file), and
the default `--config configs/default.yaml` is resolved relative to the working directory. The config keys are
documented in the `kfactors.bench` module docstring; see also `python -m kfactors.bench --help`.

## Results

The full results, with the exact commands, data hashes, per-rule tables and limitations, are in
[`results/RESULTS.md`](results/RESULTS.md). The documentation site, with three worked examples, is at
[nabdullaev.github.io/kfactors](https://nabdullaev.github.io/kfactors/). In short:

* **No rule is always right, even when the true k is known.** Over 111 simulated designs
  (2,220 panels), `onatski` has the lowest mean absolute error (0.776) and `mp_market` the most
  exact hits (59.6%), but each fails in some regime (spiked or weak factors, autocorrelated
  noise). No rule is exact in more than 11.2% of the panels with AR(1) 0.9 noise, and Kaiser and
  the 90% variance share are never exact.
* **The detectable k is not the useful k: clearly for pricing, weakly for risk.** The gap
  differs across the three uses (each tested on its own panel). Pricing the JKP factor zoo
  needs 18-38 PCs while the five spectrum-based detection rules pick 1-11. A minimum-variance
  portfolio of the Ken French 100 portfolios is best at k = 7 and no rule's median k is in its
  oracle set, but the volatility is nearly flat between 5 and 15, and `gavish_donoho` and
  `mp_market` come within 0.07 volatility points of the best. In the crypto stat-arb test the
  best choice is no hedge at all (k = 0), but that is an unhedged market bet with a Sharpe
  ratio indistinguishable from zero, so this test says more about the strategy than about k.
* **The crypto stat-arb test found no working strategy.** The Avellaneda-Lee residual reversion
  strategy on the Binance top 100 (2022-2025) loses after 10 bps costs for every k >= 1, in the
  main run and in all six design variants (PCA window 60 / 90 / 252 days, trading on the signal
  day or the next day). With trading on the next day every 90% interval of k >= 1 lies below
  zero; with trading on the signal day some reach slightly above zero. Turnover is 29-48% of
  the book per day.
* **Simple statistics did not tell us which rule to trust.** `report()` recommends `onatski` on
  all three panels; its k is in none of the seven oracle sets, against two of seven for Kaiser
  and the variance share. A rule chooser calibrated on simulations does not generalise to
  held-out design families (MAE 0.890 against 0.776 for `onatski` alone).
* **Choosing k from the use's own k-curve on past data beats the recommended rule, but not
  hindsight.** A forward test that chooses k without look-ahead (at each decision, hold the k with
  the best metric so far) beat `report()`'s pick in all seven real-data tests and the best
  detection rule in six (90% intervals exclude 0; risk is a tie). In pricing it reached a Sharpe
  ratio of 1.17-1.57, against 1.37-1.67 for the best k in hindsight on the same months. In pricing
  and risk it did not beat the best rule picked in hindsight, and in trading it settles on k = 0,
  which still loses after costs (RESULTS.md, Section 5.4).
* **Reproducible.** Plain-numpy replays of the pricing and trading backtests reproduce the
  benchmark's return series exactly, and the whole benchmark runs in about 11 minutes on a
  laptop (8 jobs, data cached).

| use (panel, strategy, metric) | best k in hindsight | k chosen by the rules (median) | regret of the best rule | regret of the worst rule |
|---|---|---|---|---|
| pricing (JKP 153 factors, tangency portfolio, Sharpe ratio; 4 experiments) | 18-38 | 1-11 (detection rules), 18 (Kaiser, variance share), 17-40 (Bai-Ng, Gavish-Donoho) | 0.04-0.07 | 1.46-1.79 (Ahn-Horenstein) |
| risk (French 100 daily, minimum variance, volatility) | 7 (volatility 8.93%) | 1-6; variance share 20 | 0.00 points (Gavish-Donoho) | +2.84 points (Ahn-Horenstein) |
| trading (Binance top 100, residual stat-arb, net Sharpe ratio; 2 windows) | 0 (no hedge; net Sharpe 0.05) | 1-20 | 0.84-1.05 (Onatski, MP) | 1.85-2.09 (Kaiser) |

Regret is the metric at the best fixed k minus the metric of the rule's choices (Sharpe units,
or annualised volatility points for risk). None of these numbers is a claim of investable
performance: the JKP factor signs and the factor list are known only ex post, and the
best k is chosen in hindsight (see the limitations in `results/RESULTS.md`). The trading design
check is run with `python -m kfactors.bench real --config configs/statarb_sensitivity.yaml
--out results/statarb_sensitivity`.

## Reproduce the results

These steps rebuild the numbers, tables and figures in [`results/`](results/RESULTS.md) from
public data. Run them from the repository root (the `kfactors/` folder of a git clone or of the
unzipped `kfactors_Code.zip`). On Windows replace `.venv/bin/python` with `.venv\Scripts\python`.

**1. Install the pinned environment.** `requirements.txt` pins the exact versions of the direct
dependencies used for `results/` (run on Python 3.11; the same pins install on 3.12 and 3.13).

```bash
python3.11 -m venv .venv                        # Python 3.11 or newer
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install -e .
```

**2. Run the tests.** The offline suite needs no data download; network and slow tests are
excluded by `pyproject.toml`.

```bash
.venv/bin/python -m pytest -q                   # about 25 s (the first run in a fresh environment can take about a minute)
.venv/bin/ruff check src tests examples scripts # linter
```

The test run ends with "N passed, 8 skipped, 3 deselected". One skipped test needs the optional
`horns` package; the other seven are scikit-learn array-API checks that run only when the
environment variable `SCIPY_ARRAY_API=1` is set. The three deselected tests download live data
(marker `network`).

**3. Get the data.** Raw market data are not part of the repository.
`scripts/download_data.py` downloads every file the benchmark and the examples need into the
kfactors cache (`$KFACTORS_DATA`, default `~/.cache/kfactors`) and skips files that are already
there. It then checks each file against the SHA-256 recorded in the cache's `manifest.json` and
tells you whether the data are the same as the snapshot behind `results/` (file hashes and panel
fingerprints of [`results/RESULTS.md`](results/RESULTS.md), Section 1.4).

```bash
.venv/bin/python scripts/download_data.py                   # download what is missing, then verify
.venv/bin/python scripts/download_data.py --check           # verify only; never downloads
.venv/bin/python scripts/download_data.py --only jkp,french # a subset of the sources
```

| source | data | size | used for |
|---|---|---|---|
| JKP Global Factor Data, [jkpfactors.com](https://jkpfactors.com) | monthly returns of 153 US anomaly factors | 1 file, 2.7 MB | pricing test, example 01 |
| Kenneth R. French Data Library, [mba.tuck.dartmouth.edu](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html) | daily returns of 100 portfolios sorted by size and book-to-market | 1 file, 15.8 MB | risk test, example 03 |
| Binance Vision, [data.binance.vision](https://data.binance.vision) | daily prices and volumes of 552 coins traded against USDT, 2021-06 to 2025-12 | 19,021 files, 32.9 MB; the first download takes 10-30 minutes | trading test, example 02 |

The JKP and French files are updated by their publishers, so a later download can differ from
the snapshot behind `results/`. The script then prints `DIFFERS`: the benchmark still runs, but
its numbers can differ slightly from the published ones. The licences are listed under
[Data sources](#data-sources).

**4. Run the benchmark.** These are the commands behind `results/`, in order
([`results/RESULTS.md`](results/RESULTS.md), Section 1.2):

```bash
# benchmark
.venv/bin/python -m kfactors.bench sim  --config configs/default.yaml --out results/ --reps 20 --n-jobs 8 --calibrate --no-cache
.venv/bin/python -m kfactors.bench real --config configs/default.yaml --out results/ --n-jobs 8 --no-cache
.venv/bin/python -m kfactors.bench real --config configs/statarb_sensitivity.yaml --out results/statarb_sensitivity --n-jobs 8 --no-cache
# derived tables (read the outputs above; deterministic)
.venv/bin/python results/derived/sim_tables.py results results/derived
.venv/bin/python results/derived/real_tables.py results results/derived
.venv/bin/python results/derived/spectrum_rolling.py configs/default.yaml results/derived
.venv/bin/python results/derived/h3_useful.py results/derived results
.venv/bin/python results/derived/trading_design_check.py results/statarb_sensitivity results/derived
.venv/bin/python results/derived/forward_k.py    # forward test of choosing k from past data, about 5 s
# independent replays of the pricing and trading backtests
.venv/bin/python results/derived/replay_jkp.py
.venv/bin/python results/derived/replay_statarb.py --rules
.venv/bin/python results/derived/replay_statarb.py --results results/statarb_sensitivity --tag design_check \
    statarb_w60_lag1 statarb_w60_lag0 statarb_w90_lag1 statarb_w90_lag0 statarb_w252_lag1 statarb_w252_lag0
```

Wall-clock times of that run (Apple M4 Pro laptop, 8 jobs, data already cached):

| step | time |
|---|---|
| `bench sim` (111 designs x 20 replications x 17 rule settings) | 4 min 38 s |
| `bench real`, `configs/default.yaml` (3 panels, 7 experiments) | 3 min 11 s |
| `bench real`, `configs/statarb_sensitivity.yaml` (6 experiments) | 3 min 13 s |
| derived tables (five scripts) | 8 s |
| replays | JKP 6 s; stat-arb 97 s (main) and about 3 min (design check) |

The commands write into `results/` and replace the committed outputs, so keep a copy of
`results/` before re-running if you want to compare. `--no-cache` recomputes everything instead
of reading the bench cache in `results/cache/`. With the same data, seed and library versions the
outputs are deterministic, and `--n-jobs` does not change them. The replay scripts print the
largest difference between their own return series and the benchmark's (0 in the published
run).

The runtime and scaling benchmark of the rules is a separate run on simulated panels (no data
download; [`results/RESULTS.md`](results/RESULTS.md), Section 8). Its absolute times depend on
the machine and on its load:

```bash
.venv/bin/python results/derived/scaling_benchmark.py results/derived           # times every cell, about 3.5 min
.venv/bin/python results/derived/scaling_benchmark.py results/derived --replot  # redraws the figures from scaling.csv only
```

**5. Where the outputs go.**

* `results/leaderboard.{md,csv}`: the simulation leaderboard and the per-use real-data tables.
* `results/sim/`: every rule call of the simulation study, accuracy tables, heatmaps and the
  calibrated rule chooser.
* `results/real/<panel>/`: the eigenvalue spectrum, the rolling k of every rule and the
  `report()` output; `experiments/<experiment>/` holds each k-curve (`curve.csv`,
  `kcurve.png`), the per-rule table (`rules.csv`), the best k in hindsight (`summary.json`)
  and the return series.
* `results/statarb_sensitivity/`: the trading design check, in the same layout.
* `results/derived/`: the derived tables, the replay outputs and the runtime and scaling
  benchmark (`scaling.{csv,md,png,pdf}`; `scaling_report.pdf` is the figure sized for a
  single-column page).

[`results/RESULTS.md`](results/RESULTS.md), Section 9, lists every output file and the script
that writes it. A kit of figures and LaTeX tables prepared for the project report is built from
these outputs by the two scripts in [`report/`](report/README.md), in about 3 seconds (the
submitted report draws its own figures):

```bash
.venv/bin/python report/figures/make_report_figures.py
.venv/bin/python report/tables/make_report_tables.py
```

**6. Run the worked examples.** Each one runs on the cached real data (step 3) and writes into
`results/examples/`, a separate folder (ignored by git), so the committed results are not
touched. The times are for the same laptop, with the data already cached:

```bash
.venv/bin/python examples/01_factor_zoo.py                          # JKP: report() and the k-curve of a tangency portfolio, about 80 s
.venv/bin/python examples/02_crypto_statarb.py --quick --n-boot 100 # Binance: small 2024 panel, a smoke test, about 6 s
.venv/bin/python examples/02_crypto_statarb.py                      # Binance: the full top-100 stat-arb run, about 2 min
.venv/bin/python examples/03_french_robustness.py                   # French: benchmark run, summary table and heatmap, about 4.5 min
```

The fastest way to see kfactors on real data: download only the JKP file (one file, 2.7 MB)
with `.venv/bin/python scripts/download_data.py --only jkp`, then run
`examples/01_factor_zoo.py`. Step-by-step walkthroughs of the three examples are on the
documentation site.

**7. Read the documentation.** The site
[nabdullaev.github.io/kfactors](https://nabdullaev.github.io/kfactors/) has the installation
guide, a quick start, the concepts, advice on choosing a rule, the three examples and the API
reference. Its sources are in `docs/`; to build it locally:

```bash
.venv/bin/python -m pip install -r docs/requirements.txt
.venv/bin/mkdocs build --strict                 # or: .venv/bin/mkdocs serve
```

## Project structure

```
src/kfactors/
  rules/          base.py (KResult, RULES, select_k), baseline.py, rmt.py, econometric.py, permutation.py
  sklearn_api.py  FactorCountSelector, SelectedPCA
  sim.py          planted-factor simulator and benchmark design grids
  data/           panel.py (Panel), cache.py (hashed download cache), loaders.py (JKP, French, Binance)
  model.py        FactorModel (PCA factor model, covariance, eigenportfolios, residuals)
  metrics.py      Sharpe, bootstrap CIs, PSR/DSR, PBO (CSCV)
  strategy.py     Strategy plug-in base + Context
  engine.py       WalkForward, WalkForwardConfig, BacktestResult
  evaluate.py     k_curve, KCurve, oracle confidence set, metric registry
  strategies/     sdf.py (TangencyPCA), minvar.py (MinVariance), statarb.py (ResidualReversion),
                  _template.py (EqualWeight)
  baselines.py    library baselines (scikit-learn, statsmodels, horns, optht)
  report.py       diagnose / recommend / report / calibrate_decision_table
  resources/      decision_table.json (heuristic draft, see its meta.status)
  plots.py        spectrum, heatmap, k-curve plots
  bench/          benchmark CLI
tests/            one test file per module (e.g. test_minvar.py, test_statarb.py, test_baselines.py);
                  tests/fixtures/ holds tiny synthetic data files
docs/             documentation site sources; design.md (interfaces, conventions, leakage contract)
configs/          benchmark configurations
examples/         three worked examples on real data (factor zoo, crypto stat-arb, French portfolios)
scripts/          download_data.py (downloads and verifies the public raw data)
requirements.txt  exact versions of the dependencies used for results/
results/          benchmark outputs of configs/default.yaml: RESULTS.md, leaderboard.{csv,md}, sim/,
                  real/<panel>/, derived/ (derived tables and replay scripts); statarb_sensitivity/
                  holds the outputs of configs/statarb_sensitivity.yaml (trading design check)
report/           scripts that build a figure (PDF) and LaTeX table kit for the report from results/,
                  their outputs and references.bib (see report/README.md)
.github/workflows/ci.yml   ruff + pytest with coverage on Python 3.11 / 3.12 / 3.13; tests against the built wheel
```

The interfaces, the conventions and the leakage contract are documented in
[`docs/design.md`](docs/design.md).

## Contributing

Bug reports and pull requests are welcome. See [`CONTRIBUTING.md`](CONTRIBUTING.md) for the
development setup, how to run the tests and the linter, and the pull-request checklist.

## Citation

```bibtex
@software{kfactors2026,
  title   = {kfactors: choosing the number of factors in high-dimensional financial panels},
  author  = {Abdullaev, Nursultan and Farzalieva, Kamilla and Bariev, Adel},
  year    = {2026},
  version = {0.1.0a1},
  note    = {HDDA course project (industrial track)}
}
```

When you publish results computed on the data sources above, also cite them: Jensen, Kelly &
Pedersen (2023) for JKP, the Kenneth R. French Data Library, and Binance Vision.

## Licence

The code is released under the [MIT License](LICENSE), © 2026 Nursultan Abdullaev, Kamilla
Farzalieva, Adel Bariev. The data sources keep their own licences (see the table above); the JKP
and Binance data are non-commercial.
