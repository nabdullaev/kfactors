# kfactors: results

This document reports the benchmark results of kfactors: how well nine rules for the number of
PCA factors `k` recover a known `k` in simulations, what each rule's choice costs on real
return panels for three uses (pricing, risk, trading), and how long each rule takes as the
panel grows (Section 8). Every number below is read from the benchmark outputs in `results/`
(or from the small scripts in `results/derived/`) of one run of the commands in Section 1; the
runtime and scaling timings of Section 8 come from a separate run of
`results/derived/scaling_benchmark.py`. Independent plain-numpy replays reproduce the pricing
and trading return series bit for bit (Section 1.6).

The project tested three hypotheses:

* **H1.** No rule is always right, even in simulations where the true `k` is known.
* **H2.** The `k` that best describes the data (*detectable*) is not the `k` that is most useful
  for a given use (*useful*).
* **H3.** Simple statistics of the data can tell us which rule to trust (`report()`).

Short answers (details in Section 6): H1 holds. H2 holds clearly for pricing and weakly for
risk; the trading test does not inform H2 because no `k >= 1` works after costs. H3 is not
supported in the form tested here. Choosing `k` from the past part of the use's own k-curve,
with no look-ahead in that choice, beat `report()`'s recommended rule in all seven real-data
tests, but not the best `k` in hindsight, nor (in pricing and risk) the best rule picked in
hindsight; in trading it settles on `k` = 0, which still loses (Section 5.4).

None of the results is a claim of alpha or of investable performance (see Section 7).

## Contents

1. [What was run](#1-what-was-run)
2. [Simulations (H1)](#2-simulations-h1)
3. [Real data: what does the choice of k cost? (H2)](#3-real-data-what-does-the-choice-of-k-cost-h2)
4. [Trading design check](#4-trading-design-check)
5. [Can simple statistics pick the rule? (H3)](#5-can-simple-statistics-pick-the-rule-h3)
6. [Answers to H1-H3](#6-answers-to-h1-h3)
7. [Limitations](#7-limitations)
8. [Runtime and scaling of the rules](#8-runtime-and-scaling-of-the-rules)
9. [File index and how to reproduce](#9-file-index-and-how-to-reproduce)

## 1. What was run

### 1.1 Code and environment

| item | value |
|---|---|
| package | `kfactors 0.1.0a1`, editable install from this repository |
| commit | `96a1ff1ebbfbbc092a41ddbd771138fd0645d574`; `src/` and `configs/` are unchanged relative to it; `tests/` adds `test_download_data.py` (4 offline tests of `scripts/download_data.py`) and `test_forward_k.py` (Section 5.4) |
| code fingerprint | `kfactors.bench.code_fingerprint()` = `3a662884ef74f0b467cd` (SHA-256 over every `.py` file of the package; part of every bench cache key) |
| tests | CI on the final code: `ruff check` clean; `pytest`: 1,115 passed, 8 skipped, 3 deselected (network and slow tests), coverage 95.22%, on Python 3.11, 3.12 and 3.13; the built-wheel job skips the 23 tests of the repository scripts (`test_download_data.py`, 4; `test_forward_k.py`, 19, Section 5.4) and gives 1,092 passed, 31 skipped. At commit `96a1ff1` (the benchmark run) CI gave 1,092 passed, 8 skipped, 3 deselected, coverage 95.08% |
| configs | `configs/default.yaml`, sha256 `85697e02e674d753e802b72d89bfbd6b75a59ef9566896db6b84a69c5e8db3b3`; `configs/statarb_sensitivity.yaml`, sha256 `9e951fe266fec74aa5f1d7e6c6116ff3d58d3fdbc639bbe8a3d8e7c514d47b5b`; resolved copies in `results/config_resolved_{sim,real}.json` and `results/statarb_sensitivity/config_resolved_real.json` |
| seed | 0 (per-design simulation seeds, bootstrap indices and the `parallel` rule are all derived from it) |
| Python and libraries | Python 3.11.14; numpy 2.4.6, pandas 3.1.0, scipy 1.17.1, scikit-learn 1.9.1, joblib 1.6.0, matplotlib 3.11.2, PyYAML 6.0.3, requests 2.34.2 (`.venv`) |
| machine | Apple M4 Pro, 14 cores, 48 GB RAM, macOS 26.7.3 |

### 1.2 Commands

Run from the repository root, in this order. `--no-cache` makes the bench recompute everything
instead of reading `results/cache/`; the market data come from the download cache (Section 1.4).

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
.venv/bin/python results/derived/forward_k.py
# independent replays (Section 1.6)
.venv/bin/python results/derived/replay_jkp.py
.venv/bin/python results/derived/replay_statarb.py --rules
.venv/bin/python results/derived/replay_statarb.py --results results/statarb_sensitivity --tag design_check \
    statarb_w60_lag1 statarb_w60_lag0 statarb_w90_lag1 statarb_w90_lag0 statarb_w252_lag1 statarb_w252_lag0
```

Each `sim` and `real` call also rebuilds the leaderboard (`leaderboard.{csv,md}` in its output
directory). The bench logs of this run are `results/bench.log` (the `sim` and `real` calls) and
`results/statarb_sensitivity/bench.log`.

### 1.3 Runtime (wall clock)

| step | time | notes |
|---|---|---|
| `bench sim` | 4 min 38 s (bench: 277.3 s; design grid 275.0 s) | 111 designs x 20 replications x 17 rule configurations = 37,740 rule calls, 0 failures |
| `bench real`, `default.yaml` | 3 min 11 s (bench: 190.8 s) | 3 panels, 7 experiments, 0 failed, 0 skipped |
| `bench real`, `statarb_sensitivity.yaml` | 3 min 13 s (bench: 192.5 s) | 1 panel, 6 experiments, 0 failed, 0 skipped |
| derived tables | 8 s | the five table scripts; re-running them reproduces their outputs byte for byte |
| forward test | 5 s | `forward_k.py` (Section 5.4); re-running it reproduces its outputs byte for byte |
| replays | JKP 6 s; stat-arb 97 s (main, 50 columns) and about 3 min (design check, 96 columns) | single process |

### 1.4 Data

Raw files are read from the download cache `~/.cache/kfactors` (`$KFACTORS_DATA` if set). Its
`manifest.json` records URL, SHA-256 and size; all 19,023 cached files were checked against
their recorded SHA-256 (0 mismatches).

| panel | file / source | sha256 | bytes |
|---|---|---|---|
| JKP usa monthly vw_cap | `jkp/usa_all_factors_monthly_vw_cap.zip` from `jkpfactors-data.s3.amazonaws.com/public/` | `f766aa2c7db1f97594f79f9063275161b7038e936db9ea960eac6eb7ec27ca80` | 2,674,337 |
| French 100 size x B/M daily | `french/100_Portfolios_10x10_Daily_CSV.zip` from `mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/` | `8fad24e04196408125ac739f7a065c4c799d7094f53cc48f9ee34df5405a0775` | 15,805,142 |
| Binance spot 1d klines | 19,021 files `binance/data/spot/monthly/klines/<SYM>/1d/*.zip` (552 symbols) from `data.binance.vision` | combined digest `52c461ed2b33abe19fbbc1edbca95d2d279f245c307dc4bdf0d232de39d95aeb` (1) | 32,857,813 |

(1) SHA-256 of the sorted lines `relpath<TAB>sha256\n` over all `binance/` manifest entries.
The symbol listings (`~/.cache/kfactors/binance/listings/`) are not in the manifest.

The panels as built. The fingerprint (in `results/real/<panel>/panel.json`) hashes the returns,
the tradable mask, the dates, the asset ids and the frequency; both replays recompute it and
get the same value.

| panel | rows x assets | sample | missing share | fingerprint |
|---|---|---|---|---|
| `jkp_usa_monthly` | 650 x 153 | 1971-11-30 .. 2025-12-31, monthly | 0.0 | `b8bf7111882b458def72` |
| `french_100_daily` | 15,918 x 100 | 1963-07-01 .. 2026-09-30, daily (252 per year) | 0.0023 | `a431e5887d7112a1484e` |
| `binance_top100` | 1,675 x 560 | 2021-06-01 .. 2025-12-31, daily (365 per year); tradable from 2022-01-01 | 0.39 | `af0dabbb46884f18f0e2` |

Binance universe: 694 candidate USDT symbols remain after excluding 28 stablecoins, 50
leveraged tokens and 4 wrapped or staked duplicates. The panel has 560 asset ids, including 8
ticker splits (BNX_2, CVC_2, FTT_2, LUNA_2, QUICK_2, STRAX_2, SUN_2, VIDT_2) and 140 partial
last bars (delistings or migrations) that keep their return but are not tradable.

### 1.5 Run-to-run stability

Compared with the outputs of an earlier run of the same benchmark (the version committed in the
repository before these outputs), the 37,740 simulation picks (`k_hat` in
`results/sim/raw.csv`) are identical, the panel diagnostics differ only in the last
floating-point digits, the calibrated tree is unchanged, and every JKP experiment output agrees
to within 1e-14. The French and Binance experiments have no earlier outputs to compare with
(that run skipped them), so this check covers the simulations, the panel diagnostics and the
JKP experiments only.

### 1.6 Replay checks

Two scripts rebuild the realised return series of the k-curves without the kfactors engine,
model or strategies; they import kfactors only to load the cached panels. They re-implement the
documented conventions in plain numpy (window and universe rule, correlation PCA with the sign
convention, the strategy formulas, timing with lag, the cost charge, the carried stat-arb
positions) and compare every column of the bench's `returns.csv`.

| replay | experiments | columns compared | max abs difference vs `returns.csv` | Sharpe ratio and oracle k |
|---|---|---|---|---|
| `replay_jkp.py` (`TangencyPCA`) | tangency_w240, tangency_w120, both also at 10 bps | 196 (k = 1..40 and 9 rule columns, x 4) | **0** (bit-identical) | annualised Sharpe identical for all 196; oracle k 38 / 33 / 38 / 18 as in the bench |
| `replay_statarb.py --rules` (`ResidualReversion`) | statarb_w60, statarb_w90 | 50 (k = 0..15 and 9 rule columns, x 2) | **0** (bit-identical) | net and gross Sharpe identical; oracle k 0 in both |
| `replay_statarb.py`, design check | the six designs of Section 4 | 96 (k = 0..15, x 6) | **0** (bit-identical) | net Sharpe identical; oracle k 0 in all six |

What the replays do and do not check:

* Fixed-k columns are rebuilt from scratch. Rule columns are rebuilt from the k path that the
  bench recorded in `k_used.csv`, so the replays check the walk-forward and the strategies for
  those paths but do not re-run the selection rules.
* The bootstrap intervals and the oracle sets are not replayed.
* The replays use the same numpy routines as the package (`svd`, `lstsq`, `solve`), which is
  why the agreement is exact. They confirm that the code does what its documentation says (no
  timing look-ahead, correct universe, costs and position carry-over); they do not test whether
  those conventions are the right ones.
* For `k = 0` the stat-arb replay also measures the market exposure of the unhedged book
  (used in Section 3.4). Per-column results: `results/derived/replay_jkp.csv`,
  `replay_statarb.csv`, `replay_statarb_design_check.csv`.

## 2. Simulations (H1)

Design grid `kfactors.sim.design_grid("default")`: 111 designs x 20 replications = 2,220
panels; `kmax = 10`; correlation matrix. The families:

| family | designs | true k | what varies |
|---|---|---|---|
| pervasive | 36 | 4 | 6 noise types x 6 shapes; factor strengths (5, 3, 2, 1.5); factor eigenvalues grow with p |
| spiked | 36 | 4 | same layout; bounded population spikes (Johnstone's spiked covariance model) |
| market | 18 | 4 | a dominant market factor plus 3 weaker ones; noise gauss, t(3), hetero; n = 250 |
| weak | 12 | 4 | spikes (25, 9, 4, `r sqrt(p/n)`), r in {0.5, 1, 1.5, 2} around the BBP threshold; n = 250 |
| null | 9 | 0 | pure noise (gauss, t(3), GARCH); n = 250 |

Shapes: (n, p) in {(100, 40), (100, 100), (100, 250), (250, 100), (250, 250), (250, 625)},
that is p/n in {0.4, 1, 2.5}. Noise types: Gaussian, t(3), AR(1) 0.5, AR(1) 0.9, GARCH(1,1),
heteroskedastic. Scores: exact % (`k_hat == k_true`), MAE and bias of `k_hat - k_true`.
Sources: `results/leaderboard.md`, `results/sim/accuracy.csv`, `results/derived/sim_*.csv`.

### 2.1 Pooled leaderboard

All 2,220 panels per rule configuration, 0 failed calls; ranked by MAE.

| rank | rule | exact % | MAE | bias |
|---|---|---|---|---|
| 1 | onatski | 55.3 | **0.776** | -0.743 |
| 2 | parallel(null=circular) | 56.8 | 0.801 | -0.073 |
| 3 | parallel(devolatilize=true, null=circular) | 59.2 | 0.833 | +0.034 |
| 4 | parallel(null=block) | 57.1 | 0.871 | +0.238 |
| 5 | mp_market | **59.6** | 1.046 | +0.601 |
| 6 | parallel | 56.0 | 1.101 | +0.489 |
| 7 | mp | 43.8 | 1.125 | +0.088 |
| 8 | parallel(devolatilize=true) | 57.4 | 1.140 | +0.622 |
| 9 | bai_ng(criterion=PC_p1) | 40.0 | 1.656 | -0.051 |
| 10 | gavish_donoho | 42.2 | 1.670 | +0.572 |
| 11 | bai_ng(criterion=IC_p1) | 39.1 | 1.770 | -0.473 |
| 12 | bai_ng (IC_p2) | 36.4 | 1.903 | -0.606 |
| 13 | ahn_horenstein(stat=GR) | 35.3 | 1.937 | -1.917 |
| 14 | ahn_horenstein (ER) | 32.0 | 2.110 | -2.104 |
| 15 | mp(noise=median) | 26.4 | 3.049 | +2.865 |
| 16 | kaiser | 0.0 | 6.156 | +6.156 |
| 17 | variance_share | 0.0 | 6.324 | +6.324 |

### 2.2 Exact % by design family

| rule | market | null | pervasive | spiked | weak |
|---|---|---|---|---|---|
| onatski | 71.9 | 98.3 | **76.4** | 28.2 | 16.2 |
| parallel(null=circular) | 50.3 | 94.4 | 72.6 | 44.4 | 27.9 |
| parallel(devolatilize=true, null=circular) | 55.3 | 98.3 | 74.9 | **45.7** | 29.2 |
| parallel(null=block) | 50.3 | 94.4 | 73.2 | 44.3 | 29.2 |
| mp_market | **85.0** | 92.8 | 70.7 | 38.8 | 25.8 |
| parallel | 50.3 | 95.6 | 73.6 | 40.7 | 27.9 |
| mp | 49.7 | 92.8 | 68.8 | 15.8 | 7.1 |
| parallel(devolatilize=true) | 58.3 | 98.3 | 70.6 | 42.8 | 30.0 |
| bai_ng(criterion=PC_p1) | 49.7 | **100.0** | 66.0 | 7.4 | 0.0 |
| gavish_donoho | 58.3 | **100.0** | 64.6 | 11.4 | 0.0 |
| bai_ng(criterion=IC_p1) | 48.6 | **100.0** | 70.6 | 0.8 | 0.0 |
| bai_ng | 47.8 | **100.0** | 63.2 | 0.3 | 0.0 |
| ahn_horenstein(stat=GR) | 46.1 | **100.0** | 60.0 | 0.8 | 0.0 |
| ahn_horenstein | 40.6 | **100.0** | 53.1 | 0.3 | 0.0 |
| mp(noise=median) | 17.5 | 91.1 | 0.6 | 33.3 | **48.3** |
| kaiser | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| variance_share | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

### 2.3 Exact % by noise type

| rule | gauss | t3 | garch | hetero | ar1-0.5 | ar1-0.9 |
|---|---|---|---|---|---|---|
| onatski | 54.2 | 79.8 | 77.3 | 51.7 | 45.8 | 2.9 |
| parallel(null=circular) | 53.9 | 71.9 | 80.7 | 57.2 | 60.0 | 4.6 |
| parallel(devolatilize=true, null=circular) | 57.4 | 77.9 | 82.0 | 58.1 | **62.9** | 0.8 |
| parallel(null=block) | 54.5 | 72.1 | 82.7 | 58.1 | 58.3 | 2.9 |
| mp_market | **62.1** | **88.6** | **83.3** | **61.7** | 28.8 | 0.0 |
| parallel | 54.1 | 73.3 | 82.3 | 57.8 | 51.2 | 0.0 |
| mp | 37.7 | 58.3 | 57.7 | 41.7 | 53.3 | **11.2** |
| parallel(devolatilize=true) | 59.2 | 79.5 | **83.3** | 59.2 | 36.2 | 0.0 |
| bai_ng(criterion=PC_p1) | 34.7 | 54.8 | 57.0 | 49.7 | 32.5 | 0.0 |
| gavish_donoho | 40.2 | 67.4 | 65.0 | 45.3 | 12.9 | 0.0 |
| bai_ng(criterion=IC_p1) | 34.7 | 55.5 | 56.3 | 35.3 | 46.2 | 0.0 |
| bai_ng | 33.0 | 52.9 | 53.3 | 31.7 | 39.6 | 0.0 |
| ahn_horenstein(stat=GR) | 33.0 | 51.4 | 52.7 | 32.8 | 30.0 | 0.8 |
| ahn_horenstein | 30.9 | 48.6 | 47.3 | 28.1 | 24.2 | 0.4 |
| mp(noise=median) | 38.6 | 33.6 | 41.3 | 18.6 | 0.0 | 0.0 |
| kaiser | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| variance_share | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

### 2.4 Best rule per regime

Best rule by exact % (MAE in brackets), with `onatski` for reference. Source:
`results/derived/sim_best_by_family_noise.csv`, `sim_best_by_family_regime.csv`,
`sim_best_by_noise.csv`.

| regime | best rule (exact %, MAE) | onatski (exact %, MAE) |
|---|---|---|
| pervasive, gauss | gavish_donoho (98.3, 0.017) | 95.0, 0.058 |
| pervasive, t3 | gavish_donoho (97.5, 0.025) | 91.7, 0.092 |
| pervasive, garch | mp_market (100, 0) | 96.7, 0.042 |
| pervasive, hetero | mp_market (90.0, 0.108) | 85.0, 0.267 |
| pervasive, ar1-0.5 | bai_ng(criterion=IC_p1) (90.0, 0.100) | 84.2, 0.275 |
| pervasive, ar1-0.9 | mp (13.3); lowest MAE onatski (1.95) | 5.8, 1.95 |
| spiked, gauss | parallel(devolatilize=true) (66.7, 0.342) | 45.0, 0.758 |
| spiked, t3 | mp_market (71.7, 0.283) | 55.8, 0.558 |
| spiked, garch | parallel(devolatilize=true) and parallel(null=block) tie at 65.8 | 46.7, 0.717 |
| spiked, hetero | mp(noise=median) (41.7, 0.658) | 14.2, 1.425 |
| spiked, ar1-0.5 | parallel(devolatilize=true, null=circular) (39.2, 1.025) | 7.5, 1.833 |
| spiked, ar1-0.9 | mp (9.2); lowest MAE ahn_horenstein(stat=GR) (3.31) | 0.0, 3.50 |
| market, pervasive | 6 rules tie at 100 (mp_market and the five parallel variants) | 97.8, 0.039 |
| market, spiked | mp_market (70.0, 0.317) | 46.1, 0.694 |
| weak (spiked, gauss) | mp(noise=median) (48.3, 0.558), see below | 16.2, 0.867 |
| null (k = 0) | 6 rules tie at 100 (three bai_ng, two ahn_horenstein, gavish_donoho) | 98.3, 0.033 |

Further observations:

* **Weak family.** The fourth spike is `r sqrt(p/n)`; for r <= 1 it is asymptotically
  invisible in the spectrum. There `onatski` returns 3 in 98.3% of the panels, which is right
  about detectability but scored as wrong. Above the threshold it is under-powered: at
  r = 1.5 / 2 it still returns 3 in 81.7% / 45.0% of the panels. `mp(noise=median)` returns 4
  in 18.3 / 36.7 / 65.0 / 73.3% of the panels for r = 0.5 / 1 / 1.5 / 2; for r <= 1 those hits
  are over-counts that happen to land on 4 (`results/derived/sim_weak_by_bbp.csv`).
* **AR(1) 0.9 noise.** No rule exceeds 11.2% exact pooled over the AR(1) 0.9 panels, or 13.3% in
  any family x noise cell.
* **Kaiser and variance share** return `kmax = 10` on 91% and 100% of the panels (0% exact
  everywhere).
* **Warnings.** 1,481 of 37,740 calls warned: 740 each for the two circular-null `parallel`
  variants (`p > 2n`, columns share shifts, as documented) and one `onatski` non-convergence.

The per-panel oracle (the best rule in hindsight for each panel) reaches 77.9% exact and MAE
0.330, against 55.3% and 0.776 for the best single rule. The calibration of a rule chooser on
these panels is reported with H3 in Section 5.2.

## 3. Real data: what does the choice of k cost? (H2)

For each use, a walk-forward backtest is run for every fixed `k` of a grid and for every rule
(the rule chooses `k` inside every estimation window). Terms used in the tables:

* **oracle k**: the fixed `k` with the best out-of-sample metric (best in hindsight; not
  available ex ante).
* **oracle set**: the smallest set of `k` that covers at least 90% of the bootstrap argmax
  draws (1,000 stationary-bootstrap draws with indices shared across all configurations).
* **in set**: the rule's median `k` over the decisions lies in the oracle set.
* **regret**: metric(oracle k) - metric(rule); the 90% interval is *paired* (percentiles of the
  per-draw differences on the shared bootstrap indices). The bracketed metric intervals are
  marginal 90% intervals.

All nine rules run with their default options. Rules are capped at `kmax = 40` on JKP and
`kmax = 20` on the other panels. No experiment had a failed rule call, a skipped decision or
a clipped `k`.

### 3.1 What the rules detect

Median [q25, q75] of the `k` each rule chooses in the rolling windows (source:
`results/derived/real_rolling_k_iqr.csv`). These are the *detectable* numbers of factors that
the uses below are compared with.

| rule | JKP, window 240 (34 yearly windows) | JKP, window 120 (407 monthly decisions) | French 100, window 126 (753) | Binance, window 90 (209) |
|---|---|---|---|---|
| ahn_horenstein | 1 [1, 1] | 1 [1, 2] | 1 [1, 1] | 1 [1, 1] |
| onatski | 2 [1, 4] | 2 [1, 4] | 3 [2, 3] | 1 [1, 1] |
| mp | 7 [7, 7.75] | 6 [5, 6] | 2 [1, 2] | 1 [1, 1] |
| parallel | 8 [8, 9] | 7 [6, 7] | 2 [1, 2] | 1 [1, 1] |
| mp_market | 11.5 [11, 12] | 8 [8, 9] | 5 [4, 5] | 6 [5, 6] |
| bai_ng | 36 [30.25, 38.75] | 17 [14, 26] | 3 [2, 3] | 1 [1, 1] |
| gavish_donoho | 40 [40, 40] | 30 [29, 32] | 5 [3, 8] | 7 [6, 9] |
| kaiser | 18 [17, 20] | 18 [16, 19] | 6 [4, 10] | 14 [12, 17] |
| variance_share | 18 [18, 23] | 18 [13, 19] | 20 [14, 20] | 20 [20, 20] |

On JKP at window 240, `gavish_donoho` sits at the cap of 40 in every window, while `bai_ng`
ranges from 20 to 40 and reaches the cap in some windows (4 of 34; Sections 3.2 and 7). The
number of eigenvalues above the
Laloux (market-adjusted Marchenko-Pastur) edge has the same medians as `mp_market`
(11.5 / 5 / 6 on JKP / French / Binance; `results/derived/spectrum_rolling_summary.csv`).

### 3.2 Pricing: JKP factor zoo (`TangencyPCA`)

Strategy: tangency portfolio of the first `k` PC portfolios of 153 JKP US monthly factors
(Kozak, Nagel and Santosh 2018, 2020), `sum |w| = 1`. Walk-forward: estimation window 240 or 120
months, monthly rebalancing, lag 0, correlation PCA, `k_grid = 1..40`. Out-of-sample period:
407 months, 1992-02 .. 2025-12, the same for all four experiments. Metric: annualised Sharpe
ratio, gross and net of 10 bps per unit of turnover across factor weights. Sources:
`results/real/jkp_usa_monthly/experiments/tangency_w{240,120}{,_cost10}/`.

**Gross (0 bps)**

| | window 240 | window 120 |
|---|---|---|
| oracle k | **38** | **33** |
| oracle set | {23, 27, 29, 30, 31, 36, 38, 40} | {18, 19, 26, 32, 33, 36, 40} |
| share of bootstrap draws with this argmax | 0.49 | 0.27 |
| Sharpe at oracle [90%] | 1.861 [1.542, 2.228] | 1.869 [1.505, 2.253] |
| fixed-k Sharpe, k = 1 / 2 / 5 / 10 / 20 / 40 | 0.09 / 0.18 / 1.04 / 1.15 / 1.60 / 1.82 | 0.10 / 0.05 / 0.75 / 1.18 / 1.70 / 1.81 |

| rule | w240: median k (mean) | Sharpe [90%] | in set | regret [90% paired] | w120: median k (mean) | Sharpe [90%] | in set | regret [90% paired] |
|---|---|---|---|---|---|---|---|---|
| ahn_horenstein | 1 (1.16) | 0.067 [-0.283, 0.446] | no | 1.794 [1.303, 2.219] | 1 (1.45) | 0.156 [-0.079, 0.409] | no | 1.713 [1.258, 2.137] |
| onatski | 2 (2.85) | 0.096 [-0.289, 0.583] | no | 1.765 [1.206, 2.222] | 2 (2.61) | 0.242 [0.002, 0.496] | no | 1.627 [1.179, 2.042] |
| mp | 7 (7.29) | 1.164 [0.830, 1.525] | no | 0.698 [0.420, 0.960] | 6 (5.68) | 0.917 [0.645, 1.226] | no | 0.952 [0.583, 1.297] |
| parallel | 8 (8.52) | 1.149 [0.812, 1.508] | no | 0.713 [0.419, 0.974] | 7 (6.65) | 0.998 [0.678, 1.321] | no | 0.871 [0.547, 1.211] |
| mp_market | 11 (11.16) | 1.127 [0.769, 1.535] | no | 0.734 [0.460, 0.974] | 8 (8.27) | 0.946 [0.604, 1.286] | no | 0.923 [0.628, 1.243] |
| kaiser | 18 (18.25) | 1.594 [1.214, 1.990] | no | 0.267 [0.031, 0.492] | 18 (17.90) | 1.685 [1.359, 2.032] | **yes** | 0.185 [-0.015, 0.405] |
| variance_share | 18 (19.77) | 1.592 [1.216, 1.960] | no | 0.269 [0.051, 0.479] | 18 (17.09) | 1.684 [1.359, 2.030] | **yes** | 0.186 [-0.030, 0.421] |
| bai_ng | 36 (33.38) | 1.762 [1.445, 2.120] | **yes** | 0.099 [-0.007, 0.199] | 17 (19.36) | 1.592 [1.280, 1.922] | no | 0.278 [0.094, 0.474] |
| gavish_donoho | 40 (40.00) | 1.823 [1.478, 2.190] | **yes** | 0.038 [-0.030, 0.095] | 30 (30.05) | 1.816 [1.427, 2.201] | no | 0.053 [-0.055, 0.171] |

**Net of 10 bps per unit of turnover**

| | window 240 | window 120 |
|---|---|---|
| oracle k | **38** | **18** |
| oracle set | {17, 23, 28, 29, 30, 31, 36, 38, 40} | {13, 14, 15, 17, 18, 19, 26, 32, 33, 36} |
| share of bootstrap draws with this argmax | 0.39 | 0.23 |
| Sharpe at oracle [90%] | 1.712 [1.388, 2.084] | 1.595 [1.249, 1.963] |
| fixed-k Sharpe, k = 1 / 2 / 5 / 10 / 20 / 40 | 0.08 / 0.17 / 1.02 / 1.07 / 1.50 / 1.66 | 0.07 / 0.02 / 0.69 / 1.07 / 1.53 / 1.45 |

| rule | w240: median k (mean) | Sharpe [90%] | in set | regret [90% paired] | w120: median k (mean) | Sharpe [90%] | in set | regret [90% paired] |
|---|---|---|---|---|---|---|---|---|
| ahn_horenstein | 1 (1.16) | 0.061 [-0.290, 0.442] | no | 1.651 [1.145, 2.078] | 1 (1.45) | 0.132 [-0.103, 0.383] | no | 1.463 [1.044, 1.867] |
| onatski | 2 (2.85) | 0.072 [-0.306, 0.559] | no | 1.640 [1.077, 2.098] | 2 (2.61) | 0.188 [-0.056, 0.434] | no | 1.407 [1.002, 1.787] |
| mp | 7 (7.29) | 1.124 [0.794, 1.483] | no | 0.588 [0.306, 0.844] | 6 (5.68) | 0.868 [0.591, 1.175] | no | 0.728 [0.412, 1.014] |
| parallel | 8 (8.52) | 1.094 [0.758, 1.445] | no | 0.618 [0.317, 0.882] | 7 (6.65) | 0.909 [0.589, 1.239] | no | 0.686 [0.417, 0.943] |
| mp_market | 11 (11.16) | 1.051 [0.694, 1.452] | no | 0.661 [0.386, 0.900] | 8 (8.27) | 0.863 [0.530, 1.202] | no | 0.732 [0.477, 1.001] |
| kaiser | 18 (18.25) | 1.501 [1.117, 1.898] | no | 0.211 [-0.027, 0.435] | 18 (17.90) | 1.525 [1.197, 1.874] | **yes** | 0.070 [0.010, 0.136] |
| variance_share | 18 (19.77) | 1.480 [1.101, 1.853] | no | 0.231 [0.006, 0.439] | 18 (17.09) | 1.518 [1.190, 1.858] | **yes** | 0.077 [-0.012, 0.175] |
| bai_ng | 36 (33.38) | 1.573 [1.253, 1.931] | **yes** | 0.138 [0.035, 0.243] | 17 (19.36) | 1.395 [1.074, 1.720] | **yes** | 0.200 [0.075, 0.342] |
| gavish_donoho | 40 (40.00) | 1.662 [1.319, 2.034] | **yes** | 0.049 [-0.017, 0.109] | 30 (30.05) | 1.498 [1.102, 1.888] | no | 0.097 [-0.112, 0.310] |

Reading:

* The useful `k` for pricing is large: the oracle is 18-38 and the oracle sets span 13-40. The
  Sharpe ratio climbs steeply up to about k = 14-17 (window 240) or k = 12 (window 120) and then
  rises slowly into a broad plateau. The location of the optimum is weakly identified: the
  oracle is the bootstrap argmax in only 23-49% of the draws, and the sets are not contiguous.
* The five rules that detect structure in the spectrum (`ahn_horenstein`, `onatski`, `mp`,
  `parallel`, `mp_market`) choose 1-11 factors. None is in any oracle set, and their paired
  regret intervals exclude 0 in all four experiments (regret 0.59-1.79 Sharpe units).
* The rules of thumb (`kaiser`, `variance_share`, both 18) land in the set at window 120, gross
  and net, and have a regret of 0.07-0.27.
* `bai_ng` and `gavish_donoho` come closest at window 240 (regret 0.04-0.14), but this is weak
  evidence that 36-40 factors are detectable. `gavish_donoho` sits at the cap of 40 in 406 of
  the 407 decisions, so its in-set status follows from the cap, not from detection. `bai_ng` is
  unstable: median 36 at window 240 but 17 at window 120; 33 on the latest full window but
  11-21 across the `report()` bootstrap draws (5-95%: 13-19; Section 5.1), which keep only
  about 152 of the 240 distinct rows; it reaches the cap of 40 in 57 of the 407 decisions at
  window 240. The effect of a different `kmax` was not tested.
* Costs move the optimum down at window 120 (33 gross, 18 at 10 bps) but do not change the
  pattern. Turnover rises with k (window 240: 0.03 a month at k = 1, 0.12 at k = 38; window
  120: 0.14 and 0.24 at k = 33), and the high-k portfolios have very low volatility (about 0.9%
  a year at k = 38, window 240), so their Sharpe ratios need leverage to matter.

### 3.3 Risk: Ken French 100 portfolios (`MinVariance`)

Strategy: global minimum-variance portfolio (`w = S^-1 1 / 1'S^-1 1`, shorting allowed) on the
k-factor covariance `S = B Cov(F) B' + D` with diagonal residual `D`. Walk-forward on 100 daily
size x book-to-market portfolios: window 126 days, rebalancing every 21 days, lag 0, no costs,
`k_grid = 0..20`. Out-of-sample period: 15,792 days, 1964-01-02 .. 2026-09-30. Metric:
annualised out-of-sample volatility (lower is better; the bench stores minus the volatility).
Source: `results/real/french_100_daily/experiments/minvar_w126/`.

| | value |
|---|---|
| oracle k | **7** |
| oracle set | {7, 8, 9, 11} (k = 7 is the argmax in 43% of the draws) |
| volatility at oracle [90%] | **8.93%** [8.10, 9.92] |
| fixed-k volatility, k = 0 / 1 / 2 / 3 / 5 / 7 / 9 / 11 / 15 / 20 | 15.72 / 11.79 / 10.46 / 9.28 / 9.09 / 8.93 / 8.94 / 8.96 / 9.09 / 9.26 % |

| rule | median k (mean) | volatility % [90%] | in set | regret, volatility points [90% paired] |
|---|---|---|---|---|
| ahn_horenstein | 1 (1.00) | 11.77 [10.53, 13.14] | no | +2.84 [+2.20, +3.57] |
| mp | 2 (1.70) | 10.83 [9.56, 12.33] | no | +1.90 [+1.28, +2.64] |
| parallel | 2 (1.82) | 10.68 [9.46, 12.11] | no | +1.75 [+1.16, +2.48] |
| bai_ng | 3 (2.73) | 9.26 [8.46, 10.19] | no | +0.33 [+0.21, +0.45] |
| onatski | 3 (2.79) | 9.39 [8.55, 10.37] | no | +0.46 [+0.33, +0.59] |
| mp_market | 5 (4.63) | 9.00 [8.16, 9.99] | no | +0.07 [+0.01, +0.13] |
| gavish_donoho | 5 (5.72) | 8.93 [8.10, 9.92] | no | -0.00 [-0.05, +0.04] |
| kaiser | 6 (7.76) | 9.20 [8.35, 10.20] | no | +0.27 [+0.15, +0.39] |
| variance_share | 20 (16.20) | 9.82 [8.69, 11.20] | no | +0.89 [+0.42, +1.51] |

Reading:

* The useful `k` (7, set 7-11) is above what most rules detect, but the volatility curve is
  flat between about 5 and 15, so the cost of a wrong `k` is small there and large only for
  `k <= 2`.
* `gavish_donoho` and `mp_market` (median 5) are within 0.1 volatility points of the oracle;
  `gavish_donoho`'s time-varying `k` even matches the best fixed `k` (regret -0.004 points,
  interval [-0.05, +0.04]). No rule's median `k` is in the oracle set.
* The rules that choose one or two factors cost 1.75-2.84 volatility points (20-32% more risk
  than the oracle portfolio); `onatski` and `bai_ng` (3) cost 0.33-0.46 points.

### 3.4 Trading: Binance residual stat-arb (`ResidualReversion`)

Strategy: Avellaneda and Lee (2010) s-score mean reversion on the residuals of a k-factor PCA
model (60-day residual regression and OU fit, entry at |s| > 1.25, exits at -0.50 / +0.75), each
position hedged with the k eigenportfolios, `sum |w| = 1`. Walk-forward on the point-in-time
Binance top-100 universe: PCA window 90 or 60 days, daily decisions, lag 1 (trade the day after
the signal), 10 bps per unit of turnover, `k_grid = 0..15`. With `k = 0` nothing is removed or
hedged: the strategy trades each coin's own deviations. Out-of-sample period: 1,459 days,
2022-01-03 .. 2025-12-31. Metric: annualised net Sharpe ratio (365 days a year). Sources:
`results/real/binance_top100/experiments/statarb_w{90,60}/`.

| | window 90 | window 60 |
|---|---|---|
| oracle k | **0** | **0** |
| oracle set | {0} (argmax in 99% of the draws) | {0} (98%) |
| net Sharpe at oracle [90%] | 0.046 [-0.753, 0.877] | 0.055 [-0.742, 0.794] |
| gross Sharpe at k = 0 | 0.259 | 0.275 |
| net annual return (geometric) and volatility at k = 0 | -10.3%, 51.8% | -9.1%, 50.0% |
| net Sharpe, k = 1 / 2 / 3 / 5 / 10 / 15 | -1.21 / -1.37 / -1.37 / -1.73 / -2.22 / -2.52 | -1.07 / -1.33 / -1.18 / -1.50 / -1.72 / -1.17 |
| gross Sharpe, k = 1 / 2 / 3 / 5 / 10 / 15 | -0.56 / -0.56 / -0.51 / -0.76 / -1.02 / -1.04 | -0.42 / -0.53 / -0.31 / -0.53 / -0.51 / +0.23 |
| mean turnover per day, k = 0 / 1 / 15 | 30% / 30% / 47% | 30% / 29% / 47% |

| rule | w90: median k (mean) | net Sharpe [90%] | gross Sharpe | regret [90% paired] | w60: median k (mean) | net Sharpe [90%] | gross Sharpe | regret [90% paired] |
|---|---|---|---|---|---|---|---|---|
| mp | 1 (1.18) | -1.007 [-1.770, -0.304] | -0.324 | 1.053 [0.351, 1.812] | 1 (1.09) | -0.834 [-1.592, -0.063] | -0.142 | 0.889 [0.181, 1.660] |
| parallel | 1 (1.31) | -1.066 [-1.800, -0.367] | -0.383 | 1.112 [0.421, 1.853] | 1 (1.20) | -0.869 [-1.630, -0.101] | -0.181 | 0.925 [0.218, 1.664] |
| bai_ng | 1 (1.29) | -1.087 [-1.883, -0.333] | -0.385 | 1.133 [0.412, 1.921] | 1 (1.23) | -0.980 [-1.781, -0.203] | -0.291 | 1.035 [0.339, 1.787] |
| onatski | 1 (1.35) | -1.109 [-1.896, -0.367] | -0.384 | 1.155 [0.385, 1.948] | 1 (1.36) | -0.780 [-1.571, -0.025] | -0.039 | 0.835 [0.136, 1.603] |
| ahn_horenstein | 1 (1.00) | -1.213 [-2.000, -0.434] | -0.563 | 1.259 [0.487, 2.035] | 1 (1.00) | -1.073 [-1.857, -0.293] | -0.420 | 1.129 [0.374, 1.889] |
| mp_market | 6 (5.59) | -1.757 [-2.575, -0.963] | -0.722 | 1.803 [0.916, 2.708] | 5 (4.64) | -1.472 [-2.296, -0.664] | -0.532 | 1.527 [0.740, 2.374] |
| gavish_donoho | 7 (7.45) | -1.783 [-2.582, -0.994] | -0.642 | 1.829 [0.968, 2.724] | 5 (4.78) | -1.674 [-2.518, -0.835] | -0.697 | 1.729 [0.993, 2.525] |
| kaiser | 14 (14.32) | -2.044 [-2.955, -1.231] | -0.683 | 2.091 [1.224, 2.969] | 15 (15.31) | -1.797 [-2.525, -1.113] | -0.348 | 1.852 [0.970, 2.744] |
| variance_share | 20 (19.83) | -1.560 [-2.386, -0.839] | 0.140 | 1.607 [0.735, 2.486] | 20 (18.92) | -1.471 [-2.249, -0.695] | 0.100 | 1.527 [0.509, 2.525] |

Reading:

* **The trading test failed to find a working strategy.** Every `k >= 1` loses after costs in
  both windows, and every one of their 90% net-Sharpe intervals lies below 0 (the highest upper
  bound is -0.29). Most are negative even before costs. The oracle `k = 0` is not a good
  strategy either: its net Sharpe ratio is about 0.05 with an interval from -0.75 to +0.88, and
  its compounded net return is -9% to -10% a year because of its high volatility.
* **`k = 0` is a market bet, not a residual trade.** Without a hedge the book's net exposure
  `sum w` is on average half of its gross exposure in absolute value (0.50 in both windows,
  with a changing sign), its daily gross return has a correlation of 0.77 with net exposure x
  the equal-weighted universe return, and its volatility is 50-52% a year (16-17% for k = 1).
  This market exposure explains about 60% of its daily variance (0.77 squared); its return is
  not a residual-reversion return. (Exposure figures from the replay,
  `results/derived/replay_statarb.csv`.)
* **Costs dominate.** Turnover is 29-47% of the book per day; at 10 bps that is a drag of about
  11-17% a year, which costs 0.65-1.48 Sharpe units for the hedged books (gross minus net).
* Among the rules, those that choose one factor lose the least (regret 0.84-1.26); `kaiser`
  (14-15 factors) loses the most (1.85-2.09). No rule is in the oracle set, and every rule's
  paired regret interval excludes 0.

## 4. Trading design check

Is the failure in Section 3.4 an artefact of the PCA window or of the one-day trade delay?
`configs/statarb_sensitivity.yaml` runs the same panel, strategy, `k` grid and 10 bps cost for
PCA windows of 60, 90 and 252 days (252 is the Avellaneda-Lee window) and lag 1 or lag 0
(lag 0 trades at the signal close, which is optimistic). All six designs start on the same
date, chosen so that the 252-day window is available: decisions from 2022-03-01, 1,400 (lag 1)
or 1,401 (lag 0) holding days to 2025-12-31. **This start differs from the main run
(2022-01-03, Section 3.4), so the numbers are comparable across the six designs but not exactly
with Section 3.4.** Sources: `results/statarb_sensitivity/`, tabulated by
`results/derived/trading_design_check.py` into `trading_design_check.csv` and
`trading_design_check_lag.csv`.

Cells are annualised Sharpe ratios, gross / net of 10 bps:

| PCA window, lag | oracle set | k = 0 | k = 1 | k = 2 | k = 3 | k = 5 | k = 10 | k = 15 | best net, k >= 1 | turnover per day, k = 0; k >= 1 |
|---|---|---|---|---|---|---|---|---|---|---|
| 60, 1 | {0} | +0.26 / +0.04 | -0.35 / -1.01 | -0.49 / -1.30 | -0.28 / -1.15 | -0.58 / -1.55 | -0.53 / -1.73 | +0.28 / -1.13 | -1.01 (k = 1) | 30%; 29-47% |
| 60, 0 | {0, 1} | +0.08 / -0.14 | -0.20 / -0.84 | -0.08 / -0.87 | -0.04 / -0.90 | -0.38 / -1.35 | -0.21 / -1.42 | +0.02 / -1.37 | -0.84 (k = 1) | 30%; 29-47% |
| 90, 1 | {0} | +0.21 / -0.01 | -0.53 / -1.18 | -0.54 / -1.35 | -0.46 / -1.31 | -0.80 / -1.77 | -1.01 / -2.21 | -0.98 / -2.46 | -1.18 (k = 1) | 30%; 30-47% |
| 90, 0 | {0, 2, 3} | -0.05 / -0.27 | -0.23 / -0.87 | +0.12 / -0.68 | +0.14 / -0.73 | -0.62 / -1.58 | -0.32 / -1.45 | -0.81 / -2.27 | -0.68 (k = 2) | 30%; 30-47% |
| 252, 1 | {0} | +0.15 / -0.08 | -0.43 / -1.09 | -0.47 / -1.24 | -0.39 / -1.24 | -0.95 / -1.95 | -0.66 / -1.94 | -0.15 / -1.66 | -1.09 (k = 1) | 30%; 30-48% |
| 252, 0 | {0} | +0.21 / -0.01 | -0.28 / -0.93 | -0.06 / -0.81 | -0.21 / -1.08 | -0.45 / -1.45 | -0.64 / -1.91 | +0.01 / -1.50 | -0.81 (k = 2) | 30%; 30-48% |

Gross Sharpe gain from trading at the signal close (lag 0 minus lag 1), averaged over k = 1..15:

| PCA window | mean gain | range over k | k with a gain |
|---|---|---|---|
| 60 | +0.24 | -0.26 .. +0.65 | 13 of 15 |
| 90 | +0.50 | +0.16 .. +0.87 | 15 of 15 |
| 252 | +0.30 | +0.03 .. +0.57 | 15 of 15 |

Reading:

* **No design makes any `k >= 1` profitable after costs.** The best net Sharpe ratio for
  `k >= 1` in any design is -0.68 (window 90, lag 0, k = 2). Every oracle set contains 0. At
  lag 1 every 90% net-Sharpe interval of `k >= 1` lies below 0. At lag 0 the intervals of some
  `k >= 1` reach slightly above zero (up to +0.23 at window 90, +0.05 at window 60, +0.04 at
  window 252), and the oracle sets at windows 60 and 90 include `k = 1` or `k = 2, 3`, so there
  the loss is a point estimate only.
* Same-day trading helps the hedged books by about +0.2 to +0.5 gross Sharpe on average, so the
  one-day delay costs part of the reversion signal. Even so, only 6 of the 90 (design, k >= 1)
  combinations have a positive gross Sharpe ratio (at most +0.28: window 60, lag 1, k = 15;
  five more at lag 0, at most +0.15), and none survives the 10 bps cost.
* A longer PCA window (252 days) does not help either.
* Turnover hardly depends on the design (30% a day at k = 0, 29-48% for k >= 1).

## 5. Can simple statistics pick the rule? (H3)

### 5.1 What `report()` recommends

`report(X)` measures diagnostics of the latest window of each panel (dimension ratio, spike share,
eigenvalue gap ratio, autocorrelation, kurtosis, variance dispersion) and walks the packaged
heuristic decision table to recommend one rule. Settings: `n_boot = 200` (stationary bootstrap,
distinct rows only), `kmax = 40` on JKP and 20 elsewhere. Sources: `results/real/<panel>/report.{md,json}`.

| panel | latest window (n x p) | recommendation | k | bootstrap median, P(k* = k) | decision path |
|---|---|---|---|---|---|
| JKP | 2006-01 .. 2025-12 (240 x 153) | onatski | 2 | 2, 0.75 | mean_abs_acf1 0.093 <= 0.2; gap_ratio_1 1.25 <= 4; spike_share 0.281 <= 0.3; p/n 0.64 <= 1 -> default onatski |
| French 100 | 2026-04-01 .. 2026-09-30 (126 x 99) | onatski | 1 | 2, 0.47 | gap_ratio_1 5.90 > 4 (dominant market mode) -> onatski |
| Binance | 2025-10-03 .. 2025-12-31 (90 x 92) | onatski | 3 | 2, 0.255 | gap_ratio_1 18.43 > 4 (dominant market mode) -> onatski |

Every rule on the same latest windows: full-window k (bootstrap median; 5-95% range).
Source: `results/real/<panel>/report_rules.csv`.

| rule | JKP | French 100 | Binance |
|---|---|---|---|
| ahn_horenstein | 2 (2; 2-2) | 1 (1; 1-1) | 1 (1; 1-1) |
| onatski | 2 (2; 2-6) | 1 (2; 1-6) | 3 (2; 1-3) |
| mp | 7 (6; 6-7) | 3 (3; 2-4) | 1 (1; 1-1) |
| parallel | 9 (8; 7-9) | 4 (4; 3-4) | 1 (1; 1-1) |
| mp_market | 10 (9; 8-9) | 6 (6; 5-6) | 7 (5; 4-6) |
| bai_ng | 33 (15; 13-19) | 4 (4; 2-4) | 1 (1; 1-2) |
| gavish_donoho | 40 (39; 34-40) | 10 (8; 7-9) | 13 (6; 3-8) |
| kaiser | 20 (19; 18-20) | 13 (15; 13-17) | 13 (12; 11-16) |
| variance_share | 23 (21; 20-22) | 20 (20; 20-20) | 20 (17; 14-20) |

The bootstrap draws keep distinct rows only (on average 152.5 / 81.9 / 57.5 of 240 / 126 / 90
rows), so most of the larger counts shift down in the draws (for example `bai_ng` 33 to a
median of 15 on JKP, `gavish_donoho` 13 to 6 and `mp_market` 7 to 5 on Binance); `kaiser` on
French shifts up (13 to 15). P(k* = k) measures the stability of `k`
under resampling, not a sampling distribution centred on the estimate.

### 5.2 Calibrating the rule choice on simulations

`bench sim --calibrate` fits a CART tree (`max_depth = 3`, `min_samples_leaf = 5`) on seven
diagnostics of the 2,220 simulated panels; the target is the rule with the smallest
`|k_hat - k_true|` on each panel. It is written to `results/sim/decision_table.json` and **not
installed**: `report()` keeps the packaged heuristic table. The tree picks `onatski` in four of
its six leaves (2,152 of 2,220 panels); the other leaves are `parallel(null=block)` (5 panels)
and `mp` (63 panels with `spike_share > 0.247`, `p/n <= 0.70`, `mean_abs_acf1 > 0.275`).
Scored as a k estimator on the simulated panels (source:
`results/derived/sim_decision_table_eval.csv`):

| selector | exact % | MAE | exact %: market / null / pervasive / spiked / weak |
|---|---|---|---|
| calibrated tree, in-sample | 56.4 | 0.746 | 71.9 / 98.3 / 78.2 / 29.7 / 16.2 |
| calibrated tree, leave-one-family-out | 55.0 | **0.890** | 71.9 / 98.3 / 75.6 / 28.2 / 16.2 |
| best single rule by MAE: onatski | 55.3 | **0.776** | 71.9 / 98.3 / 76.4 / 28.2 / 16.2 |
| best single rule by exact %: mp_market | 59.6 | 1.046 | 85.0 / 92.8 / 70.7 / 38.8 / 25.8 |
| packaged heuristic table (`report()` default) (1) | 60.6 | 0.860 | 71.9 / 98.3 / 75.6 / 42.2 / 25.8 |
| per-panel oracle (best rule in hindsight) | 77.9 | 0.330 | |

(1) Not an out-of-sample score: the packaged table was tuned partly on runs of the same design
grid (`meta.revisions` in `src/kfactors/resources/decision_table.json`).

Label accuracy of the tree (pick = target rule): 0.718 in-sample, 0.639 leave-one-family-out
(market 0.769, null 0.983, pervasive 0.661, spiked 0.479, weak 0.600). The tree beats `onatski`
in-sample by only 0.03 MAE and is worse when a whole design family is held out (0.890 vs
0.776): **the calibration does not generalise across families.** Applied to the diagnostics of
the three real panels, it also recommends `onatski` (JKP: `spike_share` 0.281 > 0.247,
`p/n` 0.64 <= 0.70, `mean_abs_acf1` 0.093 <= 0.275; French and Binance: `spike_share` > 0.247,
`p/n` > 0.70).

### 5.3 Does the recommended rule pick a useful k?

For every experiment of Section 3, the recommended rule (`onatski`) against the two textbook
rules. Regret is in the units of the experiment's metric (Sharpe ratio; volatility points for
risk). Source: `results/derived/h3_useful.csv`, `h3_useful_summary.csv`.

| use / experiment | oracle set | onatski: k, in set, regret | kaiser: k, in set, regret | variance_share: k, in set, regret | best rule (regret) |
|---|---|---|---|---|---|
| pricing, w240 | {23, ..., 40} (8 values) | 2, no, 1.765 | 18, no, 0.267 | 18, no, 0.269 | gavish_donoho (0.038) |
| pricing, w120 | {18, 19, 26, 32, 33, 36, 40} | 2, no, 1.627 | 18, **yes**, 0.185 | 18, **yes**, 0.186 | gavish_donoho (0.053) |
| pricing, w240, 10 bps | {17, 23, ..., 40} (9 values) | 2, no, 1.640 | 18, no, 0.211 | 18, no, 0.231 | gavish_donoho (0.049) |
| pricing, w120, 10 bps | {13, ..., 36} (10 values) | 2, no, 1.407 | 18, **yes**, 0.070 | 18, **yes**, 0.077 | kaiser (0.070) |
| risk, minvar w126 | {7, 8, 9, 11} | 3, no, +0.46 | 6, no, +0.27 | 20, no, +0.89 | gavish_donoho (-0.004) |
| trading, statarb w90 | {0} | 1, no, 1.155 | 14, no, 2.091 | 20, no, 1.607 | mp (1.053) |
| trading, statarb w60 | {0} | 1, no, 0.835 | 15, no, 1.852 | 20, no, 1.527 | onatski (0.835) |

| use | experiments | onatski in set | kaiser in set | variance_share in set | onatski regret below both baselines |
|---|---|---|---|---|---|
| pricing | 4 | 0 | 2 | 2 | 0 |
| risk | 1 | 0 | 0 | 0 | 0 |
| trading | 2 | 0 | 0 | 0 | 2 |
| **all** | **7** | **0** | **2** | **2** | **2** |

Pooled over the seven experiments (`results/leaderboard.md`, "All experiments"), the in-set
rates are: `bai_ng` 3/7, `gavish_donoho` 2/7, `kaiser` 2/7, `variance_share` 2/7, every
detection rule 0/7.

### 5.4 Choosing k from the past part of the k-curve (forward test)

The oracle `k` of Sections 3 and 5.3 is chosen in hindsight on the period it is scored on. This
section checks whether a `k` chosen from the *past* part of the use's own k-curve holds up on
later data. `results/derived/forward_k.py` reads the saved fixed-`k` return series of every
experiment (`returns.csv`; the benchmark is not re-run). At every decision date the forward rule
takes the fixed `k` with the best metric on the returns realised up to that date (expanding
window from the first test row; exact ties go to the smaller `k`), holds it for the next holding
period and earns the saved return of that fixed-`k` strategy over it. A decision at row `t` sees
rows `<= t`, as in the engine; the script checks this against the dates of every decision. The
forward rule starts after a warm-up of 60 months (pricing), 252 days (risk) or 180 days
(trading), and every comparison below is on exactly its holding rows. The oracle `k` here is the
best fixed `k` on those rows, in hindsight. Intervals are 90%, from the same paired bootstrap as
the k-curves. Sources: `results/derived/forward_k.{csv,md}`, `forward_k_paths.csv` (the chosen
`k` at every decision).

| use / experiment | forward | oracle k: metric (same rows) | regret [90%] | forward - onatski [90%] | forward - best rule in hindsight [90%] | chosen k: median [IQR], switches |
|---|---|---|---|---|---|---|
| pricing, w240 | 1.570 | 38: 1.663 | +0.093 [-0.006, +0.191] | +1.571 [+1.055, +2.057] | gavish_donoho: -0.035 [-0.149, +0.080] | 38 [28, 38], 15 of 346 |
| pricing, w120 | 1.507 | 33: 1.673 | +0.166 [+0.018, +0.341] | +1.296 [+0.901, +1.697] | gavish_donoho: -0.065 [-0.245, +0.095] | 33 [26, 36], 30 of 346 |
| pricing, w240, 10 bps | 1.344 | 38: 1.518 | +0.174 [+0.042, +0.307] | +1.371 [+0.849, +1.874] | gavish_donoho: -0.106 [-0.253, +0.038] | 31 [28, 38], 29 of 346 |
| pricing, w120, 10 bps | 1.166 | 18: 1.374 | +0.208 [+0.113, +0.306] | +1.002 [+0.604, +1.388] | kaiser: -0.139 [-0.250, -0.027] | 18 [18, 23], 46 of 346 |
| risk, minvar w126 | 9.02% | 7: 8.99% | +0.02 [-0.01, +0.05] | +0.44 [+0.31, +0.57] | gavish_donoho: -0.03 [-0.07, +0.02] | 4 [4, 7], 11 of 739 |
| trading, statarb w60 | -0.115 | 0: -0.041 | +0.073 [-0.019, +0.192] | +0.856 [+0.143, +1.545] | onatski: +0.856 [+0.143, +1.545] | 0 [0, 0], 5 of 1,277 |
| trading, statarb w90 | -0.242 | 0: -0.242 | 0 (identical to `k` = 0) | +1.128 [+0.390, +1.873] | mp: +1.019 [+0.306, +1.726] | 0 [0, 0], 0 of 1,277 |

Units are net Sharpe ratio for pricing and trading and annualised volatility (points) for risk.
Differences are signed so that a positive number means the forward rule is better (for risk:
lower volatility). Regret = metric of the oracle `k` minus metric of the forward rule.

* **Against `report()`'s recommended rule** (`onatski`), the forward rule is better in all 7
  tests, and every interval excludes 0. It is also better than the best *detection* rule of each
  test (intervals exclude 0) in the four pricing and the two trading tests; in risk it ties
  `mp_market` (+0.04 [-0.01, +0.11] points).
* **Against the best `k` in hindsight**, it loses 0.09-0.21 Sharpe units in pricing (the interval
  excludes 0 in three of the four tests) and is within 0.02 volatility points in risk. Its chosen
  `k` sits in the region the hindsight k-curves point to: pricing medians 18-38, and 75-94% of the
  pricing decisions fall in the full-sample oracle set. In risk the median is 4, outside the
  oracle set {7, 8, 9, 11} and just below the flat part of the volatility curve (about 5 to 15,
  Section 3.3); from 2001 on it chose `k` = 5-8, and over the scored rows it ends within 0.02
  volatility points of the best `k`.
* **Against the best rule picked in hindsight**, it is not better in any pricing or risk test, and
  it is worse at w120 with 10 bps (kaiser, interval excludes 0). Picking that rule needs
  hindsight; the forward rule does not.
* **Trading.** The forward rule settles on `k` = 0 (no hedge), the best fixed `k` of these rows,
  but its net Sharpe ratio is still negative: it does not make the strategy work.
* **Robustness.** Trailing windows (60 or 120 months for pricing, 252 or 1,260 days for risk, 90 or
  365 days for trading) switch `k` more often and do worse than the expanding window in all 7
  tests; they still beat `onatski`, with intervals excluding 0 in 12 of the 14 runs (not with the
  90-day trailing window in either trading test). Dropping the last known row changes little.
* **Switching costs are not in the saved returns.** When the forward rule switches `k`, the saved
  net return of the new `k` charges the turnover from that strategy's own previous book, not from
  the book that was held. The weights are not saved, so this cost is unknown; a worst-case bound
  of 2 x cost per switch lowers the net Sharpe ratio from 1.344 to 1.137 (w240, 10 bps) and from
  1.166 to 0.873 (w120, 10 bps).

The test removes look-ahead only from the choice of `k`. The JKP fixed-`k` returns still use
factor signs known afterwards (Section 7); the `k` grids, `kmax`, windows, strategies and
warm-up were chosen after the full-sample k-curves had been seen; and there is no correction for
multiple testing across the 7 tests and 9 rules.

## 6. Answers to H1-H3

**H1: no rule is always right, even when the true k is known. Supported.** The best rule
changes with the regime (Section 2.4): `gavish_donoho` for pervasive Gaussian or t factors,
`mp_market` with a dominant market factor or heavy tails, `parallel` variants for spiked factors
and AR(1) 0.5 noise, `mp(noise=median)` near the detection threshold. The pooled winners fail
somewhere: `onatski` (lowest MAE, 0.776) is exact in only 28% of spiked and 16% of weak-factor
panels, `mp_market` (highest exact %, 59.6) gets 0-29% under AR(1) noise, and no rule is exact
in more than 11.2% of the AR(1) 0.9 panels (13.3% in the best family). Kaiser and the variance
share are never right. Choosing the best rule per panel in hindsight would cut the MAE from
0.776 to 0.330.

**H2: the detectable k is not the useful k. Supported for pricing, weakly for risk; the trading
test does not inform it.** The direction of the gap differs across the three use/panel pairs.
Pricing needs many more factors (oracle 18-38) than the five detection rules find (1-11); their
regret is 0.59-1.79 Sharpe units with paired intervals that exclude 0. For risk, the oracle is
7 (set 7-11) against 1-5 detected and no rule's median `k` is in the oracle set, but
`gavish_donoho` and `mp_market` come within 0.07 volatility points of the oracle: the
volatility curve is flat between about 5 and 15, so only the rules that choose one or two
factors cost much (+1.75 to +2.84 volatility points). For trading, the best `k` is 0 (no
hedge) while every rule chooses at least 1, but that is an unhedged market bet with a Sharpe
ratio indistinguishable from 0, and no `k >= 1` is profitable after costs in the main run (two
windows) or in any of the six design-check variants. The result reflects the strategy rather
than `k`.

**H3: simple statistics of the data can tell us which rule to trust. Not supported in the form
tested.** `report()` recommends `onatski` on all three panels (both with the packaged table and
with the calibrated tree); that rule's median `k` is in 0 of the 7 oracle sets, against 2 of 7
for Kaiser and the variance share (both at JKP window 120). It has a lower regret than both
textbook rules only in trading, where every choice loses. In simulations, a tree that chooses
the rule from seven diagnostics does not generalise across design families (MAE 0.890 against
0.776 for `onatski` alone). The diagnostics describe the panel, not the use. Because the
useful `k` differed across the three use/panel pairs (H2), one recommendation per panel may not
fit every use of that panel; this is an argument, not a measured result, since no panel was
tested under more than one use. The results suggest checking the k-curve of the intended use on
past data rather than trusting a detection rule. A forward test that chooses `k` without
look-ahead (Section 5.4) supports this in part: choosing `k` from the past part of the use's own
k-curve beat `onatski` in all 7 tests and the best detection rule in 6 of 7, but it did not beat
the best rule picked in hindsight in pricing or risk, lost 0.09-0.21 Sharpe units to the best `k`
in hindsight in pricing, and did not make the trading strategy profitable. `report()` is useful as a
description of how stable each rule's `k` is.

## 7. Limitations

* **One run, one sample per panel.** Seed 0, one out-of-sample period per panel and no
  correction for searching over 16-40 values of `k`. The oracle metric is the maximum of many
  noisy estimates (winner's curse), so regrets are measured against an upward-biased
  benchmark.
* **The oracle set is a simple bootstrap-percentile construction**, not the model confidence
  set of Hansen, Lunde and Nason. On JKP it is scattered, and the oracle is the argmax in only
  23-49% of the draws.
* **JKP Sharpe ratios are not investable.** The JKP factors are signed by their published
  direction, which is known only ex post relative to the 1992-2025 test period, and the 153
  factors include factors published after 1992. Costs are a crude proxy (10 bps per unit of
  factor-weight turnover; the factors' own internal turnover is not charged), and the high-k
  portfolios have about 1% annual volatility, so they would need large leverage. Only the shape
  of the k-curve and the relative regrets are of interest.
* **kmax effects.** `gavish_donoho` reaches the useful region on JKP only because it sits at
  the cap of 40 (406 of 407 decisions at window 240), so its pricing results depend on the cap.
  `bai_ng`'s `k` is unstable (see Section 3.2) and reaches the cap in 57 of 407 decisions at
  window 240. No other `kmax` was run.
* **Use and panel are confounded.** Each use is tested on one panel only (pricing on JKP
  monthly factors, risk on French daily portfolios, trading on Binance daily coins), so
  differences between uses cannot be separated from differences between panels.
* **The oracle `k` is chosen in hindsight** on the same period it is scored on. The forward test
  of Section 5.4 chooses `k` from past data only, but it removes look-ahead only from the choice
  of `k`: the JKP signs are still ex post, the design (grids, `kmax`, windows, strategies,
  warm-up) was fixed after the full-sample k-curves had been seen, and switching costs are only
  bounded, not charged.
* **Risk test.** One dataset of 100 already diversified portfolios, one window (126 days), the
  diagonal residual only, and weights held constant between 21-day rebalancing dates (the
  implied re-balancing is not charged; costs are 0 in this experiment anyway).
* **Trading test.** One exchange (Binance spot, USDT pairs), 2022-2025, close-to-close daily
  returns, the published Avellaneda-Lee thresholds and a 60-day residual window without tuning,
  and a flat 10 bps cost. Short positions are taken as freely available; borrow costs and
  margin are not modelled, which would make the results worse. The universe is point in time
  and includes delisted coins, but held coins that disappear exit at their last price with no
  haircut, renamed tickers are not linked, and stablecoins, leveraged tokens and wrapped
  duplicates are excluded.
* **Simulation scoring.** `k_true` is 4 (or 0) in every design. In the weak family the fourth
  factor is invisible for r <= 1, which rewards over-counting rules. Null designs carry the
  default label `regime = "pervasive"`, so the leaderboard's "by regime / pervasive" column
  includes 180 null panels (the per-family tables do not have this problem). The packaged
  heuristic table's simulation score is in-sample.
* **H3 evidence is thin.** Seven experiments on three panels, and `report()` is evaluated on
  the latest window of each panel, while the k-curves use a rule's `k` in every window.
* **Replays** check the implementation of the conventions, not the conventions themselves, and
  they do not cover the selection rules or the bootstrap (Section 1.6).
* **Licences.** JKP data are CC BY-NC 4.0 and Binance Vision data CC BY-NC-SA 4.0
  (non-commercial). Cite Jensen, Kelly and Pedersen (2023), the Kenneth R. French Data Library
  and Binance Vision.

## 8. Runtime and scaling of the rules

How long does one call take as the panel grows? `results/derived/scaling_benchmark.py` times the
library on simulated panels. This is a separate run from the commands of Section 1.2, with
the same package code (code fingerprint `3a662884ef74f0b467cd`, as in Section 1.1). Sources:
`results/derived/scaling.csv` (every cell with median, min and max) and `scaling.md` (full
tables and the environment).

| item | value |
|---|---|
| panels | `kfactors.sim.simulate(SimSpec(n, p, k=4, regime="pervasive", noise="gauss"), random_state=0)`: 4 strong factors plus Gaussian noise. Grid A: n = 250 rows (observations), p = 50, 100, 250, 500, 1000, 2000 columns (series). Grid B: p = 250, n = 100, 250, 500, 1000, 2000. |
| methods | the nine rules via `select_k(X, rule, random_state=0)` with default settings (`kmax = 20`, correlation matrix; `parallel` uses 100 shuffled copies); `report(X)` with default settings (all nine rules plus 200 bootstrap re-draws) at 250 x 250, 250 x 1000 and 1000 x 250 only; the four baselines in `kfactors.baselines` (`sklearn_variance_share`, `sklearn_mle`, `statsmodels_bai_ng`, `optht_threshold`). `horns_parallel` was not timed because the optional package `horns` is not installed. |
| timing | wall clock of the call only (the simulation is not timed), garbage collector off, one warm-up call, then the median of 5 calls. A cell whose warm-up call took at least 2 s keeps it as the first sample and gets at most 60 s: `report` at 1000 x 250 has 3 calls, every other cell has 5. |
| machine | Apple M4 Pro, 14 cores, 48 GB RAM, macOS 26.7.3. numpy uses Apple Accelerate for linear algebra; its thread count was not pinned and is not reported by `threadpoolctl`. 1-minute load average: 1.57 at the start, 1.25 at the end. |
| versions | Python 3.11.14; kfactors 0.1.0a1, numpy 2.4.6, scipy 1.17.1, scikit-learn 1.9.1, statsmodels 0.15.0, optht 0.2.0, pandas 3.1.0 |
| run | 133 method x size cells on 10 sizes: 129 timed, 4 not applicable (below). The timing loop took 211 s. `scaling.csv` lists the shared 250 x 250 size under both grids (147 rows). |

Median time per call at the largest sizes, and the fitted scaling exponent: the slope of log
time on log size over the sizes from 250 up (four sizes per grid). Exponent 1 means that twice
the size takes twice the time. Exponent 0.25 means that 8 times the size takes about 1.7 times
the time. These are slopes over 250-2,000 only, not general growth rates. For the kfactors
rules the smaller side of the panel stays at 250 in this range, so the eigen-decomposition is a
fixed cost and only the Gram product grows; for much wider or longer panels their time becomes
proportional to the larger side.

| method | n = 250, p = 2000 | exponent in p | n = 2000, p = 250 | exponent in n |
|---|---|---|---|---|
| the eight spectrum rules (all except `parallel`) | 2.83-2.87 ms | 0.25-0.26 | 2.72-2.75 ms | 0.22-0.23 |
| `parallel` | 523 ms | 0.27 | 523 ms | 0.27 |
| `report` (1) | 11.2 s (p = 1000) | 0.24 | 17.4 s (n = 1000) | 0.55 |
| `sklearn_variance_share` | 20.0 ms | 0.73 | 17.1 ms | 0.65 |
| `sklearn_mle` | no result (p > n) | n/a (2) | 1.43 s | 0.02 |
| `statsmodels_bai_ng` | 32.1 ms | 0.69 | 31.0 ms | 0.68 |
| `optht_threshold` | 13.2 ms | 0.42 | 11.9 ms | 0.37 |

(1) `report` was timed at three sizes only (8.10 s at 250 x 250), so each of its exponents
rests on two sizes and is a rough slope.

(2) `sklearn_mle` runs only where p <= n, so grid A has a single size with p >= 250. Over
p = 50, 100 and 250 (n = 250) its slope is 2.97: the time grows with about the cube of p.

Figure: `results/derived/scaling.png` (vector version `scaling.pdf`, 11 inches wide, for
slides). It shows the median time per call against p (left) and against n (right) on log-log
axes. The eight spectrum rules are drawn as one line because their times overlap.
`results/derived/scaling_report.pdf` is the same figure 5.5 inches wide, with the legend below,
for a single-column report page.

Reproduce (absolute times depend on the machine and on its load):

```bash
.venv/bin/python results/derived/scaling_benchmark.py results/derived           # times every cell, about 3.5 min
.venv/bin/python results/derived/scaling_benchmark.py results/derived --replot  # redraws the figures from scaling.csv only
```

Reading:

* **The eight spectrum rules are cheap, and they all cost the same.** Each one computes one
  eigenvalue spectrum, and it does so on the smaller side of the panel. So about 3 ms is enough
  even for 2,000 series or 2,000 days in this timing run. The per-call times recorded inside the
  simulation run (`results/sim/raw.csv`, column `seconds`, 8 jobs at once) are higher at
  250 x 625 (median `onatski` 4.55 ms, `mp` 4.50 ms, `parallel` 555 ms); the cause was not
  profiled. Making the panel 8 times wider or longer (250 to 2,000)
  makes a call only about 1.7 times slower. The time jumps between 100 and 250 because there the
  smaller side itself grows. Above 250 the smaller side stays at 250, so the eigen-decomposition
  costs the same and only the Gram product grows. At the largest sizes these
  rules are 4-11 times faster than the three baselines that ran at every size, and the
  baselines' times grow faster (exponents 0.37-0.73).
* **Resampling is where the time goes.** `parallel` computes the spectrum again for 100 shuffled
  copies of the panel. It is 160-200 times slower than a spectrum rule (0.04-0.52 s). `report`
  runs every rule on the panel and on 200 bootstrap re-draws. It takes 8.1-17.4 s per call,
  about 4,800-8,000 spectrum-rule calls. It grows faster with more rows than with more
  columns (17.4 s at 1000 x 250 against 11.2 s at 250 x 1000). The cause of that difference
  was not profiled.
* **What fails when p > n: only scikit-learn's `sklearn_mle`.** When there are more series than
  observations, it gives no answer (4 of the 10 sizes: 250 x 500, 250 x 1000, 250 x 2000 and
  100 x 250). With p = 250 series (grid B) it takes about 1.4 s at every n, 520-820 times a
  spectrum rule. With n = 250 it grows steeply with p: 11.7 ms at p = 50, 90.6 ms at p = 100
  and 1.38 s at p = 250, about the cube of p on these three sizes (twice the series, about 8
  times the time; footnote 2). Every kfactors rule and the other three baselines ran at every
  size, up to p = 8n; `report` ran at all three sizes it was timed at (up to p = 4n).
* The timed calls did real work. At 250 x 250 (true k = 4), seven of the nine rules, `report`,
  `statsmodels_bai_ng` and `optht_threshold` return 4. `variance_share` and `kaiser` stop at the
  cap of 20, `sklearn_variance_share` returns 90 (the over-counting of Section 2), and
  `sklearn_mle` returns 5. This benchmark measures time only; it does not score accuracy.

## 9. File index and how to reproduce

### Reproduce

The full step-by-step guide is the README section "Reproduce the results"; in short:

1. Install the pinned environment (README step 1): `python3.11 -m venv .venv`, then
   `.venv/bin/python -m pip install -r requirements.txt` and `.venv/bin/python -m pip install -e .`.
2. Data (README step 3): `.venv/bin/python scripts/download_data.py` downloads what is missing
   into `~/.cache/kfactors` (JKP about 3 MB, French about 16 MB, Binance about 19,000 monthly
   files) and then checks it; `scripts/download_data.py --check` only checks and never
   downloads. The check compares every file with the cache's `manifest.json` (SHA-256 and size)
   and compares the file hashes and the panel fingerprints with Section 1.4 (the fingerprints
   are also in `results/real/<panel>/panel.json`). A later update by a publisher shows up as
   `DIFFERS`.
3. Run the commands of Section 1.2. With the same data, seed and library versions the outputs
   are deterministic; `--n-jobs` does not change them.
4. Check: `replay_jkp.py` and `replay_statarb.py` print the largest difference from the bench
   outputs (0 in this run).

### Files

* `results/leaderboard.{md,csv}`: simulation leaderboard and per-use real-data tables.
* `results/sim/`: `raw.csv` (37,740 rule calls; read with
  `pd.read_csv(path, keep_default_na=False, na_values=[""])`, otherwise the family label `null`
  becomes NaN), `accuracy.csv`, `designs.csv`, `timings.csv`, `run_info.json`,
  `decision_table.json` (calibrated tree, not installed), `heatmap.png`, `heatmap_mae.png`.
* `results/real/<panel>/` for `jkp_usa_monthly`, `french_100_daily`, `binance_top100`:
  `panel.json`, `spectrum.{json,png}`, `rolling_k.{csv,png}`, `rolling_k_summary.csv`,
  `rolling_k_info.json`, `report.{md,json,png}`, `report_rules.csv`,
  `report_k_distribution.csv`.
* `results/real/<panel>/experiments/<experiment>/`: `summary.json` (settings, oracle k and set),
  `curve.csv` (fixed-k metric with intervals), `rules.csv` (per-rule table), `kcurve.{csv,png}`,
  `k_used.csv` (each rule's `k` at every decision), `returns.csv` (the metric's return series,
  one column per configuration), `specs_summary.csv` (Sharpe, volatility, drawdown, turnover per
  configuration).
* `results/real/status.csv`, `results/real/run_info.json`, `results/run_info_{sim,real}.json`,
  `results/config_resolved_{sim,real}.json`, `results/bench.log`.
  `results/config_resolved_leaderboard.json` and `results/run_info_leaderboard.json` are
  leftovers of an older stand-alone `bench leaderboard` call with an older config; they are not
  part of this run.
* `results/statarb_sensitivity/`: the trading design check (same layout, one panel, six
  experiments, its own `leaderboard.md` and `bench.log`).
* `results/derived/`:
  * `sim_tables.py` -> `sim_best_by_{family,noise,regime,family_regime,family_noise}.csv`,
    `sim_decision_table_eval.csv`, `sim_decision_table_meta.json`, `sim_weak_by_bbp.csv`;
  * `real_tables.py` -> `real_rolling_k_iqr.csv`;
  * `spectrum_rolling.py` -> `spectrum_rolling.csv`, `spectrum_rolling_summary.csv`;
  * `h3_useful.py` -> `h3_useful.csv`, `h3_useful_summary.csv`;
  * `trading_design_check.py` -> `trading_design_check.csv`, `trading_design_check_lag.csv`;
  * `forward_k.py` -> `forward_k.csv`, `forward_k_paths.csv`, `forward_k.md` (Section 5.4);
  * `replay_jkp.py` -> `replay_jkp.csv`; `replay_statarb.py` -> `replay_statarb.csv`,
    `replay_statarb_design_check.csv`;
  * `scaling_benchmark.py` -> `scaling.csv`, `scaling.md`, `scaling.png`, `scaling.pdf`,
    `scaling_report.pdf` (Section 8; timings, so not byte-reproducible).
* `results/cache/`, `results/statarb_sensitivity/cache/`: bench caches (git-ignored).
* `report/` (repository root, not under `results/`): a kit of figures and LaTeX tables prepared
  for the project report, built from the files above (the submitted report draws its own
  figures). `report/figures/make_report_figures.py` ->
  `fig1`-`fig6` (PDF), `figure_numbers.json`, `preview/*.png`;
  `report/tables/make_report_tables.py` -> `tab_*.tex`. `report/README.md` lists the input
  files of every output; both scripts are deterministic and need no data download.

Figures: simulation heatmaps `results/sim/heatmap{,_mae}.png`; spectra, rolling `k` and
`report()` plots in `results/real/<panel>/`; k-curves in `.../experiments/<experiment>/kcurve.png`;
runtime and scaling `results/derived/scaling.{png,pdf}` (report size: `scaling_report.pdf`).
