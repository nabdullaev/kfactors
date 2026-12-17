# Runtime and scaling (simulated panels)

How long one call takes as the panel grows. A panel has n observations (rows, e.g. days) and p series (columns, e.g. assets). Grid A keeps n = 250 and grows p; grid B keeps p = 250 and grows n.

Data: `kfactors.sim.simulate(SimSpec(n, p, k=4, regime='pervasive', noise='gauss'), random_state=0)` (4 strong factors plus Gaussian noise). Only the call itself is timed, not the simulation.

Methods: the nine rules through `kfactors.select_k(X, rule, random_state=0)` with default settings (kmax = 20, correlation matrix); `kfactors.report.report(X)` with default settings (all nine rules plus 200 bootstrap re-draws) at n x p = 250 x 250, 250 x 1000, 1000 x 250; and the third-party baselines in `kfactors.baselines` (scikit-learn, statsmodels, optht). horns_parallel skipped: the optional package horns is not installed.

Timing: wall clock, one warm-up call, then the median (min, max in `scaling.csv`) of 5 timed calls with the garbage collector off. Cells whose warm-up call took at least 2 s keep it as the first sample and use fewer calls (at most 60 s per cell, at least one call); `repeats` in `scaling.csv` is the number of timed calls actually used. Whole run: 211 s.

Cells timed with fewer than 5 calls because of the 60 s cell budget (the cell is kept, with fewer samples): `report` at n x p = 1000 x 250 (3 calls).

Why the curves look the way they do: the eight rules other than `parallel` read one eigenvalue spectrum, computed from the smaller of the two Gram matrices (min(n, p) x min(n, p)), so one call costs about n p min(n, p) + min(n, p)^3 operations. `parallel` repeats that for 100 shuffled copies of the panel; `report` runs every rule on the panel and on 200 bootstrap re-draws.

## Median time per call, grid A (n = 250, p varies)

| method | p = 50 | p = 100 | p = 250 | p = 500 | p = 1000 | p = 2000 |
|---|---|---|---|---|---|---|
| variance_share | 0.239 ms | 0.444 ms | 1.68 ms | 1.92 ms | 2.22 ms | 2.83 ms |
| kaiser | 0.219 ms | 0.429 ms | 1.67 ms | 1.89 ms | 2.19 ms | 2.86 ms |
| bai_ng | 0.255 ms | 0.457 ms | 1.69 ms | 1.92 ms | 2.23 ms | 2.87 ms |
| ahn_horenstein | 0.245 ms | 0.444 ms | 1.7 ms | 1.92 ms | 2.22 ms | 2.85 ms |
| onatski | 0.27 ms | 0.451 ms | 1.69 ms | 1.91 ms | 2.25 ms | 2.86 ms |
| parallel | 38.7 ms | 89.5 ms | 295 ms | 321 ms | 386 ms | 523 ms |
| mp | 0.239 ms | 0.421 ms | 1.68 ms | 1.9 ms | 2.29 ms | 2.85 ms |
| mp_market | 0.224 ms | 0.429 ms | 1.67 ms | 1.89 ms | 2.25 ms | 2.85 ms |
| gavish_donoho | 0.236 ms | 0.438 ms | 1.69 ms | 1.95 ms | 2.24 ms | 2.85 ms |
| report |  |  | 8.1 s |  | 11.2 s |  |
| sklearn_variance_share | 0.838 ms | 1.84 ms | 4.26 ms | 7.94 ms | 12 ms | 20 ms |
| sklearn_mle | 11.7 ms | 90.6 ms | 1.38 s | fails | fails | fails |
| statsmodels_bai_ng | 3.16 ms | 4.3 ms | 7.44 ms | 12.1 ms | 18.2 ms | 32.1 ms |
| optht_threshold | 3.17 ms | 3.67 ms | 5.47 ms | 6.92 ms | 9.04 ms | 13.2 ms |

## Median time per call, grid B (p = 250, n varies)

| method | n = 100 | n = 250 | n = 500 | n = 1000 | n = 2000 |
|---|---|---|---|---|---|
| variance_share | 0.439 ms | 1.68 ms | 1.88 ms | 2.16 ms | 2.73 ms |
| kaiser | 0.424 ms | 1.67 ms | 1.86 ms | 2.16 ms | 2.73 ms |
| bai_ng | 0.455 ms | 1.69 ms | 1.89 ms | 2.18 ms | 2.75 ms |
| ahn_horenstein | 0.497 ms | 1.7 ms | 1.89 ms | 2.17 ms | 2.72 ms |
| onatski | 0.456 ms | 1.69 ms | 1.9 ms | 2.19 ms | 2.73 ms |
| parallel | 90.6 ms | 295 ms | 320 ms | 384 ms | 523 ms |
| mp | 0.454 ms | 1.68 ms | 1.87 ms | 2.17 ms | 2.73 ms |
| mp_market | 0.444 ms | 1.67 ms | 1.89 ms | 2.15 ms | 2.72 ms |
| gavish_donoho | 0.464 ms | 1.69 ms | 1.89 ms | 2.19 ms | 2.73 ms |
| report |  | 8.1 s |  | 17.4 s |  |
| sklearn_variance_share | 1.89 ms | 4.26 ms | 7.32 ms | 10.4 ms | 17.1 ms |
| sklearn_mle | fails | 1.38 s | 1.39 s | 1.41 s | 1.43 s |
| statsmodels_bai_ng | 4.36 ms | 7.44 ms | 11.5 ms | 17 ms | 31 ms |
| optht_threshold | 3.71 ms | 5.47 ms | 6.6 ms | 8.08 ms | 11.9 ms |

ms = milliseconds, s = seconds; `fails` = the method cannot be applied at that size (see below); an empty cell was not run.

## Empirical scaling exponents

Slope of log(median time) on log(size) by least squares over the larger sizes. Exponent 1: doubling the size doubles the time; exponent 2: it quadruples it. Over these sizes the smaller side stays fixed, so the min(n, p)^3 eigen-decomposition is a fixed cost and only the n p min(n, p) part grows. Exponents well below 1 therefore mean "the size barely matters over this range", not a general growth rate: for much wider or longer panels the n p min(n, p) part dominates and the time of the spectrum rules grows in proportion to the larger side. The last column is the number of factors the method returned (true k = 4), a check that the timed calls did real work.

| method | exponent in p (p >= 250) | exponent in n (n >= 250) | k returned at n = 250, p = 250 |
|---|---|---|---|
| variance_share | 0.25 | 0.23 | 20 |
| kaiser | 0.25 | 0.23 | 20 |
| bai_ng | 0.25 | 0.23 | 4 |
| ahn_horenstein | 0.25 | 0.22 | 4 |
| onatski | 0.25 | 0.23 | 4 |
| parallel | 0.27 | 0.27 | 4 |
| mp | 0.26 | 0.23 | 4 |
| mp_market | 0.26 | 0.23 | 4 |
| gavish_donoho | 0.25 | 0.23 | 4 |
| report | 0.24 | 0.55 | 4 |
| sklearn_variance_share | 0.73 | 0.65 | 90 |
| sklearn_mle | n/a | 0.02 | 5 |
| statsmodels_bai_ng | 0.69 | 0.68 | 4 |
| optht_threshold | 0.42 | 0.37 | 4 |

Methods that did not return 4 here: `variance_share` (20), `kaiser` (20), `sklearn_variance_share` (90), `sklearn_mle` (5). `variance_share`, `kaiser` and `sklearn_variance_share` are the textbook rules (90% of variance explained, eigenvalue above 1); they count noise directions as factors on such panels, which the library's own tests check (`tests/test_rules.py::test_textbook_baselines_overestimate`); the kfactors versions stop at the cap kmax = 20, the scikit-learn version has no cap. The other methods listed are reported as measured; this benchmark times the calls and does not analyse their accuracy.

## Cells that could not be run

* `sklearn_mle` fails at n x p = 250 x 500, 250 x 1000, 250 x 2000, 100 x 250: sklearn_mle requires n >= p, but n < p

## Environment

| item | value |
|---|---|
| CPU | Apple M4 Pro, 14 logical cores |
| OS | Darwin 25.6.0 (arm64) |
| Python | 3.11.14 |
| kfactors | 0.1.0a1 |
| numpy | 2.4.6 |
| scipy | 1.17.1 |
| scikit-learn | 1.9.1 |
| statsmodels | 0.15.0 |
| optht | 0.2.0 |
| pandas | 3.1.0 |
| numpy linear algebra | BLAS accelerate, LAPACK accelerate |
| thread pools (threadpoolctl) | openmp (openmp), 14 threads (numpy's BLAS is not listed, so its thread count is not reported) |
| thread variables | OMP_NUM_THREADS=unset, OPENBLAS_NUM_THREADS=unset, MKL_NUM_THREADS=unset, VECLIB_MAXIMUM_THREADS=unset, NUMEXPR_NUM_THREADS=unset, BLIS_NUM_THREADS=unset |
| 1-minute load average | 1.57 at start, 1.25 at end |

Reproduce: `python results/derived/scaling_benchmark.py results/derived`. Timings depend on the machine and on other load; the exponents are more portable than the absolute times.
