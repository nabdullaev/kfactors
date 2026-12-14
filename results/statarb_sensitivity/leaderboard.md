# kfactors benchmark leaderboard

## Simulations

_No simulation results (run `sim`)._

## Real data: what does the choice of k cost?

Oracle k = best fixed k in hindsight; oracle set = smallest set of k covering the bootstrap argmax draws at the configured level. A rule is *in set* when its median k lies in the oracle set; dist to oracle = |median k - oracle k|; regret = metric(oracle k) - metric(rule).

### All experiments

Pooled over every successful experiment (rank by in set %, then mean dist to oracle). Regret is not pooled: it is in the units of each experiment's metric, so it is averaged only within one use (strategy and metric) in the tables below.

| rank | rule | experiments | in set % | mean dist to oracle |
|---|---|---|---|---|
| 1 | ahn_horenstein | 6 | 17 | 1.00 |
| 2 | bai_ng | 6 | 17 | 1.00 |
| 3 | mp | 6 | 17 | 1.00 |
| 4 | onatski | 6 | 17 | 1.00 |
| 5 | parallel | 6 | 17 | 1.33 |
| 6 | gavish_donoho | 6 | 0 | 6.33 |
| 7 | mp_market | 6 | 0 | 6.33 |
| 8 | kaiser | 6 | 0 | 13.00 |
| 9 | variance_share | 6 | 0 | 20.00 |

### By use: `kfactors.strategies.statarb:ResidualReversion`, metric `sharpe_net` (binance_top100)

Experiments: binance_top100/statarb_w252_lag0, binance_top100/statarb_w252_lag1, binance_top100/statarb_w60_lag0, binance_top100/statarb_w60_lag1, binance_top100/statarb_w90_lag0, binance_top100/statarb_w90_lag1. Mean regret is in the units of `sharpe_net`; rank by in set %, then mean dist to oracle, then mean regret.

| rank | rule | experiments | in set % | mean dist to oracle | mean regret |
|---|---|---|---|---|---|
| 1 | mp | 6 | 17 | 1.00 | 0.762 |
| 2 | onatski | 6 | 17 | 1.00 | 0.833 |
| 3 | bai_ng | 6 | 17 | 1.00 | 0.911 |
| 4 | ahn_horenstein | 6 | 17 | 1.00 | 0.911 |
| 5 | parallel | 6 | 17 | 1.33 | 0.853 |
| 6 | gavish_donoho | 6 | 0 | 6.33 | 1.591 |
| 7 | mp_market | 6 | 0 | 6.33 | 1.762 |
| 8 | kaiser | 6 | 0 | 13.00 | 1.671 |
| 9 | variance_share | 6 | 0 | 20.00 | 1.668 |

### binance_top100 / statarb_w252_lag0

Strategy `kfactors.strategies.statarb:ResidualReversion`, metric `sharpe_net`: oracle k = **0**, oracle set = {0}.

| rule | k_median | k_mean | metric | low | high | dist_to_oracle | in_set | regret |
|---|---|---|---|---|---|---|---|---|
| ahn_horenstein | 1.0 | 1.00 | -0.933 | -1.787 | -0.082 | 1.0 | no | 0.926 |
| bai_ng | 1.0 | 1.70 | -1.124 | -1.944 | -0.308 | 1.0 | no | 1.118 |
| mp | 1.0 | 1.52 | -0.962 | -1.745 | -0.194 | 1.0 | no | 0.956 |
| onatski | 1.0 | 1.49 | -1.000 | -1.860 | -0.109 | 1.0 | no | 0.993 |
| parallel | 2.0 | 1.96 | -1.230 | -1.998 | -0.417 | 2.0 | no | 1.223 |
| gavish_donoho | 7.0 | 7.70 | -1.396 | -2.196 | -0.616 | 7.0 | no | 1.390 |
| mp_market | 8.0 | 8.04 | -1.915 | -2.688 | -1.137 | 8.0 | no | 1.909 |
| kaiser | 10.0 | 10.44 | -1.629 | -2.422 | -0.840 | 10.0 | no | 1.622 |
| variance_share | 20.0 | 20.00 | -2.073 | -2.916 | -1.307 | 20.0 | no | 2.067 |

### binance_top100 / statarb_w252_lag1

Strategy `kfactors.strategies.statarb:ResidualReversion`, metric `sharpe_net`: oracle k = **0**, oracle set = {0}.

| rule | k_median | k_mean | metric | low | high | dist_to_oracle | in_set | regret |
|---|---|---|---|---|---|---|---|---|
| ahn_horenstein | 1.0 | 1.00 | -1.095 | -1.935 | -0.268 | 1.0 | no | 1.018 |
| bai_ng | 1.0 | 1.70 | -1.310 | -2.158 | -0.511 | 1.0 | no | 1.233 |
| mp | 1.0 | 1.52 | -1.278 | -2.010 | -0.556 | 1.0 | no | 1.201 |
| onatski | 1.0 | 1.49 | -0.987 | -1.822 | -0.187 | 1.0 | no | 0.911 |
| parallel | 2.0 | 1.96 | -1.355 | -2.072 | -0.626 | 2.0 | no | 1.279 |
| gavish_donoho | 7.0 | 7.69 | -2.099 | -2.928 | -1.297 | 7.0 | no | 2.022 |
| mp_market | 8.0 | 8.04 | -2.266 | -3.042 | -1.469 | 8.0 | no | 2.189 |
| kaiser | 10.0 | 10.44 | -1.890 | -2.628 | -1.210 | 10.0 | no | 1.814 |
| variance_share | 20.0 | 20.00 | -2.450 | -3.220 | -1.657 | 20.0 | no | 2.374 |

### binance_top100 / statarb_w60_lag0

Strategy `kfactors.strategies.statarb:ResidualReversion`, metric `sharpe_net`: oracle k = **0**, oracle set = {0,1}.

| rule | k_median | k_mean | metric | low | high | dist_to_oracle | in_set | regret |
|---|---|---|---|---|---|---|---|---|
| ahn_horenstein | 1.0 | 1.00 | -0.840 | -1.731 | 0.017 | 1.0 | yes | 0.702 |
| bai_ng | 1.0 | 1.24 | -0.769 | -1.753 | 0.174 | 1.0 | yes | 0.630 |
| mp | 1.0 | 1.10 | -0.451 | -1.315 | 0.425 | 1.0 | yes | 0.313 |
| onatski | 1.0 | 1.36 | -0.674 | -1.549 | 0.171 | 1.0 | yes | 0.535 |
| parallel | 1.0 | 1.21 | -0.472 | -1.306 | 0.362 | 1.0 | yes | 0.333 |
| gavish_donoho | 5.0 | 4.87 | -1.587 | -2.447 | -0.698 | 5.0 | no | 1.449 |
| mp_market | 5.0 | 4.69 | -1.555 | -2.418 | -0.627 | 5.0 | no | 1.417 |
| kaiser | 15.0 | 15.27 | -1.561 | -2.371 | -0.813 | 15.0 | no | 1.422 |
| variance_share | 20.0 | 18.87 | -1.584 | -2.295 | -0.940 | 20.0 | no | 1.446 |

### binance_top100 / statarb_w60_lag1

Strategy `kfactors.strategies.statarb:ResidualReversion`, metric `sharpe_net`: oracle k = **0**, oracle set = {0}.

| rule | k_median | k_mean | metric | low | high | dist_to_oracle | in_set | regret |
|---|---|---|---|---|---|---|---|---|
| ahn_horenstein | 1.0 | 1.00 | -1.005 | -1.828 | -0.165 | 1.0 | no | 1.046 |
| bai_ng | 1.0 | 1.24 | -0.904 | -1.726 | -0.080 | 1.0 | no | 0.945 |
| mp | 1.0 | 1.10 | -0.754 | -1.571 | 0.089 | 1.0 | no | 0.795 |
| onatski | 1.0 | 1.36 | -0.728 | -1.527 | 0.095 | 1.0 | no | 0.769 |
| parallel | 1.0 | 1.21 | -0.797 | -1.599 | -0.006 | 1.0 | no | 0.838 |
| gavish_donoho | 5.0 | 4.87 | -1.642 | -2.480 | -0.767 | 5.0 | no | 1.683 |
| mp_market | 5.0 | 4.69 | -1.480 | -2.317 | -0.608 | 5.0 | no | 1.521 |
| kaiser | 15.0 | 15.27 | -1.834 | -2.519 | -1.089 | 15.0 | no | 1.875 |
| variance_share | 20.0 | 18.87 | -1.416 | -2.209 | -0.603 | 20.0 | no | 1.457 |

### binance_top100 / statarb_w90_lag0

Strategy `kfactors.strategies.statarb:ResidualReversion`, metric `sharpe_net`: oracle k = **0**, oracle set = {0,2,3}.

| rule | k_median | k_mean | metric | low | high | dist_to_oracle | in_set | regret |
|---|---|---|---|---|---|---|---|---|
| ahn_horenstein | 1.0 | 1.00 | -0.872 | -1.757 | -0.053 | 1.0 | no | 0.605 |
| bai_ng | 1.0 | 1.28 | -0.735 | -1.617 | 0.114 | 1.0 | no | 0.467 |
| mp | 1.0 | 1.17 | -0.591 | -1.393 | 0.183 | 1.0 | no | 0.323 |
| onatski | 1.0 | 1.32 | -0.981 | -1.799 | -0.144 | 1.0 | no | 0.713 |
| parallel | 1.0 | 1.29 | -0.676 | -1.467 | 0.089 | 1.0 | no | 0.408 |
| mp_market | 6.0 | 5.63 | -1.970 | -2.846 | -1.108 | 6.0 | no | 1.702 |
| gavish_donoho | 7.0 | 7.59 | -1.466 | -2.344 | -0.631 | 7.0 | no | 1.198 |
| kaiser | 14.0 | 14.22 | -1.548 | -2.405 | -0.742 | 14.0 | no | 1.280 |
| variance_share | 20.0 | 19.82 | -1.438 | -2.221 | -0.664 | 20.0 | no | 1.170 |

### binance_top100 / statarb_w90_lag1

Strategy `kfactors.strategies.statarb:ResidualReversion`, metric `sharpe_net`: oracle k = **0**, oracle set = {0}.

| rule | k_median | k_mean | metric | low | high | dist_to_oracle | in_set | regret |
|---|---|---|---|---|---|---|---|---|
| ahn_horenstein | 1.0 | 1.00 | -1.177 | -2.010 | -0.367 | 1.0 | no | 1.171 |
| bai_ng | 1.0 | 1.28 | -1.081 | -1.892 | -0.286 | 1.0 | no | 1.074 |
| mp | 1.0 | 1.17 | -0.991 | -1.754 | -0.271 | 1.0 | no | 0.984 |
| onatski | 1.0 | 1.32 | -1.085 | -1.879 | -0.255 | 1.0 | no | 1.079 |
| parallel | 1.0 | 1.29 | -1.043 | -1.769 | -0.323 | 1.0 | no | 1.036 |
| mp_market | 6.0 | 5.63 | -1.840 | -2.645 | -0.985 | 6.0 | no | 1.833 |
| gavish_donoho | 7.0 | 7.58 | -1.810 | -2.650 | -0.987 | 7.0 | no | 1.803 |
| kaiser | 14.0 | 14.22 | -2.017 | -2.880 | -1.200 | 14.0 | no | 2.011 |
| variance_share | 20.0 | 19.82 | -1.498 | -2.229 | -0.698 | 20.0 | no | 1.492 |
