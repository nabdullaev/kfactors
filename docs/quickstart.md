# Quick start

kfactors does two things: it chooses the number of factors k with a statistical rule, and it
measures, out of sample, what each choice of k costs a portfolio strategy. The outputs shown
below are what the snippets print.

## 1. Choose k with a rule

`select_k` runs one rule on an `n x p` panel (rows = time, columns = assets). The panel below
is simulated, so the true k is known and nothing is downloaded:

```python
from kfactors import select_k
from kfactors.sim import SimSpec, simulate

# 250 periods x 400 assets (more series than observations), 4 planted factors,
# Student-t(3) noise.
X = simulate(SimSpec(n=250, p=400, k=4, noise="t", df=3.0), random_state=0).X

res = select_k(X, "onatski", kmax=20)
print(res.k)
```

```text
4
```

`res` is a `KResult`: besides `k` it holds the eigenvalues, the rule's criterion path, its
threshold and diagnostics in `res.info`. The available rules are listed in
[Choosing a rule](rules.md).

To compare all rules on the same panel, use `report`. It runs every rule, bootstraps the rows to
see how stable each rule's k is, and recommends one rule from a few panel diagnostics:

```python
from kfactors.report import report

rep = report(X, n_boot=50, random_state=0)
print(rep.recommended["label"], rep.recommended["k"])
print(rep.rules[["k", "boot_median", "boot_p_same"]])
```

```text
onatski 4
                 k  boot_median  boot_p_same
rule
variance_share  20         20.0          1.0
kaiser          20         20.0          1.0
bai_ng           4          4.0          1.0
ahn_horenstein   4          4.0          1.0
onatski          4          4.0          1.0
parallel         4          4.0          1.0
mp               4          4.0          1.0
mp_market        4          4.0          1.0
gavish_donoho    4          4.0          1.0
```

`variance_share` and `kaiser` hit the cap `kmax = 20`; the other rules find the 4 planted
factors in every bootstrap draw (`boot_p_same` is the share of draws equal to the full-sample
k). `print(rep.to_markdown())` explains the recommendation.

## 2. Measure what k costs

The walk-forward engine re-estimates the factor model in every rolling window, using only past
data, and the strategy trades on it. `k_curve` repeats the backtest for every fixed k in
`k_grid` and for each selection rule in `rules` (seven rules by default). This example uses the
tangency (maximum-Sharpe) portfolio of the first k principal components of the 153 JKP anomaly
factors, monthly. The first call downloads the JKP file (about 2.7 MB) into the data cache; the
whole run takes a minute or two.

```python
from kfactors.data import load_jkp
from kfactors.engine import WalkForward, WalkForwardConfig
from kfactors.evaluate import k_curve
from kfactors.strategies import TangencyPCA

panel = load_jkp("usa", "monthly")       # 153 JKP factors; downloaded once, then cached
config = WalkForwardConfig(window=120, rebalance=1, min_assets=50, start="1985-01-01")
engine = WalkForward(panel, TangencyPCA(gamma=0.0), config)

kc = k_curve(engine, k_grid=range(0, 21), metric="sharpe_net", n_boot=1000)
print(kc.oracle_k, kc.oracle_set)
print(kc.rules[["k_median", "metric", "in_set", "regret"]].round(2))
kc.plot().figure.savefig("k_curve.png", dpi=150)
```

```text
18 [15, 17, 18, 19, 20]
                k_median  metric  in_set  regret
rule
mp                   6.0    1.09   False    0.72
mp_market            8.0    1.09   False    0.72
bai_ng              16.0    1.69   False    0.13
ahn_horenstein       1.0    0.12   False    1.69
onatski              2.0    0.28   False    1.53
gavish_donoho       20.0    1.79    True    0.03
parallel             7.0    1.15   False    0.66
```

How to read it:

- `kc.curve` holds the annualised out-of-sample Sharpe ratio for each fixed k with a 90%
  bootstrap interval. It is `NaN` at k = 0, where the strategy holds no position. The
  configuration charges no trading costs (`cost_bps` defaults to 0), so net equals gross here.
- `oracle_k` is the best fixed k in hindsight, and `oracle_set` is the smallest set of k that
  contains the best k in at least 90% of the bootstrap draws. The oracle is a benchmark, not a
  rule you could have used in real time.
- `kc.rules` applies each rule inside every window: `k_median` is the median k it chose,
  `in_set` says whether that k lies in the oracle set, and `regret` is the Sharpe ratio lost
  against the oracle.

Here the best fixed k is 18 and the oracle set is {15, 17, 18, 19, 20}, while six of the seven
rules pick between 1 and 16. Only `gavish_donoho` lands in the set, and its k of 20 is the cap
(`kmax = 20`) and the top of the grid. The [Factor zoo](examples/factor_zoo.md) example runs this
analysis in full; the [Crypto stat-arb](examples/crypto_statarb.md) and
[Ken French robustness](examples/french_robustness.md) examples apply it to other data.
