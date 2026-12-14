The public names are `select_k`, `KResult`, `register` and `RULES` (the dict that maps each
method name to its rule function). Import them from `kfactors.rules`; `select_k`, `KResult` and
`RULES` are also available from `kfactors`. The first three are documented below under
`kfactors.rules.base`, the module that defines them. The other modules hold the rules
themselves; call them through `select_k(X, method)`, which centres `X` (and, by default,
standardises it) and clips `kmax` first.

::: kfactors.rules
    options:
      members: false

::: kfactors.rules.base

::: kfactors.rules.baseline

::: kfactors.rules.econometric

::: kfactors.rules.rmt

::: kfactors.rules.permutation
