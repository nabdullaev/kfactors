"""Baseline k-selectors built on established third-party libraries.

These wrappers cross-check :mod:`kfactors.rules` against independent implementations
(scikit-learn, statsmodels, optht, horns) and add them to the benchmark leaderboard as
"what a practitioner would do with off-the-shelf tools". Every function takes an ``n x p``
returns matrix (rows = time, columns = assets; ndarray or DataFrame, no NaN) and returns an
``int`` number of factors, or ``None`` when the method cannot be applied (the reason is reported
with a :class:`BaselineUnavailableWarning`).

Pre-processing matches ``kfactors.select_k`` so that results are comparable.
:func:`sklearn_variance_share`, :func:`sklearn_mle` and :func:`optht_threshold` use
``Z, _, _ = kfactors.utils.preprocess(X, standardize=standardize)``: with
``standardize=True`` (default) the columns are centred and divided by their ddof=0 standard
deviation (correlation PCA); with ``standardize=False`` they are only centred. ``preprocess``
raises ``ValueError`` on NaN/inf, fewer than 3 rows or 2 columns and zero-variance columns.
:func:`statsmodels_bai_ng` and :func:`horns_parallel` pass the raw data, validated with
``kfactors.utils.as_2d_array``, because statsmodels and horns centre and scale it themselves.

References
----------
* Jolliffe, I. T. (2002), *Principal Component Analysis*, 2nd ed., Springer, Sec. 6.1.1
  (cumulative percentage of variance).
* Minka, T. P. (2000), "Automatic choice of dimensionality for PCA", NIPS 13 (Laplace
  approximation used by ``sklearn.decomposition.PCA(n_components="mle")``).
* Bai, J. & Ng, S. (2002), "Determining the number of factors in approximate factor models",
  Econometrica 70(1), 191-221 (``statsmodels.multivariate.pca.PCA(...).ic``).
* Horn, J. L. (1965), "A rationale and test for the number of factors in factor analysis",
  Psychometrika 30(2), 179-185 (``horns.parallel_analysis``).
* Gavish, M. & Donoho, D. L. (2014), "The optimal hard threshold for singular values is
  4/sqrt(3)", IEEE Trans. Inf. Theory 60(8), 5040-5053 (``optht.optht``).
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

import kfactors.utils


class BaselineUnavailableWarning(UserWarning):
    """Emitted when a baseline cannot be applied and returns ``None``; the message says why."""


def sklearn_variance_share(X, share: float = 0.9, *, standardize: bool = True) -> int:
    """Smallest k explaining more than ``share`` of the variance, via scikit-learn.

    ``sklearn.decomposition.PCA(n_components=share, svd_solver="full").fit(Z).n_components_``.

    Parameters
    ----------
    X : array-like or DataFrame, shape (n, p)
        Complete panel (no NaN).
    share : float
        Target explained-variance share, ``0 < share < 1`` (scikit-learn's float convention).
    standardize : bool, default True
        Correlation (True) or covariance (False) PCA, see the module docstring.

    Returns
    -------
    int
        ``k >= 1``. Agrees with
        ``kfactors.select_k(X, "variance_share", share=share).info["k_uncapped"]`` (up to exact
        ties: scikit-learn uses ``cumulative share > share``, kfactors ``>=``).

    Raises
    ------
    ValueError
        If ``share`` is not strictly between 0 and 1, or ``X`` is invalid.
    """
    if not 0 < share < 1:
        raise ValueError("share must be strictly between 0 and 1")

    Z, _, _ = kfactors.utils.preprocess(X, standardize=standardize)

    model = PCA(n_components=share, svd_solver="full")
    model.fit(Z)

    return int(model.n_components_)


def sklearn_mle(X, *, standardize: bool = True) -> int | None:
    """Minka (2000) Bayesian model selection for PCA, via scikit-learn.

    ``sklearn.decomposition.PCA(n_components="mle", svd_solver="full").fit(Z).n_components_``.

    Parameters
    ----------
    X : array-like or DataFrame, shape (n, p)
    standardize : bool, default True

    Returns
    -------
    int or None
        The MLE dimension. ``None`` when ``n < p``, because scikit-learn only supports
        ``n_components="mle"`` if ``n_samples >= n_features``. In that case a
        :class:`BaselineUnavailableWarning` is emitted whose message contains ``"n < p"`` and
        the actual shape; scikit-learn is not called.

    Raises
    ------
    ValueError
        If ``X`` is invalid (NaN, too small, zero-variance column).
    """
    Z, _, _ = kfactors.utils.preprocess(X, standardize=standardize)
    n, p = Z.shape

    if n < p:
        warnings.warn(
            f"sklearn_mle requires n >= p, but n < p (n={n}, p={p})",
            BaselineUnavailableWarning,
            stacklevel=2,
        )
        return None

    model = PCA(n_components="mle", svd_solver="full")
    model.fit(Z)

    return int(model.n_components_)


def statsmodels_bai_ng(X, criterion: str = "IC_p2", kmax: int = 20, *,
                       standardize: bool = True) -> int:
    """Bai & Ng (2002) information criterion computed by statsmodels.

    The number of components is capped exactly like :func:`kfactors.rules.econometric.bai_ng`
    does: ``kmax_eff = kfactors.rules.base.effective_kmax(n, p, kmax)``, ``m = min(n - 1, p)``
    and ``kmax_bn = min(kmax_eff, max(1, m // 2))``. Then
    ``pc = statsmodels.multivariate.pca.PCA(pd.DataFrame(A), ncomp=kmax_bn,
    standardize=standardize, demean=True)`` with ``A = kfactors.utils.as_2d_array(X)`` and
    ``k = int(pc.ic[criterion].to_numpy().argmin())``. Because a DataFrame is passed,
    ``pc.ic`` is a DataFrame with columns ``IC_p1, IC_p2, IC_p3`` and ``kmax_bn + 1`` rows; row
    ``r`` is ``k = r``, starting at 0. statsmodels centres and standardises the raw data itself
    (ddof=0, identical to kfactors).

    Parameters
    ----------
    X : array-like or DataFrame, shape (n, p)
    criterion : {"IC_p1", "IC_p2", "IC_p3"}
        statsmodels only computes the three ``IC_p`` criteria (not ``PC_p``).
    kmax : int, default 20
        Requested maximum number of factors, ``>= 1``; capped at ``kmax_bn`` as above.
    standardize : bool, default True

    Returns
    -------
    int
        ``0 <= k <= kmax_bn``. Equals
        ``kfactors.select_k(X, "bai_ng", criterion=criterion, kmax=kmax,
        standardize=standardize).k`` on panels with ``min(n - 1, p) >= 3``. On smaller panels
        kfactors returns 0 with a warning, while this function still takes the argmin over
        ``k = 0, 1``.

    Raises
    ------
    ValueError
        Unknown ``criterion``, ``kmax < 1``, or ``X`` that is not a finite 2-D array with at
        least 3 rows and 2 columns.
    TypeError
        If ``kmax`` is not an integer.

    Notes
    -----
    Unlike the other baselines, ``X`` is not checked for zero-variance columns. With
    ``standardize=True`` such a column makes the statsmodels computation fail.
    """
    if criterion not in ("IC_p1", "IC_p2", "IC_p3"):
        raise ValueError("criterion must be IC_p1, IC_p2 or IC_p3")

    from statsmodels.multivariate.pca import PCA

    from kfactors.rules.base import effective_kmax

    A = kfactors.utils.as_2d_array(X)
    n, p = A.shape

    kmax_eff = effective_kmax(n, p, kmax)
    m = min(n - 1, p)
    kmax_bn = min(kmax_eff, max(1, m // 2))

    pc = PCA(
        pd.DataFrame(A),
        ncomp=kmax_bn,
        standardize=standardize,
        demean=True,
    )

    return int(pc.ic[criterion].to_numpy().argmin())


def horns_parallel(X, n_sim: int = 1000, quantile: float = 0.95) -> int | None:
    """Horn (1965) parallel analysis via the optional ``horns`` package.

    Returns ``int(horns.parallel_analysis(A, simulations=n_sim, analysis_type="pca",
    quantile=quantile))`` with ``A = kfactors.utils.as_2d_array(X)``. horns computes the
    correlation matrix itself, so the raw data are passed without standardisation.

    Parameters
    ----------
    X : array-like or DataFrame, shape (n, p)
    n_sim : int, default 1000
        Number of simulated null data sets (``simulations`` in horns), ``>= 1``.
    quantile : float, default 0.95
        Null eigenvalue quantile, ``0 < quantile < 1`` (Glorfeld 1995 recommends 0.95).

    Returns
    -------
    int or None
        Number of components retained by horns. ``None`` if ``import horns`` fails
        (``ImportError``); a :class:`BaselineUnavailableWarning` whose message contains
        ``"horns"`` and ``"not installed"`` is emitted in that case.

    Raises
    ------
    ValueError
        Invalid ``n_sim``, ``quantile`` or ``X``. These checks run before ``horns`` is
        imported, so they also apply when it is not installed.

    Notes
    -----
    ``horns`` is optional and is not part of the dev extras: horns 0.6.0 requires
    ``numpy<2`` and ``numba``, while the project environment uses numpy 2.x. horns uses
    numba's internal random generator, so its output is not reproducible with a seed. It is
    imported inside the function, not at module level, so ``kfactors.baselines`` imports
    without it. The seeded kfactors implementation is ``kfactors.select_k(X, "parallel")``.
    """
    if n_sim < 1:
        raise ValueError("n_sim must be at least 1")

    if not 0 < quantile < 1:
        raise ValueError("quantile must be strictly between 0 and 1")

    A = kfactors.utils.as_2d_array(X)

    try:
        import horns
    except ImportError:
        warnings.warn(
            "horns is not installed; parallel analysis baseline is unavailable",
            BaselineUnavailableWarning,
            stacklevel=2,
        )
        return None

    return int(
        horns.parallel_analysis(
            A,
            simulations=n_sim,
            analysis_type="pca",
            quantile=quantile,
        )
    )


def optht_threshold(X, *, standardize: bool = True) -> int:
    """Gavish & Donoho (2014) optimal hard threshold (unknown noise) via ``optht``.

    With ``Z`` pre-processed as in the module docstring, ``n, p = Z.shape``,
    ``m = min(n - 1, p)`` (centring removes one degree of freedom, so only ``m`` singular values
    are non-trivial), ``sv = np.linalg.svd(Z, compute_uv=False)[:m]`` and
    ``beta = m / max(n - 1, p)``, returns ``int(optht.optht(beta, sv=sv, sigma=None))``.
    ``optht`` raises ``ValueError`` when no singular value exceeds the cutoff; ``0`` is
    returned in that case.

    Parameters
    ----------
    X : array-like or DataFrame, shape (n, p)
    standardize : bool, default True

    Returns
    -------
    int
        ``0 <= k <= m``. Equals
        ``kfactors.select_k(X, "gavish_donoho", standardize=standardize).info["k_uncapped"]``
        unless a singular value lies within ~0.05% of the cutoff (optht approximates the
        Marchenko-Pastur median numerically).

    Raises
    ------
    ValueError
        Invalid ``X``.
    """
    import optht

    Z, _, _ = kfactors.utils.preprocess(X, standardize=standardize)
    n, p = Z.shape

    m = min(n - 1, p)
    sv = np.linalg.svd(Z, compute_uv=False)[:m]
    beta = m / max(n - 1, p)

    try:
        return int(optht.optht(beta, sv=sv, sigma=None))
    except ValueError:
        return 0
