"""Offline tests of results/derived/forward_k.py (forward choice of k from the past k-curve).

Small synthetic data only (never results/): the timing map against the walk-forward engine's
own schedule (lag 1: the first holding row is two rows after the decision), no look-ahead
(corrupting every fixed-k return dated after a decision leaves its k unchanged; one row of
look-ahead would change it), a planted best k chosen at every decision, and ties -> smallest k.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from kfactors.engine import WalkForward, WalkForwardConfig
from kfactors.strategies._template import EqualWeight

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "results" / "derived" / "forward_k.py"

# The wheel job of the CI copies tests/ without results/.
pytestmark = pytest.mark.skipif(not SCRIPT.exists(), reason="results/derived/forward_k.py not found")

KS = [0, 1, 2, 3, 4]


@pytest.fixture(scope="module")
def fk():
    spec = importlib.util.spec_from_file_location("forward_k", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _contract_dates(n_panel: int, first: int, rebalance: int, lag: int):
    """Panel dates, decision dates and holding dates of the engine's timing contract."""
    idx = pd.date_range("2020-01-01", periods=n_panel, freq="D")
    last = n_panel - 1
    dec = list(range(first, last - lag, rebalance))
    hold = [r for t in dec for r in range(t + 1 + lag, min(t + rebalance + lag, last) + 1)]
    return idx, idx[dec], idx[hold]


@pytest.mark.parametrize("rebalance", [1, 3])
def test_lag1_first_holding_row_is_two_rows_after_decision(fk, make_panel, factor_returns,
                                                           rebalance):
    panel = make_panel(factor_returns(n=70, p=12, k=1, seed=1))
    eng = WalkForward(panel, EqualWeight(), WalkForwardConfig(window=20, rebalance=rebalance,
                                                              lag=1))
    res = eng.run(1)
    hmap = fk.holding_map(res.k_used.index, res.net.index, rebalance, 1)
    rows = panel.returns.index
    t = rows.get_indexer(hmap["decision"])
    assert (rows.get_indexer(hmap["hold_start"]) == t + 2).all()
    sched = eng.schedule()
    assert (hmap["hold_start"].to_numpy() == sched["hold_start"].to_numpy()).all()
    assert (hmap["hold_end"].to_numpy() == sched["hold_end"].to_numpy()).all()
    # known = saved rows dated <= the decision: everything up to the decision row itself
    assert hmap["known"].tolist() == [max(0, j * rebalance - 1) for j in range(len(hmap))]
    for d, kn in zip(hmap["decision"], hmap["known"]):
        assert kn == int((res.net.index <= d).sum())
    with pytest.raises(ValueError):            # a wrong lag contradicts the dates
        fk.holding_map(res.k_used.index, res.net.index, rebalance, 0)


@pytest.mark.parametrize("metric", ["sharpe_net", "neg_vol"])
@pytest.mark.parametrize("rebalance,lag", [(1, 0), (1, 1), (5, 0), (4, 2)])
def test_no_look_ahead(fk, metric, rebalance, lag):
    _, dec, hold = _contract_dates(150, 9, rebalance, lag)
    rng = np.random.default_rng(0)
    M = rng.normal(0.01, 0.01, (len(KS), len(hold))) * rng.uniform(0.5, 2.0, (len(KS), 1))
    hmap = fk.holding_map(dec, hold, rebalance, lag)
    fwd = hmap[hmap["known"] >= 30].reset_index(drop=True)
    base = fk.choose_k(M, KS, fwd["known"], metric, 252)
    assert len(fwd) > 5 and np.unique(base).size >= 1
    for i, d in enumerate(fwd["decision"]):
        future = np.asarray(hold > d)                       # rows realised after decision i
        assert future[:fwd["known"][i]].sum() == 0 and future[fwd["known"][i]:].all()
        bad = M.copy()
        bad[:, future] = rng.normal(0.0, 100.0, (len(KS), int(future.sum())))
        bad[KS.index(base[i]), future] = -1e3
        assert fk.choose_k(bad, KS, fwd["known"], metric, 252)[i] == base[i]
        # mutation check: one row of look-ahead (the chosen k loses 1e3 there) flips the choice
        leak = M.copy()
        leak[KS.index(base[i]), future] = -1e3
        assert fk.choose_k(leak, KS, [fwd["known"][i] + 1], metric, 252)[0] != base[i]


@pytest.mark.parametrize("metric", ["sharpe_net", "neg_vol"])
def test_planted_best_k_is_chosen_at_every_decision(fk, metric):
    _, dec, hold = _contract_dates(260, 19, 1, 1)
    rng = np.random.default_rng(3)
    M = rng.normal(0.0, 0.01, (len(KS), len(hold)))
    if metric == "sharpe_net":
        M[2] += 0.02                               # far higher Sharpe ratio from the start
    else:
        M[2] *= 0.1                                # far lower volatility from the start
    hmap = fk.holding_map(dec, hold, 1, 1)
    fwd = hmap[hmap["known"] >= 20].reset_index(drop=True)
    for window, drop in [(None, 0), (15, 0), (None, 1)]:
        k = fk.choose_k(M, KS, fwd["known"], metric, 252, window=window, drop=drop)
        assert (k == 2).all()
        assert np.array_equal(fk.forward_series(M, KS, k, fwd), M[2, fwd["hold_lo"].iloc[0]:])


def test_planted_best_k_full_pipeline(fk):
    """run_experiment on a synthetic experiment: the planted k is the oracle, regret 0, in set."""
    _, dec, hold = _contract_dates(400, 19, 1, 1)
    rng = np.random.default_rng(4)
    M = rng.normal(0.0, 0.01, (len(KS), len(hold)))
    M[3] += 0.02
    rets = pd.DataFrame(M.T, index=hold, columns=[f"k={k}" for k in KS])
    rets["onatski"], rets["mp"] = M[0], M[1]
    s = {"metric": "sharpe_net", "periods_per_year": 365, "alpha": 0.1, "n_boot": 50,
         "mean_block": None, "seed": 0, "oracle_k": 3, "oracle_set": [3],
         "walkforward": {"rebalance": 1, "lag": 1, "cost_bps": 10.0}}
    e = {"panel": "synthetic", "experiment": "planted", "summary": s, "report_rule": "onatski",
         "use": "trading", "ks": KS, "rules": ["onatski", "mp"], "returns": rets,
         "decisions": dec, "fixed": M}
    rows, paths, timing = fk.run_experiment(e)
    r = {row["spec"]: row for row in rows}[fk.PRIMARY]
    assert r["oracle_k"] == 3 and r["regret"] == 0.0 and r["fwd_in_set"]
    assert r["fwd_identical_to_k"] == "3" and r["n_switches"] == 0
    assert r["fwd_minus_report"] > 0
    assert r["fwd_metric_worst_switch"] == pytest.approx(r["fwd_metric"], rel=1e-12)
    assert timing["known_first"] == 180 and r["n_scored"] == len(hold) - 181
    assert (paths["k"] == 3).all()


def _two_regime_experiment(fk, rebalance: int, lag: int, seed: int = 7):
    """Synthetic experiment whose best k changes halfway: k = 1 first, then k = 3."""
    _, dec, hold = _contract_dates(420, 19, rebalance, lag)
    rng = np.random.default_rng(seed)
    M = rng.normal(0.0, 0.01, (len(KS), len(hold)))
    half = len(hold) // 2
    M[1, :half] += 0.004
    M[3, half:] += 0.012
    rets = pd.DataFrame(M.T, index=hold, columns=[f"k={k}" for k in KS])
    rets["onatski"], rets["mp"] = M[0], M[2]
    s = {"metric": "sharpe_net", "periods_per_year": 365, "alpha": 0.1, "n_boot": 50,
         "mean_block": None, "seed": 0, "oracle_k": 3, "oracle_set": [3],
         "walkforward": {"rebalance": rebalance, "lag": lag, "cost_bps": 0.0}}
    return {"panel": "synthetic", "experiment": "two_regimes", "summary": s,
            "report_rule": "onatski", "use": "trading", "ks": KS, "rules": ["onatski", "mp"],
            "returns": rets, "decisions": dec, "fixed": M}


def _primary_path(fk, e):
    rows, paths, _ = fk.run_experiment(e)
    row = {r["spec"]: r for r in rows}[fk.PRIMARY]
    path = paths[paths["spec"] == fk.PRIMARY].reset_index(drop=True)
    return row, path


@pytest.mark.parametrize("rebalance,lag", [(1, 1), (1, 0), (3, 0)])
def test_full_pipeline_no_look_ahead(fk, rebalance, lag):
    """End to end through run_experiment: rows dated after a decision cannot change its k."""
    e = _two_regime_experiment(fk, rebalance, lag)
    _, base = _primary_path(fk, e)
    assert base["k"].nunique() >= 2                   # the regime switch is picked up
    hold = e["returns"].index
    for i in (5, len(base) // 2, len(base) - 3):
        d = pd.Timestamp(base.loc[i, "decision"])
        future = np.asarray(hold > d)
        bad = e["returns"].copy()
        # after d, every k loses heavily except k = 4: one leaked row would flip the choice to 4
        noise = np.random.default_rng(i).normal(0.0, 0.01, (int(future.sum()), bad.shape[1]))
        bad.loc[future, :] = -5.0 + noise
        bad.loc[future, "k=4"] = 0.05 + noise[:, 0]
        e_bad = dict(e, returns=bad, fixed=bad[[f"k={k}" for k in KS]].to_numpy(dtype=float).T)
        _, path_bad = _primary_path(fk, e_bad)
        assert (path_bad.loc[:i, "k"].to_numpy() == base.loc[:i, "k"].to_numpy()).all()


@pytest.mark.parametrize("rebalance,lag", [(1, 1), (3, 0)])
def test_forward_series_earns_the_chosen_k_on_its_holding_rows(fk, rebalance, lag):
    """Rebuild the forward series from the published k path; its metric must match exactly."""
    e = _two_regime_experiment(fk, rebalance, lag, seed=11)
    row, path = _primary_path(fk, e)
    rets = e["returns"]
    parts = []
    for _, p in path.iterrows():
        on = (rets.index >= pd.Timestamp(p["hold_start"])) & (
            rets.index <= pd.Timestamp(p["hold_end"]))
        parts.append(rets.loc[on, f"k={int(p['k'])}"].to_numpy())
    series = np.concatenate(parts)
    assert len(series) == row["n_scored"]
    metric = fk.METRICS[row["metric"]].fn(series[None, :], 365)[0]
    assert metric == pytest.approx(row["fwd_metric"], rel=1e-12, abs=1e-15)


def test_ties_pick_the_smallest_k(fk):
    rng = np.random.default_rng(5)
    ks = [0, 2, 3, 5, 9]
    M = rng.normal(0.0, 0.01, (len(ks), 120))
    M[ks.index(3)] = M[ks.index(5)] = rng.normal(0.02, 0.01, 120)   # tied best: k = 3 and 5
    known = [40, 80, 120]
    assert (fk.choose_k(M, ks, known, "sharpe_net", 252) == 3).all()
    same = np.tile(rng.normal(0.0, 0.01, 120), (len(ks), 1))         # all tied
    assert (fk.choose_k(same, ks, known, "sharpe_net", 252) == 0).all()
    assert (fk.choose_k(same, ks, known, "neg_vol", 252) == 0).all()
    # a constant (flat) series has no finite score and never wins, even for neg_vol
    flat = M.copy()
    flat[0] = 0.0
    assert (fk.choose_k(flat, ks, known, "neg_vol", 252) != 0).all()
    with pytest.raises(ValueError):
        fk.choose_k(M, [0, 3, 2, 5, 9], known, "sharpe_net", 252)
