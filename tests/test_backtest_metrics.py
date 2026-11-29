"""Stage 2: performance metrics (hand-calculated + independent loop references) and benchmarks."""
import math

import numpy as np
import pandas as pd
import pytest

from portfolio_engine.backtest import benchmarks as B
from portfolio_engine.backtest import metrics as M

R = [0.10, -0.10, 0.20, 0.0]
RF = [0.01, 0.0, 0.01, 0.0]


def test_hand_calculations():
    x = [0.09, -0.10, 0.19, 0.0]
    assert M.ann_arithmetic(R) == pytest.approx(12 * 0.05)
    assert M.ann_geometric(R) == pytest.approx((1.1 * 0.9 * 1.2 * 1.0) ** (12 / 4) - 1, rel=1e-13)    # 1.188^3 - 1
    std_r = math.sqrt(sum((v - 0.05) ** 2 for v in R) / 3)
    assert M.ann_vol(R) == pytest.approx(math.sqrt(12) * std_r, rel=1e-14)
    mx = sum(x) / 4
    sx = math.sqrt(sum((v - mx) ** 2 for v in x) / 3)
    assert M.sharpe(x) == pytest.approx(math.sqrt(12) * mx / sx, rel=1e-14)
    dd = math.sqrt(12 * (0.10 ** 2) / 4)                       # only one negative excess month, -0.10
    assert M.downside_deviation(x) == pytest.approx(dd, rel=1e-14)
    assert M.sortino(x) == pytest.approx(12 * mx / dd, rel=1e-14)


def test_total_and_excess_volatility_differ_only_through_rf():
    r = np.array(R); rf = np.array(RF)
    assert M.ann_vol(r) != M.ann_vol(r - rf)
    assert M.ann_vol(r) == pytest.approx(M.ann_vol(r - np.full(4, 0.003)), rel=1e-14)       # a constant RF changes nothing
    row = M.metric_row(r, rf)
    assert row["ann_vol_total"] == pytest.approx(M.ann_vol(r)) and row["ann_vol_excess"] == pytest.approx(M.ann_vol(r - rf))


def test_wealth_and_drawdown_hand_example():
    r = [0.10, -0.20, 0.05, -0.10, 0.30]
    np.testing.assert_allclose(M.wealth(r), [1, 1.1, 0.88, 0.924, 0.8316, 1.08108], atol=1e-14)
    np.testing.assert_allclose(M.drawdown_series(r), [0, 0, -0.2, -0.16, -0.244, 1.08108 / 1.1 - 1], atol=1e-14)
    assert M.max_drawdown(r) == pytest.approx(-0.244, abs=1e-14)
    assert M.calmar(r) == pytest.approx(M.ann_geometric(r) / 0.244, rel=1e-13)


def test_drawdown_counts_initial_wealth_and_has_no_look_ahead():
    assert M.max_drawdown([-0.1, 0.05, 0.05]) == pytest.approx(-0.1, abs=1e-15)          # loss from the initial wealth 1
    rng = np.random.default_rng(0)
    r = rng.normal(0.01, 0.05, 80)
    full = M.drawdown_series(r)
    for t in (10, 40, 79):
        np.testing.assert_allclose(M.drawdown_series(r[:t])[:t + 1], full[:t + 1], atol=1e-15)    # prefix-invariance
    assert M.max_drawdown(np.full(10, 0.01)) == 0.0 and math.isnan(M.calmar(np.full(10, 0.01)))


@pytest.mark.parametrize("seed", range(5))
def test_metrics_against_independent_loop_reference(seed):
    rng = np.random.default_rng(seed)
    r = rng.normal(0.008, 0.045, 120)
    rf = rng.uniform(0, 0.004, 120)
    x = r - rf
    # loop references
    w, peak, mdd, prod = 1.0, 1.0, 0.0, 1.0
    for v in r:
        w *= 1 + v; peak = max(peak, w); mdd = min(mdd, w / peak - 1); prod *= 1 + v
    mean = sum(r) / 120
    var = sum((v - mean) ** 2 for v in r) / 119
    xm = sum(x) / 120
    xs = math.sqrt(sum((v - xm) ** 2 for v in x) / 119)
    dd = math.sqrt(12 * sum(min(v, 0.0) ** 2 for v in x) / 120)
    row = M.metric_row(r, rf)
    assert row["max_drawdown"] == pytest.approx(mdd, abs=1e-13) and row["final_wealth"] == pytest.approx(prod, rel=1e-12)
    assert row["ann_geometric"] == pytest.approx(prod ** (12 / 120) - 1, rel=1e-11)
    assert row["ann_vol_total"] == pytest.approx(math.sqrt(12 * var), rel=1e-12)
    assert row["sharpe"] == pytest.approx(math.sqrt(12) * xm / xs, rel=1e-12)
    assert row["sortino"] == pytest.approx(12 * xm / dd, rel=1e-12)
    assert row["ann_geometric"] < row["ann_arithmetic"]                                  # volatility drag


def test_tracking_error_and_information_ratio():
    r = np.array([0.02, 0.01, -0.01, 0.03]); b = np.array([0.01, 0.01, 0.0, 0.02])
    a = r - b
    te = math.sqrt(12) * math.sqrt(sum((v - a.mean()) ** 2 for v in a) / 3)
    assert M.tracking_error(r, b) == pytest.approx(te, rel=1e-13)
    assert M.information_ratio(r, b) == pytest.approx(12 * a.mean() / te, rel=1e-13)
    row = M.metric_row(r, np.zeros(4), {"b": b, "self": r})
    assert math.isnan(row["tracking_error_vs_self"]) and row["tracking_error_vs_b"] == pytest.approx(te)


def test_gross_and_net_use_same_functions_and_net_is_lower():
    rng = np.random.default_rng(1)
    g = rng.normal(0.01, 0.04, 100)
    net = (1 - 0.001) * (1 + g) - 1
    assert M.ann_geometric(net) < M.ann_geometric(g) and M.sharpe(net) < M.sharpe(g) and M.max_drawdown(net) <= M.max_drawdown(g) + 1e-12


@pytest.mark.parametrize("bad", [[0.1, np.nan, 0.2], [0.1, 0.2], [[0.1, 0.2, 0.3]], [0.1, -1.0, 0.2], [0.1, -1.5, 0.2]])
def test_invalid_inputs(bad):
    with pytest.raises(M.MetricError):
        M.wealth(bad)
    with pytest.raises(M.MetricError):
        M.ann_geometric(bad)
    with pytest.raises(M.MetricError):
        M.metric_row(bad, [0.0] * 3)


def test_alignment_errors_and_extreme_returns_are_kept():
    with pytest.raises(M.MetricError):
        M.excess([0.1, 0.2, 0.3], [0.0, 0.0])
    with pytest.raises(M.MetricError):
        M.tracking_error([0.1, 0.2, 0.3], [0.1, 0.2])
    extreme = np.array([-0.34, 0.44, 0.01, -0.2, 0.05])                                    # real-data-sized extremes: no winsorising
    assert M.wealth(extreme)[-1] == pytest.approx(np.prod(1 + extreme), rel=1e-14)


# ---------------------------------------------------------------- benchmarks
def test_buy_and_hold_hand_example_and_difference_from_rebalanced():
    R2 = np.array([[0.10, 0.00], [0.00, 0.20]])
    bh = B.buy_and_hold_equal_weight(R2)
    # V1 = (1.1 + 1.0)/2 = 1.05 ; V2 = (1.1 + 1.2)/2 = 1.15
    np.testing.assert_allclose(bh, [0.05, 1.15 / 1.05 - 1], atol=1e-15)
    rebalanced = R2.mean(axis=1)
    assert not np.allclose(bh, rebalanced)
    np.testing.assert_allclose(np.cumprod(1 + bh), [1.05, 1.15], atol=1e-14)


def test_benchmark_returns_alignment_and_market_definition():
    idx = pd.date_range("2000-01-31", periods=8, freq="ME", name="date")
    rng = np.random.default_rng(0)
    total = pd.DataFrame(rng.normal(0.01, 0.03, (8, 3)), index=idx, columns=list("ABC"))
    rf = pd.Series(rng.uniform(0, 0.003, 8), index=idx)
    fac = pd.DataFrame({"Mkt-RF": rng.normal(0.005, 0.04, 8)}, index=idx)
    out = B.benchmark_returns(total, rf, fac, 4)
    assert out.index.equals(idx[4:]) and list(out.columns) == ["market", "bh_ew", "cash"]
    np.testing.assert_allclose(out["market"], fac["Mkt-RF"].iloc[4:] + rf.iloc[4:], atol=1e-15)    # Mkt-RF + RF once
    np.testing.assert_allclose(out["cash"], rf.iloc[4:])
    with pytest.raises(ValueError):
        B.benchmark_returns(total, rf.iloc[1:], fac, 4)
    with pytest.raises(ValueError):
        B.buy_and_hold_equal_weight(np.array([[np.nan, 0.1]]))
