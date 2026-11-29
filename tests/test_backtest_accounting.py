"""Stage 1: costs, trades, turnover, drift, gross-to-net reconciliation, accounting identities."""
import numpy as np
import pandas as pd
import pytest

from portfolio_engine.backtest import accounting as A
from portfolio_engine.backtest import costs as C


# ---------- hand examples (see docs/backtest.md)
def test_hand_example_rebalance():
    led = C.dollar_ledger(200.0, [0.55, 0.45], [0.5, 0.5], 10.0)
    np.testing.assert_allclose(led["trades"], [-10.0, 10.0], atol=1e-12)
    assert led["twt"] == pytest.approx(0.1) and led["fee"] == pytest.approx(0.02) and led["kappa"] == pytest.approx(1e-4)
    assert led["v_post"] == pytest.approx(199.98, abs=1e-12)
    np.testing.assert_allclose(led["holdings"], [99.99, 99.99], atol=1e-12)
    np.testing.assert_allclose(led["weights_post"], [0.5, 0.5], atol=1e-15)


def test_hand_example_initial_investment():
    led = C.dollar_ledger(100.0, [0.0, 0.0], [0.6, 0.4], 10.0)
    np.testing.assert_allclose(led["trades"], [60.0, 40.0], atol=1e-12)
    assert led["twt"] == 1.0 and led["fee"] == pytest.approx(0.1) and led["v_post"] == pytest.approx(99.9, abs=1e-12)
    np.testing.assert_allclose(led["holdings"], [59.94, 39.96], atol=1e-12)
    np.testing.assert_allclose(led["weights_post"], [0.6, 0.4], atol=1e-15)
    t = C.turnover(np.array([0.6, 0.4]), np.zeros(2))
    assert (t["buys"], t["sells"], t["twt"], t["owt"]) == (1.0, 0.0, 1.0, 1.0)
    # exact fixed point: V = 100/1.001 ; the pro-rata convention differs at order c^2
    assert C.exact_post_trade_value(100.0, [0, 0], [0.6, 0.4], 10.0) == pytest.approx(100 / 1.001, abs=1e-12)


@pytest.mark.parametrize("seed", range(10))
def test_ledger_identities_random(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(2, 8))
    w, wp = rng.dirichlet(np.ones(n)), rng.dirichlet(np.ones(n))
    v, c = float(rng.uniform(10, 1000)), float(rng.choice(C.SCENARIOS_BPS))
    led = C.dollar_ledger(v, wp, w, c)
    assert led["fee"] == pytest.approx(c / 1e4 * np.abs(led["trades"]).sum(), rel=1e-13)          # fee = c * traded dollars
    assert led["v_post"] == pytest.approx(v - led["fee"], rel=1e-13)                              # post value = pre - fee
    np.testing.assert_allclose(led["weights_post"], w, atol=1e-14)                                # weights stay at target
    assert led["trades"].sum() == pytest.approx(0.0, abs=1e-9 * v)                                # self-financing before the fee
    t = C.turnover(w, wp)
    assert t["buys"] == pytest.approx(t["sells"], abs=1e-12) and t["twt"] == pytest.approx(2 * t["owt"], rel=1e-12)
    ex = C.exact_post_trade_value(v, wp, w, c)                                                    # exact convention: O(c^2) gap
    assert abs(ex - led["v_post"]) / v <= (c / 1e4) ** 2 * 4 + 1e-14


def test_cost_validation():
    for bad in (-1.0, float("nan"), 1e4):
        with pytest.raises(C.CostError):
            C.to_rate(bad)
    with pytest.raises(C.CostError):
        C.net_from_gross(np.zeros(3), np.zeros(4), 10)
    with pytest.raises(C.CostError):
        C.dollar_ledger(100.0, [0.5, 0.5], [0.7, 0.7], 10)


# ---------- drift, trades and multi-period accounting (hand-calculated)
def small_case():
    idx = pd.date_range("2000-01-31", periods=3, freq="ME")
    held = np.array([[0.5, 0.5], [0.4, 0.6], [0.4, 0.6]])
    R = np.array([[0.10, -0.10], [0.20, 0.00], [0.0, 0.0]])
    return held, R, idx


def test_drift_trades_and_net_hand_calculation():
    held, R, idx = small_case()
    res = A.run_accounting(held, R, idx)
    # month 1: gross 0.5*.1+.5*-.1 = 0 ; drifted weights (0.55, 0.45) ; trade to (0.4,0.6): buys .15 sells .15
    np.testing.assert_allclose(res.gross, [0.0, 0.08, 0.0], atol=1e-15)
    np.testing.assert_allclose(res.pre_trade_weights[0], [0.55, 0.45], atol=1e-15)
    # month 2: held (0.4,0.6), R (.2, 0): gross .08, drifted (0.48/1.08, .6/1.08) ; trade to (0.4, 0.6)
    np.testing.assert_allclose(res.pre_trade_weights[1], [0.48 / 1.08, 0.6 / 1.08], atol=1e-15)
    np.testing.assert_allclose(res.buys, [0.15, 0.6 - 0.6 / 1.08], atol=1e-14)
    np.testing.assert_allclose(res.sells, res.buys, atol=1e-14)
    np.testing.assert_allclose(res.twt_start, [1.0, 0.30, 2 * (0.6 - 0.6 / 1.08)], atol=1e-14)
    assert res.initial_twt == 1.0 and len(res.rebalance_twt) == 2 and np.allclose(res.rebalance_owt, res.rebalance_twt / 2)
    c = 0.001
    net = res.net(10.0)
    expected = [(1 - c * 1.0) * 1.0 - 1, (1 - c * 0.30) * 1.08 - 1, (1 - c * res.twt_start[2]) * 1.0 - 1]
    np.testing.assert_allclose(net, expected, atol=1e-15)
    np.testing.assert_allclose(res.net(0.0), res.gross, atol=0)


def test_gross_to_net_reconciliation_and_wealth_identity():
    rng = np.random.default_rng(3)
    m, n = 60, 5
    held = rng.dirichlet(np.ones(n), size=m)
    R = rng.normal(0.01, 0.05, (m, n))
    res = A.run_accounting(held, R, pd.date_range("2000-01-31", periods=m, freq="ME"))
    for c in (5.0, 10.0, 100.0):
        net = res.net(c)
        np.testing.assert_allclose(res.gross - net, c / 1e4 * res.twt_start * (1 + res.gross), atol=1e-15)   # r^g - r^n = kappa (1+r^g)
        # dollar-level ledger replay reproduces the wealth path: no double counting
        v = 1.0
        w_pre = np.zeros(n)
        for j in range(m):
            led = C.dollar_ledger(v, w_pre, held[j], c)
            np.testing.assert_allclose(led["weights_post"], held[j], atol=1e-13)
            v = led["v_post"] * (1 + res.gross[j])
            w_pre = res.pre_trade_weights[j] if j < m - 1 else w_pre
        assert v == pytest.approx(np.prod(1 + net), rel=1e-12)
    assert (res.net(25.0) < res.net(5.0)).all()
    np.testing.assert_allclose(res.net(0.0), res.gross, rtol=0, atol=1e-15)      # zero cost: net == gross up to rounding of (1+g)-1


def test_constant_target_with_identical_assets_has_only_initial_turnover():
    m, n = 12, 4
    held = np.full((m, n), 0.25)
    R = np.tile(np.array([[0.01, 0.01, 0.01, 0.01]]), (m, 1))
    res = A.run_accounting(held, R, pd.date_range("2000-01-31", periods=m, freq="ME"))
    assert res.twt_start[0] == 1.0 and np.allclose(res.twt_start[1:], 0.0, atol=1e-15)


def test_equal_weight_monthly_rebalance_has_drift_turnover():
    held = np.full((3, 2), 0.5)
    R = np.array([[0.2, 0.0], [0.0, 0.0], [0.0, 0.0]])
    res = A.run_accounting(held, R, pd.date_range("2000-01-31", periods=3, freq="ME"))
    assert res.sells[0] == pytest.approx(0.6 / 1.1 - 0.5, abs=1e-15) and res.buys[0] == pytest.approx(res.sells[0], abs=1e-15)
    assert res.sells[1] == pytest.approx(0.0, abs=1e-15)               # no drift when returns are zero


def test_timing_primary_vs_delayed_holdings_and_no_final_trade():
    total = pd.DataFrame(np.arange(1, 9 * 2 + 1, dtype=float).reshape(9, 2) / 100,
                         index=pd.date_range("2000-01-31", periods=9, freq="ME"), columns=["A", "B"])
    window = 4
    fd = total.index[window - 1:]                                  # 6 formation dates d_0..d_5
    w = pd.DataFrame(np.random.default_rng(0).dirichlet([1, 1], size=len(fd)), index=fd, columns=["A", "B"])
    held, R, idx = A.primary_holdings(w, total, window)
    assert held.shape == (5, 2) and idx[0] == total.index[window] and idx[-1] == total.index[-1]
    np.testing.assert_allclose(held, w.to_numpy()[:-1])            # the last target is never held or traded
    np.testing.assert_allclose(R, total.iloc[window:].to_numpy())
    dh, dR, didx = A.delayed_holdings(w, total, window)
    assert dh.shape == (4, 2) and didx[0] == idx[1]
    np.testing.assert_allclose(dh, w.to_numpy()[:-2])              # month j holds the target of d_{j-2}
    np.testing.assert_allclose(dR, R[1:])
    with pytest.raises(A.AccountingError):
        A.primary_holdings(w.iloc[:-1], total, window)


def test_accounting_invalid_inputs():
    held, R, idx = small_case()
    for h, r, i in [(held[:2], R, idx), (held * 1.1, R, idx), (np.where(held > 0.45, 1.2, -0.2), R, idx)]:
        with pytest.raises(A.AccountingError):
            A.run_accounting(h, r, i)
    bad = R.copy(); bad[0, 0] = np.nan
    with pytest.raises(A.AccountingError):
        A.run_accounting(held, bad, idx)
    bad = R.copy(); bad[0, 0] = -1.0
    with pytest.raises(A.AccountingError):
        A.run_accounting(held, bad, idx)
