"""Proportional transaction-cost model (scenarios, NOT observed costs).

c is the cost per dollar traded on each side. Cost of a trade = c * (dollars bought + dollars sold) = c * V_pre * TWT.

Pro-rata fee convention (primary):
    trades            D$_i  = V_pre (w_i - w~_i)
    fee               F     = c * sum|D$_i| = kappa * V_pre ,  kappa = c * TWT
    post-trade value  V_post = V_pre - F = (1 - kappa) V_pre
    holdings          h_i   = (1 - kappa) V_pre w_i          -> weights h_i / V_post = w_i  (exactly)
The fee is a debit from the account, not an additional trade: it creates no turnover and no further fee.

Exact fixed-point reference (validation only): fee charged on dollar trades sized to land exactly on V_post * w,
    V = V_pre - c * sum|V w_i - V_pre w~_i| ,
whose right-hand side minus V is continuous and strictly decreasing for c < 1, so the root is unique and is found
by bisection on [0, V_pre].
"""
from __future__ import annotations

import numpy as np

BASELINE_BPS = 10.0
SCENARIOS_BPS = (0.0, 5.0, 10.0, 25.0, 50.0, 100.0)
WEIGHT_TOL = 1e-9


class CostError(ValueError):
    pass


def to_rate(c_bps: float) -> float:
    if not np.isfinite(c_bps) or c_bps < 0 or c_bps >= 1e4:
        raise CostError(f"invalid cost {c_bps!r} bp")
    return float(c_bps) / 1e4


def turnover(w_target: np.ndarray, w_pre: np.ndarray) -> dict:
    """Buys, sells, TWT = buys + sells, OWT = max(buys, sells) for weight vectors (w_pre = 0 for the initial cash purchase)."""
    d = np.asarray(w_target, float) - np.asarray(w_pre, float)
    buys, sells = float(d[d > 0].sum()), float(-d[d < 0].sum())
    return {"buys": buys, "sells": sells, "twt": buys + sells, "owt": max(buys, sells)}


def dollar_ledger(v_pre: float, w_pre: np.ndarray, w_target: np.ndarray, c_bps: float) -> dict:
    """Dollar-level reconciliation of one trade under the pro-rata fee convention."""
    c = to_rate(c_bps)
    w_pre, w_target = np.asarray(w_pre, float), np.asarray(w_target, float)
    if v_pre <= 0 or abs(w_target.sum() - 1.0) > WEIGHT_TOL or w_target.min() < -WEIGHT_TOL:
        raise CostError("invalid pre-trade value or target weights")
    trades = v_pre * (w_target - w_pre)
    twt = turnover(w_target, w_pre)["twt"]
    fee = c * float(np.abs(trades).sum())
    kappa = c * twt
    h_post = (1.0 - kappa) * v_pre * w_target
    return {"trades": trades, "fee": fee, "kappa": kappa, "v_post": float(h_post.sum()), "holdings": h_post,
            "weights_post": h_post / h_post.sum(), "twt": twt}


def exact_post_trade_value(v_pre: float, w_pre: np.ndarray, w_target: np.ndarray, c_bps: float,
                           tol: float = 1e-15) -> float:
    """Unique solution of V = V_pre - c * sum|V w - V_pre w~| (bisection; preconditions checked)."""
    c = to_rate(c_bps)
    if c >= 1.0:
        raise CostError("bisection precondition (c < 1) violated")
    w_pre, w_target = np.asarray(w_pre, float), np.asarray(w_target, float)

    def f(v):
        return v_pre - c * np.abs(v * w_target - v_pre * w_pre).sum() - v

    lo, hi = 0.0, float(v_pre)
    if not (f(lo) > 0 and f(hi) <= 0):
        raise CostError("bisection bracket does not change sign")
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if f(mid) > 0:
            lo = mid
        else:
            hi = mid
        if hi - lo <= tol * max(1.0, v_pre):
            break
    return 0.5 * (lo + hi)


def net_from_gross(gross: np.ndarray, twt_start: np.ndarray, c_bps: float) -> np.ndarray:
    """r^n_j = (1 - kappa_{j-1}) (1 + r^g_j) - 1 with kappa = c * TWT of the trade executed at the START of month j."""
    gross, twt_start = np.asarray(gross, float), np.asarray(twt_start, float)
    if gross.shape != twt_start.shape:
        raise CostError("gross and turnover shapes differ")
    kappa = to_rate(c_bps) * twt_start
    return (1.0 - kappa) * (1.0 + gross) - 1.0
