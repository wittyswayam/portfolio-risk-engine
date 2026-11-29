"""Portfolio accounting for monthly rebalancing to target weights.

Timeline: formation dates d_0..d_639 (targets w_0..w_639). Realised month j = 1..m runs d_{j-1} -> d_j and holds
`held[j-1]` (primary: held = w_0..w_638, the final target w_639 has no holding month and is never traded).

    gross return          r^g_j  = held_j' R_j
    drifted weights       w~_j   = held_j o (1+R_j) / (1 + r^g_j)             (sum = 1)
    trade at end of j     D      = held_{j+1} - w~_j                         (rebalance into the next month)
    initial investment    D_0    = held_1 - 0 (cash purchase): buys = 1, sells = 0, TWT = OWT = 1
    TWT = buys + sells ; OWT = max(buys, sells) (= TWT/2 for every rebalance, since both sides are fully invested)

Month j is charged for the trade that ENABLES it (executed at its start): kappa_{j-1} = c * TWT_{j-1}. There are
m costs for m months (initial purchase + m-1 rebalances); no liquidation at the end.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from portfolio_engine.backtest.costs import WEIGHT_TOL, net_from_gross


class AccountingError(ValueError):
    pass


@dataclass(frozen=True)
class AccountingResult:
    index: pd.DatetimeIndex            # realisation month ends (length m)
    gross: np.ndarray                  # r^g_j
    twt_start: np.ndarray              # TWT of the trade executed at the start of month j (month 1 = initial purchase = 1)
    pre_trade_weights: np.ndarray      # drifted weights at the end of months 1..m-1 ((m-1) x n)
    buys: np.ndarray                   # rebalancing trades (m-1)
    sells: np.ndarray

    @property
    def initial_twt(self) -> float:
        return float(self.twt_start[0])

    @property
    def rebalance_twt(self) -> np.ndarray:
        return self.twt_start[1:]

    @property
    def rebalance_owt(self) -> np.ndarray:
        return np.maximum(self.buys, self.sells)

    def net(self, c_bps: float) -> np.ndarray:
        return net_from_gross(self.gross, self.twt_start, c_bps)


def run_accounting(held: np.ndarray, returns: np.ndarray, index: pd.DatetimeIndex) -> AccountingResult:
    held, R = np.asarray(held, float), np.asarray(returns, float)
    if held.ndim != 2 or held.shape != R.shape or len(index) != held.shape[0] or held.shape[0] < 2:
        raise AccountingError("held weights, returns and index must align (m x n, m >= 2)")
    if not (np.isfinite(held).all() and np.isfinite(R).all()):
        raise AccountingError("non-finite weights or returns")
    if np.abs(held.sum(axis=1) - 1.0).max() > WEIGHT_TOL or held.min() < -WEIGHT_TOL:
        raise AccountingError("held weights must be long-only and fully invested")
    if (1.0 + R).min() <= 0:
        raise AccountingError("asset return <= -100%")
    gross = (held * R).sum(axis=1)
    if (1.0 + gross).min() <= 0:
        raise AccountingError("portfolio return <= -100%")
    drift = held * (1.0 + R) / (1.0 + gross)[:, None]
    pre = drift[:-1]
    d = held[1:] - pre
    buys, sells = np.where(d > 0, d, 0.0).sum(axis=1), np.where(d < 0, -d, 0.0).sum(axis=1)
    if np.abs(buys - sells).max() > 1e-9:
        raise AccountingError("buys and sells differ for a fully invested rebalance")
    twt = np.concatenate([[1.0], buys + sells])
    return AccountingResult(index=index, gross=gross, twt_start=twt, pre_trade_weights=pre, buys=buys, sells=sells)


def primary_holdings(weights: pd.DataFrame, total: pd.DataFrame, window: int):
    """Primary timing (Phase 3/4): month j holds the target formed at d_{j-1}. Returns held, R, index."""
    realized = total.iloc[window:]
    if len(weights) != len(realized) + 1 or not weights.index[1:].equals(realized.index):
        raise AccountingError("weights must be indexed by d_0..d_m with realised months d_1..d_m")
    if list(weights.columns) != list(total.columns):
        raise AccountingError("weight and return columns differ")
    return weights.to_numpy(float)[:-1], realized.to_numpy(float), realized.index


def delayed_holdings(weights: pd.DataFrame, total: pd.DataFrame, window: int):
    """Delayed execution (exploratory): the signal at d_t is traded at d_{t+1}; month j holds the target of d_{j-2}.
    The first realised month has no earlier target, so the sample has m-1 months."""
    held, R, idx = primary_holdings(weights, total, window)
    return held[:-1], R[1:], idx[1:]
