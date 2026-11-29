"""Frictionless monthly strategy returns:  r_p,t+1 = w_t' R_total,t+1 .

Weights formed at formation month t (information through t only) are held for month t+1 and rebalanced to the
same target every month: no transaction costs, turnover charges, weight drift or other portfolio accounting.
The final formation date has no following realised month and is excluded, so 640 formation weights give 639
realised monthly returns (1973-07 .. 2026-09). RF is subtracted exactly once, from the total return of the
realisation month: excess = total - RF_{t+1}. This is the minimal Phase 4 input, not the Phase 5 backtest.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from portfolio_engine.risk import expected_returns as E

WEIGHT_SUM_TOL = 1e-9
LOWER_TOL = 1e-9


class StrategyReturnError(ValueError):
    pass


def realized_strategy_returns(weights: pd.DataFrame, total: pd.DataFrame, rf: pd.Series,
                              window: int = E.WINDOW_MONTHS) -> pd.DataFrame:
    """Columns total_return and excess_return, indexed by realisation month (weights.index[1:])."""
    if not total.index.equals(rf.index):
        raise StrategyReturnError("total returns and RF must share an identical date index")
    formation = E.formation_dates(total.index, window)
    if not weights.index.equals(formation):
        raise StrategyReturnError("weights must be indexed by exactly the validated formation dates")
    if list(weights.columns) != list(total.columns):
        raise StrategyReturnError("weights and returns must have the same asset columns")
    w = weights.to_numpy(dtype=float)
    if not np.isfinite(w).all():
        raise StrategyReturnError("non-finite weights")
    if np.abs(w.sum(axis=1) - 1.0).max() > WEIGHT_SUM_TOL or w.min() < -LOWER_TOL:
        raise StrategyReturnError("weights must be long-only and fully invested")
    realized = total.iloc[window:]                          # months following formation dates 1..639
    if not weights.index[1:].equals(realized.index):        # the final formation date has no realisation
        raise StrategyReturnError("formation / realisation dates are misaligned")
    r_total = (w[:-1] * realized.to_numpy()).sum(axis=1)    # w_t' R_{t+1}
    out = pd.DataFrame({"total_return": r_total, "excess_return": r_total - rf.loc[realized.index].to_numpy()},
                       index=realized.index)
    out.index.name = "date"
    return out
