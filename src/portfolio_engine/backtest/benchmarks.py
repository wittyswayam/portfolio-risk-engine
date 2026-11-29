"""Benchmarks constructed only from the existing Phase 2 data.

  market   : Mkt-RF + RF from the FF5 file (total return of the market factor portfolio; zero costs). NOT a basket of the
             25 portfolios, and the 25 portfolios and the factors share Fama-French construction.
  bh_ew    : equal-weight BUY-AND-HOLD of the 25 portfolios from d_0 (no rebalancing; isolates the effect of rebalancing).
  cash     : RF.
The monthly-rebalanced equal-weight portfolio is the headline `ew` strategy itself (not duplicated here).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def buy_and_hold_equal_weight(realized: np.ndarray) -> np.ndarray:
    """V_j = (1/n) sum_i prod_{s<=j}(1+R_{i,s}),  r_j = V_j / V_{j-1} - 1,  V_0 = 1."""
    R = np.asarray(realized, float)
    if R.ndim != 2 or not np.isfinite(R).all() or (1 + R).min() <= 0:
        raise ValueError("invalid asset returns")
    v = np.concatenate([[1.0], (np.cumprod(1.0 + R, axis=0)).mean(axis=1)])
    return v[1:] / v[:-1] - 1.0


def benchmark_returns(total: pd.DataFrame, rf: pd.Series, factors: pd.DataFrame, window: int) -> pd.DataFrame:
    realized = total.iloc[window:]
    idx = realized.index
    if not (rf.index.equals(total.index) and factors.index.equals(total.index)):
        raise ValueError("total returns, RF and factors must share an index")
    mkt = factors["Mkt-RF"].loc[idx] + rf.loc[idx]
    out = pd.DataFrame({"market": mkt.to_numpy(), "bh_ew": buy_and_hold_equal_weight(realized.to_numpy()),
                        "cash": rf.loc[idx].to_numpy()}, index=idx)
    out.index.name = "date"
    return out
