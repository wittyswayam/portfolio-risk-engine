"""Excess returns, formation schedule and rolling expected-return estimation.

Timing convention: a formation date t is a month-end. Estimates at t use ONLY the `window`
most recent completed monthly observations ending at t (inclusive); the resulting weights are
meant for the return of month t+1. Every function here slices by `index <= end`, so rows after
t can never enter an estimate (tested by perturbing all later rows).

Expected returns are arithmetic means of monthly EXCESS returns (total - RF), annualized by x12.
No shrinkage is applied.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

PERIODS_PER_YEAR = 12
WINDOW_MONTHS = 120


def excess_returns(total: pd.DataFrame, rf: pd.Series) -> pd.DataFrame:
    """Monthly excess returns = total returns minus the same month's RF."""
    if not total.index.equals(rf.index):
        raise ValueError("total returns and RF must share an identical date index")
    return total.sub(rf, axis=0)


def _check_index(index: pd.DatetimeIndex) -> None:
    if not index.is_unique or not index.is_monotonic_increasing:
        raise ValueError("index must be unique and increasing")
    if not (index == index + pd.offsets.MonthEnd(0)).all():
        raise ValueError("index must be month-end timestamps")
    months = index.year * 12 + index.month
    if (np.diff(months) != 1).any():
        raise ValueError("index has missing months")


def formation_dates(index: pd.DatetimeIndex, window: int = WINDOW_MONTHS) -> pd.DatetimeIndex:
    """Every month-end with a full window behind it: index[window-1:]."""
    _check_index(index)
    if len(index) < window:
        raise ValueError(f"need at least {window} months, have {len(index)}")
    return index[window - 1:]


def formation_schedule(index: pd.DatetimeIndex, window: int = WINDOW_MONTHS) -> pd.DataFrame:
    """Formation date and the month in which the weights are held (NaT for the final date,
    which has no following observation and must not be treated as a realized month)."""
    dates = formation_dates(index, window)
    realized = pd.Series(dates[1:].append(pd.DatetimeIndex([pd.NaT])), index=dates, name="realization")
    return pd.DataFrame({"formation": dates, "realization": realized.to_numpy()}).set_index("formation")


def window_ending_at(df: pd.DataFrame, end, window: int = WINDOW_MONTHS) -> pd.DataFrame:
    """The `window` consecutive monthly rows ending at `end` (inclusive). Raises on a short,
    gapped or NaN-containing window; never looks past `end`."""
    end = pd.Timestamp(end)
    _check_index(df.index)
    if end not in df.index:
        raise KeyError(f"{end.date()} is not in the index")
    pos = df.index.get_loc(end)
    if pos < window - 1:
        raise ValueError(f"only {pos + 1} months available up to {end.date()}, need {window}")
    win = df.iloc[pos - window + 1: pos + 1]
    if win.index[-1] != end or len(win) != window:   # defensive: guards the slicing above
        raise AssertionError("window does not end at the formation date")
    if win.isna().any().any():
        raise ValueError(f"NaN in the window ending {end.date()}")
    return win


def annualize_mean(mean_monthly, periods: int = PERIODS_PER_YEAR):
    return np.asarray(mean_monthly, dtype=float) * periods


def expected_excess_returns(excess: pd.DataFrame, end, window: int = WINDOW_MONTHS,
                            periods: int = PERIODS_PER_YEAR) -> np.ndarray:
    """Annualized rolling arithmetic mean of monthly excess returns as of formation date `end`."""
    return annualize_mean(window_ending_at(excess, end, window).to_numpy().mean(axis=0), periods)


def rolling_expected_excess_returns(excess: pd.DataFrame, window: int = WINDOW_MONTHS,
                                    periods: int = PERIODS_PER_YEAR) -> pd.DataFrame:
    """Annualized expected excess returns for every formation date (one row per date)."""
    dates = formation_dates(excess.index, window)
    out = np.vstack([expected_excess_returns(excess, d, window, periods) for d in dates])
    return pd.DataFrame(out, index=dates, columns=excess.columns)
