"""Performance metrics on monthly return arrays (decimals). Gross and net use the same functions on different series.

r   = monthly TOTAL return (gross or net);  x = r - RF_t, the monthly EXCESS return (RF subtracted once).

    annualised arithmetic return   12 * mean(r)
    annualised geometric return    prod(1+r)^(12/T) - 1
    annualised volatility (total)  sqrt(12) * std(r, ddof=1)            -- risk of the total return
    annualised volatility (excess) sqrt(12) * std(x, ddof=1)            -- differs only through the variability of RF
    Sharpe                         sqrt(12) * mean(x) / std(x, ddof=1)  -- reward per unit of excess-return risk
    downside deviation             sqrt(12 * mean(min(x, 0)^2))         -- MAR = RF; divisor is T, not the count below
    Sortino                        12 * mean(x) / downside deviation
    wealth                         W_0 = 1, W_t = prod_{s<=t}(1+r_s)
    max drawdown                   min_t W_t / max(1, max_{s<=t} W_s) - 1     (the initial wealth 1 is in the running max)
    Calmar                         geometric return / |max drawdown|
    tracking error                 sqrt(12) * std(r - r_b, ddof=1)
    information ratio              12 * mean(r - r_b) / tracking error  (arithmetic active mean)
Every quantity at month t uses returns up to t only.
"""
from __future__ import annotations

import numpy as np

PERIODS = 12


class MetricError(ValueError):
    pass


def _r(r, name="returns", min_len=3):
    a = np.asarray(r, float)
    if a.ndim != 1 or len(a) < min_len or not np.isfinite(a).all():
        raise MetricError(f"{name}: need a finite 1-D array with at least {min_len} observations")
    return a


def _total(r):
    a = _r(r)
    if (1.0 + a).min() <= 0:
        raise MetricError("return <= -100%")
    return a


def _ratio(num, den):
    return float("nan") if den == 0 else float(num / den)


def excess(r, rf):
    a, f = _r(r), _r(rf, "rf")
    if a.shape != f.shape:
        raise MetricError("returns and RF must align")
    return a - f


def ann_arithmetic(r) -> float:
    return float(PERIODS * _r(r).mean())


def ann_geometric(r) -> float:
    a = _total(r)
    return float(np.expm1(PERIODS / len(a) * np.log1p(a).sum()))


def ann_vol(r) -> float:
    return float(np.sqrt(PERIODS) * _r(r).std(ddof=1))


def sharpe(x) -> float:
    a = _r(x, "excess returns")
    return _ratio(np.sqrt(PERIODS) * a.mean(), a.std(ddof=1))


def downside_deviation(x) -> float:
    a = _r(x, "excess returns")
    return float(np.sqrt(PERIODS * np.mean(np.minimum(a, 0.0) ** 2)))


def sortino(x) -> float:
    a = _r(x, "excess returns")
    return _ratio(PERIODS * a.mean(), downside_deviation(a))


def wealth(r) -> np.ndarray:
    """Length T+1 path starting at 1."""
    return np.concatenate([[1.0], np.cumprod(1.0 + _total(r))])


def drawdown_series(r) -> np.ndarray:
    w = wealth(r)
    return w / np.maximum.accumulate(w) - 1.0


def max_drawdown(r) -> float:
    return float(drawdown_series(r).min())


def calmar(r) -> float:
    mdd = max_drawdown(r)
    return _ratio(ann_geometric(r), abs(mdd))


def tracking_error(r, bench) -> float:
    a, b = _r(r), _r(bench, "benchmark")
    if a.shape != b.shape:
        raise MetricError("returns and benchmark must align")
    return float(np.sqrt(PERIODS) * (a - b).std(ddof=1))


def information_ratio(r, bench) -> float:
    a, b = _r(r), _r(bench, "benchmark")
    return _ratio(PERIODS * (a - b).mean(), tracking_error(a, b))


def metric_row(r, rf, bench: dict | None = None) -> dict:
    """All metrics for one return series; `bench` maps names to benchmark return arrays (tracking error / IR)."""
    x = excess(r, rf)
    row = {"ann_arithmetic": ann_arithmetic(r), "ann_geometric": ann_geometric(r), "ann_vol_total": ann_vol(r),
           "ann_vol_excess": ann_vol(x), "sharpe": sharpe(x), "downside_deviation": downside_deviation(x),
           "sortino": sortino(x), "max_drawdown": max_drawdown(r), "calmar": calmar(r),
           "final_wealth": float(wealth(r)[-1]), "nobs": len(np.asarray(r))}
    for name, b in (bench or {}).items():
        same = np.array_equal(np.asarray(r, float), np.asarray(b, float))
        row[f"tracking_error_vs_{name}"] = float("nan") if same else tracking_error(r, b)
        row[f"information_ratio_vs_{name}"] = float("nan") if same else information_ratio(r, b)
    return row
