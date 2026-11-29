"""Newey-West (Bartlett-kernel) heteroskedasticity- and autocorrelation-consistent covariance for OLS.

With scores u_t = x_t e_t (k-vector), lag L and Bartlett weights w_l = 1 - l/(L+1):

    Omega = sum_t u_t u_t'  +  sum_{l=1..L} w_l * sum_{t=l+1..T} ( u_t u_{t-l}' + u_{t-l} u_t' )
    V     = c * (X'X)^-1 Omega (X'X)^-1 ,      c = T/(T-k) if small_sample else 1.

* L = 0 and c = 1 is exactly the White/HC0 sandwich. (L = 0 with c = T/(T-k) is HC1.)
* The Bartlett kernel makes Omega positive semi-definite for every L.
* Inference uses t critical values with T-k degrees of freedom (confidence intervals and p-values).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

from portfolio_engine.regression.ols import OLSResult, RegressionError


def bartlett_weights(lags: int) -> np.ndarray:
    """w_1..w_L with w_l = 1 - l/(L+1)."""
    if int(lags) != lags or lags < 0:
        raise RegressionError(f"lags must be a non-negative integer, got {lags}")
    lags = int(lags)
    return 1.0 - np.arange(1, lags + 1) / (lags + 1.0)


def long_run_matrix(scores: np.ndarray, lags: int) -> np.ndarray:
    """Omega = sum of Bartlett-weighted score autocovariances (unnormalised, see module docstring)."""
    u = np.asarray(scores, dtype=float)
    t = u.shape[0]
    if lags >= t:
        raise RegressionError(f"lags ({lags}) must be smaller than the number of observations ({t})")
    omega = u.T @ u
    for l, w in enumerate(bartlett_weights(lags), start=1):
        g = u[l:].T @ u[:-l]                 # sum_{t=l+1..T} u_t u_{t-l}'
        omega = omega + w * (g + g.T)
    return omega


def hac_covariance(res: OLSResult, lags: int, small_sample: bool = True) -> np.ndarray:
    """Newey-West covariance of the OLS coefficients."""
    scores = res.X * res.resid[:, None]
    omega = long_run_matrix(scores, lags)
    c = res.nobs / (res.nobs - res.k) if small_sample else 1.0
    cov = c * res.xtx_inv @ omega @ res.xtx_inv
    return 0.5 * (cov + cov.T)               # removes rounding-level asymmetry only


def hc0_covariance(res: OLSResult) -> np.ndarray:
    """White heteroskedasticity-robust covariance without small-sample correction."""
    return hac_covariance(res, 0, small_sample=False)


@dataclass(frozen=True)
class HACInference:
    lags: int
    small_sample: bool
    level: float
    df: int
    cov: np.ndarray
    se: np.ndarray
    t: np.ndarray
    p: np.ndarray
    ci_low: np.ndarray
    ci_high: np.ndarray


def hac_inference(res: OLSResult, lags: int = 6, small_sample: bool = True, level: float = 0.95) -> HACInference:
    """Standard errors, t statistics, two-sided p-values and confidence intervals (t distribution, T-k df).

    A zero standard error (e.g. a perfect fit) makes t and p undefined; they are returned as NaN, not inf."""
    if not 0.0 < level < 1.0:
        raise RegressionError(f"level must be in (0,1), got {level}")
    cov = hac_covariance(res, lags, small_sample)
    var = np.diag(cov)
    if (var < -1e-12 * max(float(np.abs(var).max()), 1e-300)).any():
        raise RegressionError("negative HAC variance: covariance is not positive semi-definite")
    se = np.sqrt(np.clip(var, 0.0, None))
    df = res.df_resid
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(se > 0, res.coef / se, np.nan)
    p = 2.0 * stats.t.sf(np.abs(t), df)
    crit = float(stats.t.ppf(1.0 - (1.0 - level) / 2.0, df))
    return HACInference(lags=int(lags), small_sample=bool(small_sample), level=float(level), df=df, cov=cov, se=se,
                        t=t, p=p, ci_low=res.coef - crit * se, ci_high=res.coef + crit * se)
