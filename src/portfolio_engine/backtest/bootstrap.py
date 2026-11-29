"""Stationary / circular-block bootstrap, Politis-White block-length selection and the studentised paired Sharpe test.

Resampling unit: the calendar month. One index matrix (B x T) is drawn per block length and the SAME matrix indexes every
strategy, benchmark and RF series, so cross-series dependence and pairing are preserved.

Sharpe influence function.  SR = mu / sqrt(v), mu = E[x], g = E[x^2], v = g - mu^2:
    dSR/dmu = g / v^1.5 ,  dSR/dg = -mu / (2 v^1.5) ,   psi_t = dSR/dmu (x_t - mu) + dSR/dg (x_t^2 - g)   (mean zero).
For a paired difference SR_a - SR_b the influence series is psi^a_t - psi^b_t; its long-run variance / T is the variance of the
estimated difference. The standard error of a Sharpe difference is therefore the Bartlett long-run variance of that series.

Block length: Politis-White (2004) with the Patton-Politis-White (2009) correction, stationary-bootstrap version, applied to
x and x^2 of every strategy / return-based benchmark and to the influence series of the primary differences; the common
length is the rounded median of all estimates (`select_common_block_length`).
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats

PERIODS = 12


class BootstrapError(ValueError):
    pass


def nw94_lag(T: int) -> int:
    """Newey-West (1994) bandwidth rule, floor(4 (T/100)^(2/9)); the default kernel bandwidth for the Sharpe standard error."""
    return int(math.floor(4.0 * (T / 100.0) ** (2.0 / 9.0)))


# ------------------------------------------------------------------ resampling indices
def stationary_indices(T: int, B: int, mean_block: float, rng: np.random.Generator) -> np.ndarray:
    """Politis-Romano: start uniformly; at each step continue (idx+1 mod T) with prob 1-1/b else restart uniformly."""
    if T < 2 or B < 1 or not np.isfinite(mean_block) or mean_block < 1:
        raise BootstrapError("need T >= 2, B >= 1 and mean block length >= 1")
    starts = rng.integers(0, T, size=(B, T))
    restart = rng.random((B, T)) < 1.0 / mean_block
    idx = np.empty((B, T), dtype=np.int64)
    idx[:, 0] = starts[:, 0]
    for t in range(1, T):
        idx[:, t] = np.where(restart[:, t], starts[:, t], (idx[:, t - 1] + 1) % T)
    return idx


def circular_block_indices(T: int, B: int, block: int, rng: np.random.Generator) -> np.ndarray:
    if T < 2 or B < 1 or int(block) != block or block < 1 or block > T:
        raise BootstrapError("need integer 1 <= block <= T")
    nb = -(-T // block)
    starts = rng.integers(0, T, size=(B, nb))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]) % T
    return idx.reshape(B, nb * block)[:, :T]


# ------------------------------------------------------------------ Politis-White block length
def politis_white_block_length(x, c: float = 2.0) -> float:
    """Stationary-bootstrap optimal mean block length (Politis & White 2004, corrected by Patton, Politis & White 2009)."""
    a = np.asarray(x, float)
    n = len(a)
    if a.ndim != 1 or n < 30 or not np.isfinite(a).all():
        raise BootstrapError("need a finite 1-D series with at least 30 observations")
    if a.std() == 0:
        raise BootstrapError("constant series")
    a = a - a.mean()
    KN = max(5, int(math.ceil(math.sqrt(math.log10(n)))))
    mmax = int(math.ceil(math.sqrt(n))) + KN
    Bmax = math.ceil(min(3.0 * math.sqrt(n), n / 3.0))
    acv = np.array([(a[k:] * a[:n - k]).sum() / n for k in range(mmax + 1)])
    rho = acv[1:] / acv[0]                                  # rho[k-1] = autocorrelation at lag k
    crit = c * math.sqrt(math.log10(n) / n)
    m_hat = None
    for k in range(1, mmax - KN + 2):                       # first k with lags k..k+KN-1 all insignificant -> m = k - 1
        if (np.abs(rho[k - 1:k - 1 + KN]) < crit).all():
            m_hat = k - 1
            break
    if m_hat is None:                                       # no such run: largest significant lag
        sig = np.nonzero(np.abs(rho) >= crit)[0]
        m_hat = int(sig[-1] + 1) if len(sig) else 0
    M = min(2 * m_hat, mmax)
    if M == 0:
        return 1.0
    ks = np.arange(-M, M + 1)
    s = np.abs(ks) / M
    lam = np.where(s <= 0.5, 1.0, 2.0 * (1.0 - s))
    gam = np.array([acv[abs(k)] for k in ks])
    G = float((lam * np.abs(ks) * gam).sum())
    g0 = float((lam * gam).sum())
    D = 2.0 * g0 ** 2
    if D <= 0:
        return 1.0
    b = (2.0 * G ** 2 / D) ** (1.0 / 3.0) * n ** (1.0 / 3.0)
    return float(min(max(b, 1.0), Bmax))


def sharpe_influence(x) -> np.ndarray:
    """Influence series psi_t of the Sharpe ratio (moment form), mean zero."""
    a = np.asarray(x, float)
    mu, g = a.mean(), (a ** 2).mean()
    v = g - mu ** 2
    if v <= 0:
        raise BootstrapError("non-positive variance")
    return (g / v ** 1.5) * (a - mu) + (-mu / (2.0 * v ** 1.5)) * (a ** 2 - g)


def influence_difference(x_a, x_b) -> np.ndarray:
    return sharpe_influence(x_a) - sharpe_influence(x_b)


def select_common_block_length(series: dict) -> tuple[int, float, pd.DataFrame]:
    """Rounded median (min 1) of Politis-White estimates over all supplied named series; returns (b, raw median, table)."""
    if not series:
        raise BootstrapError("no series")
    rows = [{"series": name, "block_length": politis_white_block_length(s)} for name, s in series.items()]
    tab = pd.DataFrame(rows)
    med = float(np.median(tab["block_length"]))
    return max(1, int(round(med))), med, tab


# ------------------------------------------------------------------ Sharpe statistics
def lrv_bartlett(psi: np.ndarray, lags: int) -> np.ndarray:
    """Bartlett long-run variance along the last axis: g0 + 2 sum_l (1 - l/(L+1)) g_l, g_l = sum_t psi_t psi_{t-l} / T."""
    psi = np.asarray(psi, float)
    T = psi.shape[-1]
    if lags < 0 or lags >= T:
        raise BootstrapError("lags must satisfy 0 <= L < T")
    out = (psi * psi).sum(axis=-1) / T
    for l in range(1, lags + 1):
        out = out + 2.0 * (1.0 - l / (lags + 1.0)) * (psi[..., l:] * psi[..., :-l]).sum(axis=-1) / T
    return out


def sharpe_monthly(x: np.ndarray) -> np.ndarray:
    """mean / std(ddof=1) along the last axis."""
    return x.mean(axis=-1) / x.std(axis=-1, ddof=1)


def _influence_rows(X: np.ndarray) -> np.ndarray:
    mu = X.mean(axis=-1, keepdims=True)
    g = (X ** 2).mean(axis=-1, keepdims=True)
    v = g - mu ** 2
    return (g / v ** 1.5) * (X - mu) + (-mu / (2.0 * v ** 1.5)) * (X ** 2 - g)


def paired_sharpe_test(x_a, x_b, idx: np.ndarray, se_lags: int | None = None, level: float = 0.95,
                       chunk: int = 500) -> dict:
    """Studentised bootstrap test of H0: SR_a - SR_b = 0 (two-sided) on monthly excess returns.

    t = D / se with D = SR_a - SR_b (ddof=1 Sharpe) and se = sqrt(LRV_Bartlett(psi_a - psi_b) / T).
    Bootstrap: t*_b = (D*_b - D) / se*_b with se* recomputed on each resample (the null is imposed by centring at D).
    p = (1 + #{|t*| >= |t|}) / (B + 1) ; CI = [D - q_{1-a/2} se, D - q_{a/2} se] (percentile-t). D and se are annualised (x sqrt 12).
    """
    a, b = np.asarray(x_a, float), np.asarray(x_b, float)
    T = len(a)
    if a.shape != b.shape or a.ndim != 1 or T < 30 or not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise BootstrapError("series must be finite, aligned, 1-D with at least 30 observations")
    idx = np.asarray(idx)
    if idx.ndim != 2 or idx.shape[1] != T or idx.min() < 0 or idx.max() >= T:
        raise BootstrapError("index matrix must be B x T with entries in [0, T)")
    L = nw94_lag(T) if se_lags is None else int(se_lags)
    D = float(sharpe_monthly(a) - sharpe_monthly(b))
    se = math.sqrt(float(lrv_bartlett(influence_difference(a, b), L)) / T)
    if se <= 0:
        raise BootstrapError("zero standard error (identical series?)")
    t = D / se
    tstar = np.empty(len(idx))
    for s in range(0, len(idx), chunk):
        ii = idx[s:s + chunk]
        A, Bm = a[ii], b[ii]
        Dstar = sharpe_monthly(A) - sharpe_monthly(Bm)
        lrv = lrv_bartlett(_influence_rows(A) - _influence_rows(Bm), L)
        if (lrv <= 0).any():
            raise BootstrapError("degenerate bootstrap resample (zero long-run variance)")
        tstar[s:s + chunk] = (Dstar - D) / np.sqrt(lrv / T)
    p = (1.0 + float((np.abs(tstar) >= abs(t)).sum())) / (len(tstar) + 1.0)
    lo_q, hi_q = np.quantile(tstar, [(1 - level) / 2, 1 - (1 - level) / 2])
    k = math.sqrt(PERIODS)
    return {"delta": k * D, "se": k * se, "t": t, "p": p, "ci_low": k * (D - hi_q * se), "ci_high": k * (D - lo_q * se),
            "B": int(len(tstar)), "se_lags": L, "sr_a": k * float(sharpe_monthly(a)), "sr_b": k * float(sharpe_monthly(b))}


# ------------------------------------------------------------------ percentile CIs of individual metrics
def bootstrap_metric_ci(r, rf, idx: np.ndarray, level: float = 0.95, chunk: int = 250) -> pd.DataFrame:
    """Percentile intervals (same resampled months for r and rf) for Sharpe, geometric return, total-return vol, Sortino, MDD."""
    from portfolio_engine.backtest import metrics as M
    r, rf = np.asarray(r, float), np.asarray(rf, float)
    T = len(r)
    if r.shape != rf.shape or idx.shape[1] != T:
        raise BootstrapError("alignment")
    names = ["sharpe", "ann_geometric", "ann_vol_total", "sortino", "max_drawdown"]
    draws = {n: np.empty(len(idx)) for n in names}
    for s in range(0, len(idx), chunk):
        ii = idx[s:s + chunk]
        R, X = r[ii], r[ii] - rf[ii]
        draws["sharpe"][s:s + chunk] = math.sqrt(PERIODS) * X.mean(1) / X.std(1, ddof=1)
        draws["ann_geometric"][s:s + chunk] = np.expm1(PERIODS / T * np.log1p(R).sum(1))
        draws["ann_vol_total"][s:s + chunk] = math.sqrt(PERIODS) * R.std(1, ddof=1)
        dd = np.sqrt(PERIODS * (np.minimum(X, 0.0) ** 2).mean(1))
        draws["sortino"][s:s + chunk] = PERIODS * X.mean(1) / dd
        W = np.concatenate([np.ones((len(ii), 1)), np.cumprod(1.0 + R, axis=1)], axis=1)
        draws["max_drawdown"][s:s + chunk] = (W / np.maximum.accumulate(W, axis=1) - 1.0).min(1)
    est = M.metric_row(r, rf)
    rows = []
    for n in names:
        lo, hi = np.quantile(draws[n], [(1 - level) / 2, 1 - (1 - level) / 2])
        rows.append({"metric": n, "estimate": est[n], "ci_low": float(lo), "ci_high": float(hi), "B": len(idx)})
    return pd.DataFrame(rows)
