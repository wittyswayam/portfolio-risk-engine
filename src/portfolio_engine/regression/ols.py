"""Ordinary least squares with an intercept.

Model:  y_t = alpha + x_t' beta + e_t ,  t = 1..T.   Design matrix columns: [1, x_1, ..., x_p].

Nothing is repaired: non-finite data, shape mismatches, T <= k and rank-deficient designs raise
`RegressionError`. R-squared is the centred statistic 1 - RSS/TSS (valid because an intercept is included);
adjusted R-squared is 1 - (1 - R2)(T - 1)/(T - k) with k = p + 1 estimated parameters.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Smallest / largest singular value of the design matrix below which it is treated as rank deficient.
# Standardised factor matrices here have condition numbers of order 1-10; 1e-10 leaves a wide margin yet
# catches exact or near-exact collinearity (which would make coefficients meaningless).
RANK_RTOL = 1e-10


class RegressionError(ValueError):
    """Invalid regression input or a numerically unusable design."""


@dataclass(frozen=True)
class OLSResult:
    names: tuple[str, ...]        # ("alpha", factor names...)
    coef: np.ndarray              # (k,)
    resid: np.ndarray             # (T,)
    fitted: np.ndarray            # (T,)
    X: np.ndarray                 # (T, k) design matrix including the intercept column
    y: np.ndarray                 # (T,)
    nobs: int
    k: int
    rss: float
    tss: float
    r2: float
    adj_r2: float
    sigma2: float                 # RSS / (T - k)
    xtx_inv: np.ndarray           # (k, k)

    @property
    def df_resid(self) -> int:
        return self.nobs - self.k


def _as_float_array(a, name: str, ndim: int) -> np.ndarray:
    x = np.asarray(a, dtype=float)
    if x.ndim != ndim:
        raise RegressionError(f"{name} must be {ndim}-D, got shape {x.shape}")
    if not np.isfinite(x).all():
        raise RegressionError(f"{name} contains NaN or infinite values")
    return x


def ols(y, factors=None, names=None) -> OLSResult:
    """Fit y on an intercept and `factors` (T x p array, or None for an intercept-only model)."""
    yv = _as_float_array(y, "y", 1)
    t = yv.size
    if factors is None:
        f = np.empty((t, 0))
    else:
        f = _as_float_array(factors, "factors", 2)
        if f.shape[0] != t:
            raise RegressionError(f"factors have {f.shape[0]} rows but y has {t}")
    p = f.shape[1]
    if names is None:
        names = tuple(f"x{i + 1}" for i in range(p))
    names = tuple(names)
    if len(names) != p:
        raise RegressionError(f"{len(names)} factor names for {p} factor columns")
    k = p + 1
    if t <= k:
        raise RegressionError(f"need T > k observations, got T={t}, k={k}")
    x = np.column_stack([np.ones(t), f])
    sv = np.linalg.svd(x, compute_uv=False)
    if not sv[-1] > RANK_RTOL * sv[0]:
        raise RegressionError(f"design matrix is rank deficient (singular value ratio {sv[-1] / sv[0]:.3e})")
    coef, *_ = np.linalg.lstsq(x, yv, rcond=None)
    fitted = x @ coef
    resid = yv - fitted
    rss = float(resid @ resid)
    tss = float(((yv - yv.mean()) ** 2).sum())
    if not tss > 0:
        raise RegressionError("dependent variable is constant: R-squared undefined")
    r2 = 1.0 - rss / tss
    adj = 1.0 - (1.0 - r2) * (t - 1) / (t - k)
    return OLSResult(names=("alpha",) + names, coef=coef, resid=resid, fitted=fitted, X=x, y=yv, nobs=t, k=k,
                     rss=rss, tss=tss, r2=r2, adj_r2=adj, sigma2=rss / (t - k), xtx_inv=np.linalg.inv(x.T @ x))


def classical_covariance(res: OLSResult) -> np.ndarray:
    """Homoskedastic OLS covariance sigma^2 (X'X)^-1 (reported for comparison only)."""
    return res.sigma2 * res.xtx_inv
