"""Covariance estimation for monthly EXCESS returns (total return minus RF).

Conventions (all documented in docs/optimization.md):

* Input is a (T x N) array/DataFrame of monthly excess returns, decimal, T > N.
* Sample covariance is the divide-by-T (maximum-likelihood) estimator about the
  sample mean. This is the convention scikit-learn's LedoitWolf is built on, so the
  two estimators are directly comparable: LW = (1 - delta) * S + delta * (tr(S)/N) * I.
  `ledoit_wolf_covariance` verifies this identity on every call and raises if it fails.
* Annualization multiplies a monthly covariance by 12 (monthly returns are treated as
  serially uncorrelated; no autocorrelation adjustment).
* Nothing is repaired: asymmetry above rounding level, non-finite values or a
  non-positive-definite matrix raise CovarianceError.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.covariance import LedoitWolf

PERIODS_PER_YEAR = 12

# Relative asymmetry max|A - A'|/max|A| allowed before raising. Floating-point matrix products
# produce ~1e-16; 1e-12 leaves four orders of magnitude of headroom yet catches any real defect.
SYMMETRY_RTOL = 1e-12
# Positive definiteness: smallest eigenvalue must exceed PD_RTOL * largest eigenvalue
# (condition number below 1e12, i.e. at least ~4 reliable digits in double precision).
PD_RTOL = 1e-12
# Tolerance for the Ledoit-Wolf identity check (relative, element-wise).
LW_IDENTITY_RTOL = 1e-10


class CovarianceError(ValueError):
    """A covariance input or estimate is invalid."""


@dataclass(frozen=True)
class CovarianceDiagnostics:
    asymmetry: float          # max|A - A'| / max|A|
    min_eigenvalue: float
    max_eigenvalue: float
    condition_number: float   # max/min eigenvalue (2-norm condition of an SPD matrix); inf if min <= 0
    is_positive_definite: bool


def _returns_array(returns) -> np.ndarray:
    x = np.asarray(returns, dtype=float)
    if x.ndim != 2:
        raise CovarianceError(f"returns must be 2-D (T x N), got shape {x.shape}")
    if not np.isfinite(x).all():
        raise CovarianceError("returns contain NaN or infinite values")
    t, n = x.shape
    if t <= n:
        raise CovarianceError(f"need T > N for a nonsingular sample covariance, got T={t}, N={n}")
    return x


def _symmetrize(a: np.ndarray, name: str) -> np.ndarray:
    asym = np.abs(a - a.T).max() / max(np.abs(a).max(), np.finfo(float).tiny)
    if asym > SYMMETRY_RTOL:
        raise CovarianceError(f"{name} is not symmetric (relative asymmetry {asym:.3e})")
    return 0.5 * (a + a.T)   # removes rounding-level asymmetry only (checked above)


def sample_covariance(returns) -> np.ndarray:
    """Divide-by-T sample covariance about the sample mean."""
    x = _returns_array(returns)
    xc = x - x.mean(axis=0)
    return _symmetrize(xc.T @ xc / x.shape[0], "sample covariance")


def shrink_to_scaled_identity(cov: np.ndarray, shrinkage: float) -> np.ndarray:
    """(1 - delta) * S + delta * (trace(S)/N) * I, with 0 <= delta <= 1."""
    if not (0.0 <= shrinkage <= 1.0):
        raise CovarianceError(f"shrinkage must be in [0, 1], got {shrinkage}")
    n = cov.shape[0]
    return (1.0 - shrinkage) * cov + shrinkage * (np.trace(cov) / n) * np.eye(n)


def ledoit_wolf_covariance(returns) -> tuple[np.ndarray, float]:
    """Ledoit-Wolf shrinkage covariance (scikit-learn) and its shrinkage intensity delta."""
    x = _returns_array(returns)
    lw = LedoitWolf(assume_centered=False).fit(x)
    cov = _symmetrize(np.asarray(lw.covariance_, dtype=float), "Ledoit-Wolf covariance")
    delta = float(lw.shrinkage_)
    expected = shrink_to_scaled_identity(sample_covariance(x), delta)
    err = np.abs(cov - expected).max() / np.abs(expected).max()
    if err > LW_IDENTITY_RTOL:
        raise CovarianceError(f"Ledoit-Wolf output does not match (1-d)S + d*mu*I with divide-by-T S "
                              f"(relative error {err:.3e}); the normalization convention differs")
    return cov, delta


def annualize_covariance(cov_monthly: np.ndarray, periods: int = PERIODS_PER_YEAR) -> np.ndarray:
    return np.asarray(cov_monthly, dtype=float) * periods


def diagnose_covariance(cov: np.ndarray) -> CovarianceDiagnostics:
    a = np.asarray(cov, dtype=float)
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise CovarianceError(f"covariance must be square, got shape {a.shape}")
    if not np.isfinite(a).all():
        raise CovarianceError("covariance contains NaN or infinite values")
    asym = float(np.abs(a - a.T).max() / max(np.abs(a).max(), np.finfo(float).tiny))
    eig = np.linalg.eigvalsh(0.5 * (a + a.T))
    lo, hi = float(eig[0]), float(eig[-1])
    return CovarianceDiagnostics(
        asymmetry=asym, min_eigenvalue=lo, max_eigenvalue=hi,
        condition_number=hi / lo if lo > 0 else float("inf"),
        is_positive_definite=bool(lo > PD_RTOL * hi))


def validate_covariance(cov: np.ndarray) -> CovarianceDiagnostics:
    """Raise CovarianceError unless cov is finite, symmetric and positive definite."""
    d = diagnose_covariance(cov)
    if d.asymmetry > SYMMETRY_RTOL:
        raise CovarianceError(f"covariance not symmetric (relative asymmetry {d.asymmetry:.3e})")
    if not d.is_positive_definite:
        raise CovarianceError(f"covariance not positive definite (min eigenvalue {d.min_eigenvalue:.3e}, "
                              f"max {d.max_eigenvalue:.3e})")
    return d
