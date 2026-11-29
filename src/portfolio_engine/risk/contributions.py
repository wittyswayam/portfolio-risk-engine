"""Marginal and component risk contributions.

For weights w and covariance S (any consistent frequency; outputs are in the same units
as sqrt(S)):

    sigma   = sqrt(w' S w)                  portfolio volatility
    MRC_i   = (S w)_i / sigma               marginal contribution  (d sigma / d w_i)
    CRC_i   = w_i * MRC_i                   component contribution
    sum_i CRC_i = w' S w / sigma = sigma    (Euler's theorem; verified on every call)
    share_i = CRC_i / sigma                 fraction of total risk, sums to 1
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Euler identity holds exactly in real arithmetic; double-precision error is ~1e-16 relative.
# 1e-12 leaves ample headroom while still catching any formula error.
RECONCILIATION_RTOL = 1e-12


class RiskContributionError(ValueError):
    pass


@dataclass(frozen=True)
class RiskDecomposition:
    volatility: float
    marginal: np.ndarray
    component: np.ndarray
    share: np.ndarray


def risk_decomposition(weights, cov, rtol: float = RECONCILIATION_RTOL) -> RiskDecomposition:
    w = np.asarray(weights, dtype=float)
    s = np.asarray(cov, dtype=float)
    if w.ndim != 1 or s.shape != (w.size, w.size):
        raise RiskContributionError(f"shape mismatch: weights {w.shape}, covariance {s.shape}")
    if not (np.isfinite(w).all() and np.isfinite(s).all()):
        raise RiskContributionError("non-finite weights or covariance")
    variance = float(w @ s @ w)
    if not variance > 0:
        raise RiskContributionError(f"portfolio variance not positive ({variance:.3e})")
    vol = float(np.sqrt(variance))
    marginal = (s @ w) / vol
    component = w * marginal
    err = abs(component.sum() - vol) / vol
    if err > rtol:
        raise RiskContributionError(f"component contributions sum to {component.sum():.15g}, "
                                    f"volatility is {vol:.15g} (relative gap {err:.3e})")
    return RiskDecomposition(volatility=vol, marginal=marginal, component=component, share=component / vol)
