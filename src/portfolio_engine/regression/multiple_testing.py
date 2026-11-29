"""Multiple-testing adjustments. Raw p-values are never modified; adjusted values are returned separately.

* Holm (1979) step-down: controls the familywise error rate under ANY dependence.
    sorted p_(1) <= ... <= p_(m);  adj_(i) = min(1, max_{j<=i} (m - j + 1) p_(j)).
* Benjamini-Yekutieli (2001) step-up: controls the false discovery rate under ANY dependence.
    c(m) = sum_{i=1..m} 1/i ;  adj_(i) = min(1, min_{j>=i} m c(m) p_(j) / j).
"""
from __future__ import annotations

import numpy as np


def _check(p) -> np.ndarray:
    a = np.asarray(p, dtype=float)
    if a.ndim != 1 or a.size == 0:
        raise ValueError("p-values must be a non-empty 1-D array")
    if not np.isfinite(a).all() or (a < 0).any() or (a > 1).any():
        raise ValueError("p-values must be finite and within [0, 1]")
    return a


def holm_adjust(p) -> np.ndarray:
    a = _check(p)
    m = a.size
    order = np.argsort(a, kind="stable")
    stepped = np.maximum.accumulate((m - np.arange(m)) * a[order])
    out = np.empty(m)
    out[order] = np.minimum(stepped, 1.0)
    return out


def by_adjust(p) -> np.ndarray:
    a = _check(p)
    m = a.size
    order = np.argsort(a, kind="stable")
    c = float(np.sum(1.0 / np.arange(1, m + 1)))
    scaled = a[order] * m * c / np.arange(1, m + 1)
    stepped = np.minimum.accumulate(scaled[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(stepped, 1.0)
    return out
