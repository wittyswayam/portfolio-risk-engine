"""INDEPENDENT pure-Python reference implementation of OLS and Newey-West covariance.

Used ONLY by tests and scripts/validate_regression_engine.py; never by the production path. It deliberately
shares no code and no data structures with ols.py/hac.py: plain lists, scalar loops over (t, lag, a, b) taken
literally from the textbook definition, Gauss-Jordan elimination, and it works on exact `fractions.Fraction`
inputs (bit-exact rational arithmetic) as well as floats.

    Omega[a][b] = sum_t u_t[a] u_t[b] + sum_{l=1..L} (1 - l/(L+1)) * sum_{t=l..T-1} (u_t[a] u_{t-l}[b] + u_{t-l}[a] u_t[b])
    V = c * A Omega A ,   A = (X'X)^-1 ,   c = T/(T-k) if small_sample else 1 ,   u_t = x_t e_t
"""
from __future__ import annotations

from fractions import Fraction


def _solve_inverse(a):
    n = len(a)
    m = [list(row) + [type(a[0][0])(1) if i == j else type(a[0][0])(0) for j in range(n)] for i, row in enumerate(a)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(m[r][col]))
        if m[piv][col] == 0:
            raise ZeroDivisionError("singular matrix")
        m[col], m[piv] = m[piv], m[col]
        d = m[col][col]
        m[col] = [v / d for v in m[col]]
        for r in range(n):
            if r != col and m[r][col] != 0:
                f = m[r][col]
                m[r] = [rv - f * cv for rv, cv in zip(m[r], m[col])]
    return [row[n:] for row in m]


def ols_reference(y, x_rows):
    """x_rows: list of T lists (WITHOUT intercept). Returns (coef list incl. intercept, residual list, design rows)."""
    t = len(y)
    zero, one = type(y[0])(0), type(y[0])(1)
    xs = [[one] + list(r) for r in x_rows]
    k = len(xs[0])
    xtx = [[sum((xs[i][a] * xs[i][b] for i in range(t)), zero) for b in range(k)] for a in range(k)]
    xty = [sum((xs[i][a] * y[i] for i in range(t)), zero) for a in range(k)]
    inv = _solve_inverse(xtx)
    coef = [sum((inv[a][b] * xty[b] for b in range(k)), zero) for a in range(k)]
    resid = [y[i] - sum((xs[i][a] * coef[a] for a in range(k)), zero) for i in range(t)]
    return coef, resid, xs


def hac_reference(y, x_rows, lags, small_sample=True):
    """Newey-West covariance matrix as nested lists (see module docstring)."""
    coef, e, xs = ols_reference(y, x_rows)
    t, k = len(y), len(xs[0])
    zero = type(y[0])(0)
    u = [[xs[i][a] * e[i] for a in range(k)] for i in range(t)]
    omega = [[sum((u[i][a] * u[i][b] for i in range(t)), zero) for b in range(k)] for a in range(k)]
    for l in range(1, lags + 1):
        w = 1 - Fraction(l, lags + 1) if isinstance(zero, Fraction) else 1.0 - l / (lags + 1.0)
        for a in range(k):
            for b in range(k):
                s = sum((u[i][a] * u[i - l][b] + u[i - l][a] * u[i][b] for i in range(l, t)), zero)
                omega[a][b] = omega[a][b] + w * s
    xtx = [[sum((xs[i][a] * xs[i][b] for i in range(t)), zero) for b in range(k)] for a in range(k)]
    inv = _solve_inverse(xtx)
    c = (Fraction(t, t - k) if isinstance(zero, Fraction) else t / (t - k)) if small_sample else type(zero)(1)
    ao = [[sum((inv[a][m] * omega[m][b] for m in range(k)), zero) for b in range(k)] for a in range(k)]
    return [[c * sum((ao[a][m] * inv[m][b] for m in range(k)), zero) for b in range(k)] for a in range(k)], coef, e
