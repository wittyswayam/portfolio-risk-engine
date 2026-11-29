"""Cost-sensitivity scans, break-even costs and the hypothesis families (Holm primary / Benjamini-Yekutieli exploratory)."""
from __future__ import annotations

import numpy as np

from portfolio_engine.backtest import metrics as M
from portfolio_engine.backtest.costs import net_from_gross
from portfolio_engine.regression.multiple_testing import by_adjust, holm_adjust

ZERO_TOL = 1e-12


def net_sharpe(gross, twt_start, rf, c_bps: float) -> float:
    return M.sharpe(net_from_gross(gross, twt_start, c_bps) - rf)


def sharpe_gap(g_i, twt_i, g_ref, twt_ref, rf, c_bps: float) -> float:
    """g(c) = SR^net_i(c) - SR^net_ref(c), both under the same cost c."""
    return net_sharpe(g_i, twt_i, rf, c_bps) - net_sharpe(g_ref, twt_ref, rf, c_bps)


def break_even(gap_fn, grid_bps, tol: float = 1e-9) -> dict:
    """Scan g on a grid, count sign changes and refine each bracketed root by bisection.

    Bisection is applied only to a bracket whose end values have strictly opposite signs (g is continuous in c: net returns and
    Sharpe are continuous while volatility > 0 and 1 + r_net > 0, both enforced upstream). Monotonicity is REPORTED, never assumed.
    Classes: all_positive / all_negative / single_root / multiple_roots / touches_zero.
    Uniqueness is only claimed at the grid resolution (a pair of roots inside one grid cell cannot be detected).
    """
    grid = np.asarray(grid_bps, float)
    g = np.array([gap_fn(c) for c in grid])
    if not np.isfinite(g).all():
        raise ValueError("non-finite Sharpe gap on the grid")
    s = np.where(np.abs(g) <= ZERO_TOL, 0, np.sign(g)).astype(int)
    monotone = bool((np.diff(g) <= 0).all() or (np.diff(g) >= 0).all())
    roots, touches = [], [float(grid[i]) for i in np.nonzero(s == 0)[0]]
    for i in range(len(grid) - 1):
        if s[i] * s[i + 1] < 0:                                    # strictly opposite signs: IVT applies
            lo, hi = float(grid[i]), float(grid[i + 1])
            glo = gap_fn(lo)
            for _ in range(200):
                mid = 0.5 * (lo + hi)
                gm = gap_fn(mid)
                if np.sign(gm) == np.sign(glo):
                    lo, glo = mid, gm
                else:
                    hi = mid
                if hi - lo < tol:
                    break
            roots.append(0.5 * (lo + hi))
    pos = []
    run = None
    for c, gv in zip(grid, g):
        if gv > ZERO_TOL and run is None:
            run = c
        if gv <= ZERO_TOL and run is not None:
            pos.append((float(run), float(c))); run = None
    if run is not None:
        pos.append((float(run), float(grid[-1])))
    if touches:
        cls = "touches_zero"
    elif not roots:
        cls = "all_positive" if (g > 0).all() else "all_negative"
    else:
        cls = "single_root" if len(roots) == 1 else "multiple_roots"
    return {"classification": cls, "roots_bps": roots, "n_sign_changes": len(roots), "monotone_on_grid": monotone,
            "gap_at_start": float(g[0]), "gap_at_end": float(g[-1]), "positive_intervals_bps": pos,
            "unique_at_grid_resolution": cls == "single_root" and monotone}


def adjust_primary(p) -> np.ndarray:
    return holm_adjust(p)


def adjust_exploratory(p) -> np.ndarray:
    return by_adjust(p)
