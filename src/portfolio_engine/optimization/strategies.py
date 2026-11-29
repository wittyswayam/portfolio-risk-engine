"""Long-only, fully invested portfolio strategies with a maximum position size.

All four strategies return weights w with   sum(w) = 1,   0 <= w_i <= cap.

Inputs must be on ONE consistent frequency. The pipeline passes ANNUALIZED excess-return
quantities (mu_ann = 12 * monthly mean, Sigma_ann = 12 * monthly covariance), see docs/optimization.md.

    equal_weight       w_i = 1/N
    minimum_variance   min  w' S w
    mean_variance      max  mu' w - (lambda/2) w' S w          (mu = expected EXCESS returns)
    risk_parity        equal component risk contributions via the Spinu convex program
                       min  1/2 y' S y - (1/N) sum_i ln y_i ,  w = y / sum(y)

Minimum variance and mean variance are convex quadratic programs
    min  1/2 w'Qw - c'w   s.t.  1'w = 1,  0 <= w <= cap          (Q = S, c = 0  or  Q = lambda S, c = mu)
solved with SLSQP; `kkt_residual` measures how far a solution is from satisfying the first-order
(KKT) optimality conditions, which are also sufficient because the problem is convex.

Failure policy: nothing is silently repaired. An infeasible cap, a failed solver, an invalid
covariance matrix or a weight vector that violates the constraints by more than CONSTRAINT_TOL
raises an exception. The ONLY adjustment made is clipping to [0, cap] of violations no larger than
CONSTRAINT_TOL (solver rounding), and its size is returned as `cleanup`.

Risk parity under a binding cap: the unconstrained equal-risk-contribution solution is computed
first. If any weight exceeds the cap, the result is NOT exact equal risk contribution; a flagged
fallback minimizes the squared deviation of risk shares from 1/N subject to the constraints, the
deviation is reported, `fallback_used` is True and a RiskParityFallbackWarning is emitted.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from portfolio_engine.risk.contributions import risk_decomposition
from portfolio_engine.risk.covariance import validate_covariance

# Largest constraint violation (sum of weights, lower bound, upper bound) accepted in a returned
# solution. 1e-9 of portfolio weight is ~1e-7 percentage points: economically zero, yet three
# orders of magnitude above SLSQP's rounding error (~1e-12) so it does not trigger on noise.
CONSTRAINT_TOL = 1e-9
# Feasibility slack when testing cap * N >= 1 (pure rounding protection).
CAP_FEASIBILITY_TOL = 1e-12
# A weight within this distance of 0 / cap is treated as being AT that bound in the KKT check.
KKT_ACTIVE_TOL = 1e-8


class OptimizationError(RuntimeError):
    """A solver failed or returned an unusable solution."""


class InfeasibleCapError(ValueError):
    """cap * N < 1: no fully invested long-only portfolio can respect the cap."""


class ConstraintViolationError(OptimizationError):
    """Returned weights violate the constraints by more than CONSTRAINT_TOL."""


class RiskParityFallbackWarning(UserWarning):
    """The 10% (or configured) cap prevented the exact equal-risk-contribution solution."""


@dataclass(frozen=True)
class WeightCheck:
    sum_error: float            # |sum(w) - 1|
    lower_violation: float      # max(0, -min(w))
    upper_violation: float      # max(0, max(w) - cap)


@dataclass(frozen=True)
class StrategyResult:
    name: str
    weights: np.ndarray
    converged: bool
    iterations: int
    solver: str
    cleanup: float                       # max |final - raw solver output| (clipping, <= CONSTRAINT_TOL)
    weight_check: WeightCheck
    objective: float | None = None       # MV: mu'w - lambda/2 w'Sw ; min-var: w'Sw ; RP: Spinu/fallback objective
    fallback_used: bool = False
    fallback_reason: str | None = None
    unconstrained_max_weight: float | None = None   # risk parity: max weight of the uncapped ERC solution
    rc_max_abs_deviation: float | None = None       # risk parity: max_i |risk share_i - 1/N| of FINAL weights
    message: str = ""


# ----------------------------------------------------------------------------- constraints
def validate_cap(n_assets: int, cap: float) -> float:
    """Return cap as float or raise. cap must satisfy 0 < cap <= 1 and cap * N >= 1."""
    if n_assets < 1:
        raise ValueError("need at least one asset")
    cap = float(cap)
    if not np.isfinite(cap) or cap <= 0 or cap > 1:
        raise ValueError(f"cap must be in (0, 1], got {cap}")
    if cap * n_assets < 1.0 - CAP_FEASIBILITY_TOL:
        raise InfeasibleCapError(f"cap {cap} infeasible for {n_assets} assets: a fully invested long-only portfolio "
                                 f"needs cap >= 1/N = {1.0 / n_assets:.6f}")
    return cap


def check_weights(weights, cap: float, tol: float = CONSTRAINT_TOL) -> WeightCheck:
    """Measure constraint violations; raise ConstraintViolationError if any exceeds tol."""
    w = np.asarray(weights, dtype=float)
    if w.ndim != 1 or not np.isfinite(w).all():
        raise ConstraintViolationError("weights must be a finite 1-D vector")
    chk = WeightCheck(sum_error=float(abs(w.sum() - 1.0)),
                      lower_violation=float(max(0.0, -w.min())),
                      upper_violation=float(max(0.0, w.max() - cap)))
    worst = max(chk.sum_error, chk.lower_violation, chk.upper_violation)
    if worst > tol:
        raise ConstraintViolationError(f"constraint violation {worst:.3e} exceeds tolerance {tol:.1e}: {chk}")
    return chk


def _finalize(raw, cap: float) -> tuple[np.ndarray, float, WeightCheck]:
    """Clip rounding-level bound violations (<= CONSTRAINT_TOL) and verify; raise on anything larger."""
    raw = np.asarray(raw, dtype=float)
    if not np.isfinite(raw).all():
        raise OptimizationError("solver returned non-finite weights")
    clipped = np.clip(raw, 0.0, cap)
    cleanup = float(np.abs(clipped - raw).max())
    if cleanup > CONSTRAINT_TOL:
        raise ConstraintViolationError(f"solver output violates the bounds by {cleanup:.3e} "
                                       f"(> {CONSTRAINT_TOL:.1e}); not repaired")
    return clipped, cleanup, check_weights(clipped, cap)


# ----------------------------------------------------------------------------- QP machinery
def minimum_variance_problem(cov) -> tuple[np.ndarray, np.ndarray]:
    """(Q, c) of  min 1/2 w'Qw - c'w  equivalent to minimizing w'Sw."""
    s = np.asarray(cov, dtype=float)
    return s, np.zeros(s.shape[0])


def mean_variance_problem(mu, cov, risk_aversion: float) -> tuple[np.ndarray, np.ndarray]:
    """(Q, c) of  min 1/2 w'Qw - c'w  equivalent to  max mu'w - (lambda/2) w'Sw."""
    return risk_aversion * np.asarray(cov, dtype=float), np.asarray(mu, dtype=float)


def kkt_residual(weights, q, c, cap: float, active_tol: float = KKT_ACTIVE_TOL) -> float:
    """Scale-free KKT residual of  min 1/2 w'Qw - c'w  s.t. 1'w=1, 0<=w<=cap.

    With gradient g = Qw - c there must be a multiplier nu such that g_i = nu for weights strictly
    inside (0, cap), g_i >= nu for weights at 0 and g_i <= nu for weights at cap. The residual is the
    smallest achievable largest violation over nu, divided by max|g|. For a convex problem a residual
    of zero certifies optimality. Primal feasibility is checked separately by `check_weights`.
    """
    w = np.asarray(weights, dtype=float)
    g = np.asarray(q, dtype=float) @ w - np.asarray(c, dtype=float)
    scale = max(float(np.abs(g).max()), np.finfo(float).tiny)
    at_lo, at_hi = w <= active_tol, w >= cap - active_tol
    free = ~(at_lo | at_hi)
    g_lo, g_hi, g_free = g[at_lo & ~at_hi], g[at_hi & ~at_lo], g[free]

    def worst(nu: float) -> float:
        v = 0.0
        if g_free.size:
            v = max(v, float(np.abs(g_free - nu).max()))
        if g_hi.size:
            v = max(v, float(g_hi.max() - nu))     # need g_hi <= nu
        if g_lo.size:
            v = max(v, float(nu - g_lo.min()))     # need g_lo >= nu
        return v

    lo, hi = float(g.min()), float(g.max())        # worst() is convex in nu: ternary search is exact enough
    for _ in range(200):
        m1, m2 = lo + (hi - lo) / 3.0, hi - (hi - lo) / 3.0
        if worst(m1) <= worst(m2):
            hi = m2
        else:
            lo = m1
    return worst(0.5 * (lo + hi)) / scale


def _solve_qp(q, c, cap: float) -> tuple[np.ndarray, bool, int, str]:
    q = np.asarray(q, dtype=float)
    c = np.asarray(c, dtype=float)
    n = c.size
    s = float(np.trace(q) / n)
    if not s > 0:
        raise OptimizationError("quadratic form has non-positive trace")
    qs, cs = q / s, c / s    # objective scaled to O(1) for the solver; the minimizer is unchanged

    res = minimize(lambda w: 0.5 * w @ qs @ w - cs @ w, np.full(n, 1.0 / n),
                   jac=lambda w: qs @ w - cs, method="SLSQP", bounds=[(0.0, cap)] * n,
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0, "jac": lambda w: np.ones(n)}],
                   options={"ftol": 1e-14, "maxiter": 1000})
    return res.x, bool(res.success), int(res.nit), str(res.message)


def _qp_strategy(name: str, q, c, cap: float, objective) -> StrategyResult:
    raw, ok, nit, msg = _solve_qp(q, c, cap)
    if not ok:
        raise OptimizationError(f"{name}: SLSQP did not converge ({msg})")
    w, cleanup, chk = _finalize(raw, cap)
    return StrategyResult(name=name, weights=w, converged=ok, iterations=nit, solver="SLSQP", cleanup=cleanup,
                          weight_check=chk, objective=float(objective(w)), message=msg)


# ----------------------------------------------------------------------------- strategies
def equal_weight(n_assets: int, cap: float) -> StrategyResult:
    cap = validate_cap(n_assets, cap)
    w, cleanup, chk = _finalize(np.full(n_assets, 1.0 / n_assets), cap)
    return StrategyResult(name="equal_weight", weights=w, converged=True, iterations=0, solver="closed form",
                          cleanup=cleanup, weight_check=chk)


def minimum_variance(cov, cap: float) -> StrategyResult:
    s = np.asarray(cov, dtype=float)
    validate_covariance(s)
    cap = validate_cap(s.shape[0], cap)
    q, c = minimum_variance_problem(s)
    return _qp_strategy("minimum_variance", q, c, cap, lambda w: w @ s @ w)


def mean_variance(mu, cov, cap: float, risk_aversion: float) -> StrategyResult:
    """max mu'w - (lambda/2) w'Sw ; mu = expected EXCESS returns, same frequency as cov."""
    s = np.asarray(cov, dtype=float)
    m = np.asarray(mu, dtype=float)
    validate_covariance(s)
    if m.shape != (s.shape[0],) or not np.isfinite(m).all():
        raise ValueError(f"mu must be a finite vector of length {s.shape[0]}")
    if not (np.isfinite(risk_aversion) and risk_aversion > 0):
        raise ValueError(f"risk_aversion must be positive, got {risk_aversion}")
    cap = validate_cap(s.shape[0], cap)
    q, c = mean_variance_problem(m, s, risk_aversion)
    return _qp_strategy(f"mean_variance(lambda={risk_aversion:g})", q, c, cap,
                        lambda w: m @ w - 0.5 * risk_aversion * (w @ s @ w))


def spinu_equal_risk_weights(cov, tol: float = 1e-13, max_iter: int = 200) -> tuple[np.ndarray, int]:
    """Equal-risk-contribution weights (no cap) from the Spinu convex program, by damped Newton.

    Minimize f(y) = 1/2 y'Sy - (1/N) sum ln y_i over y > 0 (strictly convex). The first-order condition
    y_i (Sy)_i = 1/N says all components y_i (Sy)_i are equal; w = y / sum(y) has equal risk contributions.
    Convergence is declared when N * max_i |y_i (Sy)_i - 1/N| <= tol.
    """
    s = np.asarray(cov, dtype=float)
    n = s.shape[0]
    f = lambda y: 0.5 * y @ s @ y - np.log(y).sum() / n
    y = 1.0 / (n * np.sqrt(np.diag(s)))
    for it in range(max_iter):
        sy = s @ y
        grad = sy - 1.0 / (n * y)
        if n * np.abs(y * sy - 1.0 / n).max() <= tol:
            return y / y.sum(), it
        step = -np.linalg.solve(s + np.diag(1.0 / (n * y * y)), grad)
        slope, f0, t = float(grad @ step), f(y), 1.0
        while True:
            cand = y + t * step
            if (cand > 0).all() and f(cand) <= f0 + 1e-4 * t * slope + 1e-15 * abs(f0):
                break
            t *= 0.5
            if t < 1e-14:
                raise OptimizationError("Spinu Newton: line search failed")
        y = cand
    raise OptimizationError(f"Spinu Newton did not converge in {max_iter} iterations")


def _cap_projection(w, cap: float) -> np.ndarray:
    """Clip weights at cap and push the excess proportionally onto the uncapped assets (starting point only)."""
    w = np.asarray(w, dtype=float).copy()
    for _ in range(w.size):
        over = w > cap
        if not over.any():
            break
        excess = (w[over] - cap).sum()
        w[over] = cap
        room = ~over & (w < cap)
        w[room] += excess * w[room] / w[room].sum()
    return w


def risk_parity(cov, cap: float) -> StrategyResult:
    s = np.asarray(cov, dtype=float)
    validate_covariance(s)
    n = s.shape[0]
    cap = validate_cap(n, cap)
    w_erc, nit = spinu_equal_risk_weights(s)
    max_w = float(w_erc.max())

    if max_w <= cap + CONSTRAINT_TOL:
        w, cleanup, chk = _finalize(w_erc, cap)
        dev = float(np.abs(risk_decomposition(w, s).share - 1.0 / n).max())
        return StrategyResult(name="risk_parity", weights=w, converged=True, iterations=nit, solver="Spinu-Newton",
                              cleanup=cleanup, weight_check=chk, objective=float(0.5 * w @ s @ w),
                              unconstrained_max_weight=max_w, rc_max_abs_deviation=dev)

    # ---- flagged fallback: cap binds, exact equal risk contribution is not attainable
    def deviation(w):                      # scale-free sum of squared deviations of risk shares from 1/N
        return float(np.sum((w * (s @ w) / (w @ s @ w) - 1.0 / n) ** 2))

    best = None
    for start in (_cap_projection(w_erc, cap), np.full(n, 1.0 / n)):
        res = minimize(deviation, start, method="SLSQP", bounds=[(0.0, cap)] * n,
                       constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0}],
                       options={"ftol": 1e-16, "maxiter": 1000})
        if res.success and (best is None or res.fun < best.fun):
            best = res
    if best is None:
        raise OptimizationError("risk parity fallback: SLSQP did not converge from any start")
    w, cleanup, chk = _finalize(best.x, cap)
    dev = float(np.abs(risk_decomposition(w, s).share - 1.0 / n).max())
    reason = (f"unconstrained equal-risk-contribution solution has max weight {max_w:.6f} > cap {cap:.6f}; "
              f"used capped least-squares risk-share fallback (max |risk share - 1/N| = {dev:.3e})")
    warnings.warn(reason, RiskParityFallbackWarning, stacklevel=2)
    return StrategyResult(name="risk_parity", weights=w, converged=True, iterations=int(best.nit),
                          solver="SLSQP fallback", cleanup=cleanup, weight_check=chk, objective=float(best.fun),
                          fallback_used=True, fallback_reason=reason, unconstrained_max_weight=max_w,
                          rc_max_abs_deviation=dev)
