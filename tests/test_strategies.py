"""Tests for optimization/strategies.py.

References are independent of the code under test: closed-form solutions, hand calculations,
a second solver (trust-constr, and L-BFGS-B for the Spinu program) and invariance properties.

Documented tolerances
---------------------
* weights vs closed form: atol 1e-6 (SLSQP, ftol=1e-14, is accurate to ~1e-9 there).
* weights vs trust-constr: atol 1e-5. Measured on these problems (25 assets, cap 10%): the largest weight
  difference is 2.9e-6, and in every comparison the project solver reaches an objective at least as low as
  trust-constr, so the gap is the reference solver's own convergence error, not ours. 1e-5 is still far below
  any real disagreement (a wrong active set moves weights by >1e-2). The project solver's optimality is
  asserted independently through KKT residuals < 1e-6.
* KKT residual < 1e-6 (scale-free; a non-optimal point such as equal weights gives >1e-2).
* risk-share deviation < 1e-9 for exact equal-risk solutions (Newton converges to ~1e-13).
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import Bounds, LinearConstraint, minimize

from portfolio_engine.data.loader import load_aligned_returns
from portfolio_engine.optimization import strategies as S
from portfolio_engine.risk import covariance as C
from portfolio_engine.risk import expected_returns as E
from portfolio_engine.risk.contributions import risk_decomposition

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
real = pytest.mark.skipif(not (PROCESSED / "portfolios_25_size_bm_aligned.csv").exists(), reason="processed data missing")

KKT_TOL = 1e-6
W_TOL = 1e-6
W_CROSS_TOL = 1e-5


def random_cov(n=8, seed=0, ridge=0.02):
    a = np.random.default_rng(seed).normal(size=(n, n))
    return a @ a.T / n * 0.02 + ridge * np.eye(n) * 0.02


def random_mu(n=8, seed=1):
    return np.random.default_rng(seed).normal(0.08, 0.05, size=n)


def second_solver_qp(q, c, cap):
    """Independent reference: trust-constr on  min 1/2 w'Qw - c'w, 1'w=1, 0<=w<=cap."""
    n = c.size
    s = np.trace(q) / n
    res = minimize(lambda w: 0.5 * w @ (q / s) @ w - (c / s) @ w, np.full(n, 1.0 / n),
                   jac=lambda w: (q / s) @ w - c / s, hess=lambda w: q / s, method="trust-constr",
                   bounds=Bounds(np.zeros(n), np.full(n, cap)), constraints=[LinearConstraint(np.ones((1, n)), 1.0, 1.0)],
                   options={"gtol": 1e-12, "xtol": 1e-14, "maxiter": 5000})
    return res.x


def all_results(cov, mu, cap=0.10, lam=5.0):
    n = cov.shape[0]
    return [S.equal_weight(n, cap), S.minimum_variance(cov, cap), S.mean_variance(mu, cov, cap, lam), S.risk_parity(cov, cap)]


# ------------------------------------------------------------------ constraints, every strategy
@pytest.mark.parametrize("cap", [0.10, 0.07, 0.05, 1.0])
def test_every_strategy_satisfies_sum_and_bounds(cap):
    cov, mu = random_cov(25, 3), random_mu(25, 4)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", S.RiskParityFallbackWarning)
        results = all_results(cov, mu, cap)
    for r in results:
        w = r.weights
        assert abs(w.sum() - 1.0) <= S.CONSTRAINT_TOL, r.name
        assert w.min() >= 0.0 and w.max() <= cap, r.name
        assert r.weight_check.sum_error <= S.CONSTRAINT_TOL
        assert r.cleanup <= S.CONSTRAINT_TOL
        assert r.converged


def test_equal_weight_is_one_over_n():
    r = S.equal_weight(25, 0.10)
    np.testing.assert_array_equal(r.weights, np.full(25, 0.04))
    assert r.solver == "closed form" and not r.fallback_used


def test_check_weights_accepts_rounding_and_rejects_real_violations():
    S.check_weights(np.array([0.5 + 1e-12, 0.5]), 0.6)
    S.check_weights(np.array([0.6, 0.4, -1e-12]), 0.6)
    with pytest.raises(S.ConstraintViolationError):
        S.check_weights(np.array([0.5, 0.5 + 1e-6]), 0.6)          # does not sum to 1
    with pytest.raises(S.ConstraintViolationError):
        S.check_weights(np.array([0.7, 0.4, -0.1]), 0.8)           # negative weight
    with pytest.raises(S.ConstraintViolationError):
        S.check_weights(np.array([0.7, 0.3]), 0.6)                 # above cap
    with pytest.raises(S.ConstraintViolationError):
        S.check_weights(np.array([np.nan, 1.0]), 1.0)


def test_finalize_clips_only_rounding_level_and_reports_it():
    w, cleanup, _ = S._finalize(np.array([0.5, 0.5 + 5e-10, -5e-10]) / 1.0, 0.5 + 1e-9)
    assert cleanup == pytest.approx(5e-10, rel=1e-6) and w.min() == 0.0
    with pytest.raises(S.ConstraintViolationError, match="not repaired"):
        S._finalize(np.array([0.6, 0.5, -0.1]), 0.6)


# ------------------------------------------------------------------ infeasible / invalid cap
@pytest.mark.parametrize("fn", ["eq", "mv", "mvar", "rp"])
def test_infeasible_cap_raises_for_every_strategy(fn):
    cov, mu = random_cov(25, 3), random_mu(25, 4)
    call = {"eq": lambda c: S.equal_weight(25, c), "mv": lambda c: S.minimum_variance(cov, c),
            "mvar": lambda c: S.mean_variance(mu, cov, c, 5.0), "rp": lambda c: S.risk_parity(cov, c)}[fn]
    with pytest.raises(S.InfeasibleCapError, match="1/N"):
        call(0.039)                                  # 25 * 0.039 = 0.975 < 1
    for bad in (0.0, -0.1, 1.5, float("nan")):
        with pytest.raises(ValueError):
            call(bad)


def test_cap_exactly_one_over_n_forces_equal_weights():
    cov, mu = random_cov(25, 3), random_mu(25, 4)
    cap = 1.0 / 25
    for r in (S.minimum_variance(cov, cap), S.mean_variance(mu, cov, cap, 5.0)):
        np.testing.assert_allclose(r.weights, 1.0 / 25, atol=1e-9)


# ------------------------------------------------------------------ minimum variance
def test_minimum_variance_hand_calculated_two_assets():
    cov = np.array([[0.04, 0.006], [0.006, 0.09]])
    w1 = (0.09 - 0.006) / (0.04 + 0.09 - 2 * 0.006)          # = 0.084/0.118
    r = S.minimum_variance(cov, 1.0)
    np.testing.assert_allclose(r.weights, [w1, 1 - w1], atol=1e-8)


def test_minimum_variance_unconstrained_closed_form():
    cov = np.diag(np.linspace(0.02, 0.06, 8)) + 0.004          # mild common correlation -> long-only closed form
    closed = np.linalg.solve(cov, np.ones(8))
    closed /= closed.sum()
    assert closed.min() > 0, "test precondition: closed-form solution must be long-only"
    r = S.minimum_variance(cov, 1.0)
    np.testing.assert_allclose(r.weights, closed, atol=W_TOL)
    assert r.objective == pytest.approx(1.0 / np.linalg.solve(cov, np.ones(8)).sum(), rel=1e-9)


# ------------------------------------------------------------------ mean variance
def mv_closed_form(mu, cov, lam):
    """Equality-constrained maximizer of mu'w - lam/2 w'Sw s.t. 1'w = 1."""
    x, y = np.linalg.solve(cov, mu), np.linalg.solve(cov, np.ones_like(mu))
    gamma = (np.ones_like(mu) @ x - lam) / (np.ones_like(mu) @ y)
    return (x - gamma * y) / lam


@pytest.mark.parametrize("lam", [2.0, 5.0, 10.0])
def test_mean_variance_unconstrained_closed_form(lam):
    n = 6
    cov = np.diag(np.linspace(0.02, 0.05, n)) + 0.004
    mu = np.linspace(0.055, 0.065, n)
    w = mv_closed_form(mu, cov, lam)
    assert w.min() > 0 and w.max() < 1, "test precondition: closed form must satisfy 0<=w<=1"
    r = S.mean_variance(mu, cov, 1.0, lam)
    np.testing.assert_allclose(r.weights, w, atol=W_TOL)
    assert r.objective == pytest.approx(mu @ w - 0.5 * lam * w @ cov @ w, rel=1e-9)


def test_mean_variance_with_infinite_risk_aversion_approaches_minimum_variance():
    cov, mu = random_cov(8, 11), random_mu(8, 12)
    mv = S.minimum_variance(cov, 0.5).weights
    big = S.mean_variance(mu, cov, 0.5, 1e6).weights
    np.testing.assert_allclose(big, mv, atol=1e-4)


def test_mean_variance_risk_falls_as_lambda_rises():
    cov, mu = random_cov(25, 3), random_mu(25, 4)
    var = [(lambda w: w @ cov @ w)(S.mean_variance(mu, cov, 0.10, lam).weights) for lam in (2.0, 5.0, 10.0)]
    assert var[0] >= var[1] - 1e-12 >= var[2] - 2e-12


def test_excess_versus_total_expected_returns_give_identical_weights():
    """With 1'w = 1 and a single RF, adding RF to every mean adds a constant to the objective."""
    cov, mu = random_cov(25, 3), random_mu(25, 4)
    a = S.mean_variance(mu, cov, 0.10, 5.0).weights
    b = S.mean_variance(mu + 0.043, cov, 0.10, 5.0).weights
    np.testing.assert_allclose(a, b, atol=1e-7)


def test_weights_invariant_to_consistent_frequency_scaling():
    """Monthly (mu_m, S_m, lambda) and annual (12 mu_m, 12 S_m, lambda) are the same problem."""
    cov_m, mu_m = random_cov(25, 3), random_mu(25, 4) / 12
    for f in (lambda c, m: S.minimum_variance(c, 0.10), lambda c, m: S.mean_variance(m, c, 0.10, 5.0),
              lambda c, m: S.risk_parity(c, 0.10)):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", S.RiskParityFallbackWarning)   # RP fallback is exercised here on purpose
            np.testing.assert_allclose(f(cov_m, mu_m).weights, f(12 * cov_m, 12 * mu_m).weights, atol=1e-7)


def test_mixed_frequency_inputs_change_the_solution():
    """Guard that the test above can fail: annual mu with monthly S is a different problem."""
    cov_m, mu_m = random_cov(25, 3), random_mu(25, 4) / 12
    consistent = S.mean_variance(12 * mu_m, 12 * cov_m, 0.10, 5.0).weights
    mixed = S.mean_variance(12 * mu_m, cov_m, 0.10, 5.0).weights
    assert np.abs(consistent - mixed).max() > 1e-3


def test_mean_variance_rejects_bad_inputs():
    cov, mu = random_cov(5, 1), random_mu(5, 2)
    for lam in (0.0, -1.0, float("nan")):
        with pytest.raises(ValueError, match="risk_aversion"):
            S.mean_variance(mu, cov, 0.5, lam)
    with pytest.raises(ValueError, match="mu"):
        S.mean_variance(mu[:4], cov, 0.5, 5.0)
    with pytest.raises(ValueError, match="mu"):
        S.mean_variance(np.where(np.arange(5) == 2, np.nan, mu), cov, 0.5, 5.0)


def test_invalid_covariance_is_rejected_not_repaired():
    for fn in (lambda c: S.minimum_variance(c, 1.0), lambda c: S.risk_parity(c, 1.0),
               lambda c: S.mean_variance(np.zeros(2), c, 1.0, 5.0)):
        with pytest.raises(C.CovarianceError):
            fn(np.array([[1.0, 2.0], [2.0, 1.0]]))
        with pytest.raises(C.CovarianceError):
            fn(np.array([[1.0, 0.5], [0.0, 1.0]]))


# ------------------------------------------------------------------ KKT residuals
def test_kkt_residual_zero_at_known_optimum_and_large_elsewhere():
    q, c = np.eye(2), np.zeros(2)
    assert S.kkt_residual([0.5, 0.5], q, c, 1.0) < 1e-12
    assert S.kkt_residual([0.9, 0.1], q, c, 1.0) > 0.1


def test_kkt_residual_handles_active_bounds():
    # min 1/2 (w1^2 + 2 w2^2 + 4 w3^2) with cap 0.5: optimum interior ~ (4,2,1)/7 -> w1 hits the cap
    q = np.diag([1.0, 2.0, 4.0])
    sol = S.minimum_variance(q, 0.5).weights
    assert sol[0] == pytest.approx(0.5, abs=1e-8)                   # cap is active
    assert S.kkt_residual(sol, q, np.zeros(3), 0.5) < KKT_TOL
    assert S.kkt_residual([0.4, 0.4, 0.2], q, np.zeros(3), 0.5) > 1e-2   # feasible but not optimal


@pytest.mark.parametrize("cap", [0.10, 0.06])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_qp_strategies_have_small_kkt_residual_with_active_constraints(cap, seed):
    cov, mu = random_cov(25, seed), random_mu(25, seed + 100)
    for r, (q, c) in ((S.minimum_variance(cov, cap), S.minimum_variance_problem(cov)),
                      (S.mean_variance(mu, cov, cap, 5.0), S.mean_variance_problem(mu, cov, 5.0))):
        assert S.kkt_residual(r.weights, q, c, cap) < KKT_TOL, r.name
    mvw = S.mean_variance(mu, cov, cap, 5.0).weights
    assert (mvw >= cap - 1e-8).any() or (mvw <= 1e-8).any(), "test should exercise active bounds"


# ------------------------------------------------------------------ second solver cross-check
@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_cross_check_against_trust_constr(seed):
    cov, mu = random_cov(25, seed), random_mu(25, seed + 50)
    cap = 0.10
    q, c = S.minimum_variance_problem(cov)
    mine, ref = S.minimum_variance(cov, cap).weights, second_solver_qp(q, c, cap)
    f = lambda w: 0.5 * w @ q @ w - c @ w
    assert f(mine) <= f(ref) + 1e-12                                    # never worse than the reference solver
    np.testing.assert_allclose(mine, ref, atol=W_CROSS_TOL)
    for lam in (2.0, 5.0, 10.0):
        q, c = S.mean_variance_problem(mu, cov, lam)
        mine, ref = S.mean_variance(mu, cov, cap, lam).weights, second_solver_qp(q, c, cap)
        f = lambda w: 0.5 * w @ q @ w - c @ w
        assert f(mine) <= f(ref) + 1e-12
        np.testing.assert_allclose(mine, ref, atol=W_CROSS_TOL)


# ------------------------------------------------------------------ risk parity
def test_equal_risk_diagonal_covariance_gives_inverse_volatility():
    vol = np.array([0.1, 0.2, 0.3, 0.4])
    r = S.risk_parity(np.diag(vol ** 2), 1.0)
    np.testing.assert_allclose(r.weights, (1 / vol) / (1 / vol).sum(), atol=1e-10)
    assert r.rc_max_abs_deviation < 1e-9 and not r.fallback_used


def test_equal_risk_constant_correlation_gives_inverse_volatility():
    vol = np.array([0.10, 0.15, 0.20, 0.25, 0.30])
    rho = 0.4
    corr = np.full((5, 5), rho) + (1 - rho) * np.eye(5)
    r = S.risk_parity(np.outer(vol, vol) * corr, 1.0)
    np.testing.assert_allclose(r.weights, (1 / vol) / (1 / vol).sum(), atol=1e-9)


def test_equal_risk_two_asset_hand_calculation():
    cov = np.array([[0.04, 0.006], [0.006, 0.09]])
    r = S.risk_parity(cov, 1.0)
    np.testing.assert_allclose(r.weights, [0.6, 0.4], atol=1e-10)            # w1/w2 = sigma2/sigma1 = 1.5 for any correlation
    np.testing.assert_allclose(risk_decomposition(r.weights, cov).share, [0.5, 0.5], atol=1e-10)


def test_risk_parity_gives_equal_component_contributions_on_random_covariance():
    for seed in range(5):
        cov = random_cov(25, seed)
        r = S.risk_parity(cov, 0.25)                                   # cap does not bind for these covariances
        share = risk_decomposition(r.weights, cov).share
        np.testing.assert_allclose(share, 1 / 25, atol=1e-9)
        assert r.rc_max_abs_deviation < 1e-9 and not r.fallback_used and r.unconstrained_max_weight < 0.25


def test_spinu_solution_matches_independent_lbfgs_solution():
    cov = random_cov(10, 7)
    n = 10
    ref = minimize(lambda y: 0.5 * y @ cov @ y - np.log(y).sum() / n, np.full(n, 1.0 / n),
                   jac=lambda y: cov @ y - 1.0 / (n * y), method="L-BFGS-B", bounds=[(1e-12, None)] * n,
                   options={"ftol": 1e-15, "gtol": 1e-12, "maxiter": 5000}).x
    mine, nit = S.spinu_equal_risk_weights(cov)
    np.testing.assert_allclose(mine, ref / ref.sum(), atol=1e-7)
    assert 0 < nit < 50


def test_spinu_raises_instead_of_returning_unconverged_weights():
    cov = random_cov(10, 7)
    with pytest.raises(S.OptimizationError):
        S.spinu_equal_risk_weights(cov, max_iter=1)


# ------------------------------------------------------------------ risk-parity fallback reporting
FALLBACK_COV = np.diag(np.array([0.05, 0.2, 0.2, 0.2, 0.2]) ** 2)     # ERC weights = (0.5, 0.125 x4)


def test_fallback_is_flagged_warned_and_reported_when_cap_binds():
    with pytest.warns(S.RiskParityFallbackWarning, match="cap"):
        r = S.risk_parity(FALLBACK_COV, 0.30)
    assert r.fallback_used and r.solver == "SLSQP fallback"
    assert r.unconstrained_max_weight == pytest.approx(0.5, abs=1e-9)
    assert "0.500000 > cap 0.300000" in r.fallback_reason and "max |risk share - 1/N|" in r.fallback_reason
    assert r.rc_max_abs_deviation > 1e-3                              # NOT exact equal risk; the deviation is reported
    share = risk_decomposition(r.weights, FALLBACK_COV).share
    assert r.rc_max_abs_deviation == pytest.approx(np.abs(share - 0.2).max(), rel=1e-9)
    assert r.weights.max() <= 0.30 + S.CONSTRAINT_TOL and abs(r.weights.sum() - 1) <= S.CONSTRAINT_TOL


def test_fallback_is_better_than_obvious_alternatives():
    with pytest.warns(S.RiskParityFallbackWarning):
        r = S.risk_parity(FALLBACK_COV, 0.30)

    def dev(w):
        return np.abs(risk_decomposition(w, FALLBACK_COV).share - 0.2).max()
    assert r.rc_max_abs_deviation < dev(np.full(5, 0.2))             # better than equal weights
    projected = S._cap_projection(np.array([0.5, 0.125, 0.125, 0.125, 0.125]), 0.30)   # clip-and-redistribute
    assert r.rc_max_abs_deviation <= dev(projected) + 1e-12                              # ties here, never worse


def test_fallback_not_used_and_no_warning_when_cap_does_not_bind():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        r = S.risk_parity(FALLBACK_COV, 0.60)                          # max ERC weight 0.5 <= 0.6
    assert not r.fallback_used and r.fallback_reason is None and r.solver == "Spinu-Newton"


def test_fallback_threshold_is_the_unconstrained_maximum_weight():
    just_under = S.risk_parity(FALLBACK_COV, 0.5 + 1e-6)
    assert not just_under.fallback_used
    with pytest.warns(S.RiskParityFallbackWarning):
        assert S.risk_parity(FALLBACK_COV, 0.5 - 1e-3).fallback_used


# ------------------------------------------------------------------ real data
@real
def test_real_windows_all_strategies_both_estimators():
    d = load_aligned_returns(PROCESSED)
    ex = E.excess_returns(d.total, d.rf)
    dates = E.formation_dates(ex.index)
    for end in (dates[0], dates[len(dates) // 2], dates[-1]):
        win = E.window_ending_at(ex, end)
        mu = E.expected_excess_returns(ex, end)
        for estimator in (C.sample_covariance, lambda x: C.ledoit_wolf_covariance(x)[0]):
            cov = C.annualize_covariance(estimator(win))
            with warnings.catch_warnings():
                warnings.simplefilter("error")                               # a fallback warning would fail the test
                results = all_results(cov, mu, 0.10, 5.0) + [S.mean_variance(mu, cov, 0.10, 2.0),
                                                              S.mean_variance(mu, cov, 0.10, 10.0)]
            for r in results:
                assert r.weight_check.sum_error <= S.CONSTRAINT_TOL and r.weights.min() >= 0 and r.weights.max() <= 0.10
            for r, (q, c) in ((results[1], S.minimum_variance_problem(cov)),
                              (results[2], S.mean_variance_problem(mu, cov, 5.0))):
                assert S.kkt_residual(r.weights, q, c, 0.10) < KKT_TOL
            assert results[3].rc_max_abs_deviation < 1e-9 and not results[3].fallback_used


@real
def test_real_weights_ignore_all_later_data_and_are_reproducible():
    d = load_aligned_returns(PROCESSED)
    ex = E.excess_returns(d.total, d.rf)
    end = pd.Timestamp("1999-12-31")

    def weights(frame):
        win = E.window_ending_at(frame, end)
        cov = C.annualize_covariance(C.ledoit_wolf_covariance(win)[0])
        mu = E.expected_excess_returns(frame, end)
        return [r.weights for r in all_results(cov, mu)]

    base = weights(ex)
    tampered = ex.copy()
    tampered.loc[tampered.index > end] = 9.0
    for a, b, again in zip(base, weights(tampered), weights(ex)):
        # future data cannot change earlier weights; the tampered frame has a different memory layout, so numpy may
        # sum in another order (last-bit noise ~1e-17), hence a tolerance far below any real weight change
        np.testing.assert_allclose(b, a, rtol=0, atol=1e-9)
        np.testing.assert_array_equal(a, again)                            # identical inputs give bit-identical weights


@real
def test_real_window_change_inside_window_changes_weights():
    """Guard that the look-ahead test above can fail."""
    d = load_aligned_returns(PROCESSED)
    ex = E.excess_returns(d.total, d.rf)
    end = pd.Timestamp("1999-12-31")
    mod = ex.copy()
    mod.loc[end] = mod.loc[end] + 0.05

    def mv(frame):
        win = E.window_ending_at(frame, end)
        return S.mean_variance(E.expected_excess_returns(frame, end),
                               C.annualize_covariance(C.ledoit_wolf_covariance(win)[0]), 0.10, 5.0).weights
    assert np.abs(mv(ex) - mv(mod)).max() > 1e-4
