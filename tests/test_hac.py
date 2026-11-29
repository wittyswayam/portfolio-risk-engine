"""Newey-West HAC: hand calculations, HC0 equivalence, an independently implemented reference, Bartlett/PSD properties."""
from fractions import Fraction as Fr

import numpy as np
import pytest
from scipy import stats

from portfolio_engine.regression import hac as H
from portfolio_engine.regression import reference as REF
from portfolio_engine.regression.ols import RegressionError, ols

# ---------------------------------------------------------------------------------------------- hand example A
# Intercept-only, y = 1,2,4,3,5 (T=5,k=1): ybar=3, e = -2,-1,1,0,2.
#   sum e^2 = 10 ; sum e_t e_{t-1} = (-1)(-2)+(1)(-1)+(0)(1)+(2)(0) = 1 ; sum e_t e_{t-2} = (1)(-2)+(0)(-1)+(2)(1) = 0
#   (X'X)^-1 = 1/5 ; Omega_L = 10 + 2 * sum_l w_l * gamma_l
#   L=0: 10      -> V = 10/25 = 0.4  ; corrected x T/(T-k) = 5/4 -> 0.5
#   L=1: w1=1/2: 10 + 1 = 11            -> V = 11/25 = 0.44 ; corrected 0.55
#   L=2: w1=2/3, w2=1/3: 10 + 4/3 = 34/3 -> V = 34/75 ; corrected 17/30
YA = [1, 2, 4, 3, 5]
A_UNCORR = {0: Fr(2, 5), 1: Fr(11, 25), 2: Fr(34, 75)}
A_CORR = {0: Fr(1, 2), 1: Fr(11, 20), 2: Fr(17, 30)}

# ---------------------------------------------------------------------------------------------- hand example B
# x = 1,2,3,4 ; y = 2,1,4,3 ; resid = 0.4,-1.2,1.2,-0.4 ; (X'X)^-1 = [[1.5,-0.5],[-0.5,0.2]] ; scores u_t = x_t e_t
#   u = (0.4,0.4), (-1.2,-2.4), (1.2,3.6), (-0.4,-1.6)
#   Omega_0 = [[3.2, 8.0],[8.0, 21.44]]                  -> HC0 = A Omega A = [[0.56,-0.144],[-0.144,0.0576]]
#   gamma_1 sum = [[-2.4,-4.8],[-7.2,-15.36]] ; Omega_1 = Omega_0 + 0.5 (G+G') = [[0.8,2.0],[2.0,6.08]]
#   NW(L=1) = [[0.32,-0.108],[-0.108,0.0432]] ; with T/(T-k) = 2: [[0.64,-0.216],[-0.216,0.0864]]
XB = np.array([1.0, 2.0, 3.0, 4.0])[:, None]
YB = np.array([2.0, 1.0, 4.0, 3.0])
B_HC0 = np.array([[0.56, -0.144], [-0.144, 0.0576]])
B_L1 = np.array([[0.32, -0.108], [-0.108, 0.0432]])


@pytest.mark.parametrize("lags", [0, 1, 2])
def test_hand_example_A(lags):
    r = ols(np.array(YA, float))
    assert H.hac_covariance(r, lags, small_sample=False)[0, 0] == pytest.approx(float(A_UNCORR[lags]), abs=1e-14)
    assert H.hac_covariance(r, lags, small_sample=True)[0, 0] == pytest.approx(float(A_CORR[lags]), abs=1e-14)


def test_hand_example_B_matrices():
    r = ols(YB, XB)
    np.testing.assert_allclose(H.hac_covariance(r, 0, small_sample=False), B_HC0, atol=1e-13)
    np.testing.assert_allclose(H.hac_covariance(r, 1, small_sample=False), B_L1, atol=1e-13)
    np.testing.assert_allclose(H.hac_covariance(r, 1, small_sample=True), 2 * B_L1, atol=1e-13)   # T/(T-k) = 4/2


def test_hand_example_inference_with_tabulated_t_critical_value():
    r = ols(np.array(YA, float))
    inf = H.hac_inference(r, lags=1)                                   # T-k = 4 df, t_{0.975,4} = 2.776445 (table value)
    se = np.sqrt(0.55)
    assert inf.se[0] == pytest.approx(se, abs=1e-14) and inf.df == 4
    assert inf.t[0] == pytest.approx(3.0 / se, rel=1e-13)
    assert inf.ci_low[0] == pytest.approx(3.0 - 2.776445105 * se, abs=1e-7)
    assert inf.ci_high[0] == pytest.approx(3.0 + 2.776445105 * se, abs=1e-7)
    assert inf.p[0] == pytest.approx(2 * stats.t.sf(3.0 / se, 4), rel=1e-12)


# ---------------------------------------------------------------------------------------------- HC0 equivalence
def white_sandwich(x, e):
    """Independent White/HC0: (X'X)^-1 [ sum_t e_t^2 x_t x_t' ] (X'X)^-1 via einsum."""
    xtx_inv = np.linalg.inv(x.T @ x)
    return xtx_inv @ np.einsum("t,ti,tj->ij", e ** 2, x, x) @ xtx_inv


@pytest.mark.parametrize("seed", range(5))
def test_lag_zero_without_correction_is_hc0(seed):
    rng = np.random.default_rng(seed)
    t, p = 80 + 10 * seed, 3
    f = rng.normal(size=(t, p))
    y = 0.1 + f @ np.array([1.0, 0.5, -0.3]) + rng.standard_t(4, size=t)
    r = ols(y, f)
    expected = white_sandwich(r.X, r.resid)
    np.testing.assert_allclose(H.hac_covariance(r, 0, small_sample=False), expected, rtol=1e-11, atol=1e-16)
    np.testing.assert_allclose(H.hc0_covariance(r), expected, rtol=1e-11, atol=1e-16)
    np.testing.assert_allclose(H.hac_covariance(r, 0, small_sample=True), expected * t / (t - r.k), rtol=1e-11, atol=1e-16)


# ---------------------------------------------------------------------------------------------- independent reference
@pytest.mark.parametrize("t,k,lags,seed", [(6, 1, 1, 0), (9, 2, 3, 1), (12, 3, 2, 2), (15, 4, 5, 3), (20, 3, 0, 4), (25, 5, 8, 5)])
def test_matches_exact_rational_reference(t, k, lags, seed):
    """Pure-Python Fraction arithmetic (reference.py shares no code with hac.py) on exactly represented inputs."""
    rng = np.random.default_rng(seed)
    f = np.round(rng.normal(size=(t, k - 1)), 2)
    y = np.round(0.5 + (f.sum(axis=1) if k > 1 else 0) + rng.normal(size=t), 2)
    for small in (True, False):
        ref, _, _ = REF.hac_reference([Fr(v).limit_denominator(1000) for v in y.tolist()],
                                      [[Fr(v).limit_denominator(1000) for v in row] for row in f.tolist()], lags, small)
        mine = H.hac_covariance(ols(y, f if k > 1 else None), lags, small)
        np.testing.assert_allclose(mine, np.array([[float(v) for v in row] for row in ref]), rtol=1e-10, atol=1e-14)


@pytest.mark.parametrize("lags", [0, 3, 6, 12])
def test_matches_float_reference_on_realistic_size(lags):
    rng = np.random.default_rng(10)
    t = 300
    f = rng.normal(size=(t, 4))
    e = np.zeros(t)
    for i in range(1, t):
        e[i] = 0.5 * e[i - 1] + rng.normal()
    y = 0.2 + f @ np.array([1.0, -0.4, 0.3, 0.8]) + e
    ref, coef, _ = REF.hac_reference(y.tolist(), f.tolist(), lags, True)
    r = ols(y, f)
    np.testing.assert_allclose(r.coef, coef, rtol=1e-10)
    np.testing.assert_allclose(H.hac_covariance(r, lags), np.array(ref), rtol=1e-9, atol=1e-15)


# ---------------------------------------------------------------------------------------------- kernel and covariance properties
def test_bartlett_weights():
    np.testing.assert_allclose(H.bartlett_weights(3), [0.75, 0.5, 0.25])
    assert H.bartlett_weights(0).size == 0
    w = H.bartlett_weights(6)
    assert (np.diff(w) < 0).all() and 0 < w.min() and w.max() < 1
    np.testing.assert_allclose(w, [1 - l / 7 for l in range(1, 7)])
    for bad in (-1, 1.5):
        with pytest.raises(RegressionError):
            H.bartlett_weights(bad)


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("lags", [0, 1, 6, 12])
def test_covariance_is_symmetric_positive_semidefinite(seed, lags):
    rng = np.random.default_rng(seed)
    t = 90
    f = rng.normal(size=(t, 3))
    e = np.zeros(t)
    for i in range(1, t):
        e[i] = 0.6 * e[i - 1] + rng.normal()
    r = ols(1 + f @ np.array([1, 2, 3.0]) + e, f)
    cov = H.hac_covariance(r, lags)
    np.testing.assert_array_equal(cov, cov.T)
    assert np.linalg.eigvalsh(cov).min() >= -1e-12 * np.linalg.eigvalsh(cov).max()
    omega = H.long_run_matrix(r.X * r.resid[:, None], lags)
    assert np.linalg.eigvalsh(omega).min() >= -1e-9 * np.linalg.eigvalsh(omega).max()      # Bartlett => PSD


def test_autocorrelation_changes_standard_errors_but_iid_barely():
    rng = np.random.default_rng(0)
    t = 4000
    x = rng.normal(size=(t, 1))
    iid = ols(x[:, 0] + rng.normal(size=t), x)
    ratio = H.hac_inference(iid, 6).se / H.hac_inference(iid, 0).se
    assert np.all(np.abs(ratio - 1) < 0.1)
    xa, ea = np.zeros(t), np.zeros(t)
    for i in range(1, t):
        xa[i], ea[i] = 0.7 * xa[i - 1] + rng.normal(), 0.7 * ea[i - 1] + rng.normal()
    ar = ols(xa + ea, xa[:, None])
    assert H.hac_inference(ar, 6).se[1] > 1.4 * H.hac_inference(ar, 0).se[1]


def test_scale_shift_and_permutation_invariances():
    rng = np.random.default_rng(2)
    t = 120
    f = rng.normal(size=(t, 3))
    y = 0.1 + f @ np.array([1.0, 0.5, -1.0]) + rng.normal(size=t)
    base = H.hac_covariance(ols(y, f), 6)
    np.testing.assert_allclose(H.hac_covariance(ols(7 * y, f), 6), 49 * base, rtol=1e-10)           # y -> c y
    np.testing.assert_allclose(H.hac_covariance(ols(y + 3.0, f), 6), base, rtol=1e-9, atol=1e-14)     # shift: intercept only
    perm = [2, 0, 1]
    p = H.hac_covariance(ols(y, f[:, perm]), 6)
    order = [0] + [1 + i for i in perm]
    np.testing.assert_allclose(p, base[np.ix_(order, order)], rtol=1e-9, atol=1e-14)
    s = np.array([1.0, 10.0, 1.0])
    scaled = H.hac_covariance(ols(y, f * s), 6)
    np.testing.assert_allclose(scaled[2, 2], base[2, 2] / 100, rtol=1e-9)                              # x2 -> 10 x2


def test_coverage_with_autocorrelation_hac_beats_ols(seed=123, reps=1000, t=200):
    """Seeded Monte Carlo. x and e are AR(1) with rho=0.7, true slope 1. Classical OLS intervals undercover badly
    (variance inflation (1+rho^2)/(1-rho^2) ~ 2.9); Newey-West L=6 restores near-nominal coverage.
    Tolerances: OLS < 0.85 and HAC > 0.88 (observed values are ~0.75 and ~0.91 with margin for Monte Carlo error ~0.01)."""
    rng = np.random.default_rng(seed)
    crit = stats.t.ppf(0.975, t - 2)
    cover_ols = cover_hac = 0
    for _ in range(reps):
        eps, eta = rng.normal(size=t), rng.normal(size=t)
        x, e = np.zeros(t), np.zeros(t)
        for i in range(1, t):
            x[i], e[i] = 0.7 * x[i - 1] + eta[i], 0.7 * e[i - 1] + eps[i]
        r = ols(x + e, x[:, None])
        se_ols = np.sqrt(r.sigma2 * r.xtx_inv[1, 1])
        se_hac = H.hac_inference(r, 6).se[1]
        cover_ols += abs(r.coef[1] - 1.0) <= crit * se_ols
        cover_hac += abs(r.coef[1] - 1.0) <= crit * se_hac
    assert cover_ols / reps < 0.85
    assert cover_hac / reps > 0.88
    assert cover_hac > cover_ols


# ---------------------------------------------------------------------------------------------- edge cases and invalid inputs
def test_lags_must_be_smaller_than_sample():
    r = ols(np.array(YA, float))
    with pytest.raises(RegressionError, match="smaller than"):
        H.hac_covariance(r, 5)
    H.hac_covariance(r, 4)                                                   # T-1 is allowed
    with pytest.raises(RegressionError):
        H.hac_covariance(r, -1)


def test_perfect_fit_gives_zero_se_and_undefined_t_without_crashing():
    x = np.arange(10.0)[:, None]
    r = ols(2.0 + 3.0 * x[:, 0], x)
    inf = H.hac_inference(r, 2)
    np.testing.assert_allclose(r.coef, [2.0, 3.0], atol=1e-10)
    assert (inf.se < 1e-9).all()                              # exact fit up to rounding: se is at rounding level
    # t is either a huge finite number or NaN (se == 0 exactly), never inf; p stays within [0, 1] or NaN
    assert not np.isinf(inf.t).any()
    assert np.all(np.isnan(inf.p) | ((inf.p >= 0) & (inf.p <= 1)))


def test_invalid_confidence_level():
    r = ols(np.array(YA, float))
    for lvl in (0.0, 1.0, 1.5):
        with pytest.raises(RegressionError, match="level"):
            H.hac_inference(r, 1, level=lvl)


def test_reproducible_bitwise():
    rng = np.random.default_rng(8)
    f, y = rng.normal(size=(100, 3)), rng.normal(size=100)
    a, b = H.hac_inference(ols(y, f), 6), H.hac_inference(ols(y, f), 6)
    assert a.cov.tobytes() == b.cov.tobytes() and a.p.tobytes() == b.p.tobytes()
