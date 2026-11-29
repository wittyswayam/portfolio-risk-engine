"""OLS coefficients and fit statistics: hand calculations, independent identities and invalid inputs."""
import numpy as np
import pytest

from portfolio_engine.regression.ols import RegressionError, classical_covariance, ols

# Hand example (derived on paper): x = 1,2,3,4 ; y = 2,1,4,3
#   xbar = ybar = 2.5, Sxx = 5, Sxy = 3  ->  beta = 0.6, alpha = 1.0
#   fitted = 1.6, 2.2, 2.8, 3.4 ; resid = 0.4, -1.2, 1.2, -0.4 ; RSS = 3.2 ; TSS = 5
#   R2 = 1 - 3.2/5 = 0.36 ; adjR2 = 1 - 0.64 * 3/2 = 0.04 ; sigma2 = 3.2/2 = 1.6
#   Var(beta) = sigma2/Sxx = 0.32 ; Var(alpha) = sigma2 (1/4 + xbar^2/Sxx) = 2.4 ; Cov = -sigma2 xbar/Sxx = -0.8
X1 = np.array([1.0, 2.0, 3.0, 4.0])[:, None]
Y1 = np.array([2.0, 1.0, 4.0, 3.0])


def test_hand_calculated_example():
    r = ols(Y1, X1, ["x"])
    np.testing.assert_allclose(r.coef, [1.0, 0.6], atol=1e-14)
    np.testing.assert_allclose(r.resid, [0.4, -1.2, 1.2, -0.4], atol=1e-14)
    np.testing.assert_allclose(r.fitted, [1.6, 2.2, 2.8, 3.4], atol=1e-14)
    assert r.rss == pytest.approx(3.2, abs=1e-13) and r.tss == pytest.approx(5.0, abs=1e-13)
    assert r.r2 == pytest.approx(0.36, abs=1e-13) and r.adj_r2 == pytest.approx(0.04, abs=1e-13)
    assert r.sigma2 == pytest.approx(1.6, abs=1e-13) and r.nobs == 4 and r.k == 2 and r.df_resid == 2
    np.testing.assert_allclose(classical_covariance(r), [[2.4, -0.8], [-0.8, 0.32]], atol=1e-13)
    assert r.names == ("alpha", "x")


def test_intercept_only_model_is_the_sample_mean():
    y = np.array([1.0, 2.0, 4.0, 3.0, 5.0])
    r = ols(y)
    assert r.coef.tolist() == pytest.approx([3.0])
    assert r.sigma2 == pytest.approx(10.0 / 4.0) and r.r2 == pytest.approx(0.0, abs=1e-14)


def test_matches_numpy_normal_equations_and_orthogonality():
    rng = np.random.default_rng(3)
    f = rng.normal(size=(200, 5))
    y = 0.3 + f @ np.array([1.0, -0.5, 0.2, 0.0, 2.0]) + rng.normal(size=200)
    r = ols(y, f)
    x = np.column_stack([np.ones(200), f])
    np.testing.assert_allclose(r.coef, np.linalg.solve(x.T @ x, x.T @ y), rtol=1e-10)
    np.testing.assert_allclose(x.T @ r.resid, 0.0, atol=1e-10)          # residuals orthogonal to every column
    assert abs(r.resid.mean()) < 1e-12                                   # intercept => zero mean residual
    assert r.r2 == pytest.approx(np.corrcoef(y, r.fitted)[0, 1] ** 2, rel=1e-10)
    assert r.adj_r2 == pytest.approx(1 - (1 - r.r2) * 199 / (200 - 6), rel=1e-12)


def test_single_regressor_r2_is_squared_correlation():
    rng = np.random.default_rng(4)
    x = rng.normal(size=60)
    y = 2 * x + rng.normal(size=60)
    assert ols(y, x[:, None]).r2 == pytest.approx(np.corrcoef(x, y)[0, 1] ** 2, rel=1e-12)


@pytest.mark.parametrize("bad", ["nan", "inf"])
def test_non_finite_inputs_raise(bad):
    y = Y1.copy()
    f = X1.copy()
    (y if bad == "nan" else f)[1] = np.nan if bad == "nan" else np.inf
    with pytest.raises(RegressionError, match="NaN or infinite"):
        ols(y, f)


def test_invalid_shapes_and_sizes_raise():
    with pytest.raises(RegressionError, match="rows"):
        ols(Y1, X1[:3])
    with pytest.raises(RegressionError, match="1-D"):
        ols(Y1[:, None], X1)
    with pytest.raises(RegressionError, match="2-D"):
        ols(Y1, Y1)
    with pytest.raises(RegressionError, match="T > k"):
        ols(Y1[:2], X1[:2])                              # T = k
    with pytest.raises(RegressionError, match="factor names"):
        ols(Y1, X1, ["a", "b"])


def test_rank_deficient_and_constant_inputs_raise():
    col = np.arange(10.0)
    with pytest.raises(RegressionError, match="rank deficient"):
        ols(np.arange(10.0) ** 2, np.column_stack([col, 2 * col]))       # exact collinearity
    with pytest.raises(RegressionError, match="rank deficient"):
        ols(np.arange(10.0), np.ones((10, 1)))                           # duplicates the intercept
    with pytest.raises(RegressionError, match="constant"):
        ols(np.ones(10), col[:, None])


def test_reproducible_bitwise():
    rng = np.random.default_rng(1)
    f, y = rng.normal(size=(50, 3)), rng.normal(size=50)
    a, b = ols(y, f), ols(y, f)
    assert a.coef.tobytes() == b.coef.tobytes() and a.xtx_inv.tobytes() == b.xtx_inv.tobytes()
