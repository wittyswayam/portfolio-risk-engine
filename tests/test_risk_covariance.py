"""Tests for risk/covariance.py. Synthetic matrices are used for exact-arithmetic checks;
real aligned data is used for validity across all formation windows."""
from pathlib import Path

import numpy as np
import pytest
from sklearn.covariance import ShrunkCovariance

from portfolio_engine.data.loader import load_aligned_returns
from portfolio_engine.risk import covariance as C
from portfolio_engine.risk import expected_returns as E

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
real = pytest.mark.skipif(not (PROCESSED / "portfolios_25_size_bm_aligned.csv").exists(), reason="processed data missing")


def sample_returns(t=120, n=6, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(n, n)) * 0.02
    return rng.normal(size=(t, n)) @ a + 0.005


# ------------------------------------------------------------------ normalization
def test_sample_covariance_is_divide_by_T():
    x = sample_returns()
    s = C.sample_covariance(x)
    np.testing.assert_allclose(s, np.cov(x.T, bias=True), rtol=1e-12, atol=1e-18)
    np.testing.assert_allclose(s, np.cov(x.T, ddof=1) * (len(x) - 1) / len(x), rtol=1e-12, atol=1e-18)


def test_sample_covariance_hand_example():
    x = np.array([[1.0, 2.0], [3.0, 2.0], [5.0, 8.0]])      # means 3, 4 ; deviations (-2,-2),(0,-2),(2,4)
    expected = np.array([[8.0, 12.0], [12.0, 24.0]]) / 3.0
    np.testing.assert_allclose(C.sample_covariance(x), expected, rtol=1e-14)


# ------------------------------------------------------------------ annualization
def test_annualization_multiplies_by_twelve():
    s = np.array([[0.01, 0.002], [0.002, 0.04]])
    np.testing.assert_allclose(C.annualize_covariance(s), [[0.12, 0.024], [0.024, 0.48]], rtol=1e-14)
    assert C.PERIODS_PER_YEAR == 12 == E.PERIODS_PER_YEAR


def test_annualized_volatility_scales_with_sqrt_twelve():
    s = C.sample_covariance(sample_returns())
    w = np.full(6, 1 / 6)
    assert np.sqrt(w @ C.annualize_covariance(s) @ w) == pytest.approx(np.sqrt(12) * np.sqrt(w @ s @ w), rel=1e-13)


# ------------------------------------------------------------------ shrinkage
def test_zero_shrinkage_reproduces_sample_covariance():
    x = sample_returns()
    s = C.sample_covariance(x)
    np.testing.assert_array_equal(C.shrink_to_scaled_identity(s, 0.0), s)
    # same convention as scikit-learn's own estimator with shrinkage 0
    np.testing.assert_allclose(ShrunkCovariance(shrinkage=0.0).fit(x).covariance_, s, rtol=1e-12, atol=1e-18)


def test_full_shrinkage_is_scaled_identity():
    s = C.sample_covariance(sample_returns())
    np.testing.assert_allclose(C.shrink_to_scaled_identity(s, 1.0), np.trace(s) / 6 * np.eye(6), rtol=1e-14)


def test_shrinkage_outside_unit_interval_rejected():
    with pytest.raises(C.CovarianceError):
        C.shrink_to_scaled_identity(np.eye(2), 1.1)


def test_ledoit_wolf_equals_shrunk_sample_covariance():
    x = sample_returns()
    lw, delta = C.ledoit_wolf_covariance(x)
    assert 0.0 <= delta <= 1.0
    np.testing.assert_allclose(lw, C.shrink_to_scaled_identity(C.sample_covariance(x), delta), rtol=1e-10)


def test_ledoit_wolf_improves_conditioning_and_is_valid():
    x = sample_returns(t=40, n=25, seed=3)
    s, (lw, delta) = C.sample_covariance(x), C.ledoit_wolf_covariance(x)
    ds, dl = C.validate_covariance(s), C.validate_covariance(lw)
    assert delta > 0 and dl.condition_number < ds.condition_number


# ------------------------------------------------------------------ diagnostics and rejection
def test_diagnostics_known_matrix():
    d = C.diagnose_covariance(np.diag([1.0, 4.0]))
    assert (d.min_eigenvalue, d.max_eigenvalue, d.condition_number) == (1.0, 4.0, 4.0)
    assert d.is_positive_definite and d.asymmetry == 0.0


def test_validate_rejects_asymmetric_non_pd_and_nonfinite():
    with pytest.raises(C.CovarianceError, match="symmetric"):
        C.validate_covariance(np.array([[1.0, 0.5], [0.0, 1.0]]))
    with pytest.raises(C.CovarianceError, match="positive definite"):
        C.validate_covariance(np.array([[1.0, 2.0], [2.0, 1.0]]))       # eigenvalues -1, 3
    with pytest.raises(C.CovarianceError, match="positive definite"):
        C.validate_covariance(np.ones((3, 3)))                           # singular
    with pytest.raises(C.CovarianceError, match="NaN"):
        C.validate_covariance(np.array([[1.0, np.nan], [np.nan, 1.0]]))
    with pytest.raises(C.CovarianceError, match="square"):
        C.validate_covariance(np.ones((2, 3)))


def test_estimators_reject_bad_inputs_instead_of_repairing():
    x = sample_returns()
    bad = x.copy()
    bad[3, 2] = np.nan
    for fn in (C.sample_covariance, C.ledoit_wolf_covariance):
        with pytest.raises(C.CovarianceError, match="NaN"):
            fn(bad)
        with pytest.raises(C.CovarianceError, match="T > N"):
            fn(x[:5])
        with pytest.raises(C.CovarianceError, match="2-D"):
            fn(x[:, 0])


def test_sample_covariance_is_exactly_symmetric_and_pd():
    s = C.sample_covariance(sample_returns())
    np.testing.assert_array_equal(s, s.T)
    assert C.validate_covariance(s).is_positive_definite


# ------------------------------------------------------------------ real data, every formation window
@real
def test_all_640_windows_symmetric_and_positive_definite_for_both_estimators():
    d = load_aligned_returns(PROCESSED)
    ex = E.excess_returns(d.total, d.rf)
    dates = E.formation_dates(ex.index)
    assert len(dates) == 640
    for end in dates:
        win = E.window_ending_at(ex, end)
        s = C.sample_covariance(win)
        lw, delta = C.ledoit_wolf_covariance(win)
        ds, dl = C.validate_covariance(s), C.validate_covariance(lw)       # raises if not symmetric / PD
        assert 0.0 <= delta <= 1.0
        assert dl.condition_number <= ds.condition_number * (1 + 1e-9), end
