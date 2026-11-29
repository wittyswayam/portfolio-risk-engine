"""Tests for risk/contributions.py (hand-calculated and identity checks)."""
import numpy as np
import pytest

from portfolio_engine.risk.contributions import RiskContributionError, risk_decomposition

S2 = np.array([[0.04, 0.006], [0.006, 0.09]])       # vols 0.2 and 0.3, correlation 0.1


def test_hand_calculated_two_asset_example():
    r = risk_decomposition([0.5, 0.5], S2)
    # w'Sw = .25*.04 + 2*.25*.006 + .25*.09 = 0.0355 ; (Sw) = (0.023, 0.048)
    vol = np.sqrt(0.0355)
    assert r.volatility == pytest.approx(vol, rel=1e-14)
    np.testing.assert_allclose(r.marginal, [0.023 / vol, 0.048 / vol], rtol=1e-13)
    np.testing.assert_allclose(r.component, [0.0115 / vol, 0.024 / vol], rtol=1e-13)
    np.testing.assert_allclose(r.share, [0.0115 / 0.0355, 0.024 / 0.0355], rtol=1e-13)


def test_equal_risk_two_asset_weights_have_equal_contributions():
    r = risk_decomposition([0.6, 0.4], S2)          # w1/w2 = sigma2/sigma1 = 1.5 gives equal contributions
    np.testing.assert_allclose(r.share, [0.5, 0.5], rtol=1e-13)


def test_components_sum_to_volatility_and_shares_to_one_random_cases():
    rng = np.random.default_rng(5)
    for _ in range(50):
        n = int(rng.integers(2, 30))
        a = rng.normal(size=(n, n))
        s = a @ a.T / n + 0.01 * np.eye(n)
        w = rng.dirichlet(np.ones(n))
        r = risk_decomposition(w, s)
        assert r.component.sum() == pytest.approx(r.volatility, rel=1e-13)
        assert r.share.sum() == pytest.approx(1.0, rel=1e-13)


def test_marginal_contribution_is_the_derivative_of_volatility():
    rng = np.random.default_rng(2)
    a = rng.normal(size=(5, 5))
    s = a @ a.T / 5 + 0.05 * np.eye(5)
    w = rng.dirichlet(np.ones(5))
    r = risk_decomposition(w, s)
    h = 1e-6
    for i in range(5):
        up, dn = w.copy(), w.copy()
        up[i] += h
        dn[i] -= h
        fd = (np.sqrt(up @ s @ up) - np.sqrt(dn @ s @ dn)) / (2 * h)
        assert r.marginal[i] == pytest.approx(fd, rel=1e-7)


def test_scaling_covariance_by_12_scales_volatility_by_sqrt12_and_keeps_shares():
    w = np.array([0.3, 0.7])
    a, b = risk_decomposition(w, S2), risk_decomposition(w, 12 * S2)
    assert b.volatility == pytest.approx(np.sqrt(12) * a.volatility, rel=1e-13)
    np.testing.assert_allclose(b.share, a.share, rtol=1e-13)


def test_rejects_invalid_inputs():
    with pytest.raises(RiskContributionError, match="shape"):
        risk_decomposition([0.5, 0.5, 0.0], S2)
    with pytest.raises(RiskContributionError, match="non-finite"):
        risk_decomposition([0.5, np.nan], S2)
    with pytest.raises(RiskContributionError, match="not positive"):
        risk_decomposition([0.0, 0.0], S2)
