"""Stage 3: bootstrap indices, block-length selection, Sharpe influence function, paired Sharpe test, break-even scan."""
import math

import numpy as np
import pytest

from portfolio_engine.backtest import bootstrap as BS
from portfolio_engine.backtest import comparison as CP
from portfolio_engine.regression.hac import long_run_matrix


def ar1(n, rho, seed, scale=0.04, mean=0.0):
    rng = np.random.default_rng(seed)
    e = rng.normal(size=n + 200)
    x = np.zeros(n + 200)
    for t in range(1, n + 200):
        x[t] = rho * x[t - 1] + e[t]
    return mean + scale * x[200:] / x[200:].std()


def test_nw94_lag():
    assert BS.nw94_lag(639) == 6 and BS.nw94_lag(100) == 4


# ---------------------------------------------------------------- indices
def test_stationary_indices_properties_and_reproducibility():
    T, B, b = 200, 400, 5
    a1 = BS.stationary_indices(T, B, b, np.random.default_rng(1))
    a2 = BS.stationary_indices(T, B, b, np.random.default_rng(1))
    assert a1.shape == (B, T) and a1.min() >= 0 and a1.max() < T and (a1 == a2).all()
    assert not (a1 == BS.stationary_indices(T, B, b, np.random.default_rng(2))).all()
    cont = (a1[:, 1:] == (a1[:, :-1] + 1) % T)
    p_break = 1 - cont.mean()                                  # expected (1/b)(1 - 1/T)
    se = math.sqrt(p_break * (1 - p_break) / cont.size)
    assert abs(p_break - (1 / b) * (1 - 1 / T)) < 5 * se
    counts = np.bincount(a1.ravel(), minlength=T) / a1.size   # marginals uniform
    assert abs(counts - 1 / T).max() < 0.2 / T
    iid = BS.stationary_indices(T, 50, 1, np.random.default_rng(3))
    assert (1 - (iid[:, 1:] == (iid[:, :-1] + 1) % T).mean()) > 0.98       # b = 1 is the iid bootstrap


def test_circular_block_indices_wrap_and_blocks():
    T, b = 23, 5
    idx = BS.circular_block_indices(T, 100, b, np.random.default_rng(0))
    assert idx.shape == (100, T) and idx.min() >= 0 and idx.max() < T
    for row in idx[:20]:
        for s in range(0, T - b, b):                                         # inside each full block steps are +1 mod T
            assert all(row[s + j + 1] == (row[s + j] + 1) % T for j in range(b - 1))
    assert (idx == BS.circular_block_indices(T, 100, b, np.random.default_rng(0))).all()


@pytest.mark.parametrize("bad", [(1, 5, 2), (50, 0, 2), (50, 5, 0.5), (50, 5, float("nan"))])
def test_stationary_invalid(bad):
    with pytest.raises(BS.BootstrapError):
        BS.stationary_indices(bad[0], bad[1], bad[2], np.random.default_rng(0))
    with pytest.raises(BS.BootstrapError):
        BS.circular_block_indices(50, 5, 0, np.random.default_rng(0))
    with pytest.raises(BS.BootstrapError):
        BS.circular_block_indices(50, 5, 60, np.random.default_rng(0))


# ---------------------------------------------------------------- Politis-White
def test_politis_white_behaviour():
    rng = np.random.default_rng(0)
    white = np.array([BS.politis_white_block_length(rng.normal(size=639)) for _ in range(30)])
    ar = np.array([BS.politis_white_block_length(ar1(639, 0.8, s)) for s in range(30)])
    mid = np.array([BS.politis_white_block_length(ar1(639, 0.4, s)) for s in range(30)])
    assert np.median(white) < 3 and np.median(ar) > 3 * np.median(white) and np.median(white) <= np.median(mid) <= np.median(ar)
    x = ar1(639, 0.5, 5)
    assert BS.politis_white_block_length(7.5 * x + 3.0) == pytest.approx(BS.politis_white_block_length(x), rel=1e-9)   # scale / location invariant
    assert 1.0 <= BS.politis_white_block_length(x) <= math.ceil(min(3 * math.sqrt(639), 639 / 3))


def test_politis_white_invalid():
    for bad in (np.zeros(100), np.arange(10.0), np.r_[np.ones(40), np.nan]):
        with pytest.raises(BS.BootstrapError):
            BS.politis_white_block_length(bad)


def test_select_common_block_length_is_rounded_median():
    s = {f"s{i}": ar1(300, rho, i) for i, rho in enumerate([0.0, 0.2, 0.4, 0.6, 0.8])}
    b, med, tab = BS.select_common_block_length(s)
    assert b == max(1, int(round(med))) and med == pytest.approx(np.median(tab["block_length"])) and len(tab) == 5
    with pytest.raises(BS.BootstrapError):
        BS.select_common_block_length({})


# ---------------------------------------------------------------- influence function and long-run variance
def test_sharpe_influence_mean_zero_and_matches_numerical_derivative():
    x = ar1(400, 0.2, 7, mean=0.01)
    psi = BS.sharpe_influence(x)
    assert abs(psi.mean()) < 1e-12
    mu, g = x.mean(), (x ** 2).mean()
    sr = lambda m, gg: m / math.sqrt(gg - m ** 2)
    h = 1e-7
    dmu = (sr(mu + h, g) - sr(mu - h, g)) / (2 * h)
    dg = (sr(mu, g + h) - sr(mu, g - h)) / (2 * h)
    expected = dmu * (x - mu) + dg * (x ** 2 - g)
    np.testing.assert_allclose(psi, expected, rtol=1e-6, atol=1e-8)
    # the variance of the estimated SR equals the iid influence-function variance: var(psi)/T ~ (1 + SR^2/2)/T for Gaussian x
    z = np.random.default_rng(1).normal(0.1, 1.0, 200000)
    assert np.var(BS.sharpe_influence(z)) == pytest.approx(1 + 0.5 * (0.1 / 1.0) ** 2, rel=0.02)
    with pytest.raises(BS.BootstrapError):
        BS.sharpe_influence(np.ones(10))


@pytest.mark.parametrize("lags", [0, 1, 3, 6])
def test_lrv_matches_phase4_long_run_matrix(lags):
    psi = np.random.default_rng(lags).normal(size=120)
    np.testing.assert_allclose(BS.lrv_bartlett(psi, lags), long_run_matrix(psi[:, None], lags)[0, 0] / 120, rtol=1e-12)
    batch = np.random.default_rng(9).normal(size=(4, 120))
    np.testing.assert_allclose(BS.lrv_bartlett(batch, lags), [BS.lrv_bartlett(r, lags) for r in batch], rtol=1e-13)
    with pytest.raises(BS.BootstrapError):
        BS.lrv_bartlett(psi, 120)


# ---------------------------------------------------------------- paired Sharpe test
def loop_reference(a, b, idx, L):
    """Pure-Python reference of the studentised statistics for a fixed index matrix."""
    T = len(a)

    def sr(x):
        m = sum(x) / len(x); s = math.sqrt(sum((v - m) ** 2 for v in x) / (len(x) - 1)); return m / s

    def psi(x):
        n = len(x); mu = sum(x) / n; g = sum(v * v for v in x) / n; v = g - mu * mu
        return [(g / v ** 1.5) * (xi - mu) + (-mu / (2 * v ** 1.5)) * (xi * xi - g) for xi in x]

    def se(x, y):
        p = [u - w for u, w in zip(psi(x), psi(y))]
        n = len(p); lrv = sum(v * v for v in p) / n
        for l in range(1, L + 1):
            lrv += 2 * (1 - l / (L + 1)) * sum(p[t] * p[t - l] for t in range(l, n)) / n
        return math.sqrt(lrv / n)

    D = sr(a) - sr(b); s0 = se(a, b)
    ts = []
    for row in idx:
        A = [a[i] for i in row]; Bb = [b[i] for i in row]
        ts.append((sr(A) - sr(Bb) - D) / se(A, Bb))
    t = D / s0
    return D, s0, t, (1 + sum(abs(v) >= abs(t) for v in ts)) / (len(ts) + 1), ts


def test_paired_test_matches_loop_reference_on_fixed_indices():
    a, b = ar1(60, 0.3, 1, mean=0.01), ar1(60, 0.2, 2, mean=0.004)
    idx = BS.stationary_indices(60, 40, 3, np.random.default_rng(5))
    out = BS.paired_sharpe_test(a, b, idx, se_lags=3)
    D, s0, t, p, ts = loop_reference(list(a), list(b), idx, 3)
    assert out["delta"] == pytest.approx(math.sqrt(12) * D, rel=1e-12) and out["se"] == pytest.approx(math.sqrt(12) * s0, rel=1e-12)
    assert out["t"] == pytest.approx(t, rel=1e-12) and out["p"] == pytest.approx(p, abs=1e-15)
    lo, hi = np.quantile(ts, [0.025, 0.975])
    assert out["ci_low"] == pytest.approx(math.sqrt(12) * (D - hi * s0), rel=1e-10) and out["ci_high"] == pytest.approx(math.sqrt(12) * (D - lo * s0), rel=1e-10)


def test_paired_test_symmetry_reproducibility_and_p_range():
    a, b = ar1(300, 0.2, 3, mean=0.012), ar1(300, 0.2, 4, mean=0.002)
    idx = BS.stationary_indices(300, 399, 3, np.random.default_rng(0))
    o1, o2, o3 = (BS.paired_sharpe_test(a, b, idx), BS.paired_sharpe_test(b, a, idx), BS.paired_sharpe_test(a, b, idx))
    assert o1 == o3 and o1["delta"] == pytest.approx(-o2["delta"]) and o1["t"] == pytest.approx(-o2["t"]) and o1["p"] == o2["p"]
    assert 1 / 400 <= o1["p"] <= 1
    assert o1["ci_low"] == pytest.approx(-o2["ci_high"], rel=1e-9)
    assert BS.paired_sharpe_test(a, b, idx, se_lags=6)["se"] != BS.paired_sharpe_test(a, b, idx, se_lags=0)["se"]


def test_paired_test_detects_large_difference_and_not_a_null_case():
    rng = np.random.default_rng(11)
    common = rng.normal(0, 0.04, 500)
    a, b = 0.03 + common + rng.normal(0, 0.005, 500), common + rng.normal(0, 0.005, 500)
    idx = BS.stationary_indices(500, 499, 2, np.random.default_rng(1))
    assert BS.paired_sharpe_test(a, b, idx)["p"] < 0.01
    c, d = common + rng.normal(0, 0.01, 500), common + rng.normal(0, 0.01, 500)
    assert BS.paired_sharpe_test(c, d, idx)["p"] > 0.01


def test_paired_test_invalid_inputs():
    a = ar1(100, 0.1, 1, mean=0.01)
    idx = BS.stationary_indices(100, 10, 2, np.random.default_rng(0))
    with pytest.raises(BS.BootstrapError):
        BS.paired_sharpe_test(a, a, idx)                                    # identical series: zero standard error
    with pytest.raises(BS.BootstrapError):
        BS.paired_sharpe_test(a, a[:-1], idx)
    with pytest.raises(BS.BootstrapError):
        BS.paired_sharpe_test(a, a * 0.9, idx[:, :-1])
    bad = a.copy(); bad[3] = np.nan
    with pytest.raises(BS.BootstrapError):
        BS.paired_sharpe_test(bad, a * 0.9, idx)
    with pytest.raises(BS.BootstrapError):
        BS.paired_sharpe_test(a, a * 0.9, idx + 1000)


def test_metric_ci_contains_estimate_and_is_reproducible():
    rng = np.random.default_rng(2)
    r = rng.normal(0.01, 0.04, 300)
    rf = rng.uniform(0, 0.003, 300)
    idx = BS.stationary_indices(300, 500, 4, np.random.default_rng(3))
    t1, t2 = BS.bootstrap_metric_ci(r, rf, idx), BS.bootstrap_metric_ci(r, rf, idx)
    assert t1.equals(t2) and list(t1.metric) == ["sharpe", "ann_geometric", "ann_vol_total", "sortino", "max_drawdown"]
    assert ((t1.ci_low <= t1.estimate) & (t1.estimate <= t1.ci_high)).all()


# ---------------------------------------------------------------- break-even scan
def test_break_even_classes():
    grid = np.arange(0, 101.0)
    one = CP.break_even(lambda c: 0.0505 - 0.001 * c, grid)
    assert one["classification"] == "single_root" and one["roots_bps"][0] == pytest.approx(50.5, abs=1e-6) and one["unique_at_grid_resolution"]
    assert CP.break_even(lambda c: 0.05 - 0.0001 * c, grid)["classification"] == "all_positive"
    neg = CP.break_even(lambda c: -0.01 - 0.0001 * c, grid)
    assert neg["classification"] == "all_negative" and neg["roots_bps"] == []
    multi = CP.break_even(lambda c: math.sin(c / 15.0 + 0.5) * 0.01, grid)           # non-monotone with several roots
    assert multi["classification"] == "multiple_roots" and multi["n_sign_changes"] >= 2 and not multi["monotone_on_grid"]
    assert not multi["unique_at_grid_resolution"] and len(multi["positive_intervals_bps"]) >= 1
    for r in multi["roots_bps"]:
        assert abs(math.sin(r / 15.0 + 0.5)) < 1e-6
    assert CP.break_even(lambda c: 0.0 if c == 10 else 0.01, grid)["classification"] == "touches_zero"
    with pytest.raises(ValueError):
        CP.break_even(lambda c: float("nan"), grid)


def test_sharpe_gap_matches_metrics_and_families():
    rng = np.random.default_rng(0)
    g1, g2 = rng.normal(0.012, 0.04, 200), rng.normal(0.01, 0.04, 200)
    tw1, tw2 = np.r_[1.0, rng.uniform(0, 0.4, 199)], np.r_[1.0, rng.uniform(0, 0.1, 199)]
    rf = np.full(200, 0.002)
    assert CP.sharpe_gap(g1, tw1, g2, tw2, rf, 0.0) == pytest.approx(CP.net_sharpe(g1, tw1, rf, 0.0) - CP.net_sharpe(g2, tw2, rf, 0.0))
    assert CP.sharpe_gap(g1, tw1, g2, tw2, rf, 100.0) < CP.sharpe_gap(g1, tw1, g2, tw2, rf, 0.0)         # more turnover -> hurts more
    p = [0.01, 0.04, 0.03]
    np.testing.assert_allclose(CP.adjust_primary(p), [0.03, 0.06, 0.06], atol=1e-14)
    np.testing.assert_allclose(CP.adjust_exploratory(p), [0.055, 0.22 / 3, 0.22 / 3], atol=1e-14)      # BY hand calc: m c(m) = 3 * 11/6
