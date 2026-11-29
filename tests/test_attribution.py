"""Phase 4 attribution layer: factor/portfolio alignment, RF handling, weight timing, monthly returns,
factor models, pairwise differences, subperiods, rolling betas, reconciliation, invalid inputs."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from portfolio_engine.attribution.contributions import AttributionError, attribute
from portfolio_engine.attribution.factors import FACTOR_COLUMNS, load_factor_panel
from portfolio_engine.attribution.strategy_returns import StrategyReturnError, realized_strategy_returns
from portfolio_engine.attribution.weights import (HEADLINE_KEYS, STRATEGY_SPECS, compute_weight_history)
from portfolio_engine.data.loader import load_aligned_returns
from portfolio_engine.regression.models import (MODELS, coefficient_table, fit_difference, fit_factor_model,
                                                rolling_factor_regressions, subperiod_slice)
from portfolio_engine.regression.ols import RegressionError, ols
from portfolio_engine.risk import expected_returns as E

PROCESSED = Path(__file__).resolve().parents[1] / "data" / "processed"


# ------------------------------------------------------------------ synthetic helpers
def synthetic(n_months=12, n_assets=3, window=4, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2000-01-31", periods=n_months, freq="ME", name="date")
    total = pd.DataFrame(rng.normal(0.01, 0.04, (n_months, n_assets)), index=idx, columns=list("ABC")[:n_assets])
    rf = pd.Series(rng.uniform(0.0, 0.004, n_months), index=idx, name="RF")
    return total, rf, window


def weights_for(total, window, rng):
    fd = E.formation_dates(total.index, window)
    w = rng.dirichlet(np.ones(total.shape[1]), size=len(fd))
    return pd.DataFrame(w, index=fd, columns=total.columns)


# ------------------------------------------------------------------ monthly return calculation (hand-checked)
def test_monthly_return_hand_calculation_and_timing():
    idx = pd.date_range("2000-01-31", periods=5, freq="ME", name="date")
    total = pd.DataFrame({"A": [0.01, 0.02, 0.03, 0.04, 0.05], "B": [0.10, 0.20, 0.30, 0.40, 0.50]}, index=idx)
    rf = pd.Series([0.001, 0.002, 0.003, 0.004, 0.005], index=idx, name="RF")
    window = 3
    fd = E.formation_dates(idx, window)
    assert list(fd) == list(idx[2:])                         # formation months 3,4,5 -> 3 weights
    w = pd.DataFrame([[1.0, 0.0], [0.5, 0.5], [0.0, 1.0]], index=fd, columns=["A", "B"])
    out = realized_strategy_returns(w, total, rf, window)
    assert list(out.index) == list(idx[3:])                  # 2 realised months, final formation date unused
    # month 4 uses weights formed in month 3: (1,0) . (0.04, 0.40) = 0.04 ; month 5 uses (0.5,0.5) . (0.05, 0.50) = 0.275
    np.testing.assert_allclose(out["total_return"], [0.04, 0.275], atol=1e-15)
    # RF subtracted once, from the realisation month's RF (0.004, 0.005)
    np.testing.assert_allclose(out["excess_return"], [0.04 - 0.004, 0.275 - 0.005], atol=1e-15)


def test_rf_subtracted_exactly_once():
    total, rf, window = synthetic()
    w = weights_for(total, window, np.random.default_rng(1))
    out = realized_strategy_returns(w, total, rf, window)
    np.testing.assert_allclose(out["total_return"] - out["excess_return"], rf.loc[out.index], atol=1e-15)
    zero_rf = realized_strategy_returns(w, total, rf * 0.0, window)
    np.testing.assert_allclose(zero_rf["excess_return"], out["total_return"], atol=1e-15)


def test_future_returns_do_not_change_past_realised_returns_and_final_weight_unused():
    total, rf, window = synthetic(seed=3)
    w = weights_for(total, window, np.random.default_rng(2))
    base = realized_strategy_returns(w, total, rf, window)
    w2 = w.copy()
    w2.iloc[-1] = np.roll(w2.iloc[-1].to_numpy(), 1)         # changing the final formation weights ...
    again = realized_strategy_returns(w2, total, rf, window)
    pd.testing.assert_frame_equal(base, again)               # ... changes nothing: it has no realised month


def test_return_series_invalid_inputs():
    total, rf, window = synthetic()
    w = weights_for(total, window, np.random.default_rng(1))
    with pytest.raises(StrategyReturnError):
        realized_strategy_returns(w.iloc[:-1], total, rf, window)            # missing formation date
    with pytest.raises(StrategyReturnError):
        realized_strategy_returns(w * 1.1, total, rf, window)                # does not sum to one
    bad = w.copy(); bad.iloc[0] = [1.5, -0.5, 0.0]
    with pytest.raises(StrategyReturnError):
        realized_strategy_returns(bad, total, rf, window)                    # short position
    nan = w.copy(); nan.iloc[2, 0] = np.nan
    with pytest.raises(StrategyReturnError):
        realized_strategy_returns(nan, total, rf, window)
    with pytest.raises(StrategyReturnError):
        realized_strategy_returns(w, total, rf.iloc[1:], window)             # RF index mismatch
    with pytest.raises(StrategyReturnError):
        realized_strategy_returns(w.rename(columns={"A": "Z"}), total, rf, window)


# ------------------------------------------------------------------ real data: alignment, weights timing, 639 months
@pytest.fixture(scope="module")
def real():
    if not (PROCESSED / "portfolios_25_size_bm_aligned.csv").exists():
        pytest.skip("processed data not present: download the data and run scripts/build_dataset.py (see README)")
    aligned = load_aligned_returns(PROCESSED)
    panel = load_factor_panel(PROCESSED, aligned.total.index)
    return aligned, panel


def test_factor_portfolio_alignment_and_rf_not_a_factor(real):
    aligned, panel = real
    assert panel.factors.index.equals(aligned.total.index) and panel.rf.index.equals(aligned.total.index)
    assert tuple(panel.factors.columns) == FACTOR_COLUMNS and "RF" not in panel.factors.columns
    ff5 = pd.read_csv(PROCESSED / "ff5_2x3_aligned.csv", index_col="date", parse_dates=True)
    pd.testing.assert_series_equal(panel.rf, ff5["RF"].rename("RF"), check_freq=False)
    pd.testing.assert_frame_equal(panel.factors[["Mkt-RF", "SMB", "HML", "RMW", "CMA"]],
                                  ff5[["Mkt-RF", "SMB", "HML", "RMW", "CMA"]], check_freq=False)   # used as published


def test_factor_loader_rejects_misaligned_dates(real):
    aligned, _ = real
    with pytest.raises(ValueError):
        load_factor_panel(PROCESSED, aligned.total.index[1:])


def test_weights_use_only_information_through_formation_month(real):
    aligned, _ = real
    total, rf = aligned.total, aligned.rf
    fd = E.formation_dates(total.index, E.WINDOW_MONTHS)
    pick = fd[[0, 100, 300]]
    base = compute_weight_history(total, rf, dates=pick)
    for d in pick:
        corrupted = total.copy()
        corrupted.loc[corrupted.index > d] = 0.123               # destroy every month after the formation date
        alt = compute_weight_history(corrupted, rf, dates=[d])
        for k in base.weights:
            np.testing.assert_allclose(alt.weights[k].loc[d].to_numpy(), base.weights[k].loc[d].to_numpy(), atol=1e-12,
                                       err_msg=f"look-ahead in {k} at {d.date()}")
    for k, w in base.weights.items():                            # long-only, fully invested, cap 10%
        assert np.allclose(w.sum(axis=1), 1.0, atol=1e-9) and w.min().min() >= -1e-9 and w.max().max() <= 0.10 + 1e-6


def test_639_month_common_sample_and_dates(real):
    aligned, _ = real
    fd = E.formation_dates(aligned.total.index, E.WINDOW_MONTHS)
    assert len(fd) == 640 and fd[0] == pd.Timestamp("1973-06-30") and fd[-1] == pd.Timestamp("2026-09-30")
    realised = aligned.total.index[E.WINDOW_MONTHS:]
    assert len(realised) == 639 and realised[0] == pd.Timestamp("1973-07-31") and realised[-1] == pd.Timestamp("2026-09-30")


def test_equal_weight_real_returns_match_direct_average(real):
    aligned, _ = real
    spec = [s for s in STRATEGY_SPECS if s.key == "ew"]
    fd = E.formation_dates(aligned.total.index, E.WINDOW_MONTHS)
    hist = compute_weight_history(aligned.total, aligned.rf, specs=spec)
    out = realized_strategy_returns(hist.weights["ew"], aligned.total, aligned.rf)
    direct = aligned.total.iloc[E.WINDOW_MONTHS:].mean(axis=1)
    np.testing.assert_allclose(out["total_return"], direct.to_numpy(), atol=1e-14)
    assert len(out) == 639 and hist.formation_dates.equals(fd)
    assert set(HEADLINE_KEYS) == {"ew", "minvar_lw", "mv5_lw", "rp_lw"} and len(STRATEGY_SPECS) == 9


# ------------------------------------------------------------------ factor models
def make_regression_data(n=240, seed=5):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("1990-01-31", periods=n, freq="ME", name="date")
    f = pd.DataFrame(rng.normal(0.004, 0.03, (n, 6)), index=idx, columns=FACTOR_COLUMNS)
    beta = np.array([1.0, 0.3, -0.2, 0.1, 0.05, 0.15])
    y = pd.Series(0.002 + f.to_numpy() @ beta + rng.normal(0, 0.01, n), index=idx, name="y")
    return y, f


@pytest.mark.parametrize("model", list(MODELS))
def test_fit_factor_model_matches_independent_lstsq(model):
    y, f = make_regression_data()
    fr = fit_factor_model(y, f, model, strategy="s")
    X = np.column_stack([np.ones(len(y)), f[list(MODELS[model])].to_numpy()])
    ref = np.linalg.lstsq(X, y.to_numpy(), rcond=None)[0]
    np.testing.assert_allclose(fr.ols.coef, ref, atol=1e-12)
    assert fr.nobs == len(y) and fr.alpha_annual == pytest.approx(12 * ref[0])
    t = coefficient_table(fr)
    assert list(t["term"]) == ["alpha", *MODELS[model]]


def test_rf_is_never_a_regressor():
    assert all("RF" not in names for names in MODELS.values())


def test_pairwise_difference_intercept_is_alpha_difference():
    y, f = make_regression_data()
    y2 = y * 0.8 + 0.001
    d = fit_difference(y, y2, f, "FF5")
    a, b = fit_factor_model(y, f, "FF5"), fit_factor_model(y2, f, "FF5")
    assert d.ols.coef[0] == pytest.approx(a.ols.coef[0] - b.ols.coef[0], abs=1e-12)     # linearity of OLS
    np.testing.assert_allclose(d.ols.coef[1:], a.ols.coef[1:] - b.ols.coef[1:], atol=1e-12)
    with pytest.raises(RegressionError):
        fit_difference(y, y2.iloc[1:], f.iloc[1:], "FF5")


def test_factor_model_invalid_inputs():
    y, f = make_regression_data()
    with pytest.raises(Exception):
        fit_factor_model(y, f, "NoSuchModel")
    with pytest.raises(RegressionError):
        fit_factor_model(y.iloc[:-1], f, "FF5")                                   # index mismatch
    bad = y.copy(); bad.iloc[3] = np.nan
    with pytest.raises(RegressionError):
        fit_factor_model(bad, f, "FF5")
    with pytest.raises(RegressionError):
        fit_factor_model(y.iloc[:5], f.iloc[:5], "FF5")                           # fewer observations than parameters
    dup = f.copy(); dup["SMB"] = dup["Mkt-RF"]
    with pytest.raises(RegressionError):
        fit_factor_model(y, dup, "FF5")                                           # collinear design


# ------------------------------------------------------------------ attribution reconciliation
@pytest.mark.parametrize("model", list(MODELS))
def test_attribution_reconciles(model):
    y, f = make_regression_data()
    fr = fit_factor_model(y, f, model)
    a = attribute(fr, f)
    assert a.reconciliation_error < 1e-12
    assert a.explained_sum == pytest.approx(12 * y.mean(), abs=1e-12)
    expected = [12 * fr.ols.coef[0]] + [fr.ols.coef[i + 1] * 12 * f[n].mean() for i, n in enumerate(MODELS[model])]
    np.testing.assert_allclose(a.table["contribution_annual"], expected, atol=1e-13)


def test_attribution_rejects_mismatched_factor_sample():
    y, f = make_regression_data()
    fr = fit_factor_model(y, f, "FF5")
    with pytest.raises(AttributionError):
        attribute(fr, f.iloc[:-3])


def test_attribution_detects_a_broken_identity():
    # y without an intercept in the data-generating fit still reconciles (OLS includes one); break it by tampering
    y, f = make_regression_data()
    fr = fit_factor_model(y, f, "FF5")
    coef = fr.ols.coef.copy(); coef[0] += 1e-3
    import dataclasses
    tampered = dataclasses.replace(fr, ols=dataclasses.replace(fr.ols, coef=coef))
    with pytest.raises(AttributionError):
        attribute(tampered, f)


# ------------------------------------------------------------------ subperiods and rolling betas
def test_subperiod_boundaries_inclusive_and_partition(real):
    _, panel = real
    f = panel.factors.loc["1973-07-31":]
    s1 = subperiod_slice(f, "1973-07-31", "1999-12-31")
    s2 = subperiod_slice(f, "2000-01-31", "2026-09-30")
    assert s1.index[0] == pd.Timestamp("1973-07-31") and s1.index[-1] == pd.Timestamp("1999-12-31")
    assert s2.index[0] == pd.Timestamp("2000-01-31") and s2.index[-1] == pd.Timestamp("2026-09-30")
    assert len(s1) == 318 and len(s2) == 321 and len(s1) + len(s2) == len(f) == 639
    assert s1.index.intersection(s2.index).empty
    with pytest.raises(RegressionError):
        subperiod_slice(f, "2030-01-31", "2031-01-31")


def test_rolling_betas_match_direct_ols_on_each_window():
    y, f = make_regression_data(n=150)
    r = rolling_factor_regressions(y, f, "FF5", window=120, strategy="s")
    assert len(r) == 150 - 120 + 1 and r["window_end"].iloc[0] == y.index[119] and r["window_end"].iloc[-1] == y.index[-1]
    for pos in (0, 7, len(r) - 1):
        end = 120 + pos
        X = np.column_stack([np.ones(120), f[list(MODELS["FF5"])].to_numpy()[end - 120:end]])
        ref = np.linalg.lstsq(X, y.to_numpy()[end - 120:end], rcond=None)[0]
        np.testing.assert_allclose(r.iloc[pos][["alpha_monthly", *MODELS["FF5"]]].to_numpy(dtype=float), ref, atol=1e-12)
    with pytest.raises(RegressionError):
        rolling_factor_regressions(y.iloc[:100], f.iloc[:100], "FF5", window=120)
