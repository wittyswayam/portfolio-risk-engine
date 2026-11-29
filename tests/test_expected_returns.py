"""Tests for risk/expected_returns.py and data/loader.py (windowing, annualization, look-ahead)."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from portfolio_engine.data.loader import load_aligned_returns
from portfolio_engine.risk import covariance as C
from portfolio_engine.risk import expected_returns as E

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
real = pytest.mark.skipif(not (PROCESSED / "portfolios_25_size_bm_aligned.csv").exists(), reason="processed data missing")


def frame(t=10, n=3, seed=1, start="2000-01-31"):
    idx = pd.date_range(start, periods=t, freq="ME", name="date")
    rng = np.random.default_rng(seed)
    return pd.DataFrame(rng.normal(0.01, 0.04, size=(t, n)), index=idx, columns=[f"c{i}" for i in range(n)])


def test_excess_returns_subtract_same_month_rf():
    total = frame()
    rf = pd.Series(np.linspace(0.001, 0.004, len(total)), index=total.index, name="RF")
    ex = E.excess_returns(total, rf)
    np.testing.assert_allclose(ex.to_numpy(), total.to_numpy() - rf.to_numpy()[:, None], rtol=0, atol=1e-15)
    with pytest.raises(ValueError, match="identical date index"):
        E.excess_returns(total, rf.shift(1).dropna())


def test_expected_return_hand_example_and_annualization():
    idx = pd.date_range("2020-01-31", periods=5, freq="ME")
    ex = pd.DataFrame({"a": [0.01, 0.02, 0.03, 0.04, 0.05]}, index=idx)
    mu = E.expected_excess_returns(ex, idx[4], window=3)           # mean(0.03,0.04,0.05)=0.04 -> x12
    assert mu.tolist() == pytest.approx([0.48], abs=1e-14)
    assert E.expected_excess_returns(ex, idx[2], window=3).tolist() == pytest.approx([0.24], abs=1e-14)
    assert E.annualize_mean(np.array([0.01, -0.005])).tolist() == pytest.approx([0.12, -0.06], abs=1e-15)


def test_window_is_exactly_the_last_T_rows_ending_inclusive():
    df = frame(t=20)
    end = df.index[14]
    win = E.window_ending_at(df, end, window=6)
    assert len(win) == 6 and win.index[-1] == end and win.index[0] == df.index[9]
    pd.testing.assert_frame_equal(win, df.iloc[9:15])


def test_window_errors_not_repairs():
    df = frame(t=20)
    with pytest.raises(ValueError, match="need 12"):
        E.window_ending_at(df, df.index[5], window=12)
    with pytest.raises(KeyError):
        E.window_ending_at(df, pd.Timestamp("1999-01-31"), window=6)
    nan = df.copy()
    nan.iloc[12, 1] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        E.window_ending_at(nan, df.index[15], window=6)
    E.window_ending_at(nan, df.index[10], window=6)                  # NaN outside this window is irrelevant
    gapped = df.drop(df.index[7])
    with pytest.raises(ValueError, match="missing months"):
        E.window_ending_at(gapped, gapped.index[15], window=6)
    with pytest.raises(ValueError, match="month-end"):
        E.window_ending_at(df.set_axis(df.index - pd.Timedelta(days=2)), df.index[10] - pd.Timedelta(days=2), window=6)


def test_formation_dates_and_schedule_small():
    df = frame(t=8)
    dates = E.formation_dates(df.index, window=5)
    assert list(dates) == list(df.index[4:])
    sched = E.formation_schedule(df.index, window=5)
    assert sched.realization.iloc[:-1].tolist() == list(df.index[5:])
    assert pd.isna(sched.realization.iloc[-1])                         # final date has no following month
    with pytest.raises(ValueError):
        E.formation_dates(df.index, window=9)


# ------------------------------------------------------------------ no look-ahead
# Floating-point note. The window is a pandas slice whose memory layout (contiguous or not, C or F order)
# can depend on how the frame was built and on the pandas/numpy versions. numpy's reductions may then add the
# same numbers in a different order, which changes the last bits (about 1e-17 on these inputs) without any
# information flowing from outside the window. "No look-ahead" is therefore asserted as agreement far below
# any economically meaningful change, while the perturbations below move the estimates by many orders of
# magnitude more (checked explicitly), so the tests keep their power.
FP_ATOL_MEAN = 1e-12      # annualised mean excess returns (magnitude ~1e-1)
FP_ATOL_COV = 1e-14       # monthly covariance (magnitude ~1e-3)
FP_ATOL_DELTA = 1e-12     # Ledoit-Wolf shrinkage intensity in [0, 1]


def test_modifying_future_rows_cannot_change_estimates_synthetic():
    df = frame(t=30, n=4)
    end = df.index[19]
    before = (E.expected_excess_returns(df, end, window=12), C.sample_covariance(E.window_ending_at(df, end, 12)),
              C.ledoit_wolf_covariance(E.window_ending_at(df, end, 12)))
    future = df.copy()
    future.iloc[20:] = np.random.default_rng(9).normal(5.0, 3.0, size=future.iloc[20:].shape)   # absurd future
    after = (E.expected_excess_returns(future, end, window=12), C.sample_covariance(E.window_ending_at(future, end, 12)),
             C.ledoit_wolf_covariance(E.window_ending_at(future, end, 12)))
    np.testing.assert_allclose(after[0], before[0], rtol=0, atol=FP_ATOL_MEAN)
    np.testing.assert_allclose(after[1], before[1], rtol=0, atol=FP_ATOL_COV)
    np.testing.assert_allclose(after[2][0], before[2][0], rtol=0, atol=FP_ATOL_COV)
    assert abs(before[2][1] - after[2][1]) <= FP_ATOL_DELTA
    # power check: the same perturbation applied INSIDE the window moves every estimate far beyond the tolerance
    inside = df.copy()
    inside.iloc[10:20] = np.random.default_rng(9).normal(5.0, 3.0, size=inside.iloc[10:20].shape)
    assert np.abs(E.expected_excess_returns(inside, end, window=12) - before[0]).max() > 1e6 * FP_ATOL_MEAN
    assert np.abs(C.sample_covariance(E.window_ending_at(inside, end, 12)) - before[1]).max() > 1e6 * FP_ATOL_COV


def test_modifying_a_row_inside_the_window_does_change_estimates():
    df = frame(t=30, n=4)
    end = df.index[19]
    base = E.expected_excess_returns(df, end, 12)
    mod = df.copy()
    mod.iloc[19, 0] += 0.01                                            # the formation month itself is included
    changed = E.expected_excess_returns(mod, end, 12) - base
    assert abs(changed[0]) == pytest.approx(0.01, rel=1e-9)            # 0.01 / 12 per month * 12 periods = 0.01
    assert np.abs(changed[1:]).max() <= FP_ATOL_MEAN                   # other assets unaffected
    mod2 = df.copy()
    mod2.iloc[7, 0] += 0.01                                            # one month BEFORE the window starts (index 8)
    np.testing.assert_allclose(E.expected_excess_returns(mod2, end, 12), base, rtol=0, atol=FP_ATOL_MEAN)


# ------------------------------------------------------------------ real data
@real
def test_real_schedule_is_the_validated_640_dates():
    d = load_aligned_returns(PROCESSED)
    ex = E.excess_returns(d.total, d.rf)
    dates = E.formation_dates(ex.index)
    assert len(dates) == 640 and dates[0] == pd.Timestamp("1973-06-30") and dates[-1] == pd.Timestamp("2026-09-30")
    sched = E.formation_schedule(ex.index)
    assert len(sched) == 640 and int(sched.realization.notna().sum()) == 639
    assert pd.isna(sched.realization.iloc[-1]) and sched.realization.iloc[0] == pd.Timestamp("1973-07-31")
    rolled = E.rolling_expected_excess_returns(ex)
    assert rolled.shape == (640, 25) and rolled.index.equals(dates)


@real
def test_real_excess_return_construction_and_first_window_mean():
    d = load_aligned_returns(PROCESSED)
    ex = E.excess_returns(d.total, d.rf)
    assert ex.shape == (759, 25)
    assert ex.iloc[0, 0] == pytest.approx(d.total.iloc[0, 0] - d.rf.iloc[0], abs=1e-15)
    first = E.expected_excess_returns(ex, pd.Timestamp("1973-06-30"))
    manual = (d.total.iloc[:120].to_numpy() - d.rf.iloc[:120].to_numpy()[:, None]).mean(axis=0) * 12
    np.testing.assert_allclose(first, manual, rtol=1e-13, atol=1e-15)


@real
def test_real_estimates_ignore_all_later_data():
    d = load_aligned_returns(PROCESSED)
    ex = E.excess_returns(d.total, d.rf)
    end = pd.Timestamp("2000-12-31")
    base_mu = E.expected_excess_returns(ex, end)
    base_cov = C.ledoit_wolf_covariance(E.window_ending_at(ex, end))
    tampered = ex.copy()
    tampered.loc[tampered.index > end] = 123.0
    np.testing.assert_array_equal(base_mu, E.expected_excess_returns(tampered, end))
    cov2 = C.ledoit_wolf_covariance(E.window_ending_at(tampered, end))
    np.testing.assert_array_equal(base_cov[0], cov2[0])


def test_loader_rejects_bad_inputs(tmp_path):
    idx = pd.date_range("2000-01-31", periods=4, freq="ME", name="date")
    good_p = pd.DataFrame(np.full((4, 25), 0.01), index=idx, columns=[f"p{i}" for i in range(25)])
    ff5 = pd.DataFrame({"RF": 0.001}, index=idx)

    def write(p, f, d=tmp_path):
        p.to_csv(d / "portfolios_25_size_bm_aligned.csv")
        f.to_csv(d / "ff5_2x3_aligned.csv")
        return d

    assert load_aligned_returns(write(good_p, ff5)).total.shape == (4, 25)
    with pytest.raises(ValueError, match="25 portfolio columns"):
        load_aligned_returns(write(good_p.iloc[:, :24], ff5))
    with pytest.raises(ValueError, match="indices differ"):
        load_aligned_returns(write(good_p, ff5.iloc[1:]))
    nan = good_p.copy()
    nan.iloc[1, 1] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        load_aligned_returns(write(nan, ff5))
