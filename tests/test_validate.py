import numpy as np
import pandas as pd

from portfolio_engine.data import validate


def frame(start="2020-01-31", n=6, cols=("a", "b"), value=0.01):
    idx = pd.date_range(start, periods=n, freq="ME", name="date")
    return pd.DataFrame(np.full((n, len(cols)), value), index=idx, columns=list(cols))


def failed(checks):
    return {c.name for c in checks if not c.passed}


def test_clean_frame_passes_all_checks():
    assert failed(validate.validate_table(frame(), ["a", "b"])) == set()


def test_duplicate_dates_detected():
    df = frame()
    df = pd.concat([df, df.iloc[[2]]])
    f = failed(validate.validate_table(df, ["a", "b"]))
    assert "no duplicate dates" in f


def test_missing_month_detected():
    df = frame().drop(pd.Timestamp("2020-03-31"))
    checks = validate.validate_table(df, ["a", "b"])
    assert "no missing months" in failed(checks)
    assert "1 missing of 6" in next(c.detail for c in checks if c.name == "no missing months")


def test_non_month_end_index_detected():
    df = frame()
    df.index = df.index - pd.Timedelta(days=3)
    assert "index is month-end timestamps" in failed(validate.validate_table(df, ["a", "b"]))


def test_column_mismatch_and_order_detected():
    f = failed(validate.validate_table(frame(), ["b", "a"]))
    assert "column names and order exactly as expected" in f and "column count" not in f
    assert "column count" in failed(validate.validate_table(frame(), ["a", "b", "c"]))


def test_nan_detected_not_imputed():
    df = frame()
    df.iloc[2, 0] = np.nan
    checks = validate.validate_table(df, ["a", "b"])
    assert "no missing values (NaN)" in failed(checks)
    assert df.isna().sum().sum() == 1


def test_out_of_range_values_detected():
    assert any("sanity bounds" in n for n in failed(validate.validate_table(frame(value=-1.5), ["a", "b"])))
    assert any("sanity bounds" in n for n in failed(validate.validate_table(frame(value=12.0), ["a", "b"])))


def test_align_uses_intersection_and_reports_exclusions():
    a, b = frame("2020-01-31", 6, ("a",)), frame("2020-03-31", 6, ("b",))
    aligned, excluded = validate.align({"A": a, "B": b})
    assert aligned["A"].index.equals(aligned["B"].index)
    assert aligned["A"].index.min() == pd.Timestamp("2020-03-31") and aligned["A"].index.max() == pd.Timestamp("2020-06-30")
    assert len(excluded["A"]) == 2 and len(excluded["B"]) == 2
    expected = {"start": "2020-03", "end": "2020-06", "n_months": 4}
    assert failed(validate.validate_alignment(aligned, excluded, expected)) == set()
    wrong = {"start": "2020-01", "end": "2020-06", "n_months": 6}
    assert any("expected vintage range" in n for n in failed(validate.validate_alignment(aligned, excluded, wrong)))


def test_interior_exclusion_is_flagged():
    a = frame("2020-01-31", 6, ("a",))
    b = frame("2020-01-31", 6, ("b",)).drop(pd.Timestamp("2020-03-31"))
    aligned, excluded = validate.align({"A": a, "B": b})
    f = failed(validate.validate_alignment(aligned, excluded, {"start": "2020-01", "end": "2020-06", "n_months": 5}))
    assert "no month inside the aligned range was excluded" in f


def test_describe_statistics():
    d = validate.describe(pd.DataFrame({"x": [0.0, 0.02, 0.04]}))
    assert d.loc["x", "count"] == 3 and d.loc["x", "mean"] == np.float64(0.02)
    assert d.loc["x", "min"] == 0.0 and d.loc["x", "max"] == 0.04
