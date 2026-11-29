"""Parser tests on small SYNTHETIC fixtures that imitate the real file layout (tests/fixtures; invented numbers)."""
import zipfile

import numpy as np
import pandas as pd
import pytest

from portfolio_engine.data import french
from portfolio_engine.data.french import ParseError

VW_TITLE = "Average Value Weighted Returns -- Monthly"
FF5_COLS = ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF"]
ANNUAL_ROW_FF5 = "  1964,    9.10,    1.20,   -3.30,    4.40,    2.50,    3.60"
FOOTER_LINE = "Synthetic fixture footer line, not a data row."


def set_cell(text: str, date: str, col: int, new: str) -> str:
    out = []
    for line in text.split("\n"):
        if line.split(",")[0].strip() == date:
            cells = line.split(",")
            cells[col + 1] = new
            line = ",".join(cells)
        out.append(line)
    return "\n".join(out)


def insert_after(text: str, date: str, new_line: str) -> str:
    out = []
    for line in text.split("\n"):
        out.append(line)
        if line.split(",")[0].strip() == date:
            out.append(new_line)
    return "\n".join(out)


# ------------------------------------------------------------------ FF5 / momentum
def test_ff5_monthly_section_values_and_dates(fixture_text):
    p = french.parse_monthly(fixture_text("ff5_synthetic.csv"))
    df = p.percent
    assert list(df.columns) == FF5_COLS
    assert df.shape == (6, 6)
    assert df.index[0] == pd.Timestamp("1963-07-31") and df.index[-1] == pd.Timestamp("1963-12-31")
    assert df.iloc[0].tolist() == [1.11, -0.22, 0.33, 0.44, -0.55, 0.20]
    assert df.iloc[1].tolist() == [-2.50, 0.75, -1.25, 0.60, 0.15, 0.21]
    assert p.table.frequency == "monthly"


def test_ff5_annual_section_and_footer_are_excluded(fixture_text):
    p = french.parse_monthly(fixture_text("ff5_synthetic.csv"))
    assert 1964 not in set(p.percent.index.year)          # annual rows start at 1964
    assert len(p.percent) == 6                            # no footer / annual rows leaked in
    assert all(len(t) == 6 for t in p.table.date_tokens)


def test_momentum_monthly_section(fixture_text):
    p = french.parse_monthly(fixture_text("mom_synthetic.csv"))
    assert list(p.percent.columns) == ["Mom"]
    assert p.percent["Mom"].tolist() == [0.50, -1.25, 2.75, 3.00, -0.75, 1.50]
    assert p.percent.index[0] == pd.Timestamp("1927-01-31")


def test_annual_table_is_only_reachable_as_annual(fixture_text):
    tables = french.find_tables(fixture_text("mom_synthetic.csv"))
    annual = french.select_table(tables, frequency="annual")
    assert annual.date_tokens == ("1927", "1928") and annual.values[0, 0] == 20.25
    monthly = french.select_table(tables, frequency="monthly")
    assert all(len(t) == 6 for t in monthly.date_tokens)


# ------------------------------------------------------------------ 25 portfolios
def test_p25_has_several_monthly_tables_and_title_selects_value_weighted(fixture_text, config):
    text = fixture_text("p25_synthetic.csv")
    tables = french.find_tables(text)
    assert [t.frequency for t in tables] == ["monthly", "monthly", "annual", "annual", "monthly"]
    p = french.parse_monthly(text, title=VW_TITLE)
    assert p.percent.shape == (4, 25)
    assert p.percent.iloc[0, 0] == 1.2345 and p.percent.iloc[1, 0] == -0.6789
    assert list(p.percent.columns) == config["sources"][2]["expected_columns"]


def test_p25_equal_weighted_is_a_different_table(fixture_text):
    text = fixture_text("p25_synthetic.csv")
    ew = french.parse_monthly(text, title="Average Equal Weighted Returns -- Monthly")
    vw = french.parse_monthly(text, title=VW_TITLE)
    assert ew.percent.iloc[0, 0] == 2.3456 and vw.percent.iloc[0, 0] == 1.2345


def test_p25_without_title_is_ambiguous(fixture_text):
    with pytest.raises(ParseError, match="found 3"):
        french.parse_monthly(fixture_text("p25_synthetic.csv"))


def test_p25_annual_title_cannot_be_selected_as_monthly(fixture_text):
    tables = french.find_tables(fixture_text("p25_synthetic.csv"))
    with pytest.raises(ParseError):
        french.select_table(tables, frequency="monthly", title="Average Value Weighted Returns -- Annual")
    annual = french.select_table(tables, frequency="annual", title="Average Value Weighted Returns -- Annual")
    assert annual.date_tokens == ("1927", "1928")


def test_p25_selection_is_by_title_not_position(fixture_text):
    blocks = fixture_text("p25_synthetic.csv").strip("\n").split("\n\n")
    first_table = next(i for i, b in enumerate(blocks) if any(l.startswith(",") for l in b.split("\n")))
    reordered = blocks[:first_table] + blocks[first_table:-1][::-1] + [blocks[-1]]
    p = french.parse_monthly("\n\n".join(reordered) + "\n", title=VW_TITLE)
    assert p.percent.iloc[0, 0] == 1.2345 and p.table.n_rows == 4


def test_duplicate_title_is_rejected(fixture_text):
    text = fixture_text("p25_synthetic.csv")
    blocks = text.strip("\n").split("\n\n")
    vw = next(b for b in blocks if VW_TITLE in b)
    with pytest.raises(ParseError, match="found 2"):
        french.parse_monthly(text + "\n" + vw + "\n", title=VW_TITLE)


# ------------------------------------------------------------------ monthly and annual cannot be mixed
def test_annual_row_glued_to_monthly_table_is_rejected(fixture_text):
    bad = insert_after(fixture_text("ff5_synthetic.csv"), "196312", ANNUAL_ROW_FF5)
    with pytest.raises(ParseError, match="mixes monthly"):
        french.find_tables(bad)


def test_footer_glued_to_monthly_table_is_rejected(fixture_text):
    bad = insert_after(fixture_text("ff5_synthetic.csv"), "196312", FOOTER_LINE)
    with pytest.raises(ParseError, match="not a data row"):
        french.find_tables(bad)


def test_data_rows_without_header_are_not_silently_ignored(fixture_text):
    text = fixture_text("ff5_synthetic.csv").replace(",Mkt-RF,SMB,HML,RMW,CMA,RF\n", "", 1)
    with pytest.raises(ParseError):
        french.find_tables(text)


# ------------------------------------------------------------------ structure strictness
def test_wrong_column_count_is_rejected(fixture_text):
    bad = fixture_text("ff5_synthetic.csv").replace("196308,   -2.50,    0.75,", "196308,   -2.50,", 1)
    with pytest.raises(ParseError, match="value cells"):
        french.find_tables(bad)


def test_non_numeric_cell_is_rejected(fixture_text):
    with pytest.raises(ParseError, match="non-numeric"):
        french.find_tables(set_cell(fixture_text("ff5_synthetic.csv"), "196308", 1, "abc"))


def test_duplicate_column_names_are_rejected(fixture_text):
    bad = fixture_text("mom_synthetic.csv").replace(",Mom\n192701", ",Mom,Mom\n192701", 1)
    with pytest.raises(ParseError):
        french.find_tables(bad)


def test_crlf_line_endings_parse_identically(fixture_text):
    text = fixture_text("ff5_synthetic.csv")
    a = french.parse_monthly(text).percent
    b = french.parse_monthly(text.replace("\n", "\r\n")).percent
    pd.testing.assert_frame_equal(a, b)


# ------------------------------------------------------------------ missing values
def test_missing_codes_become_nan_and_nothing_else_changes(fixture_text):
    text = fixture_text("ff5_synthetic.csv")
    base = french.parse_monthly(text).percent
    bad = set_cell(set_cell(text, "196309", 1, "-99.99"), "196310", 3, "-999")
    p = french.parse_monthly(bad)
    assert p.missing_counts == {-99.99: 1, -999.0: 1}
    assert int(p.percent.isna().sum().sum()) == 2
    assert np.isnan(p.percent.loc["1963-09-30", "SMB"]) and np.isnan(p.percent.loc["1963-10-31", "RMW"])
    untouched = p.percent.notna()
    pd.testing.assert_frame_equal(p.percent[untouched], base[untouched])


def test_values_near_but_not_equal_to_codes_are_kept(fixture_text):
    text = set_cell(set_cell(fixture_text("ff5_synthetic.csv"), "196309", 1, "-99.98"), "196310", 1, "-9.99")
    p = french.parse_monthly(text)
    assert p.percent.loc["1963-09-30", "SMB"] == -99.98 and p.percent.loc["1963-10-31", "SMB"] == -9.99
    assert p.missing_counts == {-99.99: 0, -999.0: 0}


# ------------------------------------------------------------------ dates and units
def test_month_end_index_including_leap_february():
    idx = french.month_end_index(["202402", "196307", "202609"])
    assert list(idx) == [pd.Timestamp("2024-02-29"), pd.Timestamp("1963-07-31"), pd.Timestamp("2026-09-30")]
    assert idx.name == "date"


@pytest.mark.parametrize("bad", [["196313"], ["1963"], ["19630a"]])
def test_month_end_index_rejects_invalid_tokens(bad):
    with pytest.raises(ParseError):
        french.month_end_index(bad)


def test_percent_to_decimal_is_division_by_100_and_keeps_nan():
    pct = pd.DataFrame({"a": [1.2345, np.nan, -0.6789]})
    dec = french.to_decimal(pct)
    assert dec["a"].iloc[0] == pytest.approx(0.012345, abs=1e-15)
    assert np.isnan(dec["a"].iloc[1])
    np.testing.assert_allclose(dec.to_numpy() * 100, pct.to_numpy(), atol=1e-12, equal_nan=True)


def test_column_names_are_kept_exactly(fixture_text, config):
    p = french.parse_monthly(fixture_text("p25_synthetic.csv"), title=VW_TITLE)
    assert "SMALL LoBM" in p.percent.columns and "ME1 BM2" in p.percent.columns
    assert list(p.percent.columns) == config["sources"][2]["expected_columns"]


# ------------------------------------------------------------------ vintage and ZIP reading
def test_vintage_extracted(fixture_text):
    for name in ("ff5_synthetic.csv", "mom_synthetic.csv", "p25_synthetic.csv"):
        assert french.extract_vintage(fixture_text(name)) == "202609"


def test_vintage_must_appear_exactly_once():
    with pytest.raises(ParseError):
        french.extract_vintage("no vintage here")
    with pytest.raises(ParseError):
        french.extract_vintage("created using the 202609 CRSP database\ncreated using the 202608 CRSP database")


def test_zip_reading_single_member_and_rejection_of_multiple(tmp_path, fixture_text):
    one = tmp_path / "one.zip"
    with zipfile.ZipFile(one, "w") as z:
        z.writestr("x.csv", fixture_text("ff5_synthetic.csv"))
    text, member = french.read_zip_text(one)
    assert member == "x.csv" and text == fixture_text("ff5_synthetic.csv")
    two = tmp_path / "two.zip"
    with zipfile.ZipFile(two, "w") as z:
        z.writestr("a.csv", "a")
        z.writestr("b.csv", "b")
    with pytest.raises(ParseError, match="exactly one member"):
        french.read_zip_text(two)
