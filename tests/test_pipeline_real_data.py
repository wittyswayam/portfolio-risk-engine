"""Integration tests on the REAL original ZIPs in data/raw/ (skipped if they are not present).

These confirm the full pipeline is regenerable from the original files, reproducible byte for
byte, and fails loudly if an original file is altered.
"""
import re
import shutil
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from portfolio_engine.data.pipeline import DataValidationError, build, sha256_file

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
CONFIG = ROOT / "configs" / "default.yaml"

pytestmark = pytest.mark.skipif(not (RAW / "manifest.json").exists(),
                                reason="original ZIPs / manifest not present in data/raw")


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    d = tmp_path_factory.mktemp("build")
    res = build(CONFIG, ROOT, raw_dir=RAW, out_dir=d / "processed", report_path=d / "report.md")
    return res, d


def read(path):
    return pd.read_csv(path, index_col="date", parse_dates=True)


def test_all_checks_pass(built):
    res, _ = built
    failures = [(s, c.name, c.detail) for s, c in res.checks if not c.passed]
    assert res.ok and not failures, failures


def test_row_counts_and_ranges(built):
    res, _ = built
    shapes = {k: read(p).shape for k, p in res.outputs.items()}
    assert shapes["ff5_2x3_full"] == (759, 6)
    assert shapes["momentum_full"] == (1197, 1)
    assert shapes["portfolios_25_size_bm_full"] == (1203, 25)
    for name, ncol in (("ff5_2x3", 6), ("momentum", 1), ("portfolios_25_size_bm", 25)):
        df = read(res.outputs[f"{name}_aligned"])
        assert df.shape == (759, ncol)
        assert df.index.min() == pd.Timestamp("1963-07-31") and df.index.max() == pd.Timestamp("2026-09-30")
    assert read(res.outputs["momentum_full"]).index.min() == pd.Timestamp("1927-01-31")
    assert read(res.outputs["portfolios_25_size_bm_full"]).index.min() == pd.Timestamp("1926-07-31")


def first_raw_row(zip_name, token):
    """Independent path: values of the FIRST line of the original file whose first field is `token`
    (a YYYYMM date), read with a plain regex, not with the table parser. In these files the first
    monthly block with such a row is the table the pipeline selects (checked by the assertions below)."""
    with zipfile.ZipFile(RAW / zip_name) as z:
        text = z.read(z.namelist()[0]).decode("utf-8")
    for line in text.splitlines():
        if re.match(rf"^\s*{token}\s*,", line):
            return [float(x) for x in line.split(",")[1:]]
    raise AssertionError(f"{token} not found in {zip_name}")


def test_spot_values_match_the_original_file_text_in_decimal(built):
    """Spot checks against values read from the original ZIP text at test time (no data is quoted here)."""
    res, _ = built
    ff5 = read(res.outputs["ff5_2x3_aligned"])
    for loc, token in ((0, "196307"), (-1, "202609")):
        got = ff5.iloc[loc].tolist()
        want = [v / 100 for v in first_raw_row("F-F_Research_Data_5_Factors_2x3_CSV.zip", token)]
        assert len(got) == 6 and got == pytest.approx(want, abs=1e-12)
    mom = read(res.outputs["momentum_full"])
    assert mom.iloc[0, 0] == pytest.approx(first_raw_row("F-F_Momentum_Factor_CSV.zip", "192701")[0] / 100, abs=1e-12)
    assert mom.iloc[-1, 0] == pytest.approx(first_raw_row("F-F_Momentum_Factor_CSV.zip", "202609")[0] / 100, abs=1e-12)
    p = read(res.outputs["portfolios_25_size_bm_full"])
    for date, token in (("1926-07-31", "192607"), ("2026-09-30", "202609")):
        want = np.array(first_raw_row("25_Portfolios_5x5_CSV.zip", token)[:25]) / 100
        assert p.loc[date].to_numpy() == pytest.approx(want, abs=1e-12)   # all 25 columns, not just one


def test_outputs_are_byte_reproducible(built, tmp_path):
    res, d = built
    again = build(CONFIG, ROOT, raw_dir=RAW, out_dir=tmp_path / "processed", report_path=tmp_path / "report.md")
    assert again.ok
    for key, path in res.outputs.items():
        assert sha256_file(path) == sha256_file(again.outputs[key]), key
    assert (d / "report.md").read_bytes() == (tmp_path / "report.md").read_bytes()


def test_altered_zip_is_rejected(tmp_path):
    raw = tmp_path / "raw"
    shutil.copytree(RAW, raw)
    zp = raw / "F-F_Momentum_Factor_CSV.zip"
    zp.write_bytes(zp.read_bytes() + b"\x00")
    with pytest.raises(DataValidationError, match="SHA-256"):
        build(CONFIG, ROOT, raw_dir=raw, out_dir=tmp_path / "p", report_path=tmp_path / "r.md")


def test_missing_manifest_is_rejected(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    with pytest.raises(DataValidationError, match="manifest"):
        build(CONFIG, ROOT, raw_dir=raw, out_dir=tmp_path / "p", report_path=tmp_path / "r.md")
