"""Unverified data must not silently enter the research pipeline.

The ZIPs here are built from the SYNTHETIC fixtures (invented numbers). Most validation checks of the real
dataset (expected row counts and dates) fail on them; these tests only look at the hash checks, the marker file
and the loaders."""
import hashlib
import json
import re
import zipfile
from pathlib import Path

import pytest
import yaml

from portfolio_engine.attribution.factors import load_factor_panel
from portfolio_engine.data.guard import OVERRIDE_ENV, UNVERIFIED_MARKER, UnverifiedDataError, require_verified
from portfolio_engine.data.loader import load_aligned_returns
from portfolio_engine.data.pipeline import DataValidationError, build

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "default.yaml"
FIX = {"ff5_2x3": "ff5_synthetic.csv", "momentum": "mom_synthetic.csv", "portfolios_25_size_bm": "p25_synthetic.csv"}


def overlapping(text):
    """Give the three synthetic files the same months (2000-01...), so that alignment has something to align."""
    seen = {}

    def renumber(m):
        seen.setdefault(m.group(2), f"2000{len(seen) % 6 + 1:02d}")
        return m.group(1) + seen[m.group(2)]
    out = []
    for line in text.splitlines():
        out.append(re.sub(r"^(\s*)(\d{6})(?=,)", renumber, line))
    return "\n".join(out) + "\n"


@pytest.fixture
def raw(tmp_path):
    """Synthetic 'original' ZIPs, a local manifest and a matching expected manifest."""
    cfg = yaml.safe_load(CONFIG.read_text())["data"]["sources"]
    d = tmp_path / "raw"
    d.mkdir()
    local, expected = {}, {}
    for s in cfg:
        fname = s["url"].rsplit("/", 1)[1]
        with zipfile.ZipFile(d / fname, "w") as z:
            z.writestr(fname.replace(".zip", ".csv"), overlapping((ROOT / "tests" / "fixtures" / FIX[s["name"]]).read_text()))
        sha = hashlib.sha256((d / fname).read_bytes()).hexdigest()
        local[s["name"]] = {"file": fname, "bytes": (d / fname).stat().st_size, "sha256": sha,
                            "registered_on": "2026-01-01", "original_download_date": None}
        expected[s["name"]] = {"sha256": sha}
    (d / "manifest.json").write_text(json.dumps({"schema": 2, "files": local}))
    (tmp_path / "expected.json").write_text(json.dumps({"files": expected}))
    return {"dir": d, "local": local, "expected": expected, "tmp": tmp_path}


def do_build(raw, allow=False, expected=True):
    return build(CONFIG, ROOT, raw_dir=raw["dir"], out_dir=raw["tmp"] / "processed", report_path=raw["tmp"] / "r.md",
                 expected_manifest=raw["tmp"] / "expected.json" if expected else None, allow_unverified=allow)


def set_expected(raw, name, sha):
    raw["expected"][name]["sha256"] = sha
    (raw["tmp"] / "expected.json").write_text(json.dumps({"files": raw["expected"]}))


def flag_local(raw, name):
    raw["local"][name]["matches_expected_sha256"] = False
    (raw["dir"] / "manifest.json").write_text(json.dumps({"schema": 2, "files": raw["local"]}))


def test_matching_files_build_without_marker_and_with_a_passing_expected_check(raw):
    res = do_build(raw)
    names = [c.name for _, c in res.checks if c.passed]
    assert "ZIP SHA-256 equals expected manifest" in names
    assert not (raw["tmp"] / "processed" / UNVERIFIED_MARKER).exists()


def test_hash_mismatch_against_expected_manifest_is_refused(raw):
    set_expected(raw, "momentum", "0" * 64)
    with pytest.raises(DataValidationError, match="does not match the expected manifest"):
        do_build(raw)
    assert not (raw["tmp"] / "processed").exists()                       # nothing was written


def test_file_flagged_by_the_downloader_is_refused_even_if_hashes_agree(raw):
    flag_local(raw, "ff5_2x3")
    with pytest.raises(DataValidationError, match="accepted with --accept-unverified"):
        do_build(raw)


def test_override_builds_adds_a_failing_check_and_writes_the_marker(raw):
    set_expected(raw, "momentum", "0" * 64)
    res = do_build(raw, allow=True)
    failing = [c.name for _, c in res.checks if not c.passed]
    assert any("UNVERIFIED" in n for n in failing) and res.ok is False   # the build cannot report success
    assert "momentum" in (raw["tmp"] / "processed" / UNVERIFIED_MARKER).read_text()
    assert "UNVERIFIED" in (raw["tmp"] / "r.md").read_text()             # visible in the report


def test_a_verified_rebuild_removes_the_marker(raw):
    set_expected(raw, "momentum", "0" * 64)
    do_build(raw, allow=True)
    set_expected(raw, "momentum", raw["local"]["momentum"]["sha256"])
    do_build(raw)
    assert not (raw["tmp"] / "processed" / UNVERIFIED_MARKER).exists()


def test_library_api_without_expected_manifest_is_unchanged(raw):
    set_expected(raw, "momentum", "0" * 64)
    do_build(raw, expected=False)                                        # no expected manifest -> no extra check


def test_loaders_refuse_marked_directories_unless_explicitly_overridden(tmp_path, monkeypatch):
    (tmp_path / UNVERIFIED_MARKER).write_text("x")
    monkeypatch.delenv(OVERRIDE_ENV, raising=False)
    for fn in (load_aligned_returns, load_factor_panel, require_verified):
        with pytest.raises(UnverifiedDataError, match=OVERRIDE_ENV):
            fn(tmp_path)
    monkeypatch.setenv(OVERRIDE_ENV, "1")
    require_verified(tmp_path)                                           # explicit opt-in passes the guard
    with pytest.raises(FileNotFoundError):                               # ...and the loader goes on to read files
        load_aligned_returns(tmp_path)
    monkeypatch.setenv(OVERRIDE_ENV, "true")                             # only the exact value "1" counts
    with pytest.raises(UnverifiedDataError):
        require_verified(tmp_path)


def test_unmarked_directory_passes_the_guard(tmp_path, monkeypatch):
    monkeypatch.delenv(OVERRIDE_ENV, raising=False)
    require_verified(tmp_path)


def test_report_has_no_per_series_extremes_and_no_extreme_values_in_check_details(raw):
    do_build(raw)
    text = (raw["tmp"] / "r.md").read_text()
    section = text[text.index("## 8. Sample statistics"):text.index("## 9.")]
    assert "| column | count | mean | std |" in section and "min" not in section.replace("minimum", "")
    assert "min=" not in text and "max=" not in text
