"""Manifest terminology and documentation-consistency tests."""
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "raw" / "manifest.json"


def load_downloader():
    spec = importlib.util.spec_from_file_location("download_data", ROOT / "scripts" / "download_data.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_migration_renames_registration_date_and_is_idempotent():
    dl = load_downloader()
    old = {"files": {"x": {"acquisition": "manual_registration", "downloaded_on": "2026-11-22"},
                     "y": {"acquisition": "download", "downloaded_on": "2026-11-22T10:00:00+00:00"}}}
    new = dl.migrate_manifest(old)
    assert "downloaded_on" not in new["files"]["x"]
    assert new["files"]["x"]["registered_on"] == "2026-11-22" and new["files"]["x"]["original_download_date"] is None
    assert new["files"]["y"]["registered_on"] == "2026-11-22" and new["files"]["y"]["downloaded_on"].startswith("2026-11-22T")
    import copy
    assert dl.migrate_manifest(copy.deepcopy(new)) == new
    assert new["schema"] == 2


@pytest.mark.skipif(not MANIFEST.exists(), reason="manifest not present")
def test_manifest_does_not_claim_an_unknown_download_date():
    m = json.loads(MANIFEST.read_text())
    assert m["schema"] == 2
    for name, e in m["files"].items():
        if e["acquisition"] == "manual_registration":
            assert "downloaded_on" not in e and e["original_download_date"] is None, name
        assert e["registered_on"], name


@pytest.mark.skipif(not MANIFEST.exists(), reason="manifest not present")
def test_documentation_records_actual_hashes_and_vintage():
    docs = (ROOT / "docs" / "data.md").read_text()
    for name, e in json.loads(MANIFEST.read_text())["files"].items():
        if e.get("matches_expected_sha256") is False:
            continue                                  # a file accepted with --accept-unverified is not the documented vintage
        assert e["sha256"] in docs, f"{name} hash missing from docs/data.md"
    assert "202609" in docs
