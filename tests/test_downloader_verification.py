"""Downloader: URL policy, redirects, retries, atomic installation, hash verification and the unverified-data
guard. No network is used: the fetch layer is replaced by scripted fakes, and the ZIPs are invented.

NOT covered here (needs a live connection): real HTTPS/TLS, real redirects, the real Data Library URLs."""
import hashlib
import importlib.util
import json
import re
import socket
import ssl
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("download_data", ROOT / "scripts" / "download_data.py")
dl = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(dl)

BASE = "https://data.example.invalid/lib/"


def zip_bytes(tmp: Path, payload: str) -> bytes:
    p = tmp / "_scratch.zip"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("x.csv", payload)
    return p.read_bytes()


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


@pytest.fixture
def world(tmp_path, monkeypatch):
    """Two fake sources A.zip and B.zip served by a scripted fetch()."""
    served = {BASE + "A.zip": zip_bytes(tmp_path, "synthetic A\n"), BASE + "B.zip": zip_bytes(tmp_path, "synthetic B\n")}
    calls = []

    def fake_fetch(url, **kw):
        calls.append(url)
        body = served[url]
        if isinstance(body, Exception):
            raise body
        return body, 200, "Mon, 01 Jan 2001 00:00:00 GMT"

    monkeypatch.setattr(dl, "fetch", fake_fetch)
    cfg = {"data": {"sources": [{"name": "a", "url": BASE + "A.zip", "description": "synthetic"},
                                {"name": "b", "url": BASE + "B.zip", "description": "synthetic"}]}}
    (tmp_path / "cfg.yaml").write_text(yaml.safe_dump(cfg))
    exp = {"files": {"a": {"sha256": sha(served[BASE + "A.zip"]), "file": "A.zip"},
                     "b": {"sha256": sha(served[BASE + "B.zip"]), "file": "B.zip"}}}
    (tmp_path / "expected.json").write_text(json.dumps(exp))
    return {"served": served, "calls": calls, "tmp": tmp_path, "raw": tmp_path / "raw", "good": dict(served)}


def run(world, *extra):
    argv = ["--config", str(world["tmp"] / "cfg.yaml"), "--raw-dir", str(world["raw"]),
            "--expected", str(world["tmp"] / "expected.json"), *extra]
    try:
        dl.main(argv)
        return 0, ""
    except SystemExit as exc:
        return 1, str(exc.code)


def manifest(world):
    return json.loads((world["raw"] / "manifest.json").read_text())["files"]


def leftovers(world):
    return sorted(p.name for p in world["raw"].glob("*.part"))


# ---------------------------------------------------------------- verification (existing behaviour, kept)

def test_matching_download_is_installed_and_flagged(world):
    rc, msg = run(world)
    assert rc == 0, msg
    m = manifest(world)
    assert m["a"]["sha256"] == sha(world["good"][BASE + "A.zip"]) and m["a"]["matches_expected_sha256"] is True
    assert (world["raw"] / "A.zip").exists() and (world["raw"] / "B.zip").exists() and not leftovers(world)


def test_changed_file_is_refused_and_not_installed(world):
    world["served"][BASE + "A.zip"] = zip_bytes(world["tmp"], "a different vintage\n")
    rc, msg = run(world)
    assert rc == 1 and "INCOMPLETE" in msg
    assert not (world["raw"] / "A.zip").exists() and not leftovers(world)
    assert "a" not in manifest(world) and "b" in manifest(world)          # the good file is kept


def test_refusal_message_explains_vintage(world, capsys):
    world["served"][BASE + "A.zip"] = zip_bytes(world["tmp"], "a different vintage\n")
    run(world)
    err = capsys.readouterr().err
    assert "REFUSED" in err and "vintage" in err and "--accept-unverified" in err


def test_accept_unverified_keeps_file_but_flags_it(world):
    world["served"][BASE + "A.zip"] = zip_bytes(world["tmp"], "a different vintage\n")
    rc, msg = run(world, "--accept-unverified")
    assert rc == 0, msg
    assert (world["raw"] / "A.zip").exists() and manifest(world)["a"]["matches_expected_sha256"] is False


def test_register_mode_verifies_too(world):
    folder = world["tmp"] / "manual"
    folder.mkdir()
    (folder / "A.zip").write_bytes(zip_bytes(world["tmp"], "tampered\n"))
    (folder / "B.zip").write_bytes(world["good"][BASE + "B.zip"])
    rc, msg = run(world, "--register-dir", str(folder))
    assert rc == 1 and not (world["raw"] / "A.zip").exists() and (world["raw"] / "B.zip").exists()
    (folder / "A.zip").write_bytes(world["good"][BASE + "A.zip"])
    rc, msg = run(world, "--register-dir", str(folder))
    assert rc == 0, msg
    assert manifest(world)["a"]["matches_expected_sha256"] is True


def test_unknown_source_name_never_matches(world):
    (world["tmp"] / "expected.json").write_text(json.dumps({"files": {}}))
    rc, msg = run(world)
    assert rc == 1 and not (world["raw"] / "A.zip").exists()


def test_existing_unverified_file_is_never_overwritten(world):
    world["raw"].mkdir()
    (world["raw"] / "A.zip").write_bytes(b"precious")
    rc, msg = run(world)
    assert rc == 1 and (world["raw"] / "A.zip").read_bytes() == b"precious"
    assert BASE + "A.zip" not in world["calls"]                            # not even downloaded


def test_committed_expected_manifest_is_consistent_with_config_and_holds_no_data():
    cfg = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text())["data"]["sources"]
    exp = json.loads((ROOT / "data" / "expected_manifest.json").read_text())
    assert exp["crsp_vintage"] == "202609"
    assert sorted(exp["files"]) == sorted(s["name"] for s in cfg)
    for s in cfg:
        e = exp["files"][s["name"]]
        assert e["url"] == s["url"] and re.fullmatch(r"[0-9a-f]{64}", e["sha256"])
        assert e["file"] == s["url"].rsplit("/", 1)[1]
        assert s["url"].startswith("https://")                             # configured URLs are HTTPS
    assert len((ROOT / "data" / "expected_manifest.json").read_text()) < 5000   # hashes and URLs only


# ------------------------------------------------------------------------------------------ URL policy

@pytest.mark.parametrize("bad", ["http://data.example.invalid/A.zip", "ftp://data.example.invalid/A.zip",
                                 "file:///etc/passwd", "https:///A.zip", "https://user:pw@data.example.invalid/A.zip",
                                 "//data.example.invalid/A.zip", "A.zip"])
def test_validate_url_rejects_non_https_or_malformed(bad):
    with pytest.raises(dl.DownloadError):
        dl.validate_url(bad)


def test_validate_url_accepts_https_and_lowercases_host():
    assert dl.validate_url("https://Data.Example.INVALID/x/A.zip") == "data.example.invalid"


def test_main_refuses_non_https_config_before_any_network_or_file_change(world):
    cfg = yaml.safe_load((world["tmp"] / "cfg.yaml").read_text())
    cfg["data"]["sources"][1]["url"] = "http://data.example.invalid/lib/B.zip"
    (world["tmp"] / "cfg.yaml").write_text(yaml.safe_dump(cfg))
    rc, msg = run(world)
    assert rc == 1 and "non-HTTPS" in msg
    assert world["calls"] == [] and not world["raw"].exists()


@pytest.mark.parametrize("name", ["..", ".", "A.txt", "", "A.zip/"])
def test_unsafe_filenames_are_rejected(name):
    with pytest.raises(dl.DownloadError):
        dl.filename_from_url(BASE + name)


def test_file_name_is_always_the_last_url_segment_so_it_cannot_escape_the_raw_directory():
    assert dl.filename_from_url(BASE + "../../A.zip") == "A.zip"


# ------------------------------------------------------------------------------------------ redirects

def _redirect(handler, newurl):
    req = urllib.request.Request(BASE + "A.zip")
    return handler.redirect_request(req, None, 302, "Found", {}, newurl)


def test_redirect_to_same_host_https_is_followed():
    h = dl.SameHostRedirectHandler("data.example.invalid")
    new = _redirect(h, "https://DATA.example.invalid/other/A.zip")
    assert new is not None and new.full_url == "https://DATA.example.invalid/other/A.zip"


@pytest.mark.parametrize("target", ["https://evil.example.invalid/A.zip", "https://data.example.invalid.evil.test/A.zip",
                                    "https://sub.data.example.invalid/A.zip"])
def test_redirect_to_another_host_is_refused(target):
    with pytest.raises(dl.DownloadError, match="different host"):
        _redirect(dl.SameHostRedirectHandler("data.example.invalid"), target)


@pytest.mark.parametrize("target", ["http://data.example.invalid/A.zip", "ftp://data.example.invalid/A.zip",
                                    "file:///etc/passwd"])
def test_redirect_downgrade_or_other_scheme_is_refused(target):
    with pytest.raises(dl.DownloadError, match="non-HTTPS"):
        _redirect(dl.SameHostRedirectHandler("data.example.invalid"), target)


# ------------------------------------------------------------------------------------- fetch behaviour

class FakeResp:
    def __init__(self, body=b"zip", status=200, url=BASE + "A.zip", headers=None):
        self._body, self.status, self._url = body, status, url
        self.headers = headers or {"Last-Modified": "x"}
        self._pos = 0

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def geturl(self):
        return self._url

    def read(self, n):
        chunk = self._body[self._pos:self._pos + n]
        self._pos += len(chunk)
        return chunk


def script(monkeypatch, outcomes):
    """open_url yields the scripted outcomes in order (exceptions are raised)."""
    it = iter(outcomes)
    seen = []

    def fake_open(url, timeout):
        seen.append(timeout)
        o = next(it)
        if isinstance(o, BaseException):
            raise o
        return o

    monkeypatch.setattr(dl, "open_url", fake_open)
    return seen


def test_fetch_returns_body_status_and_header(monkeypatch):
    script(monkeypatch, [FakeResp(b"abc")])
    assert dl.fetch(BASE + "A.zip", sleep=lambda s: None) == (b"abc", 200, "x")


def test_fetch_retries_transient_failures_with_backoff(monkeypatch):
    slept = []
    script(monkeypatch, [urllib.error.URLError("dns"), socket.timeout("slow"), FakeResp(b"ok")])
    assert dl.fetch(BASE + "A.zip", retries=3, sleep=slept.append)[0] == b"ok"
    assert slept == [dl.BACKOFF_SECONDS, dl.BACKOFF_SECONDS * 2]


def test_fetch_retries_5xx_then_gives_up_with_clear_message(monkeypatch):
    slept = []
    err = urllib.error.HTTPError(BASE + "A.zip", 503, "Service Unavailable", {}, None)
    script(monkeypatch, [err, err, err])
    with pytest.raises(dl.DownloadError, match=r"failed after 3 attempt\(s\)"):
        dl.fetch(BASE + "A.zip", retries=3, sleep=slept.append)
    assert len(slept) == 2


def test_fetch_does_not_retry_client_errors(monkeypatch):
    seen = script(monkeypatch, [urllib.error.HTTPError(BASE + "A.zip", 404, "Not Found", {}, None), FakeResp()])
    with pytest.raises(dl.DownloadError, match="HTTP 404"):
        dl.fetch(BASE + "A.zip", retries=3, sleep=lambda s: None)
    assert len(seen) == 1


def test_fetch_does_not_retry_tls_certificate_errors(monkeypatch):
    seen = script(monkeypatch, [urllib.error.URLError(ssl.SSLCertVerificationError("bad cert")), FakeResp()])
    with pytest.raises(dl.DownloadError, match="TLS"):
        dl.fetch(BASE + "A.zip", retries=3, sleep=lambda s: None)
    assert len(seen) == 1


def test_fetch_passes_the_timeout_to_every_attempt(monkeypatch):
    seen = script(monkeypatch, [ConnectionResetError("reset"), FakeResp()])
    dl.fetch(BASE + "A.zip", timeout=7.5, retries=2, sleep=lambda s: None)
    assert seen == [7.5, 7.5]


def test_fetch_rejects_non_200_status(monkeypatch):
    script(monkeypatch, [FakeResp(status=204)])
    with pytest.raises(dl.DownloadError, match="status 204"):
        dl.fetch(BASE + "A.zip", sleep=lambda s: None)


def test_fetch_rejects_response_from_another_host(monkeypatch):
    script(monkeypatch, [FakeResp(url="https://evil.example.invalid/A.zip")])
    with pytest.raises(dl.DownloadError, match="different host"):
        dl.fetch(BASE + "A.zip", sleep=lambda s: None)


def test_fetch_enforces_size_limit_declared_and_streamed(monkeypatch):
    script(monkeypatch, [FakeResp(b"x" * 10, headers={"Content-Length": "999999"})])
    with pytest.raises(dl.DownloadError, match="limit"):
        dl.fetch(BASE + "A.zip", max_bytes=100, sleep=lambda s: None)
    script(monkeypatch, [FakeResp(b"x" * 1000, headers={})])
    with pytest.raises(dl.DownloadError, match="exceeds"):
        dl.fetch(BASE + "A.zip", max_bytes=100, sleep=lambda s: None)


def test_fetch_rejects_http_url_without_calling_the_network(monkeypatch):
    seen = script(monkeypatch, [FakeResp()])
    with pytest.raises(dl.DownloadError, match="non-HTTPS"):
        dl.fetch("http://data.example.invalid/A.zip")
    assert seen == []


def test_a_failing_source_is_reported_and_does_not_disturb_the_others(world):
    world["served"][BASE + "B.zip"] = dl.DownloadError("HTTP 404 Not Found for B")
    rc, msg = run(world)
    assert rc == 1 and "INCOMPLETE" in msg and "'b'" in msg
    assert (world["raw"] / "A.zip").exists() and not (world["raw"] / "B.zip").exists() and not leftovers(world)
    assert set(manifest(world)) == {"a"}


# ------------------------------------------------------------------------------- registration behaviour

def test_registration_with_missing_files_registers_nothing_and_lists_all_missing(world):
    folder = world["tmp"] / "manual"
    folder.mkdir()
    (folder / "B.zip").write_bytes(world["good"][BASE + "B.zip"])         # A.zip missing
    rc, msg = run(world, "--register-dir", str(folder))
    assert rc == 1 and "A.zip" in msg and "nothing was registered" in msg
    assert not world["raw"].exists()                                      # B was NOT registered either
    rc, msg = run(world, "--register-dir", str(world["tmp"] / "empty"))
    assert rc == 1 and "A.zip" in msg and "B.zip" in msg                  # every missing file is listed


def test_registering_from_the_raw_directory_itself_verifies_in_place_and_keeps_files(world):
    world["raw"].mkdir()
    for n in ("A", "B"):
        (world["raw"] / f"{n}.zip").write_bytes(world["good"][BASE + f"{n}.zip"])
    rc, msg = run(world, "--register-dir", str(world["raw"]))
    assert rc == 0, msg
    assert manifest(world)["a"]["matches_expected_sha256"] is True and (world["raw"] / "A.zip").exists()
    assert not leftovers(world)


def test_in_place_registration_of_a_changed_file_is_refused_and_the_file_is_untouched(world):
    world["raw"].mkdir()
    changed = zip_bytes(world["tmp"], "changed\n")
    (world["raw"] / "A.zip").write_bytes(changed)
    (world["raw"] / "B.zip").write_bytes(world["good"][BASE + "B.zip"])
    rc, msg = run(world, "--register-dir", str(world["raw"]))
    assert rc == 1
    assert (world["raw"] / "A.zip").read_bytes() == changed               # the user's file is never deleted
    assert "a" not in manifest(world) and "b" in manifest(world)


# ---------------------------------------------------------------- corrupt unverified ZIPs leave nothing

@pytest.mark.parametrize("junk", [b"<html>not a zip</html>", b"PK\x03\x04truncated", b""])
def test_corrupt_zip_with_accept_unverified_is_not_installed_in_register_mode(world, junk):
    folder = world["tmp"] / "manual"
    folder.mkdir()
    (folder / "A.zip").write_bytes(junk)
    (folder / "B.zip").write_bytes(world["good"][BASE + "B.zip"])
    rc, msg = run(world, "--register-dir", str(folder), "--accept-unverified")
    assert rc == 1
    assert not (world["raw"] / "A.zip").exists() and not leftovers(world) and "a" not in manifest(world)


@pytest.mark.parametrize("junk", [b"<html>error page</html>", b"PK\x03\x04truncated"])
def test_corrupt_zip_with_accept_unverified_is_not_installed_in_download_mode(world, junk):
    world["served"][BASE + "A.zip"] = junk
    rc, msg = run(world, "--accept-unverified")
    assert rc == 1
    assert not (world["raw"] / "A.zip").exists() and not leftovers(world) and "a" not in manifest(world)


def test_corrupt_in_place_file_is_reported_but_never_deleted(world):
    world["raw"].mkdir()
    (world["raw"] / "A.zip").write_bytes(b"not a zip")
    (world["raw"] / "B.zip").write_bytes(world["good"][BASE + "B.zip"])
    rc, msg = run(world, "--register-dir", str(world["raw"]), "--accept-unverified")
    assert rc == 1 and (world["raw"] / "A.zip").read_bytes() == b"not a zip"


def test_failure_while_recording_removes_the_installed_file(world, monkeypatch):
    def boom(*a, **k):
        raise OSError("disk full")
    monkeypatch.setattr(dl, "record", boom)
    rc, msg = run(world)
    assert rc == 1 and not list(world["raw"].glob("*.zip")) and not leftovers(world)
