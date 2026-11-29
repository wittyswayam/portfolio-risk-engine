#!/usr/bin/env python3
"""Acquire the Kenneth French ZIP files and record provenance.

Original ZIP files are preserved byte for byte in data/raw/ and are never
overwritten. For every file the script records the source URL, the SHA-256
hash, the size and the ZIP member list in data/raw/manifest.json (schema 2).

Date fields (schema 2):
  downloaded_on          UTC timestamp of an actual download made by this script.
                         Only present for acquisition == "download".
  registered_on          date the file was supplied to / registered in this project.
  original_download_date date the file was originally downloaded from the Data Library,
                         only when the person supplying it states it; otherwise null
                         (unknown). It is never inferred from registered_on.

Two modes:
  python scripts/download_data.py
      Download each ZIP listed in configs/default.yaml.
  python scripts/download_data.py --register-dir DIR [--registered-on YYYY-MM-DD]
                                  [--original-download-date YYYY-MM-DD]
      Register ZIPs that were obtained elsewhere (for example downloaded in a
      browser and uploaded). The file names must equal the official ones.

Network policy: configured URLs must be HTTPS. Redirects are followed only to HTTPS URLs on the SAME host as the
configured URL; anything else is refused. Transient failures (timeouts, connection errors, HTTP 408/429/5xx) are
retried with backoff; other HTTP errors, TLS certificate failures and oversized responses are not. Options:
--timeout, --retries, --max-bytes.

Verification: every file is checked against the SHA-256 in data/expected_manifest.json (committed; it
contains URLs and hashes only, no data). A file whose hash differs is REFUSED and not installed, because the
Data Library is updated periodically and the frozen results were produced from CRSP vintage 202609. Use
--accept-unverified to keep such a file anyway; it is then recorded with matches_expected_sha256 = false and
the numerical results will not match the published ones. Such files cannot silently enter the research
pipeline: scripts/build_dataset.py refuses them unless --allow-unverified-data is given, and the loaders then
refuse the processed data unless PORTFOLIO_ENGINE_ALLOW_UNVERIFIED=1 is set.

Installation is atomic: a file is staged as NAME.part, checked (valid ZIP, SHA-256) and only then moved into
place. A failed check leaves nothing behind. In --register-dir mode all expected files must be present, otherwise
nothing is registered and every missing file is listed. If --register-dir is data/raw itself, files are verified
and recorded in place and are never deleted.

The data files themselves are not part of this repository and may not be redistributed by it; see README.md.

Nothing here interprets the content of the files; parsing lives in
src/portfolio_engine/data/.
"""
import argparse
import hashlib
import json
import os
import shutil
import socket
import ssl
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_SCHEMA = 2
MANUAL_NOTE = ("registered_on is the date the file was supplied to this project. "
               "The original download date is unknown unless original_download_date is set.")
DEFAULT_TIMEOUT = 30            # seconds per request
DEFAULT_RETRIES = 3             # attempts for transient failures
BACKOFF_SECONDS = 2.0           # 2, 4, 8, ... seconds between attempts
DEFAULT_MAX_BYTES = 50_000_000  # the real files are about 0.5 MB each
USER_AGENT = "portfolio-risk-engine/0.1"


class DownloadError(RuntimeError):
    """A failure that was understood and reported; nothing was installed."""


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def zip_members(path: Path) -> list:
    with zipfile.ZipFile(path) as z:
        bad = z.testzip()
        if bad is not None:
            raise RuntimeError(f"corrupt member {bad!r} in {path}")
        return [{"name": i.filename, "bytes": i.file_size} for i in z.infolist()]


def migrate_manifest(manifest: dict) -> dict:
    """Bring a schema-1 manifest to schema 2 (idempotent).

    Schema 1 stored the registration date of manually supplied files under
    'downloaded_on', which overstated what was known. It is renamed to
    'registered_on' and the original download date is set to null (unknown).
    """
    for entry in manifest.get("files", {}).values():
        if entry.get("acquisition") == "manual_registration" and "downloaded_on" in entry:
            entry["registered_on"] = entry.pop("downloaded_on")
            entry["original_download_date"] = None
            entry["note"] = MANUAL_NOTE
        elif entry.get("acquisition") == "download" and "registered_on" not in entry:
            entry["registered_on"] = entry["downloaded_on"][:10]
    manifest["schema"] = MANIFEST_SCHEMA
    return manifest


def load_manifest(path: Path) -> dict:
    if path.exists():
        return migrate_manifest(json.loads(path.read_text()))
    return {"schema": MANIFEST_SCHEMA, "files": {}}


def save_manifest(path: Path, manifest: dict) -> None:
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


def load_expected(path: Path) -> dict:
    """Expected {name: {sha256, bytes, ...}} from the committed hash-only manifest."""
    return json.loads(path.read_text())["files"]


def verify_against_expected(name: str, path: Path, expected: dict) -> tuple:
    """Return (matches, message). Unknown names never match."""
    entry = expected.get(name)
    if entry is None:
        return False, f"{name}: no expected hash is recorded"
    actual = sha256_of(path)
    if actual == entry["sha256"]:
        return True, "SHA-256 matches the expected manifest"
    return False, (f"{name}: SHA-256 {actual} != expected {entry['sha256']}. The Data Library has probably been "
                   "updated since CRSP vintage 202609, the vintage used for the published results.")


# ----------------------------------------------------------------------------------------------- network

def validate_url(url: str) -> str:
    """Require an https URL with a host and no embedded credentials. Returns the lower-case host."""
    parts = urllib.parse.urlparse(url)
    if parts.scheme != "https":
        raise DownloadError(f"refusing non-HTTPS URL {url!r}: only https:// URLs are allowed")
    if not parts.hostname:
        raise DownloadError(f"URL {url!r} has no host")
    if parts.username or parts.password:
        raise DownloadError(f"URL {url!r} contains credentials")
    return parts.hostname.lower()


class SameHostRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Follow redirects only to https URLs on the original host."""

    def __init__(self, allowed_host: str):
        self.allowed_host = allowed_host.lower()

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        host = validate_url(newurl)
        if host != self.allowed_host:
            raise DownloadError(f"refusing redirect to a different host: {host!r} (expected {self.allowed_host!r})")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def open_url(url: str, timeout: float):
    host = validate_url(url)
    opener = urllib.request.build_opener(SameHostRedirectHandler(host))
    return opener.open(urllib.request.Request(url, headers={"User-Agent": USER_AGENT}), timeout=timeout)


def fetch(url: str, *, timeout: float = DEFAULT_TIMEOUT, retries: int = DEFAULT_RETRIES,
          max_bytes: int = DEFAULT_MAX_BYTES, sleep=time.sleep):
    """Return (body, http_status, last_modified_header). Retries only transient failures."""
    host = validate_url(url)
    last = None
    for attempt in range(1, retries + 1):
        try:
            with open_url(url, timeout) as resp:
                status = getattr(resp, "status", None)
                if status != 200:
                    raise DownloadError(f"unexpected HTTP status {status}")
                if validate_url(resp.geturl()) != host:
                    raise DownloadError(f"response came from a different host than {host!r}")
                declared = resp.headers.get("Content-Length")
                if declared is not None and declared.isdigit() and int(declared) > max_bytes:
                    raise DownloadError(f"response declares {declared} bytes, more than the limit {max_bytes}")
                chunks, total = [], 0
                while True:
                    chunk = resp.read(1 << 16)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > max_bytes:
                        raise DownloadError(f"response exceeds the limit of {max_bytes} bytes")
                    chunks.append(chunk)
                return b"".join(chunks), status, resp.headers.get("Last-Modified")
        except DownloadError:
            raise
        except urllib.error.HTTPError as exc:
            if exc.code in (408, 429) or exc.code >= 500:
                last = exc
            else:
                raise DownloadError(f"HTTP {exc.code} {exc.reason} for {url}") from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, ssl.SSLError):
                raise DownloadError(f"TLS error for {url}: {exc.reason}") from exc
            last = exc
        except (socket.timeout, TimeoutError, ConnectionError) as exc:
            last = exc
        if attempt < retries:
            sleep(BACKOFF_SECONDS * 2 ** (attempt - 1))
    raise DownloadError(f"{url}: failed after {retries} attempt(s): {last}")


# ------------------------------------------------------------------------------------------ installation

def filename_from_url(url: str) -> str:
    name = urllib.parse.urlparse(url).path.rsplit("/", 1)[-1]
    if not name or Path(name).name != name or not name.lower().endswith(".zip"):
        raise DownloadError(f"cannot derive a safe .zip file name from {url!r}")
    return name


def guard_existing(dest: Path, name: str, manifest: dict) -> bool:
    """Return True if dest exists and matches the manifest (nothing to do).
    Raise if it exists but cannot be verified: never overwrite."""
    if not dest.exists():
        return False
    entry = manifest["files"].get(name)
    if entry and entry["sha256"] == sha256_of(dest):
        print(f"[skip] {dest.name}: present, hash matches manifest")
        return True
    raise DownloadError(f"{dest} exists but is not verified by the manifest. "
                        "Refusing to overwrite an original file; move it away first.")


def record(source, dest, manifest, fields: dict, members: list) -> None:
    entry = {
        "file": dest.name,
        "url": source["url"],
        "description": source["description"],
        "bytes": dest.stat().st_size,
        "sha256": sha256_of(dest),
        "zip_members": members,
        **fields,
    }
    manifest["files"][source["name"]] = entry
    print(f"[ok]   {dest.name}  sha256={entry['sha256']}  registered_on={entry['registered_on']}")


def check_staged(source: dict, staged: Path, expected: dict, accept_unverified: bool):
    """Validate a staged file: readable ZIP, then SHA-256. Returns (matches_expected, members)."""
    try:
        members = zip_members(staged)
    except (zipfile.BadZipFile, RuntimeError, OSError) as exc:
        raise DownloadError(f"{source['name']}: not a valid ZIP file ({exc}); nothing was installed") from exc
    ok, msg = verify_against_expected(source["name"], staged, expected)
    if not ok and not accept_unverified:
        raise DownloadError(f"REFUSED, file not installed. {msg} (re-run with --accept-unverified to keep it)")
    return ok, members


def install(source: dict, staged: Path, dest: Path, manifest: dict, expected: dict,
            accept_unverified: bool, fields: dict) -> None:
    """Atomic install: validate the staged copy, move it into place, record it. A failure at any point leaves
    neither the staged copy nor a half-registered file behind."""
    try:
        ok, members = check_staged(source, staged, expected, accept_unverified)
        os.replace(staged, dest)
    except BaseException:
        staged.unlink(missing_ok=True)
        raise
    try:
        record(source, dest, manifest, {"matches_expected_sha256": ok, **fields}, members)
    except BaseException:
        dest.unlink(missing_ok=True)
        raise


def download(source: dict, raw_dir: Path, manifest: dict, registered_on: str, expected: dict,
             accept_unverified: bool = False, *, timeout: float = DEFAULT_TIMEOUT, retries: int = DEFAULT_RETRIES,
             max_bytes: int = DEFAULT_MAX_BYTES) -> None:
    validate_url(source["url"])
    dest = raw_dir / filename_from_url(source["url"])
    if guard_existing(dest, source["name"], manifest):
        return
    body, status, last_modified = fetch(source["url"], timeout=timeout, retries=retries, max_bytes=max_bytes)
    staged = dest.with_name(dest.name + ".part")
    staged.write_bytes(body)
    install(source, staged, dest, manifest, expected, accept_unverified, {
        "acquisition": "download",
        "downloaded_on": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "registered_on": registered_on,
        "http_status": status,
        "last_modified_header": last_modified,
    })


def register(source: dict, src_dir: Path, raw_dir: Path, manifest: dict, registered_on: str,
             original_download_date, expected: dict, accept_unverified: bool = False) -> None:
    fname = filename_from_url(source["url"])
    src, dest = src_dir / fname, raw_dir / fname
    fields = {
        "acquisition": "manual_registration",
        "registered_on": registered_on,
        "original_download_date": original_download_date,
        "http_status": None,
        "last_modified_header": None,
        "note": MANUAL_NOTE,
    }
    if dest.exists() and src.resolve() == dest.resolve():
        # The file already sits in the raw directory: verify and record it in place. It is never deleted.
        entry = manifest["files"].get(source["name"])
        if entry and entry["sha256"] == sha256_of(dest):
            print(f"[skip] {dest.name}: present, hash matches manifest")
            return
        ok, members = check_staged(source, dest, expected, accept_unverified)
        record(source, dest, manifest, {"matches_expected_sha256": ok, **fields}, members)
        return
    if guard_existing(dest, source["name"], manifest):
        return
    staged = dest.with_name(dest.name + ".part")
    shutil.copyfile(src, staged)
    install(source, staged, dest, manifest, expected, accept_unverified, fields)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "default.yaml")
    ap.add_argument("--raw-dir", type=Path, default=ROOT / "data" / "raw")
    ap.add_argument("--expected", type=Path, default=ROOT / "data" / "expected_manifest.json",
                    help="hash-only manifest the files are verified against")
    ap.add_argument("--accept-unverified", action="store_true",
                    help="keep files whose SHA-256 differs from the expected manifest (results will differ; "
                         "build_dataset.py will then refuse them unless --allow-unverified-data is given)")
    ap.add_argument("--register-dir", type=Path, help="register ZIPs obtained elsewhere from this folder")
    ap.add_argument("--registered-on", default=datetime.now(timezone.utc).strftime("%Y-%m-%d"),
                    help="date the files are registered (default: today, UTC)")
    ap.add_argument("--original-download-date", default=None,
                    help="original download date, only if actually known")
    ap.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT, help="seconds per request")
    ap.add_argument("--retries", type=int, default=DEFAULT_RETRIES, help="attempts for transient failures")
    ap.add_argument("--max-bytes", type=int, default=DEFAULT_MAX_BYTES, help="refuse larger responses")
    args = ap.parse_args(argv)

    cfg = yaml.safe_load(args.config.read_text())
    sources = cfg["data"]["sources"]
    try:
        for source in sources:                       # fail fast, before touching anything
            validate_url(source["url"])
            filename_from_url(source["url"])
    except DownloadError as exc:
        sys.exit(f"ERROR: {exc}")
    if args.register_dir:
        missing = [str(args.register_dir / filename_from_url(s["url"])) for s in sources
                   if not (args.register_dir / filename_from_url(s["url"])).exists()]
        if missing:
            sys.exit("ERROR: nothing was registered because these expected files are missing:\n  "
                     + "\n  ".join(missing) + "\nThe file names must equal the official ones.")
    args.raw_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.raw_dir / "manifest.json"
    manifest = load_manifest(manifest_path)
    expected = load_expected(args.expected)

    for source in sources:
        try:
            if args.register_dir:
                register(source, args.register_dir, args.raw_dir, manifest,
                         args.registered_on, args.original_download_date, expected, args.accept_unverified)
            else:
                download(source, args.raw_dir, manifest, args.registered_on, expected, args.accept_unverified,
                         timeout=args.timeout, retries=args.retries, max_bytes=args.max_bytes)
        except (DownloadError, OSError, RuntimeError, zipfile.BadZipFile) as exc:   # report each, keep what succeeded
            print(f"[FAIL] {source['name']}: {exc}", file=sys.stderr)
        if manifest["files"] or manifest_path.exists():
            save_manifest(manifest_path, manifest)
    missing = [s["name"] for s in sources if s["name"] not in manifest["files"]]
    if missing:
        sys.exit(f"INCOMPLETE: no verified file for {missing}")


if __name__ == "__main__":
    main()
