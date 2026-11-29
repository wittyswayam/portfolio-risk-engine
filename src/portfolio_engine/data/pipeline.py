"""Ingestion pipeline: verified original ZIPs -> processed decimal-return CSVs + validation report.

Everything is regenerated from the original ZIP files in data/raw/. Deterministic: no timestamps,
fixed float format and line endings, so two runs produce byte-identical outputs.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from . import french, validate
from .guard import UNVERIFIED_MARKER
from .validate import Check

FLOAT_FORMAT = "%.10g"   # lossless for 4-decimal percentages divided by 100


class DataValidationError(RuntimeError):
    """Raised for problems that make the raw inputs untrustworthy (hash mismatch, missing file)."""


@dataclass
class BuildResult:
    ok: bool
    checks: list[tuple[str, Check]]
    outputs: dict[str, Path]
    report_path: Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, float_format=FLOAT_FORMAT, index_label="date", date_format="%Y-%m-%d", lineterminator="\n")


def _read_back(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, index_col="date", parse_dates=True)
    df.index = pd.DatetimeIndex(df.index, name="date")
    return df


def _md_table(headers: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def _ym(ts) -> str:
    return pd.Timestamp(ts).strftime("%Y-%m")


def build(config_path: Path, root: Path, raw_dir: Path | None = None, out_dir: Path | None = None,
          report_path: Path | None = None, expected_manifest: Path | None = None,
          allow_unverified: bool = False) -> BuildResult:
    """Build processed datasets. If `expected_manifest` is given, each original ZIP must also match the hash
    recorded there (and must not be flagged as unverified by the downloader); otherwise the build is refused,
    unless `allow_unverified` is set, in which case a FAILING check is added to the report and a marker file
    that blocks the loaders is written next to the processed CSVs."""
    cfg = yaml.safe_load(Path(config_path).read_text())["data"]
    raw_dir = Path(raw_dir or root / cfg["raw_dir"])
    out_dir = Path(out_dir or root / cfg["processed_dir"])
    report_path = Path(report_path or root / cfg["report_path"])

    manifest_path = raw_dir / "manifest.json"
    if not manifest_path.exists():
        raise DataValidationError(f"{manifest_path} not found; register the original ZIPs first")
    manifest = json.loads(manifest_path.read_text())["files"]
    expected = json.loads(Path(expected_manifest).read_text())["files"] if expected_manifest else None
    unverified: list[str] = []

    checks: list[tuple[str, Check]] = []
    texts: dict[str, str] = {}
    members: dict[str, str] = {}
    source_rows: list[list[str]] = []
    vintages: dict[str, str] = {}

    # 1. verify original ZIPs against the manifest (fatal on mismatch) and read them
    for src in cfg["sources"]:
        name = src["name"]
        entry = manifest.get(name)
        if entry is None:
            raise DataValidationError(f"{name}: no entry in manifest")
        zip_path = raw_dir / entry["file"]
        if not zip_path.exists():
            raise DataValidationError(f"{zip_path} is missing")
        actual = sha256_file(zip_path)
        if actual != entry["sha256"]:
            raise DataValidationError(f"{zip_path.name}: SHA-256 {actual} != manifest {entry['sha256']}")
        checks.append((name, Check("ZIP SHA-256 equals manifest", True, actual)))
        if expected is not None:
            flagged = entry.get("matches_expected_sha256") is False
            exp_sha = (expected.get(name) or {}).get("sha256")
            if flagged or exp_sha != actual:
                msg = (f"{zip_path.name}: SHA-256 {actual} does not match the expected manifest "
                       f"(expected {exp_sha}); the files were accepted with --accept-unverified or the Data Library "
                       "has changed since CRSP vintage 202609")
                if not allow_unverified:
                    raise DataValidationError(msg + ". Refusing to build; pass --allow-unverified-data to override.")
                unverified.append(name)
                checks.append((name, Check("ZIP SHA-256 equals EXPECTED manifest (UNVERIFIED, override in use)", False, msg)))
            else:
                checks.append((name, Check("ZIP SHA-256 equals expected manifest", True, actual)))
        texts[name], members[name] = french.read_zip_text(zip_path)
        checks.append((name, Check("ZIP integrity and single readable UTF-8 member", True, members[name])))
        vintages[name] = french.extract_vintage(texts[name])
        source_rows.append([name, entry["file"], f"{entry['bytes']:,}", f"`{entry['sha256']}`",
                            entry["registered_on"], str(entry.get("original_download_date") or "unknown")])
    same_vintage = len(set(vintages.values())) == 1
    checks.append(("all", Check("same CRSP vintage in all files", same_vintage,
                                ", ".join(f"{k}={v}" for k, v in vintages.items()))))

    # 2. parse the monthly tables (explicit selection), replace missing codes, convert to decimal
    parsed: dict[str, french.ParsedSeries] = {}
    full: dict[str, pd.DataFrame] = {}
    for src in cfg["sources"]:
        name = src["name"]
        parsed[name] = french.parse_monthly(texts[name], title=src["title"])
        full[name] = french.to_decimal(parsed[name].percent)
        for code, n in parsed[name].missing_counts.items():
            checks.append((name, Check(f"missing-value code {code} occurrences (replaced by NaN)", True, f"{n}")))
        checks += [(name, c) for c in validate.validate_table(full[name], src["expected_columns"])]

    # 3. aligned datasets
    aligned, excluded = validate.align(full)
    checks += [("alignment", c) for c in validate.validate_alignment(aligned, excluded, cfg["expected_aligned"])]

    # 4. write outputs, read them back and compare with the raw percent values
    outputs: dict[str, Path] = {}
    for name in full:
        for kind, frame in (("full", full[name]), ("aligned", aligned[name])):
            path = out_dir / f"{name}_{kind}.csv"
            _write_csv(frame, path)
            outputs[f"{name}_{kind}"] = path
            back = _read_back(path)
            raw_pct = parsed[name].percent.loc[frame.index]
            same_idx = back.index.equals(frame.index) and list(back.columns) == list(frame.columns)
            same_val = bool(np.allclose(back.to_numpy() * 100.0, raw_pct.to_numpy(), rtol=0, atol=1e-9, equal_nan=True))
            checks.append((name, Check(f"{kind} CSV read back: index/columns identical, values x100 equal raw percent",
                                       same_idx and same_val, f"{len(back)} rows x {back.shape[1]} columns")))

    marker = out_dir / UNVERIFIED_MARKER
    if unverified:
        marker.write_text("Built from ZIP files that do not match data/expected_manifest.json: "
                          + ", ".join(unverified) + "\nLoaders refuse this directory unless "
                          "PORTFOLIO_ENGINE_ALLOW_UNVERIFIED=1 is set.\n")
    elif marker.exists():
        marker.unlink()

    ok = all(c.passed for _, c in checks)
    report = _report(cfg, manifest, members, vintages, source_rows, parsed, full, aligned, excluded, outputs, checks, texts)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report)
    return BuildResult(ok=ok, checks=checks, outputs=outputs, report_path=report_path)


def _report(cfg, manifest, members, vintages, source_rows, parsed, full, aligned, excluded, outputs, checks, texts) -> str:
    L: list[str] = []
    passed = sum(c.passed for _, c in checks)
    L += ["# Data validation report", "",
          f"Result: **{'PASS' if passed == len(checks) else 'FAIL'}** ({passed}/{len(checks)} checks passed).",
          "Generated by `scripts/build_dataset.py` from the original ZIP files; contains no timestamps so that "
          "re-running reproduces it byte for byte.", ""]

    L += ["## 1. Sources", "",
          _md_table(["dataset", "file", "bytes", "SHA-256", "registered_on", "original download date"], source_rows), "",
          "`registered_on` is the date the files were supplied to this project; the original download date was not "
          "provided and is not inferred.", ""]

    L += ["## 2. Data vintage", "",
          _md_table(["dataset", "CRSP database vintage stated in file"], [[k, v] for k, v in vintages.items()]), ""]

    L += ["## 3. Tables found in each file and which were parsed", ""]
    for src in cfg["sources"]:
        name = src["name"]
        rows = []
        for t in french.find_tables(texts[name]):
            used = "**parsed**" if (t.start_line == parsed[name].table.start_line) else "not used"
            rows.append([used, t.frequency, f"{t.start_line}-{t.end_line}", str(t.n_rows), str(len(t.columns)),
                         (t.normalized_titles[-1] if t.title_lines else "(untitled)")[:70]])
        L += [f"**{name}** (`{members[name]}`)", "",
              _md_table(["status", "frequency", "lines", "rows", "columns", "last title line"], rows), ""]

    L += ["## 4. Parsed monthly sections", ""]
    rows = []
    for src in cfg["sources"]:
        name = src["name"]
        t = parsed[name].table
        sel = f"title = `{src['title']}`" if src["title"] else "the file's only monthly table"
        mc = ", ".join(f"{c}: {n}" for c, n in parsed[name].missing_counts.items())
        rows.append([name, sel, f"header line {t.header_line}, data lines {t.header_line + 1}-{t.end_line}",
                     str(t.n_rows), mc])
    L += [_md_table(["dataset", "selected by", "location", "rows parsed", "missing-code occurrences"], rows), ""]

    L += ["## 5. Datasets", "",
          "Returns are monthly simple returns in **decimal** (file value in percent divided by 100). "
          "Dates are month-end timestamps of the return month.", ""]
    rows = []
    for name in full:
        for kind, frame in (("full", full[name]), ("aligned", aligned[name])):
            rows.append([f"`{outputs[f'{name}_{kind}'].name}`", str(len(frame)), _ym(frame.index.min()),
                         _ym(frame.index.max()), str(frame.shape[1]), str(int(frame.isna().sum().sum()))])
    L += [_md_table(["file", "rows", "first month", "last month", "columns", "NaN cells"], rows), ""]
    L += ["Months excluded from the aligned datasets (outside the common range; none inside it):", ""]
    L += [_md_table(["dataset", "months excluded", "range"],
                    [[k, str(len(v)), f"{_ym(v.min())}..{_ym(v.max())}" if len(v) else "-"] for k, v in excluded.items()]), ""]

    L += ["## 6. Column names (kept exactly as in the files; only surrounding whitespace is trimmed)", ""]
    for name in full:
        L += [f"**{name}** ({full[name].shape[1]}): " + ", ".join(f"`{c}`" for c in full[name].columns), ""]

    L += ["## 7. Checks", ""]
    L += [_md_table(["scope", "check", "result", "detail"],
                    [[s, c.name, "PASS" if c.passed else "**FAIL**", c.detail] for s, c in checks]), ""]

    L += ["## 8. Sample statistics (aligned sample, monthly decimal returns)", "",
          "Count, mean and standard deviation only. Minimum and maximum observations are deliberately not printed, "
          "to avoid reproducing individual data points of the third-party files.", ""]
    for name in aligned:
        d = validate.describe(aligned[name])
        L += [f"**{name}**, {_ym(aligned[name].index.min())}..{_ym(aligned[name].index.max())}", "",
              _md_table(["column", "count", "mean", "std"],
                        [[f"`{i}`", str(int(r['count'])), f"{r['mean']:.6f}", f"{r['std']:.6f}"]
                         for i, r in d.iterrows()]), ""]

    L += ["## 9. Output files", "",
          _md_table(["file", "bytes", "SHA-256"],
                    [[f"`{p.name}`", f"{p.stat().st_size:,}", f"`{sha256_file(p)}`"] for p in outputs.values()]), ""]
    return "\n".join(L) + "\n"
