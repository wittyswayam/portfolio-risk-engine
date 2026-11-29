#!/usr/bin/env python3
"""Regenerate the processed datasets and the validation report from the original ZIPs in data/raw/.

    python scripts/build_dataset.py

Exit status is non-zero if any validation check fails. Nothing is repaired or imputed.
Files that do not match data/expected_manifest.json are refused unless --allow-unverified-data is given.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from portfolio_engine.data.pipeline import DataValidationError, build  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "default.yaml")
    ap.add_argument("--raw-dir", type=Path)
    ap.add_argument("--out-dir", type=Path)
    ap.add_argument("--report", type=Path)
    ap.add_argument("--expected", type=Path, default=ROOT / "data" / "expected_manifest.json",
                    help="hash-only manifest every original ZIP must match")
    ap.add_argument("--allow-unverified-data", action="store_true",
                    help="build from ZIPs that do not match the expected hashes (adds a FAILING check to the report "
                         "and blocks the loaders unless PORTFOLIO_ENGINE_ALLOW_UNVERIFIED=1)")
    args = ap.parse_args()
    try:
        result = build(args.config, ROOT, args.raw_dir, args.out_dir, args.report,
                       expected_manifest=args.expected, allow_unverified=args.allow_unverified_data)
    except DataValidationError as exc:
        sys.exit(f"FATAL: {exc}")
    failed = [(s, c) for s, c in result.checks if not c.passed]
    print(f"{len(result.checks) - len(failed)}/{len(result.checks)} checks passed")
    for s, c in failed:
        print(f"FAIL [{s}] {c.name}: {c.detail}")
    for k, p in result.outputs.items():
        print(f"wrote {p}")
    print(f"report: {result.report_path}")
    sys.exit(0 if result.ok else 1)


if __name__ == "__main__":
    main()
