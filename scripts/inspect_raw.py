#!/usr/bin/env python3
"""Describe the structure of the raw ZIP/CSV files WITHOUT assuming a layout.

For each ZIP in data/raw/ this lists the members and, for each CSV member,
splits the text into blank-line-separated blocks and reports per block:
  - the non-data lines that precede the first data row (title / header text)
  - number of data rows, first and last date token, date-token lengths
  - column counts, empty cells, non-numeric cells
  - occurrences of the documented missing-value codes (-99.99, -999)
  - for 6-digit (YYYYMM) dates: whether they are strictly increasing and gap-free
  - raw first/last rows
A line is a 'data row' if its first cell is 4-8 digits and all other cells are
numbers. This is only a detection heuristic; the output is for human review and
decides how the real parsers are written.

Usage: python scripts/inspect_raw.py [--raw-dir data/raw] [--out results/data_inspection.txt]
"""
import argparse
import io
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SENTINELS = (-99.99, -999.0)


def to_float(tok: str):
    try:
        return float(tok)
    except ValueError:
        return None


def split_blocks(lines):
    blocks, cur, start = [], [], 0
    for i, line in enumerate(lines, 1):
        if line.strip() == "":
            if cur:
                blocks.append((start, cur))
                cur = []
        else:
            if not cur:
                start = i
            cur.append(line)
    if cur:
        blocks.append((start, cur))
    return blocks


def is_data_row(line: str):
    cells = [c.strip() for c in line.split(",")]
    d = cells[0]
    if not (d.isdigit() and 4 <= len(d) <= 8):
        return None
    vals = [to_float(c) for c in cells[1:]]
    if not vals or any(v is None for v in vals):
        return None
    return d, vals


def month_index(d: str):
    return int(d[:4]) * 12 + int(d[4:6]) - 1


def describe_block(start, block, out):
    rows, pre = [], []
    empty_cells = nonnum_cells = 0
    for line in block:
        parsed = is_data_row(line)
        if parsed:
            rows.append((line, parsed))
        elif not rows:
            pre.append(line)
        else:
            # text line after data started (e.g. a footer inside the block)
            nonnum_cells += 1
    out(f"  Block starting at line {start}: {len(block)} non-blank lines, {len(rows)} data rows")
    for p in pre[:6]:
        out(f"    pre-data line: {p!r}")
    if len(pre) > 6:
        out(f"    ... {len(pre) - 6} more pre-data lines")
    if not rows:
        return
    dates = [p[0] for _, p in rows]
    ncols = sorted({len(p[1]) for _, p in rows})
    out(f"    date tokens: first={dates[0]} last={dates[-1]} lengths={sorted({len(d) for d in dates})}")
    out(f"    value columns per row: {ncols}")
    for code in SENTINELS:
        n = sum(1 for _, p in rows for v in p[1] if v == code)
        out(f"    count of {code}: {n}")
    if nonnum_cells:
        out(f"    text lines after data began inside this block: {nonnum_cells}")
    if all(len(d) == 6 for d in dates):
        idx = [month_index(d) for d in dates]
        diffs = [b - a for a, b in zip(idx, idx[1:])]
        gaps = sum(1 for x in diffs if x > 1)
        nonmono = sum(1 for x in diffs if x <= 0)
        out(f"    YYYYMM check: strictly increasing={nonmono == 0}, gaps={gaps}")
        out(f"    month count={len(dates)}")
    out(f"    first rows raw: {[l[:110] for l, _ in rows[:2]]}")
    out(f"    last rows raw:  {[l[:110] for l, _ in rows[-2:]]}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", type=Path, default=ROOT / "data" / "raw")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "data_inspection.txt")
    args = ap.parse_args()

    report = []

    def out(s=""):
        print(s)
        report.append(s)

    zips = sorted(args.raw_dir.glob("*.zip"))
    if not zips:
        out(f"No ZIP files found in {args.raw_dir}")
    for zp in zips:
        out("=" * 100)
        out(f"ZIP: {zp.name}")
        with zipfile.ZipFile(zp) as z:
            for info in z.infolist():
                out(f"  member: {info.filename}  ({info.file_size} bytes)")
            for info in z.infolist():
                if not info.filename.lower().endswith((".csv", ".txt")):
                    continue
                raw = z.read(info)
                try:
                    text, enc = raw.decode("utf-8"), "utf-8"
                except UnicodeDecodeError:
                    text, enc = raw.decode("latin-1"), "latin-1"
                lines = text.splitlines()
                out(f"\n  FILE {info.filename}: encoding={enc}, {len(lines)} lines")
                out("  first 8 raw lines:")
                for l in lines[:8]:
                    out(f"    {l[:120]!r}")
                out("  last 4 raw lines:")
                for l in lines[-4:]:
                    out(f"    {l[:120]!r}")
                for start, block in split_blocks(lines):
                    describe_block(start, block, out)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(report) + "\n")
    print(f"\n(report written to {args.out})")


if __name__ == "__main__":
    main()
