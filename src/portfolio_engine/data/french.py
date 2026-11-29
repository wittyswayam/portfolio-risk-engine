"""Parser for the Kenneth French Data Library CSV files used in this project.

Layout facts below were verified on the real files (by scripts/inspect_raw.py):

* Each ZIP holds one CSV. The CSV is a sequence of blank-line separated blocks:
  free-text blocks (preamble, footer), and table blocks.
* A table block is: zero or more title lines, one header line that starts with a
  comma (empty date cell, then column names), then data rows until the block ends.
* Monthly tables have 6-digit YYYYMM date tokens, annual tables 4-digit YYYY tokens.
* Missing data are documented as -99.99 or -999.
* Returns are in percent (the files do not say so explicitly; see docs/data.md).

The parser is strict. It never skips a line inside a table, never mixes monthly and
annual rows, and refuses to ignore data-looking rows that sit outside any table.
Selecting a table requires exactly one match, otherwise ParseError is raised.
"""
from __future__ import annotations

import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

MISSING_CODES: tuple[float, ...] = (-99.99, -999.0)
_VINTAGE_RE = re.compile(r"created using the (\d{6}) CRSP database")


class ParseError(ValueError):
    """The file does not have the structure this parser was written for."""


# --------------------------------------------------------------------------- reading
def read_zip_text(zip_path: str | Path) -> tuple[str, str]:
    """Return (text, member_name) of the single CSV inside a ZIP."""
    with zipfile.ZipFile(zip_path) as zf:
        bad = zf.testzip()
        if bad is not None:
            raise ParseError(f"{zip_path}: corrupt ZIP member {bad!r}")
        names = [i.filename for i in zf.infolist() if not i.is_dir()]
        if len(names) != 1:
            raise ParseError(f"{zip_path}: expected exactly one member, found {names}")
        raw = zf.read(names[0])
    try:
        return raw.decode("utf-8"), names[0]
    except UnicodeDecodeError as exc:
        raise ParseError(f"{zip_path}: {names[0]} is not valid UTF-8") from exc


def extract_vintage(text: str) -> str:
    """CRSP database vintage (YYYYMM) stated in the file preamble; must appear exactly once."""
    found = _VINTAGE_RE.findall(text)
    if len(found) != 1:
        raise ParseError(f"expected exactly one 'created using the YYYYMM CRSP database' line, found {len(found)}")
    return found[0]


# --------------------------------------------------------------------------- tables
@dataclass(frozen=True)
class Table:
    """One table block as found in the file (values are raw, in file units)."""
    start_line: int
    header_line: int
    end_line: int
    title_lines: tuple[str, ...]
    columns: tuple[str, ...]
    date_tokens: tuple[str, ...]
    values: np.ndarray = field(repr=False, compare=False)

    @property
    def frequency(self) -> str:
        return "monthly" if len(self.date_tokens[0]) == 6 else "annual"

    @property
    def normalized_titles(self) -> tuple[str, ...]:
        return tuple(" ".join(t.split()) for t in self.title_lines)

    @property
    def n_rows(self) -> int:
        return len(self.date_tokens)


def _groups(lines: list[str]):
    group: list[tuple[int, str]] = []
    for no, line in enumerate(lines, start=1):
        if line.strip():
            group.append((no, line))
        elif group:
            yield group
            group = []
    if group:
        yield group


def _looks_like_data_row(line: str) -> bool:
    cells = line.split(",")
    if len(cells) < 2 or not (cells[0].strip().isdigit() and len(cells[0].strip()) in (4, 6)):
        return False
    try:
        [float(c) for c in cells[1:]]
    except ValueError:
        return False
    return True


def _parse_table(group: list[tuple[int, str]], header_pos: int) -> Table:
    header_no, header = group[header_pos]
    cells = [c.strip() for c in header.split(",")]
    columns = cells[1:]
    if any(c == "" for c in columns):
        raise ParseError(f"line {header_no}: empty column name in header {header!r}")
    if len(set(columns)) != len(columns):
        raise ParseError(f"line {header_no}: duplicate column names in header")
    rows = group[header_pos + 1:]
    if not rows:
        raise ParseError(f"line {header_no}: header with no data rows")
    tokens: list[str] = []
    values: list[list[float]] = []
    for no, line in rows:
        parts = line.split(",")
        token = parts[0].strip()
        if not (token.isdigit() and len(token) in (4, 6)):
            raise ParseError(f"line {no}: not a data row inside a table: {line[:60]!r}")
        if len(parts) - 1 != len(columns):
            raise ParseError(f"line {no}: {len(parts) - 1} value cells, header has {len(columns)}")
        try:
            row = [float(p) for p in parts[1:]]
        except ValueError as exc:
            raise ParseError(f"line {no}: non-numeric cell ({exc})") from exc
        if not np.all(np.isfinite(row)):
            raise ParseError(f"line {no}: non-finite value")
        tokens.append(token)
        values.append(row)
    if len({len(t) for t in tokens}) != 1:
        raise ParseError(f"lines {rows[0][0]}-{rows[-1][0]}: table mixes monthly (6-digit) and annual (4-digit) rows")
    return Table(
        start_line=group[0][0],
        header_line=header_no,
        end_line=rows[-1][0],
        title_lines=tuple(line.strip() for _, line in group[:header_pos]),
        columns=tuple(columns),
        date_tokens=tuple(tokens),
        values=np.array(values, dtype=float),
    )


def find_tables(text: str) -> list[Table]:
    """All table blocks in the file, in file order."""
    tables: list[Table] = []
    for group in _groups(text.splitlines()):
        header_positions = [i for i, (_, line) in enumerate(group) if line.startswith(",")]
        if len(header_positions) > 1:
            raise ParseError(f"line {group[header_positions[1]][0]}: more than one header line in one block")
        if header_positions:
            tables.append(_parse_table(group, header_positions[0]))
        else:
            stray = [no for no, line in group if _looks_like_data_row(line)]
            if stray:
                raise ParseError(f"line {stray[0]}: data-like rows outside any table (header missing?)")
    return tables


def select_table(tables: list[Table], *, frequency: str, title: str | None = None) -> Table:
    """Pick exactly one table by frequency and, optionally, exact (whitespace-normalised) title."""
    if frequency not in ("monthly", "annual"):
        raise ValueError(frequency)
    candidates = [t for t in tables if t.frequency == frequency]
    if title is not None:
        wanted = " ".join(title.split())
        candidates = [t for t in candidates if wanted in t.normalized_titles]
    if len(candidates) != 1:
        found = [(t.frequency, t.normalized_titles, t.start_line) for t in tables]
        raise ParseError(f"expected exactly one {frequency} table"
                         f"{f' titled {title!r}' if title else ''}, found {len(candidates)}; tables in file: {found}")
    return candidates[0]


# --------------------------------------------------------------------------- values
def month_end_index(tokens) -> pd.DatetimeIndex:
    """YYYYMM tokens -> month-end timestamps (the label is the last day of the return month)."""
    tokens = list(tokens)
    if any(len(t) != 6 or not t.isdigit() for t in tokens):
        raise ParseError("month_end_index expects 6-digit YYYYMM tokens")
    try:
        idx = pd.to_datetime(tokens, format="%Y%m") + pd.offsets.MonthEnd(0)
    except ValueError as exc:
        raise ParseError(f"invalid YYYYMM token: {exc}") from exc
    return pd.DatetimeIndex(idx, name="date")


def replace_missing(values: np.ndarray) -> tuple[np.ndarray, dict[float, int]]:
    """Replace the documented missing-value codes with NaN. Nothing else is touched or imputed."""
    out = values.astype(float, copy=True)
    counts: dict[float, int] = {}
    for code in MISSING_CODES:
        mask = out == code
        counts[code] = int(mask.sum())
        out[mask] = np.nan
    return out, counts


def to_decimal(percent: pd.DataFrame) -> pd.DataFrame:
    """Percent -> decimal (divide by 100). NaN stays NaN."""
    return percent / 100.0


@dataclass(frozen=True)
class ParsedSeries:
    percent: pd.DataFrame            # values exactly as in the file (percent), missing codes -> NaN
    missing_counts: dict[float, int]  # occurrences of each missing code found in the table
    table: Table                      # location metadata of the parsed section


def parse_monthly(text: str, *, title: str | None = None) -> ParsedSeries:
    """Parse the single monthly table of a file (selected by title if the file has several)."""
    table = select_table(find_tables(text), frequency="monthly", title=title)
    values, counts = replace_missing(table.values)
    frame = pd.DataFrame(values, index=month_end_index(table.date_tokens), columns=list(table.columns))
    return ParsedSeries(percent=frame, missing_counts=counts, table=table)
