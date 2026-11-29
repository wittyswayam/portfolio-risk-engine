"""Validation checks for parsed (decimal-return) datasets. Checks report; they never repair data."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

# Decimal monthly returns: a loss cannot exceed 100%, and +1000% in a month is far outside
# anything plausible for these portfolios. These are sanity bounds, not data cleaning rules.
RANGE_BOUNDS = (-1.0, 10.0)


@dataclass(frozen=True)
class Check:
    name: str
    passed: bool
    detail: str


def _fmt(ts) -> str:
    return pd.Timestamp(ts).strftime("%Y-%m")


def validate_table(df: pd.DataFrame, expected_columns: list[str], *, bounds=RANGE_BOUNDS) -> list[Check]:
    """Structural and numerical checks on one decimal-return table indexed by month-end dates."""
    checks: list[Check] = []
    idx = df.index

    month_end = bool((idx == idx + pd.offsets.MonthEnd(0)).all())
    checks.append(Check("index is month-end timestamps", month_end, f"{len(idx)} dates"))

    dup = int(idx.duplicated().sum())
    checks.append(Check("no duplicate dates", dup == 0, f"{dup} duplicated"))

    mono = bool(idx.is_monotonic_increasing)
    checks.append(Check("dates strictly increasing", mono and dup == 0, f"monotonic={mono}"))

    full = pd.date_range(idx.min(), idx.max(), freq="ME")
    missing = full.difference(idx)
    detail = f"{len(missing)} missing of {len(full)} calendar months {_fmt(idx.min())}..{_fmt(idx.max())}"
    if len(missing):
        detail += f"; first missing {_fmt(missing[0])}"
    checks.append(Check("no missing months", len(missing) == 0, detail))

    cols = list(df.columns)
    checks.append(Check("column count", len(cols) == len(expected_columns),
                        f"{len(cols)} found, {len(expected_columns)} expected"))
    checks.append(Check("column names and order exactly as expected", cols == list(expected_columns),
                        "identical" if cols == list(expected_columns) else f"found {cols}"))

    n_nan = int(df.isna().sum().sum())
    checks.append(Check("no missing values (NaN)", n_nan == 0, f"{n_nan} NaN of {df.size} cells"))

    finite = bool(np.isfinite(df.to_numpy(dtype=float)[~df.isna().to_numpy()]).all())
    lo, hi = float(np.nanmin(df.to_numpy())), float(np.nanmax(df.to_numpy()))
    in_range = finite and lo > bounds[0] and hi < bounds[1]
    checks.append(Check(f"values within sanity bounds ({bounds[0]}, {bounds[1]}) decimal", in_range,
                        "all values finite and inside the bounds (extremes are deliberately not printed)"))
    return checks


def align(frames: dict[str, pd.DataFrame]) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DatetimeIndex]]:
    """Restrict every frame to the months present in ALL frames. Returns (aligned, excluded dates per frame).

    Nothing is filled or interpolated; months outside the intersection are reported, not hidden.
    """
    common = None
    for df in frames.values():
        common = df.index if common is None else common.intersection(df.index)
    common = common.sort_values()
    aligned = {name: df.loc[common].copy() for name, df in frames.items()}
    excluded = {name: df.index.difference(common) for name, df in frames.items()}
    return aligned, excluded


def validate_alignment(aligned: dict[str, pd.DataFrame], excluded: dict[str, pd.DatetimeIndex],
                       expected: dict) -> list[Check]:
    checks: list[Check] = []
    indices = [df.index for df in aligned.values()]
    same = all(indices[0].equals(i) for i in indices[1:])
    checks.append(Check("aligned datasets share an identical date index", same,
                        f"{len(indices[0])} dates in each of {len(indices)} datasets"))
    idx = indices[0]
    start, end, n = _fmt(idx.min()), _fmt(idx.max()), len(idx)
    ok = (start, end, n) == (expected["start"], expected["end"], expected["n_months"])
    checks.append(Check("aligned range and length equal the expected vintage range", ok,
                        f"found {start}..{end} ({n} months); expected {expected['start']}..{expected['end']} "
                        f"({expected['n_months']} months)"))
    full = pd.date_range(idx.min(), idx.max(), freq="ME")
    checks.append(Check("aligned index has no missing months", len(full.difference(idx)) == 0,
                        f"{len(full)} calendar months, {n} rows"))
    nan = sum(int(df.isna().sum().sum()) for df in aligned.values())
    checks.append(Check("aligned datasets contain no NaN", nan == 0, f"{nan} NaN"))
    # Excluded months must lie entirely outside the aligned range: nothing in the middle may be dropped.
    inside = sum(int(((d >= idx.min()) & (d <= idx.max())).sum()) for d in excluded.values())
    checks.append(Check("no month inside the aligned range was excluded", inside == 0,
                        "; ".join(f"{k}: {len(v)} excluded"
                                  + (f" ({_fmt(v.min())}..{_fmt(v.max())})" if len(v) else "")
                                  for k, v in excluded.items())))
    return checks


def describe(df: pd.DataFrame) -> pd.DataFrame:
    """count / mean / std / min / max per column (monthly decimal returns)."""
    return pd.DataFrame({
        "count": df.count(),
        "mean": df.mean(),
        "std": df.std(),
        "min": df.min(),
        "max": df.max(),
    })
