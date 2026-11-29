"""Read-only loader for the validated aligned datasets produced in Phase 2.

Nothing is written, repaired or filled. The loader only re-checks the properties the
risk modules rely on (identical month-end index, no NaN, 25 portfolios).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .guard import require_verified


@dataclass(frozen=True)
class AlignedReturns:
    total: pd.DataFrame   # 25 value-weighted portfolios, monthly TOTAL returns, decimal
    rf: pd.Series         # monthly risk-free rate (FF5 'RF'), decimal, same index


def _read(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, index_col="date", parse_dates=True)
    df.index = pd.DatetimeIndex(df.index, name="date")
    return df


def load_aligned_returns(processed_dir: str | Path, n_assets: int = 25) -> AlignedReturns:
    d = Path(processed_dir)
    require_verified(d)
    total = _read(d / "portfolios_25_size_bm_aligned.csv")
    ff5 = _read(d / "ff5_2x3_aligned.csv")
    if total.shape[1] != n_assets:
        raise ValueError(f"expected {n_assets} portfolio columns, found {total.shape[1]}")
    if not total.index.equals(ff5.index):
        raise ValueError("portfolio and factor date indices differ")
    if not (total.index == total.index + pd.offsets.MonthEnd(0)).all():
        raise ValueError("index is not month-end")
    if total.isna().any().any() or ff5["RF"].isna().any():
        raise ValueError("NaN in aligned data")
    return AlignedReturns(total=total, rf=ff5["RF"].rename("RF"))
