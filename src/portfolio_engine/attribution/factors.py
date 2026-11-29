"""Read-only loader of the aligned monthly factor data (Phase 2 outputs). Nothing is written or repaired.

Factors: Mkt-RF, SMB, HML, RMW, CMA from the FF5 2x3 file and Mom from the momentum file, monthly decimals.
RF is returned separately and is NOT part of the factor panel.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from ..data.guard import require_verified

FACTOR_COLUMNS = ("Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom")


@dataclass(frozen=True)
class FactorPanel:
    factors: pd.DataFrame     # columns FACTOR_COLUMNS
    rf: pd.Series             # monthly risk-free rate, same index


def _read(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, index_col="date", parse_dates=True)
    df.index = pd.DatetimeIndex(df.index, name="date")
    return df


def load_factor_panel(processed_dir: str | Path, expected_index: pd.DatetimeIndex | None = None) -> FactorPanel:
    d = Path(processed_dir)
    require_verified(d)
    ff5 = _read(d / "ff5_2x3_aligned.csv")
    mom = _read(d / "momentum_aligned.csv")
    if not ff5.index.equals(mom.index):
        raise ValueError("FF5 and momentum date indices differ")
    if expected_index is not None and not ff5.index.equals(expected_index):
        raise ValueError("factor dates do not match the portfolio dates")
    if not (ff5.index == ff5.index + pd.offsets.MonthEnd(0)).all():
        raise ValueError("factor index is not month-end")
    need = {"Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF"}
    if not need.issubset(ff5.columns) or "Mom" not in mom.columns:
        raise ValueError("factor columns missing")
    factors = pd.concat([ff5[["Mkt-RF", "SMB", "HML", "RMW", "CMA"]], mom[["Mom"]]], axis=1)
    if factors.isna().any().any() or ff5["RF"].isna().any():
        raise ValueError("NaN in factor data")
    return FactorPanel(factors=factors[list(FACTOR_COLUMNS)], rf=ff5["RF"].rename("RF"))
