"""Weight history for the nine Phase 4 strategy series, produced by CALLING the frozen Phase 3 code.

No Phase 3 module is modified and no methodology changes: 120-month window, excess returns for mu and Sigma,
annualised inputs (x12), cap 10%, the validated 640-date formation schedule. Weights at formation month t use
only the 120 monthly observations ending at t (window_ending_at never looks past t).
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

from portfolio_engine.optimization import strategies as S
from portfolio_engine.risk import covariance as C
from portfolio_engine.risk import expected_returns as E

CAP = 0.10


@dataclass(frozen=True)
class StrategySpec:
    key: str
    label: str
    strategy: str                     # equal_weight | min_variance | mean_variance | risk_parity
    covariance: str | None            # ledoit_wolf | sample | None (equal weight)
    risk_aversion: float | None
    tier: str                         # headline (confirmatory) | exploratory


STRATEGY_SPECS: tuple[StrategySpec, ...] = (
    StrategySpec("ew", "Equal Weight", "equal_weight", None, None, "headline"),
    StrategySpec("minvar_lw", "Minimum Variance (Ledoit-Wolf)", "min_variance", "ledoit_wolf", None, "headline"),
    StrategySpec("mv5_lw", "Mean-Variance l=5 (Ledoit-Wolf)", "mean_variance", "ledoit_wolf", 5.0, "headline"),
    StrategySpec("rp_lw", "Risk Parity (Ledoit-Wolf)", "risk_parity", "ledoit_wolf", None, "headline"),
    StrategySpec("minvar_sample", "Minimum Variance (Sample)", "min_variance", "sample", None, "exploratory"),
    StrategySpec("mv5_sample", "Mean-Variance l=5 (Sample)", "mean_variance", "sample", 5.0, "exploratory"),
    StrategySpec("rp_sample", "Risk Parity (Sample)", "risk_parity", "sample", None, "exploratory"),
    StrategySpec("mv2_lw", "Mean-Variance l=2 (Ledoit-Wolf)", "mean_variance", "ledoit_wolf", 2.0, "exploratory"),
    StrategySpec("mv10_lw", "Mean-Variance l=10 (Ledoit-Wolf)", "mean_variance", "ledoit_wolf", 10.0, "exploratory"),
)
HEADLINE_KEYS = tuple(s.key for s in STRATEGY_SPECS if s.tier == "headline")
EXPLORATORY_KEYS = tuple(s.key for s in STRATEGY_SPECS if s.tier == "exploratory")


@dataclass(frozen=True)
class WeightHistory:
    weights: dict[str, pd.DataFrame]          # key -> (formation dates x assets)
    fallback_windows: dict[str, int]          # risk-parity fallback uses per strategy (expected 0)
    formation_dates: pd.DatetimeIndex


def _weights(spec: StrategySpec, n: int, cap: float, mu: np.ndarray, covs: dict[str, np.ndarray]) -> np.ndarray:
    if spec.strategy == "equal_weight":
        return S.equal_weight(n, cap).weights
    cov = covs[spec.covariance]
    if spec.strategy == "min_variance":
        return S.minimum_variance(cov, cap).weights
    if spec.strategy == "mean_variance":
        return S.mean_variance(mu, cov, cap, spec.risk_aversion).weights
    if spec.strategy == "risk_parity":
        return S.risk_parity(cov, cap).weights
    raise ValueError(f"unknown strategy {spec.strategy!r}")


def compute_weight_history(total: pd.DataFrame, rf: pd.Series, specs=STRATEGY_SPECS, cap: float = CAP,
                           window: int = E.WINDOW_MONTHS, dates: pd.DatetimeIndex | None = None) -> WeightHistory:
    """Weights for every formation date (or the given subset `dates`). Failures propagate; nothing is repaired."""
    ex = E.excess_returns(total, rf)
    all_dates = E.formation_dates(ex.index, window)
    use = all_dates if dates is None else pd.DatetimeIndex(dates)
    n = ex.shape[1]
    need_lw = any(s.covariance == "ledoit_wolf" for s in specs)
    need_sample = any(s.covariance == "sample" for s in specs)
    rows = {s.key: [] for s in specs}
    fallbacks = {s.key: 0 for s in specs}
    for d in use:
        win = E.window_ending_at(ex, d, window)
        mu = E.expected_excess_returns(ex, d, window)
        covs = {}
        if need_sample:
            covs["sample"] = C.annualize_covariance(C.sample_covariance(win))
        if need_lw:
            covs["ledoit_wolf"] = C.annualize_covariance(C.ledoit_wolf_covariance(win)[0])
        for s in specs:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                w = _weights(s, n, cap, mu, covs)
            fallbacks[s.key] += sum(issubclass(c.category, S.RiskParityFallbackWarning) for c in caught)
            rows[s.key].append(w)
    return WeightHistory(weights={k: pd.DataFrame(np.vstack(v), index=use, columns=ex.columns) for k, v in rows.items()},
                         fallback_windows=fallbacks, formation_dates=use)
