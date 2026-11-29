"""Factor-model regressions of monthly strategy EXCESS returns on monthly factor returns.

    r_p,t - RF_t = alpha + beta' F_t + e_t

Conventions (no double RF subtraction): the dependent variable is the only series from which RF is subtracted;
Mkt-RF, SMB, HML, RMW, CMA and Mom are used exactly as published (they are already excess / long-short returns)
and RF is never a regressor. All series are monthly decimals; alpha is annualised arithmetically (x12).

The FF3-style model uses SMB and HML from the FF5 2x3 file, NOT from a separately published FF3 dataset.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from portfolio_engine.regression.hac import HACInference, hac_inference, hc0_covariance
from portfolio_engine.regression.ols import OLSResult, RegressionError, classical_covariance, ols

PERIODS_PER_YEAR = 12
BASELINE_MODEL = "FF5"
BASELINE_LAGS = 6
MODELS: dict[str, tuple[str, ...]] = {
    "CAPM": ("Mkt-RF",),
    "FF3-style": ("Mkt-RF", "SMB", "HML"),
    "FF5": ("Mkt-RF", "SMB", "HML", "RMW", "CMA"),
    "FF5+Mom": ("Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom"),
}


@dataclass(frozen=True)
class FactorRegression:
    strategy: str
    model: str
    factor_names: tuple[str, ...]
    start: pd.Timestamp
    end: pd.Timestamp
    ols: OLSResult
    hac: HACInference
    se_ols: np.ndarray
    se_hc0: np.ndarray

    @property
    def nobs(self) -> int:
        return self.ols.nobs

    @property
    def alpha_monthly(self) -> float:
        return float(self.ols.coef[0])

    @property
    def alpha_annual(self) -> float:
        return PERIODS_PER_YEAR * self.alpha_monthly

    @property
    def resid_vol_annual(self) -> float:
        """sqrt(12) * sqrt(RSS / (T - k))."""
        return float(np.sqrt(PERIODS_PER_YEAR * self.ols.sigma2))

    @property
    def appraisal_ratio(self) -> float:
        """Descriptive: annualised alpha / annualised residual volatility (not a test statistic)."""
        return self.alpha_annual / self.resid_vol_annual

    @property
    def mean_excess_annual(self) -> float:
        return PERIODS_PER_YEAR * float(self.ols.y.mean())

    @property
    def vol_excess_annual(self) -> float:
        return float(np.sqrt(PERIODS_PER_YEAR) * self.ols.y.std(ddof=1))


def _check_inputs(y: pd.Series, factors: pd.DataFrame) -> None:
    if not isinstance(y, pd.Series) or not isinstance(factors, pd.DataFrame):
        raise RegressionError("y must be a pandas Series and factors a pandas DataFrame")
    if not y.index.equals(factors.index):
        raise RegressionError("dependent variable and factors must share an identical date index")
    if not (y.index.is_unique and y.index.is_monotonic_increasing):
        raise RegressionError("date index must be unique and increasing")
    if y.isna().any() or factors.isna().any().any():
        raise RegressionError("NaN in regression data (observations are never dropped or filled)")


def fit_factor_model(y: pd.Series, factors: pd.DataFrame, model: str, strategy: str = "",
                     lags: int = BASELINE_LAGS, small_sample: bool = True, level: float = 0.95) -> FactorRegression:
    """OLS of `y` (monthly excess returns) on the factors of `model`, with Newey-West inference."""
    if model not in MODELS:
        raise RegressionError(f"unknown model {model!r}; choose from {list(MODELS)}")
    _check_inputs(y, factors)
    names = MODELS[model]
    missing = [c for c in names if c not in factors.columns]
    if missing:
        raise RegressionError(f"factor columns missing: {missing}")
    res = ols(y.to_numpy(), factors[list(names)].to_numpy(), names)
    return FactorRegression(strategy=strategy, model=model, factor_names=names, start=y.index[0], end=y.index[-1],
                            ols=res, hac=hac_inference(res, lags, small_sample, level),
                            se_ols=np.sqrt(np.diag(classical_covariance(res))),
                            se_hc0=np.sqrt(np.diag(hc0_covariance(res))))


def coefficient_table(fr: FactorRegression) -> pd.DataFrame:
    """One row per term (alpha, factors): estimate with HAC se / t / p / CI plus OLS and HC0 standard errors."""
    return pd.DataFrame({
        "strategy": fr.strategy, "model": fr.model, "term": fr.ols.names, "coef": fr.ols.coef,
        "se_hac": fr.hac.se, "t_hac": fr.hac.t, "p_hac": fr.hac.p, "ci_low": fr.hac.ci_low, "ci_high": fr.hac.ci_high,
        "se_ols": fr.se_ols, "se_hc0": fr.se_hc0, "nobs": fr.nobs, "lags": fr.hac.lags})


def summary_row(fr: FactorRegression) -> dict:
    return {"strategy": fr.strategy, "model": fr.model, "start": fr.start.date().isoformat(),
            "end": fr.end.date().isoformat(), "nobs": fr.nobs, "k": fr.ols.k, "r2": fr.ols.r2,
            "adj_r2": fr.ols.adj_r2, "alpha_monthly": fr.alpha_monthly, "alpha_annual": fr.alpha_annual,
            "alpha_se_hac_annual": PERIODS_PER_YEAR * float(fr.hac.se[0]), "alpha_t_hac": float(fr.hac.t[0]),
            "alpha_p_hac": float(fr.hac.p[0]),
            "alpha_ci_low_annual": PERIODS_PER_YEAR * float(fr.hac.ci_low[0]),
            "alpha_ci_high_annual": PERIODS_PER_YEAR * float(fr.hac.ci_high[0]),
            "resid_vol_annual": fr.resid_vol_annual, "appraisal_ratio": fr.appraisal_ratio,
            "mean_excess_annual": fr.mean_excess_annual, "vol_excess_annual": fr.vol_excess_annual,
            "lags": fr.hac.lags}


def fit_difference(y_a: pd.Series, y_b: pd.Series, factors: pd.DataFrame, model: str = BASELINE_MODEL,
                   label: str = "", lags: int = BASELINE_LAGS) -> FactorRegression:
    """Paired comparison: regress (y_a - y_b) on the factors. The intercept is the alpha difference."""
    if not y_a.index.equals(y_b.index):
        raise RegressionError("strategies must share an identical date index")
    return fit_factor_model(y_a - y_b, factors, model, strategy=label, lags=lags)


def rolling_factor_regressions(y: pd.Series, factors: pd.DataFrame, model: str = BASELINE_MODEL, window: int = 120,
                               strategy: str = "") -> pd.DataFrame:
    """OLS point estimates over rolling windows (exploratory; no standard errors). Row index = window end month."""
    _check_inputs(y, factors)
    names = MODELS[model]
    if len(y) < window:
        raise RegressionError(f"need at least {window} observations, have {len(y)}")
    f = factors[list(names)].to_numpy()
    yv = y.to_numpy()
    rows = []
    for end in range(window, len(y) + 1):
        r = ols(yv[end - window:end], f[end - window:end], names)
        rows.append([y.index[end - 1], *r.coef, r.r2])
    out = pd.DataFrame(rows, columns=["window_end", "alpha_monthly", *names, "r2"])
    out.insert(0, "strategy", strategy)
    out.insert(1, "model", model)
    return out


def subperiod_slice(df, start: str, end: str):
    """Rows with start <= date <= end (inclusive, month-end timestamps). Raises if the slice is empty."""
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    out = df.loc[(df.index >= s) & (df.index <= e)]
    if len(out) == 0:
        raise RegressionError(f"empty subperiod {start}..{end}")
    return out
