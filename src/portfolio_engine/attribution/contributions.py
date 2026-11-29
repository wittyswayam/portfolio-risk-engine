"""Descriptive decomposition of mean excess return into alpha and factor contributions.

For an OLS regression with an intercept the residuals average exactly zero, therefore

    12 * mean(y)  =  12 * alpha  +  sum_k  beta_k * ( 12 * mean(F_k) )

holds as an identity over the regression sample. `attribute` computes both sides and raises if they do not
reconcile. These are DESCRIPTIVE statistical contributions (average exposure x average factor premium over the
sample); they are not causal explanations. No standard errors are reported for contributions: a fixed-factor-mean
delta method would understate their uncertainty (Phase 4 decision).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from portfolio_engine.regression.models import PERIODS_PER_YEAR, FactorRegression

# Arithmetic reconciliation tolerance on annualised decimal returns; actual errors are ~1e-16.
RECONCILE_TOL = 1e-12


class AttributionError(ValueError):
    pass


@dataclass(frozen=True)
class Attribution:
    table: pd.DataFrame          # component, exposure, factor_mean_annual, contribution_annual
    mean_excess_annual: float    # 12 * mean(y)
    explained_sum: float         # alpha + sum of factor contributions
    reconciliation_error: float  # |mean_excess_annual - explained_sum|


def attribute(fr: FactorRegression, factors: pd.DataFrame) -> Attribution:
    sample = factors.loc[fr.start:fr.end, list(fr.factor_names)]
    if len(sample) != fr.nobs or sample.isna().any().any():
        raise AttributionError("factor sample does not match the regression sample")
    premium = PERIODS_PER_YEAR * sample.mean().to_numpy()
    beta = fr.ols.coef[1:]
    contrib = np.concatenate([[fr.alpha_annual], beta * premium])
    table = pd.DataFrame({
        "component": ["alpha", *fr.factor_names],
        "exposure": np.concatenate([[np.nan], beta]),
        "factor_mean_annual": np.concatenate([[np.nan], premium]),
        "contribution_annual": contrib})
    explained = float(contrib.sum())
    err = abs(fr.mean_excess_annual - explained)
    if err > RECONCILE_TOL:
        raise AttributionError(f"decomposition does not reconcile: |{fr.mean_excess_annual!r} - {explained!r}| = {err:.3e}")
    return Attribution(table=table, mean_excess_annual=fr.mean_excess_annual, explained_sum=explained,
                       reconciliation_error=err)
