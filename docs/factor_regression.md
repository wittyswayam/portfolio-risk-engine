# Phase 4: Fama-French factor regressions and performance attribution

Scope: factor regressions and descriptive attribution of nine strategy return series. This is **not** the Phase 5
backtest: no transaction costs, turnover, drift or portfolio accounting, no Sharpe comparisons, no bootstrap inference.
Phase 1-3 code, configuration and data are unchanged (Phase 3 modules are called, never modified).

## 1. Strategy return series

* Weights come from the frozen Phase 3 code (120-month window, cap 10%, annualised inputs, 640 formation dates
  1973-06-30 .. 2026-09-30). `attribution/weights.py` only calls it.
* Frictionless realised return: `r_p,t+1 = w_t' R_total,t+1`. Weights formed at month t (information through t only)
  are held for month t+1 and rebalanced to the same target every month.
* The final formation date (2026-09-30) has no following month and is excluded: 640 weights -> **639 realised months,
  1973-07 .. 2026-09**, identical for every strategy and model.
* Excess return `r_p,t+1 - RF_t+1`: RF is subtracted exactly once, from the total return of the realisation month.
* Headline (confirmatory): Equal Weight, Min-Variance LW, Mean-Variance LW (lambda = 5), Risk Parity LW.
  Exploratory: Min-Variance sample, Mean-Variance sample (5), Risk Parity sample, Mean-Variance LW (2), Mean-Variance LW (10).

## 2. Models

`r_p,t - RF_t = alpha + beta' F_t + e_t`, monthly decimals. Factors are used as published (already excess or long-short);
RF is never a regressor.

| Model | Regressors |
|---|---|
| CAPM | Mkt-RF |
| FF3-style | Mkt-RF, SMB, HML (SMB/HML are taken from the FF5 2x3 file, **not** an official FF3 dataset) |
| FF5 (headline baseline) | Mkt-RF, SMB, HML, RMW, CMA |
| FF5+Mom (main robustness) | FF5 + Mom |

Alpha is annualised arithmetically (x12). Reported per regression: alpha, betas, HAC SE / t / p / 95% CI, R-squared,
adjusted R-squared, annualised residual volatility, descriptive appraisal ratio (annualised alpha / annualised residual
volatility), and descriptive annualised mean and volatility of excess returns.

## 3. Inference

OLS with a Newey-West covariance (NumPy, `regression/hac.py`): scores `u_t = x_t e_t`;
`Omega = sum_t u_t u_t' + sum_{l=1..L} w_l (G_l + G_l')`, Bartlett `w_l = 1 - l/(L+1)`; `V = c (X'X)^-1 Omega (X'X)^-1`
with `c = T/(T-k)`; t critical values with `T-k` degrees of freedom. Baseline L = 6 (Newey-West 1994 rule
`floor(4 (T/100)^(2/9))` for T = 639). Sensitivity L = 0, 3, 12. L = 0 **without** the correction is exactly
White/HC0 (tested); L = 0 with the correction is HC1 and is labelled as such.

Validation (`scripts/validate_regression_engine.py`, `results/hac_validation_report.md`): hand calculations; an independent
pure-Python exact-`Fraction` implementation (`regression/reference.py`) that shares no code with the engine; a Bartlett
kernel-matrix NumPy formulation; the textbook White formula; `numpy.linalg.lstsq` and scikit-learn for OLS.

## 4. Multiple testing

| Family | Tests | Method |
|---|---|---|
| Confirmatory | 4 FF5 headline alphas | Holm |
| Confirmatory | 6 pairwise headline alpha differences (FF5; regression of the return difference on the factors) | Holm |
| Exploratory | 32 remaining full-sample alpha tests (9 strategies x 4 models minus the 4 confirmatory) | Benjamini-Yekutieli |
| Exploratory | 72 subperiod alpha tests (9 strategies x 4 models x 2 subperiods) | Benjamini-Yekutieli (own family) |

Raw p-values are always kept beside adjusted p-values (`multiple_testing.csv`). Exploratory results are never presented as
confirmatory.

## 5. Attribution

With an intercept the residuals average zero, so `12 mean(y) = 12 alpha + sum_k beta_k (12 mean(F_k))` over the regression
sample; the code computes both sides and raises if they differ by more than 1e-12. Contributions are **descriptive**
(average exposure x average factor premium), not causal. **No standard errors are reported for contributions**: a
fixed-factor-mean delta method understates their uncertainty and no joint (alpha, beta, factor-mean) method was implemented.

## 6. Robustness

* Subperiods (inclusive, month-end): 1973-07..1999-12 (318 months) and 2000-01..2026-09 (321). Same specification; results
  are descriptive and do not change the full-sample baseline.
* Rolling 120-month FF5 OLS point estimates (no standard errors), exploratory (`rolling_betas_ff5.csv`).

## 7. Outputs and commands

```
python scripts/run_factor_regressions.py        # CSVs in results/factor_regression/ + results/factor_regression_report.md
python scripts/validate_regression_engine.py    # results/hac_validation_report.md (exit code 1 on any failed check)
python -m pytest
```

CSVs: `strategy_weights`, `strategy_monthly_returns`, `regression_coefficients`, `regression_summary`,
`factor_contributions`, `pairwise_alpha_differences`, `multiple_testing`, `lag_sensitivity` (with a `correction` column),
`subperiod_results`, `rolling_betas_ff5`. Outputs contain no timestamps and are deterministic (tested). `strategy_weights.csv`, `strategy_monthly_returns.csv` and
`rolling_betas_ff5.csv` are generated locally by `scripts/run_factor_regressions.py` and are **not committed** (they are
per-date series derived from third-party data; see `NOTICE`); all other tables are committed.

## 8. Limitations

* Gross, frictionless returns on academic portfolios; alphas are not investable estimates.
* The test assets are Fama-French's own size/book-to-market portfolios; high R-squared and small alphas are partly mechanical.
* Factor exposures are time-varying because weights change; a static beta is an average exposure.
* Fixed-lag HAC inference is asymptotic; finite-sample size distortions are possible with heavy-tailed monthly returns.
* Alpha is annualised arithmetically; compounding is ignored. Sharpe ratios and bootstrap inference are deferred to Phase 5.
