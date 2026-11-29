# Risk estimation and optimization (Phase 3)

Scope: estimators and weight construction only. No transaction costs, drift, backtests, performance, Sharpe ratios,
factor regressions or Newey-West (later phases).

## Inputs and conventions
- Assets: the 25 Size/BM portfolios. Series: **excess returns** = total return − RF (same month), in decimals.
- Formation windows: 120 completed monthly observations ending at each formation date; 640 dates (1973-06-30 …
  2026-09-30). The final date has no following realized month and is never treated as realized.
- μ = 12 × window mean of monthly excess returns. Σ = 12 × divide-by-T (maximum-likelihood) monthly covariance.
  Annualizing Σ by 12 assumes serially uncorrelated monthly returns.
- No look-ahead: `window_ending_at` slices rows ≤ the formation date and raises on short, gapped or NaN windows.
- No expected-return shrinkage.

## Covariance (`risk/covariance.py`)
Sample (divide-by-T) and Ledoit-Wolf (scikit-learn, shrinks toward (tr S / N)·I; the identity
LW = (1−δ)S + δ(tr S/N)I is verified on every call). Zero shrinkage reproduces the sample estimator exactly.
Every estimate is checked for finiteness, symmetry (rtol 1e-12) and positive definiteness; failure raises
`CovarianceError`. Nothing is repaired.

## Strategies (`optimization/strategies.py`)
All are long-only, fully invested, with a per-asset cap (10%). If cap·N < 1 the problem is infeasible and
`InfeasibleCapError` is raised; weights violating constraints by more than 1e-9 raise `ConstraintViolationError`
(only rounding-level noise ≤ 1e-9 is clipped, and the clip size is reported).
- **Equal weight:** 1/N.
- **Minimum variance:** min ½wᵀΣw.
- **Mean-variance:** max μᵀw − (λ/2)wᵀΣw, λ = 5 baseline, 2 and 10 sensitivities.
  Both QPs use SLSQP; optimality is verified by a scale-free KKT residual.
- **Risk parity:** equal component risk contributions via the Spinu convex program
  min ½yᵀΣy − (1/N)Σ ln yᵢ, w = y/Σy (damped Newton; raises if it does not converge).
  **Fallback:** if the exact solution has a weight above the cap, a capped least-squares fit of risk shares to 1/N is used.
  This is never silent: `RiskParityFallbackWarning` is emitted and the result records `fallback_used`, `fallback_reason`,
  `unconstrained_max_weight` and `rc_max_abs_deviation` (max |risk share − 1/N|).

## Risk contributions (`risk/contributions.py`)
σ = √(wᵀΣw); marginal = Σw/σ; component = w∘marginal; share = component/σ. Components sum to σ (Euler identity, checked).

## Tolerances
| Constant | Value | Use |
|---|---|---|
| CONSTRAINT_TOL | 1e-9 | weight sum / bounds |
| CAP_FEASIBILITY_TOL | 1e-12 | cap·N ≥ 1 |
| KKT_ACTIVE_TOL | 1e-8 | classifying active bounds |
| KKT pass threshold (tests, report) | 1e-6 | scale-free residual |
| Weights vs trust-constr (tests) | 1e-5 | measured reference-solver error ≤ 2.9e-6 |

## Validation
`pytest` (unit, closed-form, second-solver, no-look-ahead, reproducibility) and
`python scripts/validate_optimizers.py` → `results/optimizer_validation_report.md` (all 640 windows, both estimators).
