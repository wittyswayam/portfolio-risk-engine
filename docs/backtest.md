# Phase 5: performance evaluation and backtesting

Scope: gross and net performance of the nine Phase 3/4 strategy series under drift-aware monthly-rebalanced accounting,
stylised proportional-cost scenarios, benchmarks, and bootstrap inference. Phase 1-4 code, data and outputs are unchanged
(Phase 3 weights are recomputed by calling the frozen code; Phase 4 gross returns are used as a reconciliation target).
This is **not** live or paper trading, and the returns are on academic Fama-French portfolios that are not directly investable.

## 1. Timeline and accounting

Formation dates `d_0 … d_639` carry targets `w_0 … w_639`. Realised month `j = 1…639` runs `d_{j-1} → d_j` and holds `w_{j-1}`
(primary timing, as in Phase 3/4: the signal at the close of month t uses data through t only, is executed at that close and is
held during t+1). The final target `w_639` has no holding month and is never traded.

```
gross return         r^g_j = held_j' R_j
drifted weights      w~_j  = held_j o (1 + R_j) / (1 + r^g_j)
trade at end of j    D     = held_{j+1} - w~_j                       (j = 1 … 638: the 638 rebalances)
initial investment   D_0   = held_1 - 0  (cash): buys 1, sells 0
Buys = Σ D⁺, Sells = Σ D⁻ ; two-way turnover TWT = Buys + Sells ; one-way OWT = max(Buys, Sells)
```

For every rebalance both sides are fully invested, so Buys = Sells and OWT = TWT/2. For the initial purchase TWT = OWT = 1 (one
side only); it is reported separately (`turnover_summary.initial_twt`) and excluded from recurring-turnover statistics, which
average the 638 rebalances and are annualised ×12. Equal Weight is **not** zero-turnover: monthly rebalancing back to 1/25 trades away
the drift (about 10% one-way per year in this sample).

## 2. Transaction costs (scenarios, not observed costs)

Cost is proportional and uniform across the 25 portfolios; `c` is per dollar traded per side. The dataset has no spreads or
market-impact information, so asset-specific costs are not modelled. Scenarios: 0, 5, 10 (baseline), 25, 50, 100 bp.

Pro-rata fee convention, for one trade with pre-trade value `V`, drifted weights `w~`, target `w`:

```
dollar trades   D$_i = V (w_i - w~_i)            fee F = c Σ|D$_i| = κ V ,  κ = c·TWT
post-trade      V_post = V - F = (1 - κ) V        holdings h_i = (1 - κ) V w_i  =>  h_i / V_post = w_i  (exactly)
net return      r^n_j = (1 - κ_{j-1}) (1 + r^g_j) - 1
```

The fee is a debit from the account, not an additional trade: it creates no turnover and no further fee, and costs are applied
once, as the factor `(1 - κ)`. Month j is charged for the trade that enables it (executed at its start), so 639 months carry 639
costs (initial purchase + 638 rebalances); no liquidation cost is charged. The exact alternative (fee charged on trades sized to
land exactly on `V_post·w`, solved by bisection on a strictly decreasing function) differs at order `c²`; the validation report
measures the gap on all 639 trades per strategy.

## 3. Metrics (`backtest/metrics.py`)

`r` = monthly total return (gross or net); `x = r − RF` = monthly excess return (RF subtracted once).

| Metric | Definition |
|---|---|
| Annualised arithmetic / geometric return | `12·mean(r)` ; `Π(1+r)^(12/T) − 1` |
| **Annualised volatility** | `√12·std(r, ddof=1)` on **total** returns |
| Excess-return volatility | `√12·std(x, ddof=1)` (reported separately) |
| Sharpe | `√12·mean(x)/std(x, ddof=1)` on **excess** returns |
| Downside deviation / Sortino | `√(12·mean(min(x,0)²))` (MAR = RF; divisor T) ; `12·mean(x)/downside deviation` |
| Wealth, max drawdown, Calmar | `W_0 = 1`, `W_t = Π(1+r)`; `min_t W_t / max(1, max_{s≤t} W_s) − 1` ; geometric return / \|MDD\| |
| Tracking error, information ratio | `√12·std(r − r_b)` ; `12·mean(r − r_b)/TE` |

**Total-return vs excess-return volatility.** Volatility describes the risk of the portfolio's total return. The Sharpe ratio and the
downside measures describe return above cash, so they use the excess series. The two volatilities differ only by the
variability of the risk-free rate (RF is small and slowly moving, so they are very close, but not identical). Net metrics use the
same functions on net returns; drawdown and wealth use only past data.

## 4. Benchmarks

Monthly-rebalanced equal weight is the headline `ew` strategy. Additional benchmarks (gross, no costs, constructed only from
existing data): `market` (Mkt−RF + RF, not a basket of the 25 portfolios), `bh_ew` (equal-weight buy-and-hold) and `cash` (RF).
The 25 portfolios and the factors share Fama-French construction, so comparisons with the market series are partly mechanical.

## 5. Statistical inference

* **Resampling unit:** the calendar month. One `B × T` index matrix (stationary bootstrap, B = 10,000) per block length, the **same
  matrix for every strategy, benchmark and RF series**. Seeds derive from one `SeedSequence`.
* **Common block length (one documented rule):** Politis-White (2004) estimates with the Patton-Politis-White (2009) correction,
  stationary-bootstrap version, computed for `x` and `x²` of every strategy and return-based benchmark **and** the influence-function
  series of the three primary differences; the common length is `round(median)` of all estimates, minimum 1. When the estimated lag
  `m̂` is 0 (no significant autocorrelation) the estimator gives `b = 1` (an iid bootstrap); this is a possible, reported outcome.
  Sensitivity: stationary at 3, 6, 12, 24 and a circular-block cross-check at the selected length. The Phase 4 HAC lag (6) is unrelated.
* **Influence function.** `SR = μ/√(γ−μ²)`, `μ = E[x]`, `γ = E[x²]`: `ψ_t = (γ/v^{3/2})(x_t−μ) − (μ/(2v^{3/2}))(x_t²−γ)`, `v = γ−μ²`. For a
  paired difference the series is `ψ^a_t − ψ^b_t`; its Bartlett long-run variance divided by T is the variance of the estimated
  difference. This is why it belongs in the block-length selection: it is the series whose dependence determines the standard error
  of the primary comparisons.
* **Primary test** (three headline strategies vs Equal Weight, net 10 bp): H0 `SR_i − SR_EW = 0`, two-sided. `t = D/se`,
  `D = SR_i − SR_EW` (ddof = 1 Sharpe), `se = √(LRV_Bartlett(ψ_i − ψ_EW)/T)` with the Newey-West (1994) bandwidth `⌊4(T/100)^{2/9}⌋ = 6`
  (a standard-error bandwidth, not the block length; sensitivity 3 and 12). Bootstrap `t*_b = (D*_b − D)/se*_b` (null imposed by
  centring); `p = (1 + #{|t*| ≥ |t|})/(B + 1)`; percentile-t 95% CI. **Holm** over the three p-values.
* **Exploratory family (eight tests):** the three non-Equal-Weight headline pairs and the five exploratory strategies vs Equal Weight,
  Benjamini-Yekutieli. The six headline pairwise comparisons are flagged in `sharpe_difference_tests.csv`; the three that involve Equal
  Weight are the primary tests and are not re-adjusted.
* **Individual metrics:** 95% percentile intervals (Sharpe, geometric return, total-return volatility, Sortino, maximum drawdown). The
  drawdown interval is indicative only (block resampling breaks drawdown paths). Turnover and costs are deterministic given the weights
  and carry no intervals.

## 6. Break-even cost

`g_i(c) = SR^net_i(c) − SR^net_EW(c)` on a 1 bp grid over 0-100 bp (cross-checked on 0.1 bp). Sign changes are counted; each strictly
sign-changing bracket is refined by bisection (continuity holds while volatility > 0 and `1 + r_net > 0`). Classes: `all_positive`,
`all_negative`, `single_root`, `multiple_roots` (all roots and the positive intervals listed, no single break-even stated),
`touches_zero`. Monotonicity is reported, never assumed; uniqueness is claimed only at grid resolution; roots beyond 100 bp are reported
as "none in range".

## 7. Delayed execution (exploratory robustness)

Signal at `d_t`, trade at `d_{t+1}`: month j holds the target of `d_{j-2}` (638 months; the primary series is shown on the same
months). It is a robustness check, not a re-specification of any strategy, and is never used to select or tune one.

## 8. Commands and outputs

```
python scripts/run_backtest.py               # CSVs in results/backtest/ + results/backtest_report.md
python scripts/validate_backtest_engine.py   # results/backtest_validation_report.md (exit code 1 on a failed check)
python -m pytest
```

CSVs: `monthly_returns`, `wealth_drawdown`, `performance_metrics`, `turnover_summary`, `cost_scenarios`, `break_even_costs`,
`block_length_selection`, `bootstrap_metric_ci`, `sharpe_difference_tests`, `multiple_testing`, `bootstrap_sensitivity`,
`delayed_execution`. Outputs contain no timestamps and are reproduced byte for byte (tested).

## 9. Limitations

Academic, hindsight-built portfolios with annual internal reconstitution (costs excluded); uniform stylised costs; same-close
signal and execution; limited power of Sharpe-difference tests; asymptotic bootstrap inference; single-path drawdown statistics; nine
configurations examined across Phases 4-5 (forking paths for exploratory results).
