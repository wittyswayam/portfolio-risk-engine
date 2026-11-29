#!/usr/bin/env python3
"""Phase 5: gross / net performance, turnover, costs, benchmarks, bootstrap uncertainty and Sharpe comparisons.

Pipeline: Phase 3 weights (frozen code, recomputed) -> drift-aware accounting (primary timing = Phase 3/4) -> gross returns
(reconciled to Phase 4) -> net returns for each cost scenario -> metrics -> common block length (Politis-White over strategy,
benchmark and influence series) -> ONE stationary-bootstrap index matrix shared by every series -> tests (Holm primary,
Benjamini-Yekutieli exploratory), CIs, sensitivities, break-even scans -> delayed-execution robustness (exploratory).
Cost levels are stylised SCENARIOS, not observed costs. Nothing is tuned.

Usage: python scripts/run_backtest.py [--out-dir results/backtest] [--report PATH] [--replications 10000]
"""
from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from portfolio_engine.attribution.factors import load_factor_panel  # noqa: E402
from portfolio_engine.attribution.strategy_returns import realized_strategy_returns  # noqa: E402
from portfolio_engine.attribution.weights import (EXPLORATORY_KEYS, HEADLINE_KEYS, STRATEGY_SPECS,  # noqa: E402
                                                   compute_weight_history)
from portfolio_engine.backtest import accounting as A  # noqa: E402
from portfolio_engine.backtest import benchmarks as BM  # noqa: E402
from portfolio_engine.backtest import bootstrap as BS  # noqa: E402
from portfolio_engine.backtest import comparison as CP  # noqa: E402
from portfolio_engine.backtest import metrics as M  # noqa: E402
from portfolio_engine.backtest.costs import BASELINE_BPS, SCENARIOS_BPS  # noqa: E402
from portfolio_engine.data.loader import load_aligned_returns  # noqa: E402
from portfolio_engine.risk import expected_returns as E  # noqa: E402

PROCESSED = ROOT / "data" / "processed"
SEED = 20261126
REPLICATIONS = 10000
SENSITIVITY_BLOCKS = (3, 6, 12, 24)
SE_LAG_SENSITIVITY = (3, 12)
BREAK_EVEN_GRID = np.arange(0.0, 100.0 + 1e-9, 1.0)
BREAK_EVEN_FINE_GRID = np.arange(0.0, 100.0 + 1e-9, 0.1)
EXPECTED_MONTHS = 639
LABEL = {s.key: s.label for s in STRATEGY_SPECS}
TIER = {s.key: s.tier for s in STRATEGY_SPECS}
KEYS = [s.key for s in STRATEGY_SPECS]
NET_SCENARIOS = tuple(c for c in SCENARIOS_BPS if c > 0)
CSV_NAMES = ["monthly_returns", "wealth_drawdown", "performance_metrics", "turnover_summary", "cost_scenarios",
             "break_even_costs", "block_length_selection", "bootstrap_metric_ci", "sharpe_difference_tests",
             "multiple_testing", "bootstrap_sensitivity", "delayed_execution"]
PRIMARY_REF = "ew"
EXPLORATORY_PAIRS = [("minvar_lw", "mv5_lw"), ("minvar_lw", "rp_lw"), ("mv5_lw", "rp_lw")]


def col(c: float) -> str:
    return f"net_{int(c)}bp"


def build_outputs(processed_dir: Path = PROCESSED, B: int = REPLICATIONS, seed: int = SEED) -> dict:
    aligned = load_aligned_returns(processed_dir)
    panel = load_factor_panel(processed_dir, aligned.total.index)
    window = E.WINDOW_MONTHS
    hist = compute_weight_history(aligned.total, aligned.rf)
    bench = BM.benchmark_returns(aligned.total, aligned.rf, panel.factors, window)
    idx = bench.index
    rf = aligned.rf.loc[idx].to_numpy()
    if len(idx) != EXPECTED_MONTHS:
        raise RuntimeError(f"expected {EXPECTED_MONTHS} realised months, found {len(idx)}")

    # ---- accounting; gross returns must equal the Phase 4 series exactly
    acc, p4diff = {}, 0.0
    for k in KEYS:
        held, R, i2 = A.primary_holdings(hist.weights[k], aligned.total, window)
        acc[k] = A.run_accounting(held, R, i2)
        p4 = realized_strategy_returns(hist.weights[k], aligned.total, aligned.rf)["total_return"].to_numpy()
        p4diff = max(p4diff, float(np.abs(p4 - acc[k].gross).max()))
    if p4diff > 1e-12:
        raise RuntimeError(f"gross returns differ from Phase 4 by {p4diff:.2e}")
    phase4_csv_diff = float("nan")
    p4csv = ROOT / "results" / "factor_regression" / "strategy_monthly_returns.csv"
    if p4csv.exists():
        old = pd.read_csv(p4csv, index_col=0, parse_dates=True)
        phase4_csv_diff = max(float(np.abs(old[f"{k}__total_return"].to_numpy() - acc[k].gross).max()) for k in KEYS)
        if phase4_csv_diff > 1e-10:
            raise RuntimeError(f"gross returns differ from the committed Phase 4 CSV by {phase4_csv_diff:.2e}")

    series = {}                                     # (name, basis) -> monthly total-return array
    for k in KEYS:
        series[(k, "gross")] = acc[k].gross
        for c in NET_SCENARIOS:
            series[(k, col(c))] = acc[k].net(c)
    for b in ("market", "bh_ew", "cash"):
        series[(b, "gross")] = bench[b].to_numpy()

    # ---- monthly returns table
    cols = {"RF": rf}
    for b in ("market", "bh_ew", "cash"):
        cols[f"bench__{b}"] = bench[b].to_numpy()
    for k in KEYS:
        cols[f"{k}__gross"] = acc[k].gross
        for c in NET_SCENARIOS:
            cols[f"{k}__{col(c)}"] = series[(k, col(c))]
        cols[f"{k}__twt_start"] = acc[k].twt_start
    monthly = pd.DataFrame(cols, index=idx)
    monthly.index.name = "date"

    # ---- wealth and drawdown (baseline net and gross)
    d0 = aligned.total.index[window - 1]
    widx = pd.DatetimeIndex([d0]).append(idx)
    wd = {}
    for name, basis in [(k, b) for k in KEYS for b in ("gross", col(BASELINE_BPS))] + [(b, "gross") for b in ("market", "bh_ew")]:
        r = series[(name, basis)]
        wd[f"{name}__{basis}__wealth"] = M.wealth(r)
        wd[f"{name}__{basis}__drawdown"] = M.drawdown_series(r)
    wealth = pd.DataFrame(wd, index=widx)
    wealth.index.name = "date"

    # ---- performance metrics
    perf_rows = []
    for (name, basis), r in series.items():
        kind = "strategy" if name in KEYS else "benchmark"
        ref = {"ew": series[(PRIMARY_REF, basis if kind == "strategy" else "gross")], "market": series[("market", "gross")]}
        row = M.metric_row(r, rf, ref)
        row.update({"series": name, "kind": kind, "tier": TIER.get(name, "benchmark"), "basis": "gross" if basis == "gross" else "net",
                    "cost_bps": 0.0 if basis == "gross" else float(basis.split("_")[1][:-2])})
        perf_rows.append(row)
    perf = pd.DataFrame(perf_rows)
    lead = ["series", "kind", "tier", "basis", "cost_bps"]
    perf = perf[lead + [c for c in perf.columns if c not in lead]]

    # ---- turnover and costs
    to_rows = []
    for k in KEYS:
        a = acc[k]
        row = {"strategy": k, "tier": TIER[k], "initial_twt": a.initial_twt, "n_rebalances": len(a.rebalance_twt),
               "mean_owt_monthly": a.rebalance_owt.mean(), "annual_owt": 12 * a.rebalance_owt.mean(),
               "mean_twt_monthly": a.rebalance_twt.mean(), "annual_twt": 12 * a.rebalance_twt.mean(), "max_owt_monthly": a.rebalance_owt.max()}
        for c in NET_SCENARIOS:
            row[f"initial_cost_{int(c)}bp"] = c / 1e4 * a.initial_twt
            row[f"annual_rebalancing_cost_{int(c)}bp"] = 12 * c / 1e4 * a.rebalance_twt.mean()
        to_rows.append(row)
    turnover = pd.DataFrame(to_rows)

    ew_a = acc[PRIMARY_REF]
    cs_rows = []
    for k in KEYS:
        for c in SCENARIOS_BPS:
            net = acc[k].net(c)
            cs_rows.append({"strategy": k, "tier": TIER[k], "cost_bps": c, "sharpe_net": M.sharpe(net - rf),
                            "sharpe_change_vs_gross": M.sharpe(net - rf) - M.sharpe(acc[k].gross - rf),
                            "sharpe_gap_vs_ew": CP.sharpe_gap(acc[k].gross, acc[k].twt_start, ew_a.gross, ew_a.twt_start, rf, c)
                            if k != PRIMARY_REF else float("nan"),
                            "ann_geometric_net": M.ann_geometric(net), "max_drawdown_net": M.max_drawdown(net)})
    cost_sc = pd.DataFrame(cs_rows)

    # ---- break-even costs (Sharpe gap vs equal weight); monotonicity is reported, not assumed
    be_rows = []
    for k in KEYS:
        if k == PRIMARY_REF:
            continue
        f = lambda c, k=k: CP.sharpe_gap(acc[k].gross, acc[k].twt_start, ew_a.gross, ew_a.twt_start, rf, c)  # noqa: E731
        coarse, fine = CP.break_even(f, BREAK_EVEN_GRID), CP.break_even(f, BREAK_EVEN_FINE_GRID)
        be_rows.append({"strategy": k, "tier": TIER[k], "classification": coarse["classification"],
                        "break_even_bps": ";".join(f"{r:.6f}" for r in coarse["roots_bps"]), "n_sign_changes": coarse["n_sign_changes"],
                        "monotone_on_grid": coarse["monotone_on_grid"], "unique_at_grid_resolution": coarse["unique_at_grid_resolution"],
                        "gap_at_0bp": coarse["gap_at_start"], "gap_at_100bp": coarse["gap_at_end"],
                        "positive_intervals_bps": ";".join(f"{a}-{b}" for a, b in coarse["positive_intervals_bps"]),
                        "fine_grid_classification": fine["classification"], "fine_grid_n_sign_changes": fine["n_sign_changes"],
                        "fine_grid_roots_bps": ";".join(f"{r:.6f}" for r in fine["roots_bps"])})
    breakeven = pd.DataFrame(be_rows)

    # ---- common block length: Politis-White over x, x^2 of strategies/benchmarks and the primary influence series
    xb = BASELINE_BPS
    xs = {k: series[(k, col(xb))] - rf for k in KEYS}
    xs["bench_market"] = bench["market"].to_numpy() - rf
    xs["bench_bh_ew"] = bench["bh_ew"].to_numpy() - rf
    sel = {}
    for n, x in xs.items():
        sel[f"{n}:x"], sel[f"{n}:x2"] = x, x ** 2
    for k in HEADLINE_KEYS:
        if k != PRIMARY_REF:
            sel[f"IF({k}-{PRIMARY_REF})"] = BS.influence_difference(xs[k], xs[PRIMARY_REF])
    b_sel, b_median, bl_tab = BS.select_common_block_length(sel)
    bl_tab["group"] = ["influence_difference" if s.startswith("IF(") else ("x_squared" if s.endswith(":x2") else "x") for s in bl_tab.series]
    bl_tab["used_in_median"] = True
    summary_rows = [{"series": "MEDIAN (raw)", "block_length": b_median, "group": "selection", "used_in_median": False},
                    {"series": "SELECTED common b (rounded, min 1)", "block_length": float(b_sel), "group": "selection", "used_in_median": False}]
    for g in ("x", "x_squared", "influence_difference"):
        summary_rows.append({"series": f"median of group {g}", "block_length": float(bl_tab[bl_tab.group == g].block_length.median()),
                             "group": "selection", "used_in_median": False})
    bl_tab = pd.concat([bl_tab, pd.DataFrame(summary_rows)], ignore_index=True)

    # ---- one index matrix per block length, shared by every series
    T = len(idx)
    ss = np.random.SeedSequence(seed)
    kids = ss.spawn(len(SENSITIVITY_BLOCKS) + 2)
    idx_main = BS.stationary_indices(T, B, b_sel, np.random.default_rng(kids[0]))
    idx_sens = {b: BS.stationary_indices(T, B, b, np.random.default_rng(kids[1 + j])) for j, b in enumerate(SENSITIVITY_BLOCKS)}
    idx_circ = BS.circular_block_indices(T, B, b_sel, np.random.default_rng(kids[-1]))

    # ---- hypothesis tests at the baseline cost
    def test(a, b, ix=idx_main, se_lags=None):
        return BS.paired_sharpe_test(xs[a], xs[b], ix, se_lags)

    primary = [(k, PRIMARY_REF) for k in HEADLINE_KEYS if k != PRIMARY_REF]
    expl = [(k, PRIMARY_REF) for k in EXPLORATORY_KEYS] + EXPLORATORY_PAIRS
    res = {pair: test(*pair) for pair in primary + expl}
    p_prim = CP.adjust_primary([res[p]["p"] for p in primary])
    p_expl = CP.adjust_exploratory([res[p]["p"] for p in expl])
    six = {(a, b) for a, b in itertools.combinations(HEADLINE_KEYS, 2)}
    trows = []
    for fam, pairs, adj, method in (("primary_confirmatory", primary, p_prim, "Holm"),
                                    ("exploratory", expl, p_expl, "Benjamini-Yekutieli")):
        for pair, pa in zip(pairs, adj):
            r = res[pair]
            trows.append({"family": fam, "strategy_a": pair[0], "strategy_b": pair[1], "cost_bps": xb, "sr_a": r["sr_a"], "sr_b": r["sr_b"],
                          "delta_sharpe": r["delta"], "se": r["se"], "t": r["t"], "p_raw": r["p"], "p_adjusted": pa, "method": method,
                          "family_size": len(pairs), "ci_low": r["ci_low"], "ci_high": r["ci_high"], "B": r["B"], "block_length": b_sel,
                          "se_lags": r["se_lags"], "in_headline_pairwise_six": (pair in six) or ((pair[1], pair[0]) in six)})
    tests = pd.DataFrame(trows)
    mt = tests[["family", "strategy_a", "strategy_b", "p_raw", "p_adjusted", "method", "family_size"]].copy()
    mt["adjusted_below_0.05"] = mt.p_adjusted < 0.05

    # ---- sensitivity of the three primary tests (raw p; descriptive)
    srows = []
    def add(variant, ix, se_lags=None):
        for pair in primary:
            r = test(*pair, ix=ix, se_lags=se_lags)
            srows.append({"variant": variant, "strategy_a": pair[0], "strategy_b": pair[1], "delta_sharpe": r["delta"], "se": r["se"], "t": r["t"],
                          "p_raw": r["p"], "ci_low": r["ci_low"], "ci_high": r["ci_high"], "B": r["B"], "se_lags": r["se_lags"]})
    add(f"stationary b={b_sel} (selected)", idx_main)
    for b in SENSITIVITY_BLOCKS:
        add(f"stationary b={b}", idx_sens[b])
    add(f"circular block b={b_sel} (cross-check)", idx_circ)
    for L in SE_LAG_SENSITIVITY:
        add(f"stationary b={b_sel}, SE bandwidth L={L}", idx_main, L)
    sens = pd.DataFrame(srows)

    # ---- bootstrap percentile intervals of individual metrics (same resampled months for series and RF)
    ci_frames = []
    for name, basis in [(k, b) for k in KEYS for b in ("gross", col(xb))] + [("market", "gross"), ("bh_ew", "gross")]:
        t = BS.bootstrap_metric_ci(series[(name, basis)], rf, idx_main)
        t.insert(0, "basis", "gross" if basis == "gross" else "net")
        t.insert(0, "series", name)
        t["cost_bps"] = 0.0 if basis == "gross" else xb
        ci_frames.append(t)
    metric_ci = pd.concat(ci_frames, ignore_index=True)

    # ---- delayed execution (exploratory): separate series, separate sample (638 months)
    dl_rows = []
    for k in KEYS:
        held, Rd, di = A.delayed_holdings(hist.weights[k], aligned.total, window)
        ad = A.run_accounting(held, Rd, di)
        rf_d = rf[1:]
        for variant, gross, twt, nrebal in (("primary_same_638_months", acc[k].gross[1:], acc[k].twt_start[1:], len(acc[k].twt_start) - 2),
                                            ("delayed_execution", ad.gross, ad.twt_start, len(ad.rebalance_twt))):
            net = (1 - xb / 1e4 * twt) * (1 + gross) - 1
            # primary restricted to months 2..639: every trade is a rebalance; delayed: the first trade is the initial purchase
            ann_twt = 12 * float(np.mean(twt if variant == "primary_same_638_months" else twt[1:]))
            for basis, r in (("gross", gross), ("net", net)):
                dl_rows.append({"strategy": k, "tier": TIER[k], "variant": variant, "basis": basis, "cost_bps": 0.0 if basis == "gross" else xb,
                                "nobs": len(r), "sharpe": M.sharpe(r - rf_d), "ann_geometric": M.ann_geometric(r), "ann_vol_total": M.ann_vol(r),
                                "max_drawdown": M.max_drawdown(r), "annual_twt_rebalancing": ann_twt})
    delayed = pd.DataFrame(dl_rows)

    return dict(aligned=aligned, panel=panel, hist=hist, acc=acc, bench=bench, idx=idx, rf=rf, series=series, b_sel=b_sel, b_median=b_median,
                B=B, seed=seed, p4diff=p4diff, phase4_csv_diff=phase4_csv_diff,
                tables={"monthly_returns": monthly, "wealth_drawdown": wealth, "performance_metrics": perf, "turnover_summary": turnover,
                        "cost_scenarios": cost_sc, "break_even_costs": breakeven, "block_length_selection": bl_tab,
                        "bootstrap_metric_ci": metric_ci, "sharpe_difference_tests": tests, "multiple_testing": mt,
                        "bootstrap_sensitivity": sens, "delayed_execution": delayed})


def write_outputs(out: dict, out_dir: Path) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, df in out["tables"].items():
        p = out_dir / f"{name}.csv"
        df.to_csv(p, index=name in ("monthly_returns", "wealth_drawdown"), float_format="%.12g")
        paths[name] = p
    return paths


# ----------------------------------------------------------------------------- report
def g(x, d=3):
    return "nan" if pd.isna(x) else f"{x:.{d}g}"


def pct(x, d=2):
    return "nan" if pd.isna(x) else f"{100 * x:.{d}f}%"


def render_report(out: dict) -> str:
    T = out["tables"]
    perf, to, tests, sens, bl, be, cs, ci, dl = (T["performance_metrics"], T["turnover_summary"], T["sharpe_difference_tests"],
                                                 T["bootstrap_sensitivity"], T["block_length_selection"], T["break_even_costs"],
                                                 T["cost_scenarios"], T["bootstrap_metric_ci"], T["delayed_execution"])
    idx = out["idx"]
    L = []
    a = L.append
    a("# Performance Evaluation and Backtest Report (Phase 5)\n")
    a("Generated by `scripts/run_backtest.py`; all figures are computed from the repository data at run time (no timestamps). "
      "Returns are on **academic Fama-French portfolios** (hindsight-built, annually reconstituted, no internal trading costs) and are "
      "**not directly investable**. Transaction costs are **stylised scenarios, not observed costs**. Nothing was tuned; exploratory "
      "configurations are never promoted to headline status.\n")
    a("## 1. Setup and conventions\n")
    a("| Item | Value |\n|---|---|")
    a(f"| Realised months | {len(idx)} ({idx[0].date()} to {idx[-1].date()}), identical for every series |")
    a(f"| Timing (primary, as Phase 3/4) | target formed with data through month-end t, executed at that close, held during t+1, rebalanced monthly to target |")
    a(f"| Gross returns | w_t' R_total,t+1; reconciled to Phase 4 (max abs. difference in code {out['p4diff']:.1e}; vs committed Phase 4 CSV {g(out['phase4_csv_diff'])}) |")
    a("| Costs | proportional, uniform, per $ traded per side; cost = c x two-way turnover; charged to the month the trade enables; initial purchase charged and reported separately; no liquidation cost |")
    a(f"| Scenarios (bp) | {', '.join(str(int(c)) for c in SCENARIOS_BPS)}; baseline {int(BASELINE_BPS)} bp |")
    a("| Turnover | one-way = max(buys, sells) = half of two-way for rebalances; drift-aware; mean over 638 rebalances, annualised x12 |")
    a("| Volatility | annualised volatility uses TOTAL returns; Sharpe, Sortino and downside deviation use EXCESS returns (r − RF); the two volatilities differ only through RF variability |")
    a(f"| Bootstrap | stationary, B = {out['B']:,}, seed {out['seed']}, common mean block length b = {out['b_sel']} (median {g(out['b_median'])} of Politis-White estimates), the same resampled months for every series and RF |\n")

    def row(k, basis, cost=None):
        q = perf[(perf.series == k) & (perf.basis == basis)]
        if cost is not None:
            q = q[q.cost_bps == cost]
        return q.iloc[0]

    def table(keys, title):
        a(f"### {title}\n")
        a("| Strategy | Basis | Ann. arith. | Ann. geom. | Ann. vol (total) | Sharpe | Sortino | Max DD | Calmar | Final wealth | Ann. one-way turnover |")
        a("|---|---|---|---|---|---|---|---|---|---|---|")
        for k in keys:
            t_ = to[to.strategy == k].iloc[0]
            for basis, cost in (("gross", None), ("net", BASELINE_BPS)):
                r = row(k, basis, cost)
                a(f"| {LABEL[k]} | {'gross' if basis == 'gross' else f'net {int(BASELINE_BPS)} bp'} | {pct(r.ann_arithmetic)} | {pct(r.ann_geometric)} | "
                  f"{pct(r.ann_vol_total)} | {r.sharpe:.3f} | {r.sortino:.3f} | {pct(r.max_drawdown)} | {g(r.calmar)} | {r.final_wealth:.1f} | {pct(t_.annual_owt)} |")
        a("")

    a("## 2. Headline strategies (confirmatory tier)\n")
    table(HEADLINE_KEYS, "Gross vs net performance")
    a("### Benchmarks (gross; no costs)\n")
    a("| Benchmark | Ann. arith. | Ann. geom. | Ann. vol (total) | Sharpe | Max DD | Final wealth |\n|---|---|---|---|---|---|---|")
    for b, lab in (("market", "Market (Mkt−RF + RF)"), ("bh_ew", "Equal-weight buy-and-hold (25 portfolios)"), ("cash", "Cash (RF)")):
        r = row(b, "gross")
        a(f"| {lab} | {pct(r.ann_arithmetic)} | {pct(r.ann_geometric)} | {pct(r.ann_vol_total)} | {g(r.sharpe)} | {pct(r.max_drawdown)} | {r.final_wealth:.1f} |")
    a("\nThe monthly-rebalanced equal-weight portfolio is the headline Equal Weight strategy. The market series is not a basket of the 25 portfolios, and the portfolios and the factors share Fama-French construction, so comparisons with it are partly mechanical.\n")

    a("### Net Sharpe ratio by cost scenario\n")
    scs = list(SCENARIOS_BPS)
    a("| Strategy | " + " | ".join(f"{int(c)} bp" for c in scs) + " | Annual rebalancing cost at 10 bp |\n|---|" + "---|" * (len(scs) + 1))
    for k in HEADLINE_KEYS:
        v = cs[cs.strategy == k].set_index("cost_bps")["sharpe_net"]
        a(f"| {LABEL[k]} | " + " | ".join(f"{v[c]:.3f}" for c in scs) + f" | {pct(to[to.strategy == k].iloc[0]['annual_rebalancing_cost_10bp'], 3)} |")
    a("\nInitial purchase cost (one-off, TWT = 1): " + ", ".join(f"{int(c)} bp -> {c / 100:.2f}% of the initial investment" for c in NET_SCENARIOS) + ".\n")

    a("## 3. Primary statistical comparisons (confirmatory)\n")
    a(f"H0: net Sharpe ratio (10 bp) equals that of Equal Weight; two-sided studentised stationary bootstrap, B = {out['B']:,}, b = {out['b_sel']}. "
      "Holm adjustment over these three tests. Raw p-values are retained. Differences are in annualised Sharpe units.\n")
    a("| Strategy vs Equal Weight | Sharpe (strategy) | Sharpe (EW) | Difference | SE | t | p raw | p Holm | 95% CI |\n|---|---|---|---|---|---|---|---|---|")
    for r in tests[tests.family == "primary_confirmatory"].itertuples():
        a(f"| {LABEL[r.strategy_a]} | {r.sr_a:.3f} | {r.sr_b:.3f} | {r.delta_sharpe:.3f} | {r.se:.3f} | {r.t:.2f} | {g(r.p_raw)} | {g(r.p_adjusted)} | [{r.ci_low:.3f}, {r.ci_high:.3f}] |")
    prim = tests[tests.family == "primary_confirmatory"]
    a(f"\nHolm-adjusted p < 0.05 in {int((prim.p_adjusted < 0.05).sum())} of {len(prim)} primary tests. With roughly 53 years of monthly data and Sharpe differences of this size, limited power is expected; "
      "a non-rejection is not evidence of equal performance.\n")

    a("## 4. Exploratory results (not confirmatory evidence)\n")
    a("Eight tests (three non-Equal-Weight headline pairs and five exploratory strategies versus Equal Weight), Benjamini-Yekutieli. "
      "The six headline pairwise comparisons are displayed in `sharpe_difference_tests.csv` (`in_headline_pairwise_six`); the three involving Equal Weight are the primary tests above and are not re-adjusted.\n")
    a("| A | B | Difference (A − B) | SE | p raw | p BY | 95% CI |\n|---|---|---|---|---|---|---|")
    for r in tests[tests.family == "exploratory"].itertuples():
        a(f"| {LABEL[r.strategy_a]} | {LABEL[r.strategy_b]} | {r.delta_sharpe:.3f} | {r.se:.3f} | {g(r.p_raw)} | {g(r.p_adjusted)} | [{r.ci_low:.3f}, {r.ci_high:.3f}] |")
    ex = tests[tests.family == "exploratory"]
    a(f"\nBY-adjusted p < 0.05 in {int((ex.p_adjusted < 0.05).sum())} of {len(ex)} tests.\n")
    table(EXPLORATORY_KEYS, "Exploratory strategies: gross vs net")

    a("## 5. Individual-metric uncertainty (95% percentile intervals; headline, baseline cost)\n")
    a("Intervals describe sampling uncertainty under the stationary bootstrap. The maximum-drawdown interval is indicative only because block resampling breaks drawdown paths.\n")
    a("| Strategy | Basis | Sharpe | Ann. geom. | Ann. vol (total) | Sortino | Max DD |\n|---|---|---|---|---|---|---|")
    for k in HEADLINE_KEYS:
        for basis in ("gross", "net"):
            q = ci[(ci.series == k) & (ci.basis == basis)].set_index("metric")
            f = lambda m, pc=False: (f"{pct(q.loc[m, 'estimate'])} [{pct(q.loc[m, 'ci_low'])}, {pct(q.loc[m, 'ci_high'])}]" if pc  # noqa: E731
                                     else f"{q.loc[m, 'estimate']:.3f} [{q.loc[m, 'ci_low']:.3f}, {q.loc[m, 'ci_high']:.3f}]")
            a(f"| {LABEL[k]} | {basis} | {f('sharpe')} | {f('ann_geometric', True)} | {f('ann_vol_total', True)} | {f('sortino')} | {f('max_drawdown', True)} |")
    a("")

    a("## 6. Block-length selection and bootstrap sensitivity\n")
    a(f"Politis-White (Patton-Politis-White corrected) stationary-bootstrap block lengths were estimated for {int(bl.used_in_median.sum())} series: x and x² for every strategy and return-based benchmark, and the "
      f"influence-function series of the three primary Sharpe differences. Common b = round(median) = {out['b_sel']} (median {g(out['b_median'])}). "
      "The Phase 4 HAC lag (6) is not used for this. Per-series values are in `block_length_selection.csv`.\n")
    a("| Group | Median block length |\n|---|---|")
    for gname in ("x", "x_squared", "influence_difference"):
        a(f"| {gname} | {bl[bl.series == f'median of group {gname}'].block_length.iloc[0]:.2f} |")
    a("\nPrimary tests (raw p, unadjusted) under alternative block lengths and a circular-block cross-check:\n")
    a("| Variant | " + " | ".join(f"{LABEL[k]} p" for k in HEADLINE_KEYS if k != PRIMARY_REF) + " |\n|---|" + "---|" * 3)
    for v in sens.variant.unique():
        q = sens[sens.variant == v].set_index("strategy_a")
        a(f"| {v} | " + " | ".join(g(q.loc[k, 'p_raw']) for k in HEADLINE_KEYS if k != PRIMARY_REF) + " |")
    a("")

    a("## 7. Break-even costs versus Equal Weight\n")
    a("Cost at which the net Sharpe ratio equals Equal Weight's (both under the same cost). Monotonicity is checked, not assumed; "
      "uniqueness is claimed only at grid resolution (1 bp, cross-checked on a 0.1 bp grid). Range examined: 0 to 100 bp.\n")
    a("| Strategy | Tier | Classification | Break-even (bp) | Sign changes | Monotone on grid | Gap at 0 bp | Gap at 100 bp | 0.1 bp grid: class / roots |\n|---|---|---|---|---|---|---|---|---|")
    for r in be.itertuples():
        a(f"| {LABEL[r.strategy]} | {r.tier} | {r.classification} | {r.break_even_bps if isinstance(r.break_even_bps, str) and r.break_even_bps else 'none in range'} | "
          f"{r.n_sign_changes} | {r.monotone_on_grid} | {r.gap_at_0bp:.4f} | {r.gap_at_100bp:.4f} | {r.fine_grid_classification} / {r.fine_grid_n_sign_changes} |")
    a("")

    a("## 8. Delayed execution (exploratory robustness; not a re-specification)\n")
    a("Signal formed at d_t is executed at d_{t+1}; month j holds the target of d_{j−2}. The first realised month has no earlier target, so the delayed series has 638 months; "
      "the primary series is shown on the same 638 months. Baseline cost, headline strategies.\n")
    a("| Strategy | Variant | Basis | Sharpe | Ann. geom. | Max DD | Ann. rebalancing two-way turnover |\n|---|---|---|---|---|---|---|")
    for k in HEADLINE_KEYS:
        for v in ("primary_same_638_months", "delayed_execution"):
            for basis in ("gross", "net"):
                r = dl[(dl.strategy == k) & (dl.variant == v) & (dl.basis == basis)].iloc[0]
                a(f"| {LABEL[k]} | {v} | {basis} | {r.sharpe:.3f} | {pct(r.ann_geometric)} | {pct(r.max_drawdown)} | {g(r.annual_twt_rebalancing)} |")
    a("")

    a("## 9. Limitations\n")
    for s_ in [
        "Academic portfolios: hindsight construction, annual reconstitution costs excluded, no capacity limits. Net results remain optimistic.",
        "Costs are uniform stylised scenarios; real costs differ widely across size portfolios and over time. No asset-level spreads or market impact are available in the data.",
        "Signal and execution use the same month-end close (idealisation); the delayed-execution table is the only timing robustness examined.",
        "Sharpe-difference tests have limited power over this sample; failure to reject does not show equal performance. Nine configurations were examined in Phase 4 and Phase 5; exploratory results carry forking-path risk.",
        "Block-length selection is data-driven and the bootstrap is asymptotic; the null-calibration evidence is in `results/backtest_validation_report.md` and is limited by Monte Carlo precision.",
        "Maximum drawdown and Calmar are single-path statistics; bootstrap intervals for drawdown are indicative only.",
        "Market benchmark returns come from the factor file and are not a basket of the 25 test portfolios.",
    ]:
        a(f"- {s_}")
    a("")
    return "\n".join(L) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(ROOT / "results" / "backtest"))
    ap.add_argument("--report", default=str(ROOT / "results" / "backtest_report.md"))
    ap.add_argument("--replications", type=int, default=REPLICATIONS)
    args = ap.parse_args()
    out = build_outputs(B=args.replications)
    paths = write_outputs(out, Path(args.out_dir))
    rp = Path(args.report)
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(render_report(out))
    print(f"wrote {len(paths)} CSVs to {args.out_dir} and {rp}; {len(out['series'])} series; {len(out['idx'])} months; "
          f"b={out['b_sel']} (median {out['b_median']:.2f}); B={out['B']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
