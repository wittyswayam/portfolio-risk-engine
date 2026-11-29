"""End-to-end Phase 5 outputs on the real data (small B for speed): coverage, reconciliation, schema, reproducibility,
family structure, config consistency, and that Phase 1-4 outputs are untouched by running the pipeline."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("run_backtest", ROOT / "scripts" / "run_backtest.py")
RUN = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(RUN)
B_TEST = 300


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    if not (ROOT / "data" / "processed" / "portfolios_25_size_bm_aligned.csv").exists():
        pytest.skip("processed data not present: download the data and run scripts/build_dataset.py (see README)")
    out = RUN.build_outputs(B=B_TEST)
    d1, d2 = tmp_path_factory.mktemp("r1"), tmp_path_factory.mktemp("r2")
    RUN.write_outputs(out, d1)
    out2 = RUN.build_outputs(B=B_TEST)
    RUN.write_outputs(out2, d2)
    return out, d1, d2, out2


def test_config_matches_script_constants():
    cfg = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text())["backtest"]
    from portfolio_engine.backtest.costs import BASELINE_BPS, SCENARIOS_BPS
    assert cfg["costs"]["baseline_bps"] == BASELINE_BPS and tuple(cfg["costs"]["scenarios_bps"]) == SCENARIOS_BPS
    assert cfg["bootstrap"]["replications"] == RUN.REPLICATIONS and cfg["bootstrap"]["seed"] == RUN.SEED
    assert tuple(cfg["bootstrap"]["sensitivity_blocks"]) == RUN.SENSITIVITY_BLOCKS
    assert tuple(cfg["bootstrap"]["se_bandwidth_sensitivity"]) == RUN.SE_LAG_SENSITIVITY
    assert cfg["tests"]["primary"]["family"] == [k for k in RUN.HEADLINE_KEYS if k != "ew"] and cfg["tests"]["primary"]["reference"] == RUN.PRIMARY_REF
    assert cfg["tests"]["exploratory"]["size"] == len(RUN.EXPLORATORY_KEYS) + len(RUN.EXPLORATORY_PAIRS)
    g0, g1, gs = cfg["break_even"]["grid_bps"]
    assert (RUN.BREAK_EVEN_GRID[0], RUN.BREAK_EVEN_GRID[-1], RUN.BREAK_EVEN_GRID[1] - RUN.BREAK_EVEN_GRID[0]) == (g0, g1, gs)
    assert cfg["benchmarks"] == ["market", "bh_ew", "cash"]


def test_sample_gross_reconciliation_and_series_coverage(built):
    out = built[0]
    assert len(out["idx"]) == 639 and out["idx"][0] == pd.Timestamp("1973-07-31") and out["idx"][-1] == pd.Timestamp("2026-09-30")
    assert out["p4diff"] < 1e-12
    if (ROOT / "results" / "factor_regression" / "strategy_monthly_returns.csv").exists():
        assert out["phase4_csv_diff"] < 1e-10       # compared only if scripts/run_factor_regressions.py was run
    else:
        assert np.isnan(out["phase4_csv_diff"])     # file not generated yet: the comparison is not made
    perf = out["tables"]["performance_metrics"]
    strat = perf[perf.kind == "strategy"]
    assert strat.series.nunique() == 9 and (strat.nobs == 639).all()
    assert sorted(strat.cost_bps.unique()) == [0.0, 5.0, 10.0, 25.0, 50.0, 100.0]
    assert len(strat) == 9 * 6 and set(strat.tier) == {"headline", "exploratory"}
    # net never exceeds gross, Sharpe falls with cost
    for k, g in strat.groupby("series"):
        g = g.sort_values("cost_bps")
        assert (np.diff(g.ann_geometric) < 0).all() and (np.diff(g.final_wealth) < 0).all()


def test_turnover_and_cost_tables(built):
    to = built[0]["tables"]["turnover_summary"]
    assert (to.initial_twt == 1.0).all() and (to.n_rebalances == 638).all()
    np.testing.assert_allclose(to.annual_twt, 2 * to.annual_owt, rtol=1e-12)
    ew = to[to.strategy == "ew"].iloc[0]
    assert 0.05 < ew.annual_owt < 0.2                                  # equal weight is NOT zero turnover (drift rebalancing)
    np.testing.assert_allclose(to["annual_rebalancing_cost_10bp"], 10 / 1e4 * to.annual_twt, rtol=1e-12)
    monthly = built[0]["tables"]["monthly_returns"]
    for k in RUN.KEYS:                                                   # gross - net identity from the CSV table
        np.testing.assert_allclose(monthly[f"{k}__gross"] - monthly[f"{k}__net_10bp"],
                                   10 / 1e4 * monthly[f"{k}__twt_start"] * (1 + monthly[f"{k}__gross"]), atol=1e-14)
        assert monthly[f"{k}__twt_start"].iloc[0] == 1.0


def test_families_and_adjustments(built):
    t = built[0]["tables"]["sharpe_difference_tests"]
    prim, expl = t[t.family == "primary_confirmatory"], t[t.family == "exploratory"]
    assert len(prim) == 3 and set(prim.strategy_a) == {"minvar_lw", "mv5_lw", "rp_lw"} and (prim.strategy_b == "ew").all()
    assert (prim.method == "Holm").all() and (prim.family_size == 3).all()
    assert len(expl) == 8 and (expl.method == "Benjamini-Yekutieli").all() and (expl.family_size == 8).all()
    assert set(expl.strategy_a[expl.strategy_b == "ew"]) == set(RUN.EXPLORATORY_KEYS)
    assert {(a, b) for a, b in zip(expl.strategy_a, expl.strategy_b) if b != "ew"} == set(RUN.EXPLORATORY_PAIRS)
    from portfolio_engine.regression.multiple_testing import by_adjust, holm_adjust
    np.testing.assert_allclose(prim.p_adjusted, holm_adjust(prim.p_raw.to_numpy()), atol=1e-15)
    np.testing.assert_allclose(expl.p_adjusted, by_adjust(expl.p_raw.to_numpy()), atol=1e-15)
    assert (t.p_adjusted >= t.p_raw - 1e-15).all() and t.p_raw.between(1 / (B_TEST + 1), 1).all()
    assert t.in_headline_pairwise_six.sum() == 6                         # 3 primary + 3 exploratory headline pairs
    assert (t.B == B_TEST).all() and (t.block_length == built[0]["b_sel"]).all()


def test_block_length_includes_all_required_series(built):
    bl = built[0]["tables"]["block_length_selection"]
    series = bl[bl.used_in_median].series
    assert len(series) == 2 * 9 + 2 * 2 + 3                              # x, x^2 for 9 strategies + 2 benchmarks, 3 influence series
    for k in ("minvar_lw", "mv5_lw", "rp_lw"):
        assert f"IF({k}-ew)" in set(series)
    used = bl[bl.used_in_median].block_length
    assert built[0]["b_sel"] == max(1, int(round(float(np.median(used)))))
    assert (used >= 1).all()


def test_break_even_and_sensitivity_tables(built):
    be, sens = built[0]["tables"]["break_even_costs"], built[0]["tables"]["bootstrap_sensitivity"]
    assert len(be) == 8 and set(be.classification) <= {"all_positive", "all_negative", "single_root", "multiple_roots", "touches_zero"}
    assert (be[be.classification == "single_root"].n_sign_changes == 1).all()
    b = built[0]["b_sel"]
    variants = set(sens.variant)
    assert {f"stationary b={x}" for x in (3, 6, 12, 24)} <= variants and any(v.startswith("circular") for v in variants)
    assert len(sens) == 3 * len(variants)


def test_outputs_reproducible_byte_for_byte_and_report_deterministic(built):
    out, d1, d2, out2 = built
    for name in RUN.CSV_NAMES:
        a, b = (d1 / f"{name}.csv").read_bytes(), (d2 / f"{name}.csv").read_bytes()
        assert len(a) > 0 and a == b, name
    assert RUN.render_report(out) == RUN.render_report(out2)


def test_csv_schema_and_missing_values(built):
    _, d1, _, _ = built
    m = pd.read_csv(d1 / "monthly_returns.csv", index_col=0)
    assert len(m) == 639 and np.isfinite(m.to_numpy()).all()
    w = pd.read_csv(d1 / "wealth_drawdown.csv", index_col=0)
    assert len(w) == 640 and w.index[0] == "1973-06-30" and (w.filter(like="__wealth").iloc[0] == 1.0).all()
    assert (w.filter(like="__drawdown") <= 1e-15).all().all()
    perf = pd.read_csv(d1 / "performance_metrics.csv")
    assert {"sharpe", "ann_vol_total", "ann_vol_excess", "max_drawdown", "ann_geometric", "tracking_error_vs_ew"} <= set(perf.columns)
    cash = perf[perf.series == "cash"].iloc[0]
    assert np.isnan(cash.sharpe) and np.isnan(cash.calmar)                                     # zero excess volatility / zero drawdown
    core = perf[perf.kind == "strategy"][["ann_arithmetic", "ann_geometric", "ann_vol_total", "ann_vol_excess", "sharpe", "sortino",
                                          "max_drawdown", "calmar", "final_wealth"]]
    assert np.isfinite(core.to_numpy()).all()

def test_running_the_pipeline_leaves_phase4_outputs_untouched():
    import subprocess
    r = subprocess.run(["git", "status", "--porcelain", "--", "results/factor_regression", "src/portfolio_engine/regression",
                        "src/portfolio_engine/attribution", "data"], cwd=ROOT, capture_output=True, text=True)
    assert r.stdout.strip() == ""
