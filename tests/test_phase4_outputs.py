"""End-to-end Phase 4 outputs on the real data: coverage, common sample, schema, reproducibility, L=0 == HC0,
multiple-testing families, reconciliation."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("run_factor_regressions", ROOT / "scripts" / "run_factor_regressions.py")
RUN = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(RUN)


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    if not (ROOT / "data" / "processed" / "portfolios_25_size_bm_aligned.csv").exists():
        pytest.skip("processed data not present: download the data and run scripts/build_dataset.py (see README)")
    out = RUN.build_outputs()
    d1, d2 = tmp_path_factory.mktemp("run1"), tmp_path_factory.mktemp("run2")
    RUN.write_outputs(out, d1)
    out2 = RUN.build_outputs()
    RUN.write_outputs(out2, d2)
    return out, d1, d2, out2


def test_coverage_36_regressions_on_common_639_month_sample(built):
    out = built[0]
    s = out["tables"]["regression_summary"]
    assert len(s) == 36 and set(s.model) == set(RUN.MODELS) and s.strategy.nunique() == 9
    assert (s["nobs"] == 639).all()
    idx = out["rets"]["ew"].index
    assert all(r.index.equals(idx) for r in out["rets"].values())
    assert idx[0] == pd.Timestamp("1973-07-31") and idx[-1] == pd.Timestamp("2026-09-30")
    assert len(out["hist"].formation_dates) == 640 and out["hist"].formation_dates[-1] == pd.Timestamp("2026-09-30")
    assert out["max_reconciliation_error"] < 1e-12
    assert all(v >= 0 for v in out["hist"].fallback_windows.values())          # reported in the report, not hidden


def test_all_csvs_written_and_reproducible_byte_for_byte(built):
    _, d1, d2, _ = built
    for name in RUN.CSV_NAMES:
        a, b = (d1 / f"{name}.csv").read_bytes(), (d2 / f"{name}.csv").read_bytes()
        assert len(a) > 0 and a == b, name
    assert RUN.render_report(built[0]) == RUN.render_report(built[3])


def test_csv_schema_and_finite_values(built):
    _, d1, _, _ = built
    coef = pd.read_csv(d1 / "regression_coefficients.csv")
    assert {"strategy", "model", "term", "coef", "se_hac", "t_hac", "p_hac", "ci_low", "ci_high", "nobs", "lags"} <= set(coef.columns)
    assert len(coef) == 9 * sum(1 + len(v) for v in RUN.MODELS.values())
    assert np.isfinite(coef[["coef", "se_hac", "t_hac", "p_hac"]].to_numpy()).all()
    assert ((coef.p_hac >= 0) & (coef.p_hac <= 1)).all() and (coef.lags == 6).all()
    w = pd.read_csv(d1 / "strategy_weights.csv", index_col=0)
    assert w.shape == (640, 9 * 25) and np.isfinite(w.to_numpy()).all()
    r = pd.read_csv(d1 / "strategy_monthly_returns.csv", index_col=0)
    assert len(r) == 639 and np.isfinite(r.to_numpy()).all()
    for k in RUN.STRATEGY_SPECS:
        np.testing.assert_allclose(r[f"{k.key}__total_return"] - r[f"{k.key}__excess_return"], r["RF"], atol=1e-12)
    roll = pd.read_csv(d1 / "rolling_betas_ff5.csv")
    assert len(roll) == 9 * (639 - 120 + 1)


def test_lag_zero_without_correction_is_hc0(built):
    out = built[0]
    lag, coef = out["tables"]["lag_sensitivity"], out["tables"]["regression_coefficients"].set_index(["strategy", "model", "term"])
    h0 = lag[(lag.lags == 0) & (lag.correction == "none (HC0)")]
    assert len(h0) == 9 * sum(1 + len(v) for v in RUN.MODELS.values())
    for r in h0.itertuples():
        assert r.se_hac == pytest.approx(coef.loc[(r.strategy, r.model, r.term), "se_hc0"], rel=1e-12)
    h1 = lag[(lag.lags == 0) & (lag.correction == "T/(T-k) (HC1)")]
    assert (h1.se_hac.to_numpy() > h0.se_hac.to_numpy()).all()                # correction inflates SEs
    assert set(lag.lags) == {0, 3, 6, 12}
    base = lag[(lag.lags == 6)].set_index(["strategy", "model", "term"])["se_hac"]
    assert np.allclose(base.sort_index().to_numpy(), coef["se_hac"].sort_index().to_numpy(), rtol=1e-12)


def test_multiple_testing_families_and_raw_p_kept(built):
    mt = built[0]["tables"]["multiple_testing"]
    sizes = mt.groupby("family").size().to_dict()
    assert sizes == {"confirmatory_alpha_FF5": 4, "pairwise_headline_alpha_difference_FF5": 6,
                     "exploratory_alpha": 32, "exploratory_subperiod_alpha": 72}
    assert (mt.adjusted_p >= mt.raw_p - 1e-15).all() and (mt.adjusted_p <= 1).all()
    for fam, m in mt.groupby("family").method.unique().items():
        assert list(m) == (["Holm"] if fam in ("confirmatory_alpha_FF5", "pairwise_headline_alpha_difference_FF5")
                           else ["Benjamini-Yekutieli"])
    conf = mt[mt.family == "confirmatory_alpha_FF5"]
    assert set(conf.test) == set(RUN.HEADLINE_KEYS) and (conf.model == "FF5").all()
    expl = mt[mt.family == "exploratory_alpha"]
    assert not ((expl.test.isin(RUN.HEADLINE_KEYS)) & (expl.model == "FF5")).any()   # confirmatory tests not re-counted


def test_subperiod_results_cover_both_periods(built):
    sub = built[0]["tables"]["subperiod_results"]
    n = sub.groupby(["subperiod"]).nobs.unique()
    assert {k: list(v) for k, v in n.items()} == {"1973-07..1999-12": [318], "2000-01..2026-09": [321]}
    assert len(sub[sub.term == "alpha"]) == 72


def test_factor_contributions_reconcile_in_csv(built):
    c = built[0]["tables"]["factor_contributions"]
    g = c.groupby(["strategy", "model"])
    assert len(g) == 36
    assert np.allclose(g.contribution_annual.sum().to_numpy(), g.mean_excess_annual.first().to_numpy(), atol=1e-12)
