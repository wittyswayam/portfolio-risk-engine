#!/usr/bin/env python3
"""Phase 4: run all nine strategy series against all four factor models and write the CSVs and
results/factor_regression_report.md. Every number is computed here from the repository data; nothing is hardcoded.

Pipeline: Phase 3 weights (frozen code) -> frictionless monthly returns r_{t+1} = w_t' R_total,t+1 (639 months)
-> excess = total - RF (once) -> OLS + Newey-West (L=6, T/(T-k), t(T-k)) on CAPM / FF3-style / FF5 / FF5+Mom
-> contributions, lag sensitivity, pairwise alpha differences, multiple-testing adjustments, subperiods, rolling betas.

Usage: python scripts/run_factor_regressions.py [--out-dir results/factor_regression] [--report PATH]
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

from portfolio_engine.attribution.contributions import attribute  # noqa: E402
from portfolio_engine.attribution.factors import load_factor_panel  # noqa: E402
from portfolio_engine.attribution.strategy_returns import realized_strategy_returns  # noqa: E402
from portfolio_engine.attribution.weights import (EXPLORATORY_KEYS, HEADLINE_KEYS, STRATEGY_SPECS,  # noqa: E402
                                                   compute_weight_history)
from portfolio_engine.data.loader import load_aligned_returns  # noqa: E402
from portfolio_engine.regression.models import (BASELINE_LAGS, BASELINE_MODEL, MODELS, PERIODS_PER_YEAR,  # noqa: E402
                                                coefficient_table, fit_difference, fit_factor_model,
                                                rolling_factor_regressions, subperiod_slice, summary_row)
from portfolio_engine.regression.multiple_testing import by_adjust, holm_adjust  # noqa: E402

PROCESSED = ROOT / "data" / "processed"
SENSITIVITY_LAGS = (0, 3, 6, 12)
SUBPERIODS = (("1973-07..1999-12", "1973-07-31", "1999-12-31"), ("2000-01..2026-09", "2000-01-31", "2026-09-30"))
ROLLING_WINDOW = 120
EXPECTED_MONTHS = 639
LABEL = {s.key: s.label for s in STRATEGY_SPECS}
CSV_NAMES = ["strategy_weights", "strategy_monthly_returns", "regression_coefficients", "regression_summary",
             "factor_contributions", "pairwise_alpha_differences", "multiple_testing", "lag_sensitivity",
             "subperiod_results", "rolling_betas_ff5"]


def build_outputs(processed_dir: Path = PROCESSED) -> dict:
    """Compute every output table from the full Phase 3 formation schedule."""
    aligned = load_aligned_returns(processed_dir)
    panel = load_factor_panel(processed_dir, aligned.total.index)
    hist = compute_weight_history(aligned.total, aligned.rf)
    keys = [s.key for s in STRATEGY_SPECS]

    # ---- strategy return series (frictionless)
    rets = {k: realized_strategy_returns(hist.weights[k], aligned.total, aligned.rf) for k in keys}
    idx = rets[keys[0]].index
    for k in keys:
        if not rets[k].index.equals(idx):
            raise RuntimeError("strategy return indices differ")
    if len(idx) != EXPECTED_MONTHS:
        raise RuntimeError(f"expected {EXPECTED_MONTHS} realised months, found {len(idx)}")
    factors = panel.factors.loc[idx]
    returns_wide = pd.concat([panel.rf.loc[idx].rename("RF")] +
                             [rets[k][["total_return", "excess_return"]].add_prefix(f"{k}__") for k in keys], axis=1)
    weights_wide = pd.concat([hist.weights[k].add_prefix(f"{k}/") for k in keys], axis=1)
    weights_wide.index.name = "formation_date"

    # ---- full-sample regressions: 9 strategies x 4 models, Newey-West L=6
    fits = {(k, m): fit_factor_model(rets[k]["excess_return"], factors, m, strategy=k, lags=BASELINE_LAGS)
            for k in keys for m in MODELS}
    coef = pd.concat([coefficient_table(f) for f in fits.values()], ignore_index=True)
    summary = pd.DataFrame([summary_row(f) for f in fits.values()])
    contrib_rows, recon = [], 0.0
    for (k, m), f in fits.items():
        a = attribute(f, factors)
        recon = max(recon, a.reconciliation_error)
        t = a.table.copy()
        t.insert(0, "model", m)
        t.insert(0, "strategy", k)
        t["mean_excess_annual"] = a.mean_excess_annual
        t["explained_sum"] = a.explained_sum
        t["reconciliation_error"] = a.reconciliation_error
        contrib_rows.append(t)
    contrib = pd.concat(contrib_rows, ignore_index=True)

    # ---- lag sensitivity. L=0 without correction is exactly White/HC0; every L also carries the T/(T-k) correction
    # (L=0 with correction is HC1). Both variants are reported and labelled.
    lag_rows = []
    for k in keys:
        for m in MODELS:
            for L in SENSITIVITY_LAGS:
                variants = [("T/(T-k)", True)] if L > 0 else [("none (HC0)", False), ("T/(T-k) (HC1)", True)]
                for label, small in variants:
                    t = coefficient_table(fit_factor_model(rets[k]["excess_return"], factors, m, strategy=k, lags=L,
                                                           small_sample=small))
                    t = t[["strategy", "model", "lags", "term", "coef", "se_hac", "t_hac", "p_hac", "ci_low", "ci_high"]].copy()
                    t.insert(3, "correction", label)
                    lag_rows.append(t)
    lag = pd.concat(lag_rows, ignore_index=True)

    # ---- pairwise alpha differences among the headline strategies (FF5)
    pair_rows = []
    for a, b in itertools.combinations(HEADLINE_KEYS, 2):
        f = fit_difference(rets[a]["excess_return"], rets[b]["excess_return"], factors, BASELINE_MODEL, label=f"{a} - {b}")
        pair_rows.append({"strategy_a": a, "strategy_b": b, "model": BASELINE_MODEL, "nobs": f.nobs,
                          "alpha_diff_monthly": f.alpha_monthly, "alpha_diff_annual": f.alpha_annual,
                          "se_annual": PERIODS_PER_YEAR * float(f.hac.se[0]), "t_hac": float(f.hac.t[0]),
                          "p_raw": float(f.hac.p[0]), "ci_low_annual": PERIODS_PER_YEAR * float(f.hac.ci_low[0]),
                          "ci_high_annual": PERIODS_PER_YEAR * float(f.hac.ci_high[0]),
                          "r2": f.ols.r2})
    pairs = pd.DataFrame(pair_rows)
    pairs["p_holm"] = holm_adjust(pairs["p_raw"].to_numpy())

    # ---- subperiods (L=6, same specification; descriptive and unadjusted)
    sub_rows = []
    for name, s, e in SUBPERIODS:
        f_sub = subperiod_slice(factors, s, e)
        for k in keys:
            y_sub = subperiod_slice(rets[k]["excess_return"], s, e)
            for m in MODELS:
                t = coefficient_table(fit_factor_model(y_sub, f_sub, m, strategy=k, lags=BASELINE_LAGS))
                t.insert(2, "subperiod", name)
                sub_rows.append(t)
    sub = pd.concat(sub_rows, ignore_index=True)

    # ---- multiple testing
    conf = [(k, BASELINE_MODEL, float(fits[(k, BASELINE_MODEL)].hac.p[0])) for k in HEADLINE_KEYS]
    p_conf = holm_adjust([c[2] for c in conf])
    mt = [{"family": "confirmatory_alpha_FF5", "test": k, "model": m, "raw_p": p, "adjusted_p": adj, "method": "Holm",
           "family_size": len(conf)} for (k, m, p), adj in zip(conf, p_conf)]
    p_pair = pairs["p_holm"].to_numpy()
    mt += [{"family": "pairwise_headline_alpha_difference_FF5", "test": f"{r.strategy_a} - {r.strategy_b}",
            "model": BASELINE_MODEL, "raw_p": r.p_raw, "adjusted_p": r.p_holm, "method": "Holm", "family_size": len(pairs)}
           for r in pairs.itertuples()]
    expl = [(k, m, float(fits[(k, m)].hac.p[0])) for k in keys for m in MODELS
            if not (k in HEADLINE_KEYS and m == BASELINE_MODEL)]
    p_expl = by_adjust([e[2] for e in expl])
    mt += [{"family": "exploratory_alpha", "test": k, "model": m, "raw_p": p, "adjusted_p": adj,
            "method": "Benjamini-Yekutieli", "family_size": len(expl)} for (k, m, p), adj in zip(expl, p_expl)]
    # subperiod alpha tests: exploratory family, Benjamini-Yekutieli (descriptive; raw p retained)
    sub_alpha = sub[sub.term == "alpha"].reset_index(drop=True)
    p_sub = by_adjust(sub_alpha["p_hac"].to_numpy())
    mt += [{"family": "exploratory_subperiod_alpha", "test": f"{r.strategy} [{r.subperiod}]", "model": r.model,
            "raw_p": r.p_hac, "adjusted_p": adj, "method": "Benjamini-Yekutieli", "family_size": len(sub_alpha)}
           for r, adj in zip(sub_alpha.itertuples(), p_sub)]
    mtdf = pd.DataFrame(mt)
    mtdf["adjusted_p_below_0.05"] = mtdf["adjusted_p"] < 0.05

    # ---- rolling 120-month FF5 estimates (exploratory)
    roll = pd.concat([rolling_factor_regressions(rets[k]["excess_return"], factors, BASELINE_MODEL, ROLLING_WINDOW, k)
                      for k in keys], ignore_index=True)

    return dict(aligned=aligned, panel=panel, hist=hist, rets=rets, factors=factors, fits=fits, keys=keys,
                tables={"strategy_weights": weights_wide, "strategy_monthly_returns": returns_wide,
                        "regression_coefficients": coef, "regression_summary": summary,
                        "factor_contributions": contrib, "pairwise_alpha_differences": pairs,
                        "multiple_testing": mtdf, "lag_sensitivity": lag, "subperiod_results": sub,
                        "rolling_betas_ff5": roll},
                max_reconciliation_error=recon)


def write_outputs(out: dict, out_dir: Path) -> dict[str, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, df in out["tables"].items():
        p = out_dir / f"{name}.csv"
        df.to_csv(p, index=name in ("strategy_weights", "strategy_monthly_returns"), float_format="%.12g")
        paths[name] = p
    return paths


# ----------------------------------------------------------------------------- report
def g(x, d=3):
    return "nan" if pd.isna(x) else f"{x:.{d}g}"


def pct(x, d=2):
    return "nan" if pd.isna(x) else f"{100 * x:.{d}f}%"


def render_report(out: dict) -> str:
    T = out["tables"]
    summ, coef, contrib, pairs, mt = (T["regression_summary"], T["regression_coefficients"], T["factor_contributions"],
                                      T["pairwise_alpha_differences"], T["multiple_testing"])
    keys, idx = out["keys"], out["rets"][out["keys"][0]].index
    L = []
    a = L.append
    a("# Factor Regression Report (Phase 4)\n")
    a("Generated by `scripts/run_factor_regressions.py`; every figure is computed from the repository data at run time and the file "
      "contains no timestamps. Factor contributions are **descriptive statistical decompositions, not causal explanations**; alpha is "
      "'return not explained by the chosen factors', not evidence of skill. Strategy returns are **frictionless** (no costs, drift or turnover).\n")

    a("## 1. Setup and verification\n")
    a("| Item | Value |\n|---|---|")
    a(f"| Strategy series | {len(keys)} ({len(HEADLINE_KEYS)} headline/confirmatory, {len(EXPLORATORY_KEYS)} exploratory) |")
    a(f"| Factor models | {', '.join(MODELS)} (FF3-style uses SMB/HML from the FF5 2x3 file, not an official FF3 dataset) |")
    a(f"| Regressions fitted (full sample) | {len(out['fits'])} = {len(keys)} × {len(MODELS)} |")
    a(f"| Formation dates / realised months | {len(out['hist'].formation_dates)} / {len(idx)} (final formation date "
      f"{out['hist'].formation_dates[-1].date()} has no following month and is excluded) |")
    a(f"| Evaluation sample | {idx[0].date()} to {idx[-1].date()}, {len(idx)} months, identical for every strategy and model: "
      f"{bool((summ['nobs'] == len(idx)).all())} |")
    a("| Return construction | r_{t+1} = w_t' R_total,t+1; excess = total − RF_{t+1} (RF subtracted once); factors used as published |")
    a(f"| Inference | OLS; Newey-West (Bartlett, L={BASELINE_LAGS}), covariance × T/(T−k), t critical values with T−k df; 95% CIs |")
    a(f"| Risk-parity fallback uses in weight construction | {sum(out['hist'].fallback_windows.values())} |")
    a(f"| Max attribution reconciliation error (annualised) | {g(out['max_reconciliation_error'])} |")
    a("| Alpha annualisation | 12 × monthly alpha (arithmetic) |\n")

    def row_of(k, m):
        return summ[(summ.strategy == k) & (summ.model == m)].iloc[0]

    a(f"## 2. Headline strategies — {BASELINE_MODEL} baseline (confirmatory)\n")
    a("Alpha is annualised; SE, t and p are Newey-West. `p Holm` adjusts the four confirmatory alphas jointly (raw p retained).\n")
    a("| Strategy | Alpha (ann.) | HAC SE | t | p raw | p Holm | 95% CI | R² | Adj. R² | Resid. vol (ann.) | Appraisal ratio | Mean excess (ann.) | Vol excess (ann.) |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    conf_mt = mt[mt.family == "confirmatory_alpha_FF5"].set_index("test")
    for k in HEADLINE_KEYS:
        r = row_of(k, BASELINE_MODEL)
        a(f"| {LABEL[k]} | {pct(r.alpha_annual)} | {pct(r.alpha_se_hac_annual)} | {g(r.alpha_t_hac)} | {g(r.alpha_p_hac)} | "
          f"{g(conf_mt.loc[k, 'adjusted_p'])} | [{pct(r.alpha_ci_low_annual)}, {pct(r.alpha_ci_high_annual)}] | {r.r2:.4f} | {r.adj_r2:.4f} | "
          f"{pct(r.resid_vol_annual)} | {g(r.appraisal_ratio)} | {pct(r.mean_excess_annual)} | {pct(r.vol_excess_annual)} |")
    a("")
    a("### Factor exposures (FF5, headline): beta (HAC t-statistic)\n")
    terms = list(MODELS[BASELINE_MODEL])
    a("| Strategy | " + " | ".join(terms) + " |\n|---|" + "---|" * len(terms))
    for k in HEADLINE_KEYS:
        c = coef[(coef.strategy == k) & (coef.model == BASELINE_MODEL)].set_index("term")
        a(f"| {LABEL[k]} | " + " | ".join(f"{c.loc[t, 'coef']:.3f} ({c.loc[t, 't_hac']:.1f})" for t in terms) + " |")
    a("")
    a("### Factor contributions to average excess return (FF5, headline, annualised; descriptive)\n")
    a("Contribution = beta × (12 × mean factor return over the sample). Mean excess return = alpha + sum of contributions. "
      "No standard errors are reported for contributions (see Limitations).\n")
    comps = ["alpha", *terms]
    a("| Strategy | " + " | ".join(comps) + " | Sum | Mean excess (ann.) | Reconciliation error |\n|---|" + "---|" * (len(comps) + 3))
    for k in HEADLINE_KEYS:
        c = contrib[(contrib.strategy == k) & (contrib.model == BASELINE_MODEL)].set_index("component")
        a(f"| {LABEL[k]} | " + " | ".join(pct(c.loc[t, "contribution_annual"]) for t in comps) +
          f" | {pct(c['explained_sum'].iloc[0])} | {pct(c['mean_excess_annual'].iloc[0])} | {g(c['reconciliation_error'].iloc[0])} |")
    a("")

    a("## 3. Headline strategies across the four models\n")
    a("Alpha (annualised) with HAC t-statistic and adjusted R². Only the FF5 alphas are confirmatory; alphas under the other models are exploratory.\n")
    a("| Strategy | " + " | ".join(f"{m} alpha (t)" for m in MODELS) + " | " + " | ".join(f"{m} adj. R²" for m in MODELS) + " |\n|---|" + "---|" * (2 * len(MODELS)))
    for k in HEADLINE_KEYS:
        rs = {m: row_of(k, m) for m in MODELS}
        a(f"| {LABEL[k]} | " + " | ".join(f"{pct(rs[m].alpha_annual)} ({rs[m].alpha_t_hac:.2f})" for m in MODELS) + " | " +
          " | ".join(f"{rs[m].adj_r2:.4f}" for m in MODELS) + " |")
    a("")

    a("## 4. Pairwise alpha differences among headline strategies (FF5, confirmatory)\n")
    a("Regression of the return difference on the FF5 factors; the intercept is the alpha difference (A − B). Holm adjustment over the six pairs.\n")
    a("| A | B | Alpha difference (ann.) | HAC SE | t | p raw | p Holm | 95% CI |\n|---|---|---|---|---|---|---|---|")
    for r in pairs.itertuples():
        a(f"| {LABEL[r.strategy_a]} | {LABEL[r.strategy_b]} | {pct(r.alpha_diff_annual)} | {pct(r.se_annual)} | {g(r.t_hac)} | "
          f"{g(r.p_raw)} | {g(r.p_holm)} | [{pct(r.ci_low_annual)}, {pct(r.ci_high_annual)}] |")
    a("")

    a("## 5. Exploratory results (not confirmatory evidence)\n")
    ex = mt[mt.family == "exploratory_alpha"]
    a(f"All {len(ex)} remaining alpha tests (nine strategies × four models, excluding the four confirmatory FF5 headline alphas) form one family, "
      f"adjusted with Benjamini-Yekutieli (valid under arbitrary dependence). Adjusted p < 0.05 in {int(ex['adjusted_p_below_0.05'].sum())} of {len(ex)} tests. "
      "Raw p-values are shown alongside.\n")
    a("| Strategy | Model | Tier | Alpha (ann.) | t | p raw | p BY |\n|---|---|---|---|---|---|---|")
    for r in ex.itertuples():
        s_ = row_of(r.test, r.model)
        tier = "headline" if r.test in HEADLINE_KEYS else "exploratory"
        a(f"| {LABEL[r.test]} | {r.model} | {tier} | {pct(s_.alpha_annual)} | {g(s_.alpha_t_hac)} | {g(r.raw_p)} | {g(r.adjusted_p)} |")
    a("")

    a("## 6. Sensitivity (descriptive, unadjusted)\n")
    a("### Newey-West lag sensitivity — FF5 alpha t-statistic (headline)\n")
    lag = T["lag_sensitivity"]
    lags = sorted(lag["lags"].unique())
    a("| Strategy | " + " | ".join(f"L={l}" for l in lags) + " |\n|---|" + "---|" * len(lags))
    for k in HEADLINE_KEYS:
        v = lag[(lag.strategy == k) & (lag.model == BASELINE_MODEL) & (lag.term == "alpha") &
                (lag.correction != "T/(T-k) (HC1)")].set_index("lags")["t_hac"]   # L=0 -> HC0
        a(f"| {LABEL[k]} | " + " | ".join(f"{v[l]:.2f}" for l in lags) + " |")
    a("\nL = 0 is shown uncorrected (White/HC0); the T/(T−k)-corrected L = 0 variant (HC1) and all lags × models are in `lag_sensitivity.csv` (column `correction`).\n")
    a("### Subperiods — FF5 alpha (annualised) and HAC t-statistic (headline)\n")
    sub = T["subperiod_results"]
    names = [s[0] for s in SUBPERIODS]
    a("| Strategy | " + " | ".join(f"{n} alpha (t), n" for n in names) + " |\n|---|" + "---|" * len(names))
    for k in HEADLINE_KEYS:
        cells = []
        for n in names:
            r = sub[(sub.strategy == k) & (sub.model == BASELINE_MODEL) & (sub.subperiod == n) & (sub.term == "alpha")].iloc[0]
            cells.append(f"{pct(PERIODS_PER_YEAR * r.coef)} ({r.t_hac:.2f}), {int(r.nobs)}")
        a(f"| {LABEL[k]} | " + " | ".join(cells) + " |")
    a("\nSubperiod results do not change the full-sample baseline; the subperiod alpha tests form their own Benjamini-Yekutieli family in `multiple_testing.csv` (exploratory).\n")
    a(f"### Rolling {ROLLING_WINDOW}-month FF5 exposures (exploratory CSV `rolling_betas_ff5.csv`; min / median / max over windows, headline)\n")
    roll = T["rolling_betas_ff5"]
    fcols = list(MODELS[BASELINE_MODEL])
    a("| Strategy | Windows | " + " | ".join(fcols) + " |\n|---|---|" + "---|" * len(fcols))
    for k in HEADLINE_KEYS:
        r = roll[roll.strategy == k]
        a(f"| {LABEL[k]} | {len(r)} | " + " | ".join(f"{r[c].min():.2f} / {r[c].median():.2f} / {r[c].max():.2f}" for c in fcols) + " |")
    a("")

    a("## 7. Limitations\n")
    for s_ in [
        "Strategy returns are frictionless gross returns on academic Fama-French portfolios (no costs, taxes, drift or capacity limits); alphas are not investable estimates.",
        "The test assets are Fama-French's own size/book-to-market portfolios, whose sorts help define SMB and HML; high R² and small alphas are partly mechanical. Results are an exposure decomposition, not evidence of skill.",
        "The FF3-style model takes SMB/HML from the FF5 2x3 file; it is not the published FF3 dataset.",
        "Exposures vary over time because weights change; a static beta is an average exposure (see the subperiod and rolling results).",
        "Contributions are arithmetic and descriptive (average exposure × average factor premium over this sample). No contribution standard errors are reported because a fixed-factor-mean delta method would understate uncertainty and no joint method was implemented.",
        "Alpha is annualised arithmetically (×12); compounding is ignored.",
        "HAC inference uses a fixed lag (L = 6); finite-sample size distortions are possible and the lag sensitivity is shown above. L = 0 is reported both as HC0 (uncorrected) and HC1.",
        "Only the four FF5 headline alphas and the six headline pairwise differences are confirmatory. Everything else is exploratory; subperiod and lag results are unadjusted and descriptive.",
        "HAC t-statistics with heavy-tailed monthly returns are asymptotic; 639 observations are used per regression.",
    ]:
        a(f"- {s_}")
    a("")
    return "\n".join(L) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(ROOT / "results" / "factor_regression"))
    ap.add_argument("--report", default=str(ROOT / "results" / "factor_regression_report.md"))
    args = ap.parse_args()
    out = build_outputs()
    paths = write_outputs(out, Path(args.out_dir))
    rp = Path(args.report)
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(render_report(out))
    print(f"wrote {len(paths)} CSVs to {args.out_dir} and {rp}; {len(out['fits'])} regressions; "
          f"{len(out['rets'][out['keys'][0]])} months; max reconciliation error {out['max_reconciliation_error']:.2e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
