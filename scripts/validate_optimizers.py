#!/usr/bin/env python3
"""Run every Phase 3 estimator and optimizer on all 640 formation windows and write
results/optimizer_validation_report.md.

Every number in the report is computed here from the processed repository data; nothing is hardcoded.
No returns are realized, no performance is computed, and no portfolio is held (that is Phase 5+).

Usage:  python scripts/validate_optimizers.py [--cap 0.10] [--report results/optimizer_validation_report.md]
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import time
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from portfolio_engine.data.loader import load_aligned_returns  # noqa: E402
from portfolio_engine.optimization import strategies as S  # noqa: E402
from portfolio_engine.risk import covariance as C  # noqa: E402
from portfolio_engine.risk import expected_returns as E  # noqa: E402
from portfolio_engine.risk.contributions import risk_decomposition  # noqa: E402

PROCESSED = ROOT / "data" / "processed"
LAMBDAS = (2.0, 5.0, 10.0)
ESTIMATORS = ("ledoit_wolf", "sample")
STRATEGIES = ("equal_weight", "min_variance", "mean_variance_l2", "mean_variance_l5", "mean_variance_l10", "risk_parity")
KKT_STRATEGIES = ("min_variance", "mean_variance_l2", "mean_variance_l5", "mean_variance_l10")
KKT_PASS = 1e-6          # documented tolerance, see tests/test_strategies.py
RP_EXACT = 1e-9          # equal-risk deviation expected when the Spinu solution is feasible


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_window(win: pd.DataFrame, mu: np.ndarray, cap: float):
    """Return per-estimator covariance diagnostics and per-strategy records. Failures are recorded, never hidden."""
    out, failures = [], []
    n = win.shape[1]
    for est in ESTIMATORS:
        try:
            if est == "sample":
                monthly, delta = C.sample_covariance(win), 0.0
            else:
                monthly, delta = C.ledoit_wolf_covariance(win)
            diag = C.validate_covariance(monthly)                 # raises if asymmetric / not PD
            cov = C.annualize_covariance(monthly)
        except Exception as exc:                                  # noqa: BLE001 - recorded, then reported
            failures.append((est, "covariance", type(exc).__name__, str(exc)))
            continue
        cinfo = dict(est=est, delta=delta, cond=diag.condition_number, min_eig=diag.min_eigenvalue,
                     asym=diag.asymmetry)
        calls = {
            "equal_weight": lambda: S.equal_weight(n, cap),
            "min_variance": lambda: S.minimum_variance(cov, cap),
            "mean_variance_l2": lambda: S.mean_variance(mu, cov, cap, 2.0),
            "mean_variance_l5": lambda: S.mean_variance(mu, cov, cap, 5.0),
            "mean_variance_l10": lambda: S.mean_variance(mu, cov, cap, 10.0),
            "risk_parity": lambda: S.risk_parity(cov, cap),
        }
        recs = {}
        for name, call in calls.items():
            try:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    r = call()
                w = r.weights
                rec = dict(converged=bool(r.converged), iters=r.iterations, sum_err=abs(w.sum() - 1.0),
                           min_w=float(w.min()), max_w=float(w.max()), cleanup=r.cleanup,
                           n_active_cap=int((w >= cap - 1e-8).sum()), n_zero=int((w <= 1e-8).sum()),
                           fallback=bool(r.fallback_used), fallback_reason=r.fallback_reason,
                           warned_fallback=any(issubclass(c.category, S.RiskParityFallbackWarning) for c in caught),
                           other_warnings=[str(c.message) for c in caught
                                           if not issubclass(c.category, S.RiskParityFallbackWarning)],
                           weights=w)
                if name in KKT_STRATEGIES:
                    q, c = (S.minimum_variance_problem(cov) if name == "min_variance"
                            else S.mean_variance_problem(mu, cov, float(name.split("_l")[1])))
                    rec["kkt"] = S.kkt_residual(w, q, c, cap)
                if name == "risk_parity":
                    d = risk_decomposition(w, cov)                # recomputed independently of the optimizer's own report
                    rec["rc_dev"] = float(np.abs(d.share - 1.0 / n).max())
                    rec["rc_dev_reported"] = r.rc_max_abs_deviation
                    rec["rc_sum_err"] = abs(d.component.sum() - d.volatility) / d.volatility
                    rec["unc_max_w"] = r.unconstrained_max_weight
                recs[name] = rec
            except Exception as exc:                              # noqa: BLE001
                failures.append((est, name, type(exc).__name__, str(exc)))
        out.append((cinfo, recs))
    return out, failures


def run_all(ex: pd.DataFrame, dates: pd.DatetimeIndex, cap: float):
    rows, fails = [], []
    for end in dates:
        win = E.window_ending_at(ex, end)
        mu = E.expected_excess_returns(ex, end)
        res, f = run_window(win, mu, cap)
        rows.append((end, res))
        fails.extend((end,) + x for x in f)
    return rows, fails


def weights_digest(rows) -> str:
    h = hashlib.sha256()
    for end, res in rows:
        for cinfo, recs in res:
            for name in STRATEGIES:
                if name in recs:
                    h.update(np.ascontiguousarray(recs[name]["weights"]).tobytes())
    return h.hexdigest()


def stats(x) -> str:
    x = np.asarray(list(x), dtype=float)
    if x.size == 0:
        return "n/a"
    return f"{x.min():.3g} / {np.median(x):.3g} / {x.max():.3g}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap", type=float, default=0.10)
    ap.add_argument("--report", default=str(ROOT / "results" / "optimizer_validation_report.md"))
    args = ap.parse_args()

    d = load_aligned_returns(PROCESSED)
    ex = E.excess_returns(d.total, d.rf)
    dates = E.formation_dates(ex.index)
    sched = E.formation_schedule(ex.index)
    n_assets = ex.shape[1]

    t0 = time.time()
    rows, fails = run_all(ex, dates, args.cap)
    elapsed = time.time() - t0
    rows2, fails2 = run_all(ex, dates, args.cap)                  # second identical run: reproducibility
    digest1, digest2 = weights_digest(rows), weights_digest(rows2)

    failed_dates = {f[0] for f in fails}
    n_total, n_failed = len(dates), len(failed_dates)

    L = []
    add = L.append
    add("# Optimizer Validation Report (Phase 3)\n")
    add("Generated by `scripts/validate_optimizers.py`; every figure below is computed from the repository data at run time.\n")
    add("## Setup\n")
    add(f"- Assets: {n_assets} (25 Size/BM portfolios); excess returns = total return − RF, {ex.shape[0]} months "
        f"({ex.index[0].date()} to {ex.index[-1].date()}).")
    add("- Window: 120 completed monthly observations; μ = 12 × window mean; Σ = 12 × divide-by-T monthly covariance.")
    add(f"- Formation dates: {len(dates)} ({dates[0].date()} to {dates[-1].date()}); with a following realized month: "
        f"{int(sched.realization.notna().sum())}; final date has no realized month: {bool(pd.isna(sched.realization.iloc[-1]))}. "
        "No realized returns are used in this report.")
    add(f"- Constraints: long-only, fully invested, per-asset cap {args.cap:.2%} (feasible: cap·N = {args.cap * n_assets:.2f} ≥ 1).")
    add(f"- Strategies: {', '.join(STRATEGIES)}; covariance estimators: {', '.join(ESTIMATORS)}.")
    add(f"- Input hashes (SHA-256): `{PROCESSED.name}/portfolios_25_size_bm_aligned.csv` "
        f"`{sha256(PROCESSED / 'portfolios_25_size_bm_aligned.csv')[:16]}…`, `ff5_2x3_aligned.csv` "
        f"`{sha256(PROCESSED / 'ff5_2x3_aligned.csv')[:16]}…`.")
    add(f"- Runtime for one full pass: {elapsed:.1f} s.\n")

    add("## Window outcomes\n")
    add("| Quantity | Value |\n|---|---|")
    add(f"| Formation windows | {n_total} |")
    add(f"| Windows fully successful (both estimators, all {len(STRATEGIES)} strategies) | {n_total - n_failed} |")
    add(f"| Windows with at least one failure | {n_failed} |")
    add(f"| Individual failures (estimator × strategy × window) | {len(fails)} |")
    add(f"| Reproducibility: weight digest identical across two full runs | {digest1 == digest2} |")
    add(f"| Weight digest (SHA-256) | `{digest1[:32]}…` |\n")

    add("## Covariance diagnostics (monthly covariance of excess returns; min / median / max over windows)\n")
    add("| Estimator | Windows valid (sym + PD) | Condition number | Min eigenvalue | Max asymmetry |\n|---|---|---|---|---|")
    for est in ESTIMATORS:
        cs = [c for _, res in rows for c, _ in res if c["est"] == est]
        add(f"| {est} | {len(cs)} / {n_total} | {stats(c['cond'] for c in cs)} | "
            f"{stats(c['min_eig'] for c in cs)} | {max((c['asym'] for c in cs), default=float('nan')):.3g} |")
    lw = [c for _, res in rows for c, _ in res if c["est"] == "ledoit_wolf"]
    sm = {end: c for end, res in rows for c, _ in res if c["est"] == "sample"}
    ratios = [sm[end]["cond"] / c["cond"] for (end, res) in rows for c, _ in res if c["est"] == "ledoit_wolf" and end in sm]
    add("")
    add("**Ledoit-Wolf shrinkage intensity δ** (min / median / max): " + stats(c["delta"] for c in lw))
    if lw:
        deltas = np.array([c["delta"] for c in lw])
        add(f"- δ exactly 0 in {(deltas == 0).sum()} windows; δ = 1 in {(deltas == 1).sum()} windows; mean δ = {deltas.mean():.4f}.")
    if ratios:
        add(f"- Sample / Ledoit-Wolf condition-number ratio (min / median / max): {stats(ratios)}; "
            f"LW never worse than sample in {sum(r >= 1 - 1e-9 for r in ratios)} / {len(ratios)} windows.")
    add("")

    add("## Strategy convergence and constraint diagnostics (min / median / max over windows)\n")
    add(f"Constraint tolerance: {S.CONSTRAINT_TOL:g}. Any violation beyond it raises and appears under Failures; none is repaired.\n")
    add("| Estimator | Strategy | Converged | max abs(Σw−1) | min weight | max weight | Cleanup clip | Solver iterations | Assets at cap (median / max) |")
    add("|---|---|---|---|---|---|---|---|---|")
    for est in ESTIMATORS:
        for name in STRATEGIES:
            rs = [recs[name] for _, res in rows for c, recs in res if c["est"] == est and name in recs]
            if not rs:
                add(f"| {est} | {name} | 0 / {n_total} | – | – | – | – | – | – |")
                continue
            add(f"| {est} | {name} | {sum(r['converged'] for r in rs)} / {n_total} | {max(r['sum_err'] for r in rs):.3g} | "
                f"{min(r['min_w'] for r in rs):.3g} | {max(r['max_w'] for r in rs):.6f} | {max(r['cleanup'] for r in rs):.3g} | "
                f"{stats(r['iters'] for r in rs)} | {np.median([r['n_active_cap'] for r in rs]):.0f} / {max(r['n_active_cap'] for r in rs)} |")
    add("")

    add("## KKT residuals (scale-free; pass threshold 1e-6)\n")
    add("| Estimator | Strategy | Windows | min / median / max | Above 1e-6 |\n|---|---|---|---|---|")
    for est in ESTIMATORS:
        for name in KKT_STRATEGIES:
            ks = [recs[name]["kkt"] for _, res in rows for c, recs in res if c["est"] == est and name in recs]
            add(f"| {est} | {name} | {len(ks)} | {stats(ks)} | {sum(k > KKT_PASS for k in ks)} |")
    add("")

    add("## Risk parity: contribution errors and fallback usage\n")
    add("Deviation = max over assets of abs(risk share − 1/N), recomputed here from the returned weights and Σ "
        "(independently of the optimizer's own report).\n")
    add("| Estimator | Windows | Spinu (exact) windows | Max deviation, Spinu windows | Fallback windows | "
        "Deviation in fallback windows (min / median / max) | Max abs(reported − recomputed) | Max abs(ΣCRC − σ) / σ |")
    add("|---|---|---|---|---|---|---|---|")
    fb_detail = {}
    for est in ESTIMATORS:
        items = [(end, recs["risk_parity"]) for end, res in rows for c, recs in res if c["est"] == est and "risk_parity" in recs]
        exact = [r for _, r in items if not r["fallback"]]
        fb = [(e, r) for e, r in items if r["fallback"]]
        fb_detail[est] = fb
        add(f"| {est} | {len(items)} | {len(exact)} | {max((r['rc_dev'] for r in exact), default=float('nan')):.3g} | {len(fb)} | "
            f"{stats(r['rc_dev'] for _, r in fb)} | {max((abs(r['rc_dev'] - r['rc_dev_reported']) for _, r in items), default=float('nan')):.3g} | "
            f"{max((r['rc_sum_err'] for _, r in items), default=float('nan')):.3g} |")
    add("")
    exact_over = [(est, end) for est in ESTIMATORS for end, res in rows for c, recs in res
                  if c["est"] == est and "risk_parity" in recs and not recs["risk_parity"]["fallback"]
                  and recs["risk_parity"]["rc_dev"] > RP_EXACT]
    add(f"Windows where the exact (non-fallback) solution has deviation above {RP_EXACT:g}: {len(exact_over)}.")
    unflagged = sum(1 for est in ESTIMATORS for end, res in rows for c, recs in res if c["est"] == est
                    and "risk_parity" in recs and recs["risk_parity"]["fallback"] != recs["risk_parity"]["warned_fallback"])
    add(f"Windows where fallback usage and `RiskParityFallbackWarning` disagree (silent switch): {unflagged}.")
    add(f"Windows where the unconstrained Spinu maximum weight exceeded the cap: "
        f"{sum(1 for est in ESTIMATORS for _, r in fb_detail[est])} (all are fallback windows by construction).\n")
    for est in ESTIMATORS:
        fb = fb_detail[est]
        add(f"**{est} fallback windows: {len(fb)}**" + ("" if fb else " — none; the 10% cap never prevented the exact Spinu solution."))
        for end, r in fb[:20]:
            add(f"- {end.date()}: unconstrained max weight {r['unc_max_w']:.4f}, resulting max abs(share − 1/N) = {r['rc_dev']:.3e}")
        if len(fb) > 20:
            add(f"- … and {len(fb) - 20} more (full list reproducible by rerunning the script).")
    add("")

    add("## Failures\n")
    if not fails:
        add("None. Every covariance estimate was symmetric and positive definite, every optimizer converged, and no "
            "constraint violation exceeded tolerance.\n")
    else:
        add("| Window | Estimator | Component | Exception | Message |\n|---|---|---|---|---|")
        for end, est, comp, exc, msg in fails:
            add(f"| {end.date()} | {est} | {comp} | {exc} | {msg[:200].replace('|', '/')} |")
        kinds = Counter((f[2], f[3]) for f in fails)
        add("\nFailure counts by component and exception: " + "; ".join(f"{k[0]}/{k[1]}: {v}" for k, v in kinds.items()) + "\n")
    other = Counter(w for _, res in rows for c, recs in res for r in recs.values() for w in r["other_warnings"])
    add(f"Unexpected warnings emitted during optimization: {sum(other.values())}"
        + ("" if not other else " — " + "; ".join(f"{k[:100]} (×{v})" for k, v in other.items())) + "\n")

    add("## Scope\n")
    add("This report validates estimation and optimization only. It contains no transaction costs, weight drift, realized "
        "returns, Sharpe ratios, performance comparisons, factor regressions or Newey-West results.\n")

    report = Path(args.report)
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("\n".join(L) + "\n")
    print(f"wrote {report}  ({n_total - n_failed}/{n_total} windows fully successful, {len(fails)} failures, "
          f"reproducible={digest1 == digest2})")
    return 0 if not fails and digest1 == digest2 else 1


if __name__ == "__main__":
    raise SystemExit(main())
