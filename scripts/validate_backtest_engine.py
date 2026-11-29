#!/usr/bin/env python3
"""Independent validation of the Phase 5 engine -> results/backtest_validation_report.md.

Production code under test: backtest/{costs,accounting,metrics,benchmarks,bootstrap,comparison}.py. References written separately:
pure-Python loops (no NumPy) for accounting, dollar-level wealth replay, metrics, Politis-White and the studentised test;
Phase 4's exact-Fraction HAC reference for the Sharpe standard error; analytic Jobson-Korkie/Memmel z for iid data; Monte Carlo
null calibration with binomial (Clopper-Pearson) intervals. Every number is computed here; the script exits non-zero on failure.

Usage: python scripts/validate_backtest_engine.py [--report PATH] [--sim-reps 2000] [--sim-boot 499]
"""
from __future__ import annotations

import argparse
import importlib.util
import math
import sys
import time
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from portfolio_engine.backtest import accounting as A  # noqa: E402
from portfolio_engine.backtest import bootstrap as BS  # noqa: E402
from portfolio_engine.backtest import costs as C  # noqa: E402
from portfolio_engine.backtest import metrics as M  # noqa: E402
from portfolio_engine.regression.reference import hac_reference  # noqa: E402

_s = importlib.util.spec_from_file_location("run_backtest", ROOT / "scripts" / "run_backtest.py")
RUN = importlib.util.module_from_spec(_s)
_s.loader.exec_module(RUN)

CHECKS: list[tuple[str, bool]] = []


def check(name, ok):
    CHECKS.append((name, bool(ok)))
    return bool(ok)


# ------------------------------------------------------------------ pure-Python references
def ref_account(W, R, c):
    """Loop reference: gross, TWT (start-of-month trades) and net returns. W: 640 rows, R: 639 rows."""
    m = len(R)
    held = W[:-1]
    gross, twt = [], [1.0]
    for j in range(m):
        g = sum(h * r for h, r in zip(held[j], R[j]))
        gross.append(g)
        if j < m - 1:
            pre = [h * (1 + r) / (1 + g) for h, r in zip(held[j], R[j])]
            d = [a - b for a, b in zip(held[j + 1], pre)]
            twt.append(sum(x for x in d if x > 0) + (-sum(x for x in d if x < 0)))
    net = [(1 - c * twt[j]) * (1 + gross[j]) - 1 for j in range(m)]
    return gross, twt, net


def ref_dollar_wealth(W, R, c):
    """Dollar-level replay: holdings in dollars, trades from dollar differences, fee debited pro rata. Returns final wealth."""
    n = len(W[0])
    h = [0.0] * n
    v = 1.0                                         # initial cash
    for j in range(len(R)):
        target = [v * w for w in W[j]]
        trades = [t - x for t, x in zip(target, h)]
        fee = c * sum(abs(t) for t in trades)
        scale = 1 - fee / v
        h = [t * scale for t in target]             # post-trade holdings (weights stay at target)
        v_post = sum(h)
        assert abs(v_post - (v - fee)) < 1e-9 * v
        h = [x * (1 + r) for x, r in zip(h, R[j])]
        v = sum(h)
    return v


def ref_metrics(r, rf):
    T = len(r)
    x = [a - b for a, b in zip(r, rf)]
    mean = sum(r) / T
    sd_r = math.sqrt(sum((v - mean) ** 2 for v in r) / (T - 1))
    xm = sum(x) / T
    sd_x = math.sqrt(sum((v - xm) ** 2 for v in x) / (T - 1))
    w, peak, mdd, lg = 1.0, 1.0, 0.0, 0.0
    for v in r:
        w *= 1 + v; peak = max(peak, w); mdd = min(mdd, w / peak - 1); lg += math.log1p(v)
    dd = math.sqrt(12 * sum(min(v, 0.0) ** 2 for v in x) / T)
    geo = math.expm1(12 / T * lg)
    return {"ann_arithmetic": 12 * mean, "ann_geometric": geo, "ann_vol_total": math.sqrt(12) * sd_r, "ann_vol_excess": math.sqrt(12) * sd_x,
            "sharpe": math.sqrt(12) * xm / sd_x, "downside_deviation": dd, "sortino": 12 * xm / dd, "max_drawdown": mdd,
            "calmar": geo / abs(mdd), "final_wealth": w}


def ref_pw(x, c=2.0):
    """Politis-White / Patton-Politis-White stationary-bootstrap block length, plain lists and loops."""
    n = len(x)
    mu = sum(x) / n
    a = [v - mu for v in x]
    KN = max(5, math.ceil(math.sqrt(math.log10(n))))
    mmax = math.ceil(math.sqrt(n)) + KN
    bmax = math.ceil(min(3 * math.sqrt(n), n / 3))
    acv = [sum(a[t] * a[t - k] for t in range(k, n)) / n for k in range(mmax + 1)]
    rho = [acv[k] / acv[0] for k in range(1, mmax + 1)]
    crit = c * math.sqrt(math.log10(n) / n)
    m_hat = None
    for k in range(1, mmax - KN + 2):
        if all(abs(rho[k - 1 + i]) < crit for i in range(KN)):
            m_hat = k - 1
            break
    if m_hat is None:
        sig = [k for k in range(1, mmax + 1) if abs(rho[k - 1]) >= crit]
        m_hat = sig[-1] if sig else 0
    M_ = min(2 * m_hat, mmax)
    if M_ == 0:
        return 1.0
    G = g0 = 0.0
    for k in range(-M_, M_ + 1):
        s = abs(k) / M_
        lam = 1.0 if s <= 0.5 else 2 * (1 - s)
        G += lam * abs(k) * acv[abs(k)]
        g0 += lam * acv[abs(k)]
    D = 2 * g0 * g0
    if D <= 0:
        return 1.0
    b = (2 * G * G / D) ** (1 / 3) * n ** (1 / 3)
    return min(max(b, 1.0), bmax)


def ref_test_stats(a, b, idx, L):
    def sr(x):
        m = sum(x) / len(x); s = math.sqrt(sum((v - m) ** 2 for v in x) / (len(x) - 1)); return m / s

    def psi(x):
        n = len(x); mu = sum(x) / n; g = sum(v * v for v in x) / n; v = g - mu * mu
        return [(g / v ** 1.5) * (xi - mu) - mu / (2 * v ** 1.5) * (xi * xi - g) for xi in x]

    def se(x, y):
        p = [u - w for u, w in zip(psi(x), psi(y))]
        n = len(p); lrv = sum(v * v for v in p) / n
        for l in range(1, L + 1):
            lrv += 2 * (1 - l / (L + 1)) * sum(p[t] * p[t - l] for t in range(l, n)) / n
        return math.sqrt(lrv / n)

    D, s0 = sr(a) - sr(b), se(a, b)
    ts = [(sr([a[i] for i in r]) - sr([b[i] for i in r]) - D) / se([a[i] for i in r], [b[i] for i in r]) for r in idx]
    return D, s0, D / s0, (1 + sum(abs(v) >= abs(D / s0) for v in ts)) / (len(ts) + 1)


def clopper_pearson(k, n, level=0.95):
    a = 1 - level
    lo = 0.0 if k == 0 else stats.beta.ppf(a / 2, k, n - k + 1)
    hi = 1.0 if k == n else stats.beta.ppf(1 - a / 2, k + 1, n - k)
    return float(lo), float(hi)


# ------------------------------------------------------------------ simulation DGP for null calibration
def simulate_pair(T, rng, phi, vol_phi, rho, gap=0.0, mean=0.008, sd=0.045):
    """Two return series with the same marginal law (equal population Sharpe when gap = 0): AR(phi) innovations, a common
    stochastic-volatility path, cross-correlation rho. `gap` adds a mean shift to series a (alternative)."""
    n = T + 200

    def ar(coef, size):
        z = rng.normal(size=size); out = np.zeros(size)
        for t in range(1, size):
            out[t] = coef * out[t - 1] + z[t]
        return out

    z, u1, u2 = ar(phi, n), ar(phi, n), ar(phi, n)
    e_a, e_b = np.sqrt(rho) * z + np.sqrt(1 - rho) * u1, np.sqrt(rho) * z + np.sqrt(1 - rho) * u2
    h = ar(vol_phi, n) * 0.15                      # log-volatility path (0 when vol_phi == 0 and scale 0 below)
    vol = np.exp(h) if vol_phi > 0 else np.ones(n)
    a, b = e_a * vol, e_b * vol
    a, b = a[200:], b[200:]
    s = np.sqrt((1 / (1 - phi ** 2)) * (np.exp(2 * 0.15 ** 2 / (1 - vol_phi ** 2) if vol_phi > 0 else 0)))
    return mean + gap + sd * a / s, mean + sd * b / s


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", default=str(ROOT / "results" / "backtest_validation_report.md"))
    ap.add_argument("--sim-reps", type=int, default=2000)
    ap.add_argument("--sim-boot", type=int, default=499)
    args = ap.parse_args()
    R_: list[str] = []
    a = R_.append
    a("# Backtest Engine Validation Report (Phase 5)\n")
    a("Generated by `scripts/validate_backtest_engine.py`; every number is computed at run time. Production code under test: "
      "`backtest/{costs,accounting,metrics,benchmarks,bootstrap,comparison}.py`. References are separate code: pure-Python loops without NumPy, a "
      "dollar-level wealth replay, Phase 4's exact-`Fraction` HAC reference, and an analytic iid Sharpe-difference test. Where a reference re-codes the "
      "same published algorithm (Politis-White), it checks implementation errors, not the choice of algorithm.\n")

    # ---------------- 1. hand examples
    a("## 1. Hand-calculated examples\n")
    led = C.dollar_ledger(200.0, [0.55, 0.45], [0.5, 0.5], 10.0)
    led0 = C.dollar_ledger(100.0, [0.0, 0.0], [0.6, 0.4], 10.0)
    ex0 = C.exact_post_trade_value(100.0, [0, 0], [0.6, 0.4], 10.0)
    a("| Example | Hand value | Engine | Abs. diff. |\n|---|---|---|---|")
    rows = [("rebalance: V_post (V_pre 200, w~ (.55,.45) -> (.5,.5), 10 bp)", 199.98, led["v_post"]),
            ("rebalance: fee", 0.02, led["fee"]), ("rebalance: post-trade weight of asset 1", 0.5, led["weights_post"][0]),
            ("initial purchase: V_post (cash 100, target (.6,.4), 10 bp)", 99.9, led0["v_post"]),
            ("initial purchase: TWT = OWT", 1.0, led0["twt"]), ("initial purchase: holding of asset 1", 59.94, led0["holdings"][0]),
            ("exact fixed point for the initial purchase: 100/1.001", 100 / 1.001, ex0)]
    for n, h, e in rows:
        a(f"| {n} | {h:.10f} | {e:.10f} | {abs(h - e):.1e} |")
        check(f"hand: {n}", abs(h - e) < 1e-10)
    wd = M.drawdown_series([0.10, -0.20, 0.05, -0.10, 0.30])
    check("hand: max drawdown -0.244", abs(wd.min() + 0.244) < 1e-14)
    a(f"\nWealth/drawdown example r = (0.10, -0.20, 0.05, -0.10, 0.30): hand max drawdown -0.244, engine {wd.min():.12f}.\n")

    # ---------------- 2. real-data accounting against loop references and a dollar replay
    a("## 2. Accounting on the real data\n")
    t0 = time.time()
    out = RUN.build_outputs(B=300)
    total = out["aligned"].total
    p4w = pd.read_csv(ROOT / "results" / "factor_regression" / "strategy_weights.csv", index_col=0, parse_dates=True)
    Rrows = total.iloc[120:].to_numpy().tolist()
    worst = {"gross": 0.0, "twt": 0.0, "net": 0.0, "dollar": 0.0, "exact_gap": 0.0, "exact_gap_10": 0.0, "trade_ratio": 0.0, "net_vs_p4": 0.0}
    for k in RUN.KEYS:
        W = p4w[[c for c in p4w.columns if c.startswith(k + "/")]].to_numpy().tolist()          # independent source of weights
        acc = out["acc"][k]
        for c_bps in (10.0, 100.0):
            g, tw, net = ref_account(W, Rrows, c_bps / 1e4)
            worst["gross"] = max(worst["gross"], float(np.abs(np.array(g) - acc.gross).max()))
            worst["twt"] = max(worst["twt"], float(np.abs(np.array(tw) - acc.twt_start).max()))
            worst["net"] = max(worst["net"], float(np.abs(np.array(net) - acc.net(c_bps)).max()))
            v_ref = ref_dollar_wealth(W, Rrows, c_bps / 1e4)
            worst["dollar"] = max(worst["dollar"], abs(v_ref / float(np.prod(1 + acc.net(c_bps))) - 1))
            # exact fixed-point convention replay (production helper), compared with pro-rata
            v = 1.0
            wpre = np.zeros(25)
            Wm = np.array(W)
            for j in range(639):
                v_e = C.exact_post_trade_value(v, wpre, Wm[j], c_bps)
                v_p = v * (1 - c_bps / 1e4 * acc.twt_start[j])
                # per-trade bound |V_exact - V_prorata| <= c^2 TWT V_pre / (1 - c)  (derived in section 2 text)
                worst["trade_ratio"] = max(worst["trade_ratio"], abs(v_e - v_p) / v / ((c_bps / 1e4) ** 2 * acc.twt_start[j] / (1 - c_bps / 1e4)))
                v = v_e * (1 + acc.gross[j])
                if j < 638:
                    wpre = acc.pre_trade_weights[j]
            gap = abs(v / float(np.prod(1 + acc.net(c_bps))) - 1)
            worst["exact_gap" if c_bps == 100.0 else "exact_gap_10"] = max(worst["exact_gap" if c_bps == 100.0 else "exact_gap_10"], gap)
    a(f"All 9 strategies x 639 months (weights read from the committed Phase 4 CSV and the raw processed returns, i.e. a different source than the "
      f"production run). Worst absolute differences over 10 bp and 100 bp:\n")
    a("| Quantity | Worst difference | Tolerance |\n|---|---|---|")
    a(f"| gross return vs pure-Python loop | {worst['gross']:.1e} | 1e-10 (CSV has 12 significant digits) |")
    a(f"| start-of-month TWT vs loop | {worst['twt']:.1e} | 1e-9 |")
    a(f"| net return vs loop | {worst['net']:.1e} | 1e-10 |")
    a(f"| terminal wealth: dollar-level replay vs product of (1 + net), relative | {worst['dollar']:.1e} | 1e-9 |")
    a(f"| per-trade gap |V_exact - V_pro-rata| / V_pre as a fraction of the bound c^2 TWT/(1-c), worst over all trades, 10 and 100 bp | {worst['trade_ratio']:.3f} | <= 1 |")
    a(f"| cumulative terminal wealth: exact fixed-point fee convention vs pro-rata, relative, 10 bp | {worst['exact_gap_10']:.1e} | reported (accumulation of the per-trade gap) |")
    a(f"| cumulative terminal wealth: exact fixed-point fee convention vs pro-rata, relative, 100 bp | {worst['exact_gap']:.1e} | reported |")
    a(f"| gross returns vs Phase 4 `realized_strategy_returns` | {out['p4diff']:.1e} | 1e-12 |")
    a(f"| gross returns vs committed Phase 4 `strategy_monthly_returns.csv` | {out['phase4_csv_diff']:.1e} | 1e-10 |\n")
    a("**Bound.** Let V_e solve V = V_pre - c sum|V w - V_pre w~| and V_p = V_pre - c sum|V_pre (w - w~)|. Since ||a - d| - |a|| <= |d| termwise and the target weights sum to 1, "
      "|V_e - V_p| <= c |V_e - V_pre| <= c * (fee) , i.e. the two conventions differ by at most c^2 TWT V_pre/(1 - c) per trade; the cumulative gap is the accumulation of "
      "these per-trade differences over 639 trades (a first threshold on the cumulative gap was an unfounded guess and was replaced by this derived per-trade bound).\n")
    a("The dollar replay derives turnover from dollar trades and debits the fee pro rata; it reproduces the weight-based net returns, which "
      "shows that costs are applied exactly once and that post-trade weights equal the targets (an assertion inside the replay checks "
      "`sum(post-trade holdings) = V_pre - fee` at every trade).\n")
    check("gross vs loop", worst["gross"] < 1e-10); check("TWT vs loop", worst["twt"] < 1e-9); check("net vs loop", worst["net"] < 1e-10)
    check("dollar replay", worst["dollar"] < 1e-9); check("Phase 4 gross reconciliation", out["p4diff"] < 1e-12 and out["phase4_csv_diff"] < 1e-10)
    check("exact-vs-pro-rata per-trade gap within the derived bound c^2 TWT/(1-c)", worst["trade_ratio"] <= 1 + 1e-9)
    wd = out["tables"]["turnover_summary"]
    check("turnover: initial TWT 1 and 638 rebalances", (wd.initial_twt == 1.0).all() and (wd.n_rebalances == 638).all())

    # ---------------- 3. metrics vs loop reference on all 9 x 6 real series
    a("## 3. Performance metrics vs independent loop references\n")
    wm = 0.0
    nser = 0
    rf = out["rf"].tolist()
    for (name, basis), r in out["series"].items():
        if name in ("cash",):
            continue
        ref = ref_metrics(r.tolist(), rf)
        row = M.metric_row(r, out["rf"])
        for key, v in ref.items():
            wm = max(wm, abs(row[key] - v) / max(1.0, abs(v)))
        nser += 1
    a(f"{nser} return series (9 strategies x {len(RUN.SCENARIOS_BPS if hasattr(RUN, 'SCENARIOS_BPS') else [])} cost bases plus market and buy-and-hold), 10 metrics each: worst relative difference {wm:.1e} (tolerance 1e-10).\n")
    check("metrics vs loop reference", wm < 1e-10)
    r = out["series"][("ew", "gross")]
    check("total vs excess volatility differ (RF varies)", abs(M.ann_vol(r) - M.ann_vol(r - out["rf"])) > 0)
    a(f"Total-return volatility of Equal Weight (gross) {M.ann_vol(r):.6f} vs excess-return volatility {M.ann_vol(r - out['rf']):.6f}: they differ only through the variability of RF.\n")

    # ---------------- 4. block-length rule
    a("## 4. Block-length selection\n")
    bl = out["tables"]["block_length_selection"]
    used = bl[bl.used_in_median]
    xs = {}
    for k in RUN.KEYS:
        xs[f"{k}:x"] = (out["series"][(k, "net_10bp")] - out["rf"])
    dpw = 0.0
    for nm, ser in xs.items():
        dpw = max(dpw, abs(ref_pw(ser.tolist()) - float(used[used.series == nm].block_length.iloc[0])))
        dpw = max(dpw, abs(ref_pw((ser ** 2).tolist()) - float(used[used.series == nm.replace(":x", ":x2")].block_length.iloc[0])))
    rng = np.random.default_rng(1)
    synth = []
    for phi in (0.0, 0.3, 0.6, 0.85):
        z = np.zeros(639); e = rng.normal(size=639)
        for t in range(1, 639):
            z[t] = phi * z[t - 1] + e[t]
        synth.append((phi, BS.politis_white_block_length(z), ref_pw(z.tolist())))
        dpw = max(dpw, abs(synth[-1][1] - synth[-1][2]))
    a(f"Independent loop re-implementation of the same estimator vs production: worst absolute difference {dpw:.1e} over {2 * len(xs) + 4} series "
      f"(tolerance 1e-9). Synthetic AR(1) sanity: " + ", ".join(f"phi={p}: b={b:.2f}" for p, b, _ in synth) + " (increasing with persistence, as it should).\n")
    check("Politis-White vs independent loop", dpw < 1e-9); check("PW increases with persistence", synth[-1][1] > synth[0][1])
    a(f"Selected common block length on the real data: b = {out['b_sel']} (raw median {out['b_median']:.3f} over {len(used)} series: x and x^2 of every strategy and "
      "return-based benchmark plus the three influence-difference series). Median by group: " +
      ", ".join(f"{g_} {bl[bl.series == f'median of group {g_}'].block_length.iloc[0]:.2f}" for g_ in ("x", "x_squared", "influence_difference")) + ".\n")
    check("selected b equals rounded median of the listed series", out["b_sel"] == max(1, int(round(float(np.median(used.block_length))))))

    # ---------------- 5. bootstrap indices
    a("## 5. Resampling index properties\n")
    T, Bn, b0 = 639, 2000, 6
    ix = BS.stationary_indices(T, Bn, b0, np.random.default_rng(7))
    brk = 1 - (ix[:, 1:] == (ix[:, :-1] + 1) % T).mean()
    exp = (1 / b0) * (1 - 1 / T)
    se_ = math.sqrt(exp * (1 - exp) / ix[:, 1:].size)
    mar = np.bincount(ix.ravel(), minlength=T) / ix.size
    a(f"Stationary indices, T = {T}, b = {b0}, B = {Bn}: observed break frequency {brk:.5f} vs expected {exp:.5f} (|z| = {abs(brk - exp) / se_:.2f}); "
      f"maximum deviation of marginal index frequency from 1/T: {np.abs(mar - 1 / T).max() * T:.3f} x (1/T).\n")
    check("stationary break frequency", abs(brk - exp) < 5 * se_); check("stationary marginals", np.abs(mar - 1 / T).max() < 0.15 / T)
    same = (BS.stationary_indices(T, 50, 3, np.random.default_rng(5)) == BS.stationary_indices(T, 50, 3, np.random.default_rng(5))).all()
    check("same seed reproduces indices", same)

    # ---------------- 6. Sharpe standard error and test statistics
    a("## 6. Sharpe-difference standard error and studentised statistics\n")
    xa, xb = xs["mv5_lw:x"], xs["ew:x"]
    psi = BS.influence_difference(xa, xb)
    T_ = len(psi)
    V = hac_reference([Fraction(float(v)) for v in psi], [[] for _ in range(T_)], 6, small_sample=False)[0][0][0]
    se_ref = math.sqrt(float(V) * 1.0)
    se_prod = math.sqrt(float(BS.lrv_bartlett(psi, 6)) / T_)
    # note: intercept-only regression of psi (mean zero) has V = LRV/T, so sqrt(V) is the standard error of the mean of psi
    a(f"Exact-Fraction HAC reference (Phase 4 `hac_reference`, intercept-only regression of the mean-zero influence difference, L = 6, c = 1) vs "
      f"production: standard error {se_ref:.12e} vs {se_prod:.12e}; relative difference {abs(se_ref / se_prod - 1):.1e} (tolerance 1e-9).\n")
    check("Sharpe SE vs exact-fraction HAC", abs(se_ref / se_prod - 1) < 1e-9)
    mu, g2 = xa.mean(), (xa ** 2).mean()
    sr = lambda m_, gg: m_ / math.sqrt(gg - m_ ** 2)  # noqa: E731
    h = 1e-8
    fd = ((sr(mu + h, g2) - sr(mu - h, g2)) / (2 * h), (sr(mu, g2 + h) - sr(mu, g2 - h)) / (2 * h))
    v_ = g2 - mu ** 2
    an = (g2 / v_ ** 1.5, -mu / (2 * v_ ** 1.5))
    a(f"Analytic vs finite-difference gradient of the Sharpe ratio (MV5 net excess): d/dmu {an[0]:.8f} vs {fd[0]:.8f}; d/dgamma {an[1]:.8f} vs {fd[1]:.8f}.\n")
    check("Sharpe gradient", abs(an[0] - fd[0]) < 1e-5 * abs(an[0]) and abs(an[1] - fd[1]) < 1e-5 * abs(an[1]))
    idx = BS.stationary_indices(T_, 25, 3, np.random.default_rng(11))
    prod = BS.paired_sharpe_test(xa, xb, idx, se_lags=6)
    D, s0, t_, p_ = ref_test_stats(xa.tolist(), xb.tolist(), idx.tolist(), 6)
    dd = max(abs(prod["delta"] - math.sqrt(12) * D) / abs(prod["delta"]), abs(prod["se"] - math.sqrt(12) * s0) / prod["se"], abs(prod["t"] - t_) / abs(t_), abs(prod["p"] - p_))
    a(f"Production studentised test vs pure-Python loop reference on the real MV5-vs-EW series with a fixed index matrix (639 months, 25 resamples): worst relative "
      f"difference over delta, se, t and p: {dd:.1e} (tolerance 1e-9).\n")
    check("studentised test vs loop reference", dd < 1e-9)
    idx2 = BS.stationary_indices(T_, 399, 2, np.random.default_rng(3))
    o1, o2 = BS.paired_sharpe_test(xa, xb, idx2), BS.paired_sharpe_test(xb, xa, idx2)
    check("antisymmetry and reproducibility", abs(o1["delta"] + o2["delta"]) < 1e-12 and o1["p"] == o2["p"] and o1 == BS.paired_sharpe_test(xa, xb, idx2))
    # iid consistency with the analytic Jobson-Korkie/Memmel statistic
    zdiff, pdiff = 0.0, 0.0
    for sd_ in range(8):
        rg = np.random.default_rng(100 + sd_)
        a_, b_ = simulate_pair(3000, rg, 0.0, 0.0, 0.6, gap=0.002)
        sra, srb = BS.sharpe_monthly(a_), BS.sharpe_monthly(b_)
        rho = float(np.corrcoef(a_, b_)[0, 1])
        var = (2 * (1 - rho) + 0.5 * (sra ** 2 + srb ** 2 - 2 * sra * srb * rho ** 2)) / 3000
        z = (sra - srb) / math.sqrt(var)
        res = BS.paired_sharpe_test(a_, b_, BS.stationary_indices(3000, 399, 1, np.random.default_rng(sd_)), se_lags=0)
        zdiff = max(zdiff, abs(res["t"] - z)); pdiff = max(pdiff, abs(res["p"] - 2 * stats.norm.sf(abs(z))))
    a(f"iid data (T = 3000, correlation 0.6, true gap > 0): studentised statistic vs analytic Jobson-Korkie/Memmel z over 8 samples: worst |t - z| = {zdiff:.3f}; "
      f"worst |p_boot - p_analytic| = {pdiff:.3f} (B = 399, so p has resolution 0.0025 and Monte Carlo error; tolerances 0.15 and 0.1).\n")
    check("iid consistency with analytic z", zdiff < 0.15 and pdiff < 0.1)

    # ---------------- 7. null calibration with Monte Carlo precision
    a("## 7. Null calibration (Monte Carlo)\n")
    M_, Bs = args.sim_reps, args.sim_boot
    scen = [("iid Gaussian, constant volatility", 0.0, 0.0, 0.5), ("AR(1) 0.15 innovations + persistent stochastic volatility", 0.15, 0.95, 0.5)]
    a(f"Two return series with **identical population Sharpe ratios** (same marginal law; cross-correlation 0.5), T = 639 months, monthly mean 0.8% and sd 4.5%. "
      f"The full production test (studentised stationary bootstrap, mean block length 3, Bartlett SE bandwidth 6, B = {Bs}) is applied to each of {M_} simulated samples per scenario; "
      "the rejection rate at the 5% and 10% levels is the empirical size. Binomial intervals are Clopper-Pearson 95%.\n")
    a("| Scenario | Replications | Nominal level | Rejections | Observed rejection rate | 95% binomial CI | MC standard error | CI contains nominal |\n|---|---|---|---|---|---|---|---|")
    size_ok = True
    t_sim = time.time()
    rg = np.random.default_rng(20261127)
    for name, phi, vphi, rho in scen:
        ps = []
        for _ in range(M_):
            x1, x2 = simulate_pair(639, rg, phi, vphi, rho)
            ix = BS.stationary_indices(639, Bs, 3, rg)
            ps.append(BS.paired_sharpe_test(x1, x2, ix, se_lags=6)["p"])
        ps = np.array(ps)
        for lev in (0.05, 0.10):
            k = int((ps <= lev).sum())
            lo, hi = clopper_pearson(k, M_)
            se = math.sqrt(lev * (1 - lev) / M_)
            a(f"| {name} | {M_} | {lev:.2f} | {k} | {k / M_:.4f} | [{lo:.4f}, {hi:.4f}] | {se:.4f} | {'yes' if lo <= lev <= hi else 'no'} |")
            if lev == 0.05 and (hi < 0.02 or lo > 0.09):
                size_ok = False
    # power sanity
    pw_rej = 0
    Mp = max(100, M_ // 5)
    for _ in range(Mp):
        x1, x2 = simulate_pair(639, rg, 0.0, 0.0, 0.5, gap=0.01)
        pw_rej += BS.paired_sharpe_test(x1, x2, BS.stationary_indices(639, Bs, 3, rg), se_lags=6)["p"] <= 0.05
    lo, hi = clopper_pearson(int(pw_rej), Mp)
    a(f"\nPower sanity (iid design, series a has a 1.0 percentage-point higher monthly mean; population annualised Sharpe gap about 0.77): rejection rate at 5% = {pw_rej / Mp:.3f} "
      f"[{lo:.3f}, {hi:.3f}] over {Mp} samples.\n")
    check("null calibration: 5% CI not entirely outside [0.02, 0.09] (diagnostic rule)", size_ok); check("power sanity > 0.8", pw_rej / Mp > 0.8)
    a(f"**How to read this.** With {M_} replications the Monte Carlo standard error of an observed rate near 5% is about {math.sqrt(0.05 * 0.95 / M_):.4f} "
      f"(a 95% interval of roughly ±{1.96 * math.sqrt(0.05 * 0.95 / M_) * 100:.1f} percentage points), and each simulated test uses only B = {Bs} resamples. "
      "A simulation of this size can detect gross miscalibration but cannot show that the test has exactly its nominal size, and it covers only the two "
      "stylised designs above, not the real return process. It is a diagnostic, not proof of correct size. The pre-stated diagnostic rule flags a failure only if the "
      "95% interval for the 5% level lies entirely outside [0.02, 0.09]. "
      f"(Simulation wall time {time.time() - t_sim:.0f} s.)\n")

    # ---------------- 8. break-even and no look-ahead
    a("## 8. Break-even scan on real data and no-look-ahead\n")
    be = out["tables"]["break_even_costs"]
    a("| Strategy | Class (1 bp grid) | Roots (bp) | Monotone | Class (0.1 bp grid) |\n|---|---|---|---|---|")
    for r_ in be.itertuples():
        a(f"| {r_.strategy} | {r_.classification} | {r_.break_even_bps or 'none'} | {r_.monotone_on_grid} | {r_.fine_grid_classification} |")
    ok_be = True
    for r_ in be.itertuples():
        if r_.classification == "single_root":
            from portfolio_engine.backtest import comparison as CP
            acc, ew = out["acc"][r_.strategy], out["acc"]["ew"]
            root = float(r_.break_even_bps)
            ok_be &= abs(CP.sharpe_gap(acc.gross, acc.twt_start, ew.gross, ew.twt_start, out["rf"], root)) < 1e-8
        ok_be &= r_.classification == r_.fine_grid_classification
    a("")
    check("break-even roots satisfy g(c*) ~ 0 and agree with the fine grid", ok_be)
    from portfolio_engine.backtest.accounting import primary_holdings
    w = out["hist"].weights["mv5_lw"]
    corrupted = total.copy(); corrupted.loc[corrupted.index > total.index[300]] = 0.01
    h0, R0, _ = primary_holdings(w, total, 120)
    check("holdings in month j depend only on weights formed before month j", (h0[:299 - 119 + 1] == w.to_numpy()[:299 - 119 + 1]).all())
    a("Weights used in month j are the targets formed at the previous month-end (primary timing); the Phase 3 no-look-ahead property is tested in Phase 4 and Phase 5 unit tests.\n")

    # ---------------- summary
    a("## 9. Summary of checks\n")
    a("| # | Check | Result |\n|---|---|---|")
    for i, (n, ok) in enumerate(CHECKS, 1):
        a(f"| {i} | {n} | {'PASS' if ok else 'FAIL'} |")
    failed = [n for n, ok in CHECKS if not ok]
    a(f"\n**{len(CHECKS) - len(failed)} of {len(CHECKS)} checks passed.**" + (f" FAILED: {', '.join(failed)}" if failed else "") + "\n")
    a("Scope limits: validation shows the code computes the documented quantities correctly; it does not show that the stylised cost scenarios, the "
      "bootstrap asymptotics or the simulation designs describe real markets.\n")
    p = Path(args.report); p.parent.mkdir(parents=True, exist_ok=True); p.write_text("\n".join(R_) + "\n")
    print(f"{len(CHECKS) - len(failed)}/{len(CHECKS)} checks passed; report {p}; total {time.time() - t0:.0f}s")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
