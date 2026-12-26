"""Phase 10 — Orthogonal Cross-Sectional Funding Carry & Trend+Carry Multi-Strategy Evaluation.

Strictly implements locked ``research/phase10/phase10_preregistration.md``
(SHA-256 verified at runtime).

Hard rules:
- Zero reads of Purge Gap 2 / Final (>= 2023-12-18 00:00:00Z).
- Zero Open Interest (OI), zero live orders, zero exchange keys.
- Exact +864 rows appended to research/trials.parquet (6,183 -> 7,047; K_nominal=666, K_audit_grid=676).
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from trade.config import (
    AccountConfig,
    BacktestConfig,
    CostConfig,
    DEFAULT_PHASE9_SIGNALS,
    StrategyConfig,
    get_strategy_preset,
)
from trade.data.panel import MarketPanel, load_unsealed_panel
from trade.data.splits import SEALED_CUTOFF_MS, assert_unsealed
from trade.engine.backtest import BacktestEngine, BacktestResult
from trade.engine.nautilus_bridge import run_nautilus_comparison
from trade.portfolio.covariance import estimate_shrunk_covariance_ann
from trade.portfolio.rounding import round_portfolio_gmax
from trade.portfolio.sizing import compute_no_trade_buffer, vol_norm_weights
from trade.risk.costs import compute_exit_cost_components
from trade.signals.base import SignalModel
from trade.signals.carry_ortho import CrossSectionalCarrySignal, OrthogonalTrendCarrySignal
from trade.signals.daily_mtf import DailyMTFSignal
from trade.signals.e6_tsmom import E6TSMOMSignal
from trade.signals.n4_btcspill import N4BTCSpilloverSignal

from research.phase2.run_phase2_edges import (
    BLOCK_LEN_H,
    HOURS_PER_YEAR,
    MC_HORIZON_H,
    N_MC_PATHS,
    TRIALS_PARQUET,
    _circular_block_boot_sharpe,
    _compute_dsr,
    hash_id_to_int,
)
from research.phase4.run_phase4_portfolio import (
    DAILY_BREAKER_FRAC,
    _psr_k1,
    mc_dd_diagnostics,
    paired_block_boot_p4,
)
from research.phase4b.run_phase4b_leverage_rr import build_tail_shock_market
from research.phase7.run_phase7_models import observe_w_pre
from research.pipeline.artifacts import (
    TRIALS_COLUMNS,
    append_trials_rows,
    count_trials_rows,
    normalise_trials_frame,
)

# ---------------------------------------------------------------------------
# Phase 10 Locked Constants
# ---------------------------------------------------------------------------

PHASE10_DIR = Path(__file__).resolve().parent
PREREG_PATH = PHASE10_DIR / "phase10_preregistration.md"
PREREG_SHA_PATH = PHASE10_DIR / "phase10_preregistration.sha256"
RESULTS_JSON_PATH = PHASE10_DIR / "phase10_results.json"
REPORT_MD_PATH = PHASE10_DIR / "phase10_report.md"

PHASE_TAG = "phase10_ortho_carry"
SEED_P10_BOOT: int = 20261011
SEED_P10_MC_DD: int = 20261012
N_BOOT_P10: int = 10_000

EXPECTED_TRIALS_BEFORE: int = 6183
EXPECTED_ROWS_APPEND: int = 864
EXPECTED_TRIALS_AFTER: int = 7047
TRIAL_ID_START_NUM: int = 6184
K_NOMINAL_ENTERING: int = 570
K_NOMINAL_NEW: int = 96
K_NOMINAL_EXITING: int = 666
K_AUDIT_BASE: int = 673
K_AUDIT_EXITING: int = 676

ANCHOR_P1_SEL_10K_PNL: float = 1971.55
ANCHOR_N4_SEL_10K_PNL: float = 2691.26
ANCHOR_M10B_SEL_10K_PNL: float = 2702.75
TEN_PCT_MO_LOGG: float = 12.0 * math.log(1.10)

MODELS: tuple[str, ...] = ("C1", "C2", "C3", "C4")
MODES: tuple[dict[str, Any], ...] = (
    {"mode": "1x", "suffix": "s12", "sigma_target": 0.12, "g_max": 1.0},
    {"mode": "2x", "suffix": "lev2x_s24", "sigma_target": 0.24, "g_max": 2.0},
    {"mode": "5x", "suffix": "lev5x_s60", "sigma_target": 0.60, "g_max": 5.0},
    {"mode": "8x", "suffix": "lev8x_s96", "sigma_target": 0.96, "g_max": 8.0},
)
MODEL_PREFIX: dict[str, str] = {
    "C1": "C1_carry72_cs",
    "C2": "C2_carry168_cs",
    "C3": "C3_ortho_n4_carry",
    "C4": "C4_ortho_m10b_carry",
}
MODEL_FAM: dict[str, str] = {
    "C1": "c1_carry72",
    "C2": "c2_carry168",
    "C3": "c3_ortho_n4_carry",
    "C4": "c4_ortho_m10b_carry",
}

VARIANTS: list[str] = []
VARIANT_META: dict[str, dict[str, Any]] = {}
for _m in MODELS:
    for _md in MODES:
        _vid = f"{MODEL_PREFIX[_m]}_{_md['suffix']}"
        VARIANTS.append(_vid)
        VARIANT_META[_vid] = {
            "variant_id": _vid, "model": _m, "signal_family": MODEL_FAM[_m],
            "mode": _md["mode"], "sigma_target": _md["sigma_target"], "g_max": _md["g_max"],
        }

TRACKS: tuple[dict[str, Any], ...] = (
    {"track_id": "acct_10k_top30", "equity": 10_000.0, "universe": "top30_pit"},
    {"track_id": "acct_1k_top30", "equity": 1_000.0, "universe": "top30_pit"},
    {"track_id": "acct_100_alt5_nosurv", "equity": 100.0, "universe": "alt5_pit_nosurv"},
)
COST_REGIMES: tuple[dict[str, Any], ...] = (
    {"cost_regime": "taker_1x", "cost_mult": 1.0},
    {"cost_regime": "taker_2x", "cost_mult": 2.0},
)


def verify_prereg_lock() -> str:
    expected = PREREG_SHA_PATH.read_text(encoding="utf-8").strip().split()[0].upper()
    actual = hashlib.sha256(PREREG_PATH.read_bytes()).hexdigest().upper()
    if actual != expected:
        raise RuntimeError(f"Phase 10 prereg SHA-256 mismatch: actual={actual} expected={expected}")
    return actual


def assert_zero_oi_panel(panel: MarketPanel) -> None:
    bad = [f.name for f in dataclasses.fields(panel) if ("open_interest" in f.name.lower()) or (f.name.lower() == "oi") or f.name.lower().startswith("oi_") or f.name.lower().endswith("_oi")]
    if bad:
        raise AssertionError(f"OI fields forbidden in Phase 10 panel: {bad}")


def _ex_ablation_logg(hourly_net_r: np.ndarray, ts_slice_ms: np.ndarray, month_str: str) -> float:
    months = pd.to_datetime(ts_slice_ms, unit="ms", utc=True).strftime("%Y-%m").to_numpy()
    keep = months != month_str
    r = np.clip(hourly_net_r[keep], -0.999, 10.0)
    return float(np.sum(np.log1p(r)) / max(len(r) / HOURS_PER_YEAR, 1e-12))


def _flash_crash_30pct(max_gross_hourly: float, g_max: float, universe: str, mmr_alt: float = 0.010, liq_fee: float = 0.005) -> dict[str, Any]:
    peak_g = float(max_gross_hourly)
    shock_pnl_frac = -0.30 * peak_g
    raw_eq = 1.0 + shock_pnl_frac
    mm_after = 0.70 * peak_g * mmr_alt
    liq = raw_eq <= mm_after
    return {
        "peak_gross_ratio": round(peak_g, 4), "g_max": float(g_max), "universe": universe,
        "shock_loss_pct": round(shock_pnl_frac * 100.0, 2),
        "eq_after_frac": round(0.0 if liq else max(raw_eq, 0.0), 4),
        "liquidated_ruin": bool(liq),
        "breaker_25pct_bypassed": bool(raw_eq < 0.75),
        "liq_clearance_fee_est_frac": round(0.70 * peak_g * liq_fee, 4),
    }


def _run_ex_sol(panel: MarketPanel, scfg: StrategyConfig, smod: SignalModel, acct: AccountConfig) -> float:
    if "SOLUSDT" not in panel.sym_to_idx:
        return float("nan")
    si = panel.sym_to_idx["SOLUSDT"]
    ot, oa = panel.in_top30[:, si].copy(), panel.in_alt5[:, si].copy()
    try:
        panel.in_top30[:, si] = False
        panel.in_alt5[:, si] = False
        r = BacktestEngine(panel=panel).run(BacktestConfig(scfg, acct, "selection", skip_mc=True), signal_model=smod)
        return float(r.metrics["ann_log_growth"])
    finally:
        panel.in_top30[:, si] = ot
        panel.in_alt5[:, si] = oa


def _trade_episode_stats(panel: MarketPanel, smod: SignalModel, acct_usdt: float, univ: str, slice_name: str, sigma_tgt: float, g_max: float) -> dict[str, Any]:
    """Measure exact episode win rate, profit factor, funding PnL & rejection rate."""
    s_idx = panel.pretrain_start_idx if slice_name == "pretrain" else panel.sel_start_idx
    e_idx = panel.pretrain_end_idx if slice_name == "pretrain" else panel.sel_end_idx
    is_top30 = univ == "top30_pit"
    u_all = panel.in_top30 if is_top30 else panel.in_alt5
    ch_all = panel.can_hold_next_top30 if is_top30 else panel.can_hold_next_alt5
    n_sym = len(panel.symbols)

    eq = acct_usdt
    qty = np.zeros(n_sym)
    last_px = np.zeros(n_sym)
    active: dict[int, dict[str, float]] = {}
    closed: list[dict[str, float]] = []
    n_orders, n_rej = 0, 0
    tot_fund = 0.0

    for step_i in range(e_idx - s_idx + 1):
        t = s_idx + step_i
        p_t = panel.p_fill[t]
        held = np.flatnonzero(qty != 0.0)
        if step_i > 0 and len(held) > 0:
            for g in held:
                px = float(p_t[g]) if (np.isfinite(p_t[g]) and p_t[g] > 0) else float(last_px[g])
                dp = qty[g] * (px - last_px[g])
                fd = 0.0
                if panel.funding_settles[t, g]:
                    fr = float(panel.funding_event_rate[t, g])
                    mc = float(panel.mark_close[t, g])
                    ref = mc if (np.isfinite(mc) and mc > 0) else px
                    if np.isfinite(fr):
                        fd = qty[g] * ref * fr
                eq += dp - fd
                tot_fund -= fd
                if int(g) in active:
                    active[int(g)]["gross"] += dp
                    active[int(g)]["fund"] -= fd
        for g in np.flatnonzero(qty != 0.0):
            if not ch_all[t, g]:
                px = float(p_t[g]) if (np.isfinite(p_t[g]) and p_t[g] > 0) else float(last_px[g])
                c_tot, _, _, _ = compute_exit_cost_components(float(panel.tier_half_spread_bps[t, g]), float(panel.tier_base_slip_bps[t, g]), float(panel.sigma_720[t, g]), 1.0)
                cost = abs(qty[g]) * px * c_tot
                eq -= cost
                n_orders += 1
                if int(g) in active:
                    active[int(g)]["cost"] += cost
                    closed.append(active.pop(int(g)))
                qty[g] = 0.0
        if panel.is_day_00[t]:
            u_idxs = np.flatnonzero(u_all[t] & panel.present[t] & np.isfinite(p_t) & (p_t > 0))
            so = smod.signal_at(panel, t, u_idxs, ch_all)
            e_idxs = so.idxs
            cur_w = np.where(np.isfinite(p_t) & (p_t > 0), qty * p_t / max(eq, 1e-12), 0.0)
            tgt_w = np.zeros(n_sym)
            do_tr: set[int] = set()
            if len(e_idxs) > 0:
                w0 = max(0, t - 719)
                cov = estimate_shrunk_covariance_ann(panel.r_1h[w0 : t + 1, e_idxs], 0.10, 0.10)
                rm_eff = float(np.clip(getattr(so, "risk_mult", 1.0), 0.50, 1.50))
                s_eff = sigma_tgt * rm_eff
                wt = vol_norm_weights(so.signals, so.sigma_ann, cov, s_eff, g_max)
                c1 = np.array([compute_exit_cost_components(float(panel.tier_half_spread_bps[t, g]), float(panel.tier_base_slip_bps[t, g]), float(panel.sigma_720[t, g]), 1.0)[0] for g in e_idxs])
                delta = compute_no_trade_buffer(wt, 2.0 * c1, s_eff, 4.0)
                wp = cur_w[e_idxs]
                ex = (np.abs(wt - wp) > delta) | (wt == 0) | ((wt * wp < 0) & (np.abs(wt) > delta))
                for li, g in enumerate(e_idxs):
                    tgt_w[g] = wt[li]
                    if ex[li]:
                        do_tr.add(int(g))
            e_set = set(int(x) for x in e_idxs)
            for g in np.flatnonzero(qty != 0.0):
                if int(g) not in e_set:
                    tgt_w[g] = 0.0
                    do_tr.add(int(g))
            if do_tr:
                old_q, new_q = qty.copy(), qty.copy()
                cands = [g for g in sorted(do_tr) if tgt_w[g] != 0.0]
                for g in sorted(do_tr):
                    if tgt_w[g] == 0.0:
                        new_q[g] = 0.0
                if cands:
                    kept = [int(i) for i in np.flatnonzero(new_q != 0.0) if int(i) not in do_tr]
                    kg = sum(abs(new_q[g]) * float(p_t[g]) for g in kept if np.isfinite(p_t[g]) and p_t[g] > 0)
                    avail = max(g_max * eq - kg, 0.0)
                    if avail <= 0:
                        for g in cands:
                            new_q[g] = 0.0
                            n_rej += 1
                    else:
                        qr = round_portfolio_gmax(np.array([tgt_w[g] * eq for g in cands]), avail, 1.0, [float(p_t[g]) for g in cands], [panel.specs[g] for g in cands])
                        for k, g in enumerate(cands):
                            new_q[g] = float(qr["qtys"][k])
                            if qr["orders"][k]["rejected"]:
                                n_rej += 1
                for g in np.flatnonzero(np.abs(new_q - old_q) > 1e-12):
                    gi = int(g)
                    px = float(p_t[gi]) if (np.isfinite(p_t[gi]) and p_t[gi] > 0) else float(last_px[gi])
                    c_tot, _, _, _ = compute_exit_cost_components(float(panel.tier_half_spread_bps[t, gi]), float(panel.tier_base_slip_bps[t, gi]), float(panel.sigma_720[t, gi]), 1.0)
                    cost = abs(new_q[gi] - old_q[gi]) * px * c_tot
                    eq -= cost
                    n_orders += 1
                    os_, ns_ = np.sign(old_q[gi]), np.sign(new_q[gi])
                    if os_ != 0 and ns_ != os_ and gi in active:
                        active[gi]["cost"] += cost * (abs(old_q[gi]) / abs(new_q[gi] - old_q[gi]))
                        closed.append(active.pop(gi))
                    if ns_ != 0 and ns_ != os_:
                        active[gi] = {"gross": 0.0, "fund": 0.0, "cost": cost * (abs(new_q[gi]) / abs(new_q[gi] - old_q[gi])) if os_ != 0 else cost}
                    elif gi in active and ns_ == os_:
                        active[gi]["cost"] += cost
                    qty[gi] = new_q[gi]
        for g in np.flatnonzero(qty != 0.0):
            if np.isfinite(p_t[g]) and p_t[g] > 0:
                last_px[g] = float(p_t[g])
    closed.extend(active.values())
    nets = np.array([c["gross"] + c["fund"] - c["cost"] for c in closed], dtype=np.float64)
    wins = nets[nets > 0.0]
    losses = nets[nets <= 0.0]
    tot_gross = sum(c["gross"] for c in closed)
    tot_cost = sum(c["cost"] for c in closed)
    return {
        "n_episodes": int(len(nets)),
        "win_rate_pct": round(float(np.mean(nets > 0.0) * 100.0), 2) if len(nets) > 0 else 0.0,
        "profit_factor": round(float(np.sum(wins) / max(-float(np.sum(losses)), 1e-9)), 3) if len(nets) > 0 else 0.0,
        "gross_price_pnl_usdt": round(float(tot_gross), 2),
        "funding_pnl_usdt": round(float(tot_fund), 2),
        "total_cost_usdt": round(float(tot_cost), 2),
        "n_orders": int(n_orders),
        "n_rejected": int(n_rej),
        "reject_rate_pct": round(float(n_rej / max(n_orders + n_rej, 1) * 100.0), 1),
    }


def _run_diag_bt(engine: BacktestEngine, panel: MarketPanel, bt_cfg: BacktestConfig, smod: SignalModel, *, variant_id: str, track_id: str, cost_regime: str, tail_ctx: tuple[np.ndarray, np.ndarray, np.ndarray]) -> tuple[dict[str, Any], BacktestResult]:
    s_idx = panel.pretrain_start_idx if bt_cfg.slice_name == "pretrain" else panel.sel_start_idx
    e_idx = panel.pretrain_end_idx if bt_cfg.slice_name == "pretrain" else panel.sel_end_idx
    t_steps = e_idx - s_idx + 1
    with observe_w_pre(panel, s_idx, t_steps) as w_pre_list:
        res = engine.run(bt_cfg, signal_model=smod)
    m = res.metrics
    rr = res.hourly_net_r
    non_price = rr - res.hourly_gross_r
    boot_res = _circular_block_boot_sharpe(rr, block_len=BLOCK_LEN_H, n_boot=N_BOOT_P10, seed=SEED_P10_BOOT + (hash_id_to_int(f"{track_id}|{cost_regime}|{variant_id}|{bt_cfg.slice_name}") % 10000))
    ruin = bool(m["ruin"])
    if ruin:
        p30_base, p30_rho1 = 1.0, 1.0
    else:
        mc_b = mc_dd_diagnostics(rr, n_paths=N_MC_PATHS, horizon_h=MC_HORIZON_H, block_len=BLOCK_LEN_H, breaker_frac=DAILY_BREAKER_FRAC, seed=SEED_P10_MC_DD + (hash_id_to_int(f"base|{track_id}|{cost_regime}|{variant_id}|{bt_cfg.slice_name}") % 10000))
        p30_base = float(mc_b["p_dd30_12m"])
        tail_mask, r_mkt_sl, sig_mkt_sl = tail_ctx
        rr_tail = rr.copy()
        for step_i in range(1, t_steps):
            if tail_mask[step_i] and sig_mkt_sl[step_i] > 1e-12:
                h_idx, w_arr = w_pre_list[step_i]
                if len(h_idx) > 0:
                    ti = s_idx + step_i
                    sig_i = panel.sigma_720[ti - 1, h_idx]
                    sig_i = np.where(np.isfinite(sig_i) & (sig_i > 0.0), sig_i, sig_mkt_sl[step_i])
                    rr_tail[step_i] = float(np.sum(w_arr * (sig_i / sig_mkt_sl[step_i]) * r_mkt_sl[step_i]) + non_price[step_i])
        mc_t = mc_dd_diagnostics(rr_tail, n_paths=N_MC_PATHS, horizon_h=MC_HORIZON_H, block_len=BLOCK_LEN_H, breaker_frac=DAILY_BREAKER_FRAC, seed=SEED_P10_MC_DD + (hash_id_to_int(f"rho1|{track_id}|{cost_regime}|{variant_id}|{bt_cfg.slice_name}") % 10000))
        p30_rho1 = float(mc_t["p_dd30_12m"])
    ts_sl = panel.ts_ms[s_idx : e_idx + 1]
    ex_23_03 = _ex_ablation_logg(rr, ts_sl, "2023-03") if bt_cfg.slice_name == "selection" else float("nan")
    meta = VARIANT_META[variant_id]
    return {
        "variant_id": variant_id, "model": meta["model"], "mode": meta["mode"], "g_max": meta["g_max"],
        "track_id": track_id, "universe": bt_cfg.account.universe,
        "equity_start_usdt": float(m["equity_start_usdt"]), "equity_end_usdt": float(m["equity_end_usdt"]),
        "cost_regime": cost_regime, "slice": bt_cfg.slice_name,
        "net_pnl_usdt": float(m["net_pnl_usdt"]), "net_return_pct": float(m["net_return_pct"]),
        "ann_log_growth": float(m["ann_log_growth"]), "monthly_comp_return_pct": float(m["monthly_comp_return_pct"]),
        "ann_comp_return_pct": float(m["ann_comp_return_pct"]),
        "net_sharpe": float(m["net_sharpe"]), "net_sharpe_ci_low": float(boot_res["boot_ci_low"]),
        "net_sharpe_ci_high": float(boot_res["boot_ci_high"]), "gross_sharpe": float(m["gross_sharpe"]),
        "max_drawdown_pct": float(m["max_drawdown_pct"]), "p_dd30_12m": p30_base, "p_dd30_12m_tail_rho1": p30_rho1,
        "liquidations": int(m["liquidations"]), "ruin": ruin, "breaker_trips": int(m["breaker_trips"]),
        "turnover_rt_per_yr": float(m["turnover_rt_per_yr"]), "avg_cost_bps_rt": float(m["avg_cost_bps_rt"]),
        "max_gross_hourly": float(m["max_gross_hourly"]), "avg_gross_exposure": float(m["avg_gross_exposure"]),
        "min_eq_mm_ratio": m["min_margin_ratio_eq_over_mm"],
        "fees_usdt": float(m["fees_usdt"]), "spread_usdt": float(m["spread_usdt"]),
        "slippage_usdt": float(m["slippage_usdt"]), "funding_income_usdt": float(m["funding_income_usdt"]),
        "price_pnl_usdt": float(m["price_pnl_usdt"]), "conservation_err_usdt": float(m["conservation_err_usdt"]),
        "n_trades": int(m["n_trades"]), "n_rejected_orders": int(m["n_rejected_orders"]),
        "ex_2023_03_logg": ex_23_03, "fixed_cost_scenarios": m["fixed_cost_scenarios"],
        "flash_crash_30pct": _flash_crash_30pct(m["max_gross_hourly"], meta["g_max"], bt_cfg.account.universe),
    }, res


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Phase 10 orthogonal Carry & Trend+Carry evaluation.")
    ap.add_argument("--skip-trials-append", action="store_true")
    return ap.parse_args()


def main() -> None:
    t0 = time.time()
    args = parse_args()
    print("=== Phase 10: Orthogonal Cross-Sectional Funding Carry & Trend+Carry ===", flush=True)
    prereg_sha = verify_prereg_lock()
    print(f"[1/7] Prereg SHA-256 verified: {prereg_sha}", flush=True)

    rows_before = count_trials_rows(TRIALS_PARQUET)
    if not args.skip_trials_append:
        assert rows_before == EXPECTED_TRIALS_BEFORE, f"Expected {EXPECTED_TRIALS_BEFORE}, got {rows_before}"

    panel = load_unsealed_panel()
    assert_unsealed(panel.ts_ms, "phase10_ortho_carry")
    assert_zero_oi_panel(panel)

    # Funding-regime compression diagnostic (2021 vs Selection 2022-10..2023-12)
    f_pre = panel.funding_per_h[panel.pretrain_start_idx : panel.pretrain_end_idx + 1]
    m_pre = panel.in_top30[panel.pretrain_start_idx : panel.pretrain_end_idx + 1] & np.isfinite(f_pre)
    f_sel = panel.funding_per_h[panel.sel_start_idx : panel.sel_end_idx + 1]
    m_sel = panel.in_top30[panel.sel_start_idx : panel.sel_end_idx + 1] & np.isfinite(f_sel)
    fp_vals = f_pre[m_pre]
    fs_vals = f_sel[m_sel]
    fp_cs_std = np.nanstd(np.where(m_pre, f_pre, np.nan), axis=1)
    fs_cs_std = np.nanstd(np.where(m_sel, f_sel, np.nan), axis=1)
    funding_regime = {
        "pretrain_mean_bps_h": round(float(np.mean(fp_vals) * 1e4), 4),
        "pretrain_median_bps_h": round(float(np.median(fp_vals) * 1e4), 4),
        "pretrain_iqr_bps_h": round(float((np.percentile(fp_vals, 75) - np.percentile(fp_vals, 25)) * 1e4), 4),
        "pretrain_std_bps_h": round(float(np.std(fp_vals) * 1e4), 4),
        "pretrain_pos_frac": round(float(np.mean(fp_vals > 0.0)), 4),
        "pretrain_cs_disp_mean_bps_h": round(float(np.nanmean(fp_cs_std) * 1e4), 4),
        "pretrain_mean_ann_pct": round(float(np.mean(fp_vals) * HOURS_PER_YEAR * 100.0), 2),
        "selection_mean_bps_h": round(float(np.mean(fs_vals) * 1e4), 4),
        "selection_median_bps_h": round(float(np.median(fs_vals) * 1e4), 4),
        "selection_iqr_bps_h": round(float((np.percentile(fs_vals, 75) - np.percentile(fs_vals, 25)) * 1e4), 4),
        "selection_std_bps_h": round(float(np.std(fs_vals) * 1e4), 4),
        "selection_pos_frac": round(float(np.mean(fs_vals > 0.0)), 4),
        "selection_cs_disp_mean_bps_h": round(float(np.nanmean(fs_cs_std) * 1e4), 4),
        "selection_mean_ann_pct": round(float(np.mean(fs_vals) * HOURS_PER_YEAR * 100.0), 2),
    }
    print(f"[2/7] Funding regime (top30 bps/h): Pre-train mean={funding_regime['pretrain_mean_bps_h']:+.3f} (std {funding_regime['pretrain_std_bps_h']:.3f}) | Selection mean={funding_regime['selection_mean_bps_h']:+.3f} (std {funding_regime['selection_std_bps_h']:.3f})", flush=True)

    c72 = CrossSectionalCarrySignal(window_h=72, name="c1_carry72")
    c168 = CrossSectionalCarrySignal(window_h=168, name="c2_carry168")
    n4 = N4BTCSpilloverSignal()
    e6 = E6TSMOMSignal()
    m10b = DailyMTFSignal(name="m10b_1m_ppo", npz_path=str(DEFAULT_PHASE9_SIGNALS), npz_key="sig_M10b", rm_key="rm_M10b")

    sig_models: dict[str, SignalModel] = {
        "C1": c72,
        "C2": c168,
        "C3": OrthogonalTrendCarrySignal(n4, c168, name="c3_ortho_n4_carry"),
        "C4": OrthogonalTrendCarrySignal(m10b, c168, name="c4_ortho_m10b_carry"),
    }

    print("[3/7] Evaluating 16 orthogonal variants x 3 tracks x 2 costs...", flush=True)
    engine = BacktestEngine(panel=panel)
    tail_sel = build_tail_shock_market(panel, "selection")
    tail_pre = build_tail_shock_market(panel, "pretrain")
    results_sel, results_pre = [], []
    sel_returns: dict[tuple[str, str, str], np.ndarray] = {}

    for trk in TRACKS:
        tid = trk["track_id"]
        acct = AccountConfig(trk["equity"], trk["universe"])
        for c_cfg in COST_REGIMES:
            cname = c_cfg["cost_regime"]
            cost = CostConfig(cost_mult=c_cfg["cost_mult"])
            for vid in VARIANTS:
                meta = VARIANT_META[vid]
                scfg = StrategyConfig(vid, meta["signal_family"], meta["sigma_target"], meta["g_max"])
                smod = sig_models[meta["model"]]
                rp, _ = _run_diag_bt(engine, panel, BacktestConfig(scfg, acct, "pretrain", cost=cost, skip_mc=True), smod, variant_id=vid, track_id=tid, cost_regime=cname, tail_ctx=tail_pre)
                results_pre.append(rp)
                rs, res_s = _run_diag_bt(engine, panel, BacktestConfig(scfg, acct, "selection", cost=cost, skip_mc=True), smod, variant_id=vid, track_id=tid, cost_regime=cname, tail_ctx=tail_sel)
                rs["ex_sol_logg"] = _run_ex_sol(panel, scfg, smod, acct) if cname == "taker_1x" else float("nan")
                results_sel.append(rs)
                sel_returns[(tid, cname, vid)] = res_s.hourly_net_r.copy()
                if cname == "taker_1x" and tid in ("acct_10k_top30", "acct_100_alt5_nosurv"):
                    print(
                        f"      Sel {tid:20s} {vid:26s}: PnL=${rs['net_pnl_usdt']:+9.2f} "
                        f"Mo={rs['monthly_comp_return_pct']:+5.2f}% NSR={rs['net_sharpe']:+.3f} "
                        f"Fund=${rs['funding_income_usdt']:+7.2f} DD={rs['max_drawdown_pct']:5.2f}% "
                        f"P30={rs['p_dd30_12m']:.3f}/{rs['p_dd30_12m_tail_rho1']:.3f} exSOL={rs['ex_sol_logg']:+.3f} Liq={rs['liquidations']}",
                        flush=True,
                    )

    # Trade-level Selection forensics (before vs after!)
    print("[4/7] Computing Selection trade-level Win Rate / PF / Funding / Rejection comparison...", flush=True)
    forensics_10k = {
        "E6_1x": _trade_episode_stats(panel, e6, 10_000.0, "top30_pit", "selection", 0.12, 1.0),
        "N4_1x": _trade_episode_stats(panel, n4, 10_000.0, "top30_pit", "selection", 0.12, 1.0),
        "M10b_1x": _trade_episode_stats(panel, m10b, 10_000.0, "top30_pit", "selection", 0.12, 1.0),
        "C1_carry72_1x": _trade_episode_stats(panel, c72, 10_000.0, "top30_pit", "selection", 0.12, 1.0),
        "C2_carry168_1x": _trade_episode_stats(panel, c168, 10_000.0, "top30_pit", "selection", 0.12, 1.0),
        "C3_n4_carry_1x": _trade_episode_stats(panel, sig_models["C3"], 10_000.0, "top30_pit", "selection", 0.12, 1.0),
        "C4_m10b_carry_1x": _trade_episode_stats(panel, sig_models["C4"], 10_000.0, "top30_pit", "selection", 0.12, 1.0),
    }
    forensics_100_2x = {
        "E6_2x": _trade_episode_stats(panel, e6, 100.0, "alt5_pit_nosurv", "selection", 0.24, 2.0),
        "N4_2x": _trade_episode_stats(panel, n4, 100.0, "alt5_pit_nosurv", "selection", 0.24, 2.0),
        "M10b_2x": _trade_episode_stats(panel, m10b, 100.0, "alt5_pit_nosurv", "selection", 0.24, 2.0),
        "C3_n4_carry_2x": _trade_episode_stats(panel, sig_models["C3"], 100.0, "alt5_pit_nosurv", "selection", 0.24, 2.0),
        "C4_m10b_carry_2x": _trade_episode_stats(panel, sig_models["C4"], 100.0, "alt5_pit_nosurv", "selection", 0.24, 2.0),
    }

    # Anchors & correlation matrix
    acct_10k = AccountConfig(10_000.0, "top30_pit")
    p1_r = engine.run(BacktestConfig(get_strategy_preset("p1_e6"), acct_10k, "selection", skip_mc=True))
    n4_r = engine.run(BacktestConfig(get_strategy_preset("n4_btcspill"), acct_10k, "selection", skip_mc=True))
    m10b_r = engine.run(BacktestConfig(get_strategy_preset("m10b_1m_ppo"), acct_10k, "selection", skip_mc=True))
    corr_keys = ["P1_e6", "N4", "M10b", "C1_carry72", "C2_carry168", "C3_n4_carry", "C4_m10b_carry"]
    corr_vecs = [
        p1_r.hourly_net_r, n4_r.hourly_net_r, m10b_r.hourly_net_r,
        sel_returns[("acct_10k_top30", "taker_1x", "C1_carry72_cs_s12")],
        sel_returns[("acct_10k_top30", "taker_1x", "C2_carry168_cs_s12")],
        sel_returns[("acct_10k_top30", "taker_1x", "C3_ortho_n4_carry_s12")],
        sel_returns[("acct_10k_top30", "taker_1x", "C4_ortho_m10b_carry_s12")],
    ]
    cmat = np.corrcoef(corr_vecs)
    corr_dict = {corr_keys[i]: {corr_keys[j]: round(float(cmat[i, j]), 4) for j in range(len(corr_keys))} for i in range(len(corr_keys))}

    # [5/7] DSR(666/673/676) & paired bootstraps
    print("[5/7] Computing DSR(666/673/676) & B=10,000 paired bootstraps...", flush=True)
    prior_df = pd.read_parquet(TRIALS_PARQUET)
    san_phases = {
        "phase2_round1_sanitized", "phase2_round2", "phase2_round3", "phase3_stage1",
        "phase4_portfolio", "phase4b_leverage_rr", "phase6a_new_edges", "phase6b_transformer",
        "phase7_daily_mtf", "phase8_xasset_gpu", "phase9_rl_posttrain",
    }
    prior_sr = prior_df.loc[prior_df["phase"].isin(san_phases) & (prior_df["slice"] == "selection") & (prior_df["metric_name"] == "net_sharpe"), "metric_value"].astype(float).to_numpy()
    assert len(prior_sr) == K_NOMINAL_ENTERING, f"Expected {K_NOMINAL_ENTERING}, got {len(prior_sr)}"
    p10_sr_h = [float(np.mean(rr) / np.std(rr, ddof=1)) if float(np.std(rr, ddof=1)) > 1e-15 else 0.0 for rr in sel_returns.values()]
    var_sr_h = float(np.var((prior_sr / math.sqrt(HOURS_PER_YEAR)).tolist() + p10_sr_h, ddof=1))

    for r in results_sel:
        rr = sel_returns[(r["track_id"], r["cost_regime"], r["variant_id"])]
        r["dsr_k666"] = float(_compute_dsr(rr, k_trials=K_NOMINAL_EXITING, var_sr_hourly=var_sr_h)["dsr"])
        r["dsr_k673"] = float(_compute_dsr(rr, k_trials=K_AUDIT_BASE, var_sr_hourly=var_sr_h)["dsr"])
        r["dsr_k676"] = float(_compute_dsr(rr, k_trials=K_AUDIT_EXITING, var_sr_hourly=var_sr_h)["dsr"])
        r["psr_k1"] = float(_psr_k1(rr))

    paired_10k = {}
    for mk in MODELS:
        v1 = f"{MODEL_PREFIX[mk]}_s12"
        rr1 = sel_returns[("acct_10k_top30", "taker_1x", v1)]
        paired_10k[f"{v1}-P1"] = paired_block_boot_p4(rr1, p1_r.hourly_net_r, block_len=BLOCK_LEN_H, n_boot=N_BOOT_P10, seed=SEED_P10_BOOT + hash_id_to_int(f"{v1}-P1") % 1000)
        paired_10k[f"{v1}-N4"] = paired_block_boot_p4(rr1, n4_r.hourly_net_r, block_len=BLOCK_LEN_H, n_boot=N_BOOT_P10, seed=SEED_P10_BOOT + hash_id_to_int(f"{v1}-N4") % 1000)
        paired_10k[f"{v1}-M10b"] = paired_block_boot_p4(rr1, m10b_r.hourly_net_r, block_len=BLOCK_LEN_H, n_boot=N_BOOT_P10, seed=SEED_P10_BOOT + hash_id_to_int(f"{v1}-M10b") % 1000)

    # Matched-leverage orthogonal gain tests (C3 - N4, C4 - M10b)
    for md in MODES:
        sf = md["suffix"]
        n4_m = engine.run(BacktestConfig(StrategyConfig(f"n4_{sf}", "n4_btcspill", md["sigma_target"], md["g_max"]), acct_10k, "selection", skip_mc=True))
        m10b_m = engine.run(BacktestConfig(StrategyConfig(f"m10b_{sf}", "m10b_1m_ppo", md["sigma_target"], md["g_max"], checkpoint_path=DEFAULT_PHASE9_SIGNALS), acct_10k, "selection", skip_mc=True))
        vc3, vc4 = f"C3_ortho_n4_carry_{sf}", f"C4_ortho_m10b_carry_{sf}"
        paired_10k[f"{vc3}-N4_{sf}"] = paired_block_boot_p4(sel_returns[("acct_10k_top30", "taker_1x", vc3)], n4_m.hourly_net_r, block_len=BLOCK_LEN_H, n_boot=N_BOOT_P10, seed=SEED_P10_BOOT + hash_id_to_int(f"{vc3}-N4") % 1000)
        paired_10k[f"{vc4}-M10b_{sf}"] = paired_block_boot_p4(sel_returns[("acct_10k_top30", "taker_1x", vc4)], m10b_m.hourly_net_r, block_len=BLOCK_LEN_H, n_boot=N_BOOT_P10, seed=SEED_P10_BOOT + hash_id_to_int(f"{vc4}-M10b") % 1000)

    by_sel = {(r["track_id"], r["cost_regime"], r["variant_id"]): r for r in results_sel}
    gates: dict[str, Any] = {}
    for vid in VARIANTS:
        r10 = by_sel[("acct_10k_top30", "taker_1x", vid)]
        r10_2x = by_sel[("acct_10k_top30", "taker_2x", vid)]
        r100 = by_sel[("acct_100_alt5_nosurv", "taker_1x", vid)]
        g_map: dict[str, Any] = {
            "P10-10PCT-10K": "PASS" if (r10["monthly_comp_return_pct"] >= 10.0 and r10["ann_log_growth"] >= TEN_PCT_MO_LOGG and r10_2x["ann_log_growth"] > 0.0 and r10["ex_sol_logg"] > 0.0 and r10["ex_2023_03_logg"] > 0.0 and (not r10["ruin"])) else "FAIL",
            "P10-10PCT-100": "PASS" if (r100["monthly_comp_return_pct"] >= 10.0 and r100["fixed_cost_scenarios"]["$2/mo"]["net_pnl_after_fixed_usdt"] > 0.0 and r100["ex_sol_logg"] > 0.0 and (not r100["ruin"])) else "FAIL",
        }
        if VARIANT_META[vid]["mode"] == "1x":
            p_p1 = 1.0 - float(paired_10k[f"{vid}-P1"]["p_delta_logg_gt0"])
            p_n4 = 1.0 - float(paired_10k[f"{vid}-N4"]["p_delta_logg_gt0"])
            p_m10b = 1.0 - float(paired_10k[f"{vid}-M10b"]["p_delta_logg_gt0"])
            ok_1x = (
                r10["net_pnl_usdt"] > max(ANCHOR_P1_SEL_10K_PNL, ANCHOR_N4_SEL_10K_PNL, ANCHOR_M10B_SEL_10K_PNL)
                and p_p1 < 0.05 and p_n4 < 0.05 and p_m10b < 0.05
                and r10["p_dd30_12m"] < 0.05 and r10["dsr_k666"] >= 0.95 and r10["dsr_k676"] >= 0.95
                and r10["ex_sol_logg"] > 0.0 and r10["ex_2023_03_logg"] > 0.0 and r10_2x["ann_log_growth"] > 0.0 and (not r10["ruin"])
            )
            g_map["P10-1X"] = "PASS" if ok_1x else "FAIL"
        sf = vid.split("_")[-1] if vid.endswith("s12") else "_".join(vid.split("_")[-2:])
        if VARIANT_META[vid]["model"] == "C3":
            p_og = 1.0 - float(paired_10k[f"{vid}-N4_{sf}"]["p_delta_logg_gt0"])
            g_map["P10-ORTHO-GAIN"] = "PASS" if p_og < 0.05 else "FAIL"
            g_map["p_vs_base"] = p_og
        elif VARIANT_META[vid]["model"] == "C4":
            p_og = 1.0 - float(paired_10k[f"{vid}-M10b_{sf}"]["p_delta_logg_gt0"])
            g_map["P10-ORTHO-GAIN"] = "PASS" if p_og < 0.05 else "FAIL"
            g_map["p_vs_base"] = p_og
        gates[vid] = g_map

    # [6/7] Independent NautilusTrader cross-check on top 1x & top non-ruined 5x/8x
    top_1x = max([f"{MODEL_PREFIX[m]}_s12" for m in MODELS], key=lambda v: by_sel[("acct_10k_top30", "taker_1x", v)]["net_pnl_usdt"])
    hi_cands = [v for v in VARIANTS if VARIANT_META[v]["mode"] in ("5x", "8x") and not by_sel[("acct_10k_top30", "taker_1x", v)]["ruin"]]
    top_hi = max(hi_cands, key=lambda v: by_sel[("acct_10k_top30", "taker_1x", v)]["net_pnl_usdt"]) if hi_cands else None
    nt_checks = {}
    for vchk in ([top_1x] + ([top_hi] if top_hi else [])):
        mt = VARIANT_META[vchk]
        print(f"[6/7] NautilusTrader cross-check on {vchk}...", flush=True)
        ntr = run_nautilus_comparison(
            BacktestConfig(StrategyConfig(vchk, mt["signal_family"], mt["sigma_target"], mt["g_max"]), acct_10k, "selection", skip_mc=True),
            panel=panel, signal_model=sig_models[mt["model"]], fill_mode="p_fill",
        )
        nt_checks[vchk] = ntr
        print(f"      NT {vchk}: Custom=${ntr['custom_net_pnl_usdt']:+.2f} | NT=${ntr['nautilus_reconciled_net_pnl_usdt']:+.2f} | Δ={ntr['net_pnl_diff_usdt']:+.2f} ({ntr['net_pnl_diff_pct_of_pnl']:.3f}%) | {'PASS' if ntr['parity_ok_5pct'] else 'FAIL'}", flush=True)

    # [7/7] Atomic append +864 rows to research/trials.parquet
    date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    if not args.skip_trials_append:
        print(f"[7/7] Appending +{EXPECTED_ROWS_APPEND} rows to research/trials.parquet...", flush=True)
        new_rows = []
        tnum = TRIAL_ID_START_NUM - 1
        for r in results_sel:
            notes = (
                f"phase={PHASE_TAG};model={r['model']};mode={r['mode']};cost_regime={r['cost_regime']};"
                f"g_max={r['g_max']:.1f};K_nominal_sel={K_NOMINAL_EXITING};K_audit_base={K_AUDIT_BASE};"
                f"K_audit_grid={K_AUDIT_EXITING};dsr_k673={r['dsr_k673']:.4f};dsr_k676={r['dsr_k676']:.4f};"
                f"psr_k1={r['psr_k1']:.4f};monthly_comp_pct={r['monthly_comp_return_pct']:.4f};"
                f"liquidations={r['liquidations']};ruin={r['ruin']};breaker_trips={r['breaker_trips']};"
                f"p_dd30_tail_rho1={r['p_dd30_12m_tail_rho1']:.4f}"
            )
            m_vals = {
                "net_log_growth_ann": (r["ann_log_growth"], float("nan"), float("nan")),
                "net_sharpe": (r["net_sharpe"], r["net_sharpe_ci_low"], r["net_sharpe_ci_high"]),
                "gross_sharpe": (r["gross_sharpe"], float("nan"), float("nan")),
                "net_pnl_usdt": (r["net_pnl_usdt"], float("nan"), float("nan")),
                "max_drawdown_pct": (r["max_drawdown_pct"], float("nan"), float("nan")),
                "p_dd30_12m": (r["p_dd30_12m"], float("nan"), float("nan")),
                "turnover_rt_per_yr": (r["turnover_rt_per_yr"], float("nan"), float("nan")),
                "avg_cost_bps_rt": (r["avg_cost_bps_rt"], float("nan"), float("nan")),
                "dsr_running": (r["dsr_k666"], float("nan"), float("nan")),
            }
            for mn, (mv, cl, ch) in m_vals.items():
                tnum += 1
                new_rows.append({
                    "trial_id": f"P10-{tnum:04d}", "phase": PHASE_TAG, "date_utc": date_str,
                    "author": "edge_researcher", "variant_name": f"{r['variant_id']}_{r['cost_regime']}",
                    "universe": r["universe"], "account_size_usdt": r["equity_start_usdt"], "slice": "selection",
                    "metric_name": mn, "metric_value": float(mv), "ci_low": float(cl), "ci_high": float(ch),
                    "status": "RUIN_LIQUIDATED" if r["ruin"] else ("LOW_DSR_UNVALIDATED" if r["dsr_k666"] < 0.50 else "PASS_DSR"),
                    "notes": notes, "code_ref": "research/phase10/run_phase10_ortho_carry.py",
                })
        assert len(new_rows) == EXPECTED_ROWS_APPEND
        append_trials_rows(normalise_trials_frame(pd.DataFrame(new_rows, columns=TRIALS_COLUMNS)), path=TRIALS_PARQUET)
        rows_after = count_trials_rows(TRIALS_PARQUET)
        assert rows_after == EXPECTED_TRIALS_AFTER, f"Expected {EXPECTED_TRIALS_AFTER}, got {rows_after}"
    else:
        rows_after = rows_before

    payload = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": round(time.time() - t0, 2),
        "prereg_sha256": prereg_sha,
        "funding_regime": funding_regime,
        "forensics_selection_10k_1x": forensics_10k,
        "forensics_selection_100_2x": forensics_100_2x,
        "corr_matrix_10k_1x": corr_dict,
        "paired_diffs_10k_sel": paired_10k,
        "gates": gates,
        "nautilus_checks": nt_checks,
        "multiple_testing": {"rows_before": rows_before, "rows_after": rows_after, "rows_appended": rows_after - rows_before, "k_nominal": K_NOMINAL_EXITING, "k_audit_base": K_AUDIT_BASE, "k_audit_grid": K_AUDIT_EXITING, "var_sr_hourly": var_sr_h},
        "results_selection": results_sel,
        "results_pretrain": results_pre,
    }
    RESULTS_JSON_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Write concise report
    lines = [
        "# Phase 10 Report — Orthogonal Cross-Sectional Funding Carry & Trend+Carry Portfolios",
        "",
        f"- **Generated (UTC):** `{payload['generated_utc']}` (`elapsed {payload['elapsed_s']:.1f}s`)",
        f"- **Prereg SHA-256:** `{prereg_sha}` (`PASS`)",
        f"- **Funding Regime Compression (`top30` bps/h):** Pre-train `{funding_regime['pretrain_mean_bps_h']:+.3f}` (std `{funding_regime['pretrain_std_bps_h']:.3f}`) → Selection `{funding_regime['selection_mean_bps_h']:+.3f}` (std `{funding_regime['selection_std_bps_h']:.3f}`)",
        f"- **Multiple-Testing Ledger:** `{rows_before} -> {rows_after}` (`K_nominal={K_NOMINAL_EXITING}`, `K_audit_base={K_AUDIT_BASE}`, `K_audit_grid={K_AUDIT_EXITING}`)",
        "",
        "## Selection OOS — `$10,000 top30_pit` (`taker_1x`, `14.17 mo`)",
        "",
        "| Variant | Net PnL | Mo Comp | Ann LogG | Net SR | Fund `$` | Max DD | `P30` Base / `ρ=1` | `ex-SOL` | `2×` LogG | `DSR(666/676)` | `10%/mo` |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | :---: | :---: |",
    ]
    for vid in VARIANTS:
        r1 = by_sel[("acct_10k_top30", "taker_1x", vid)]
        r2 = by_sel[("acct_10k_top30", "taker_2x", vid)]
        lines.append(
            f"| `{vid}` | `${r1['net_pnl_usdt']:+,.2f}` | `{r1['monthly_comp_return_pct']:+.2f}%` | `{r1['ann_log_growth']:+.4f}` | "
            f"`{r1['net_sharpe']:+.3f}` | `${r1['funding_income_usdt']:+,.0f}` | `{r1['max_drawdown_pct']:.2f}%` | `{r1['p_dd30_12m']:.3f}/{r1['p_dd30_12m_tail_rho1']:.3f}` | "
            f"`{r1['ex_sol_logg']:+.3f}` | `{r2['ann_log_growth']:+.4f}` | `{r1['dsr_k666']*100:.2f}%/{r1['dsr_k676']*100:.2f}%` | `{gates[vid]['P10-10PCT-10K']}` |"
        )
    lines.extend([
        "",
        "## Selection OOS — `$100 alt5_pit_nosurv` (`taker_1x`, `14.17 mo`)",
        "",
        "| Variant | Net PnL | Mo Comp | Max DD | `P30` Base / `ρ=1` | `$2/mo` Net | `ex-SOL` | `10%/mo` |",
        "| :--- | ---: | ---: | ---: | :---: | ---: | ---: | :---: |",
    ])
    for vid in VARIANTS:
        r1 = by_sel[("acct_100_alt5_nosurv", "taker_1x", vid)]
        f2 = r1["fixed_cost_scenarios"]["$2/mo"]["net_pnl_after_fixed_usdt"]
        lines.append(
            f"| `{vid}` | `${r1['net_pnl_usdt']:+.2f}` | `{r1['monthly_comp_return_pct']:+.2f}%` | `{r1['max_drawdown_pct']:.1f}%` | "
            f"`{r1['p_dd30_12m']:.3f}/{r1['p_dd30_12m_tail_rho1']:.3f}` | `${f2:+.2f}` | `{r1['ex_sol_logg']:+.3f}` | `{gates[vid]['P10-10PCT-100']}` |"
        )
    lines.extend(["", "## Trade-Level Forensics (`$10k 1×` Selection)", "", "| Strategy | Episodes | Win Rate | Profit Factor | Gross `$` | Funding `$` | Cost `$` | Reject `%` |", "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for k, v in forensics_10k.items():
        lines.append(f"| `{k}` | `{v['n_episodes']}` | `{v['win_rate_pct']:.1f}%` | `{v['profit_factor']:.3f}` | `${v['gross_price_pnl_usdt']:+,.2f}` | `${v['funding_pnl_usdt']:+,.2f}` | `${v['total_cost_usdt']:,.2f}` | `{v['reject_rate_pct']:.1f}%` |")
    lines.extend(["", "## Trade-Level Forensics (`$100 alt5_pit_nosurv 2×` Selection)", "", "| Strategy | Episodes | Win Rate | Profit Factor | Gross `$` | Funding `$` | Cost `$` | Reject `%` |", "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for k, v in forensics_100_2x.items():
        lines.append(f"| `{k}` | `{v['n_episodes']}` | `{v['win_rate_pct']:.1f}%` | `{v['profit_factor']:.3f}` | `${v['gross_price_pnl_usdt']:+,.2f}` | `${v['funding_pnl_usdt']:+,.2f}` | `${v['total_cost_usdt']:,.2f}` | `{v['reject_rate_pct']:.1f}%` |")
    lines.extend(["", "## Return Correlation Matrix (`$10k 1×` Selection)", "", "| | " + " | ".join(corr_keys) + " |", "| :--- |" + " ---: |" * len(corr_keys)])
    for rk in corr_keys:
        lines.append(f"| `{rk}` | " + " | ".join(f"`{corr_dict[rk][ck]:+.3f}`" for ck in corr_keys) + " |")
    REPORT_MD_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Done in {time.time() - t0:.1f}s -> {RESULTS_JSON_PATH}", flush=True)


if __name__ == "__main__":
    main()
