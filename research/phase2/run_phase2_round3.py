"""Phase 2 Round 3 (FINAL Phase 2 Round) — Low-Turnover Variants of E6_tsmom_volnorm_12.

Strictly implements locked ``research/phase2/phase2_round3_prereg.md``
(SHA-256: 1EC5B253C33793C9DF311D8CE1DE122EC869A0363C3761AED201CB8F54806C65).

Variants (2, zero tuning, zero OI, strictly causal):
  - E9_e6_weekly_rebal: identical E6, cadence weekly Monday 00:00Z (forced closes/breaker hourly).
  - E9b_e6_slow_horizons: identical E6 daily 00:00Z, horizons {168, 336, 720, 1440}h
    (requiring {168, 336, 720} valid; mean over valid subset) + kappa_b = 6.0.

Phase 2 ENDS after Round 3 regardless of outcome.
Research code only — no live orders, no exchange keys, no real money.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.phase2.run_phase2_edges import (
    ACCOUNT_TRACKS,
    BLOCK_LEN_H,
    COST_REGIMES,
    DAILY_BREAKER_FRAC,
    DEFAULT_OUT_DIR,
    EDGES as R1_EDGES,
    FIXED_COSTS_MONTHLY,
    HOURS_PER_MONTH,
    HOURS_PER_YEAR,
    MC_HORIZON_H,
    N_BOOT,
    N_MC_PATHS,
    SEED_P2_BOOT,
    SEED_P2_MC_DD,
    SIGMA_TARGET_ANN,
    TRIALS_PARQUET,
    PanelData,
    _circular_block_boot_sharpe,
    _compute_cost_arrays_1x,
    _compute_cost_components,
    _compute_dsr,
    _compute_k_eff,
    _mc_p_dd30_12m,
    _rolling_epoch_log_ret,
    classify_survival,
    fmt_pct,
    fmt_usdt,
    hash_id_to_int,
    load_panel_data,
    simulate_edge as simulate_edge_r1,
)
from research.phase2.run_phase2_round2 import (
    R2_EDGES,
    R2Features,
    _compute_e6_base_vector,
    _get_sigma_r2_ann,
    _vol_norm,
    build_r2_features,
    paired_block_boot,
    simulate_edge_r2,
)
from research.pipeline.artifacts import append_trials_rows, count_trials_rows
from research.pipeline.costs import compute_be_sr_log, summarize_net_pnl
from research.pipeline.execution import DailyLossBreaker, round_portfolio_no_leverage

PREREG_R3_PATH = DEFAULT_OUT_DIR / "phase2_round3_prereg.md"
PREREG_R3_EXPECTED_SHA256 = "1EC5B253C33793C9DF311D8CE1DE122EC869A0363C3761AED201CB8F54806C65"
R1_RESULTS_JSON = DEFAULT_OUT_DIR / "phase2_round1_results.json"
R2_RESULTS_JSON = DEFAULT_OUT_DIR / "phase2_round2_results.json"

R3_EDGES: tuple[str, ...] = (
    "E9_e6_weekly_rebal",
    "E9b_e6_slow_horizons",
)

# Immutable Round 2 anchor (phase2_round3_prereg.md Sec 2 & Sec 5.4)
E6_ANCHOR_NSR = 1.1586
E6_ANCHOR_LOGG = 0.152258
E6_ANCHOR_SR_GAP = 1.8635 - 1.1586  # 0.7049
BAR_NSR_R3 = E6_ANCHOR_NSR + 0.15  # >= +1.3086
BAR_LOGG_R3 = E6_ANCHOR_LOGG + 0.02  # >= +0.172258


def verify_prereg_lock() -> str:
    h = hashlib.sha256(PREREG_R3_PATH.read_bytes()).hexdigest().upper()
    if h != PREREG_R3_EXPECTED_SHA256:
        raise RuntimeError(f"Round 3 prereg SHA-256 mismatch: got {h}, expected {PREREG_R3_EXPECTED_SHA256}")
    return h


def _buffer_kappa(panel: PanelData, t: int, e_idxs: np.ndarray, w_tgt: np.ndarray, kappa_b: float) -> np.ndarray:
    g_t = float(np.sum(np.abs(w_tgt)))
    n_act = max(len(e_idxs), 1)
    c_rt = 2.0 * _compute_cost_arrays_1x(panel, t, e_idxs)
    frac = np.clip(kappa_b * np.power(c_rt, 1.0 / 3.0) * (SIGMA_TARGET_ANN ** (2.0 / 3.0)), 0.10, 0.40)
    return (max(g_t, 0.05) / float(n_act)) * frac


def _compute_e9b_vector(
    panel: PanelData,
    r2: R2Features,
    r_1440h: np.ndarray,
    valid_1440h: np.ndarray,
    t: int,
    u_idxs: np.ndarray,
    can_hold_all: np.ndarray,
    cov_cache: dict[tuple[int, tuple[int, ...]], np.ndarray],
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Compute unbuffered E9b target weights: {168, 336, 720, 1440}h (require {168, 336, 720})."""
    elig_local = (
        panel.tradable[t, u_idxs]
        & (~panel.is_frozen[t, u_idxs])
        & np.isfinite(panel.sigma_ann[t, u_idxs])
        & np.isfinite(panel.sigma_720[t, u_idxs])
        & (panel.sigma_720[t, u_idxs] > 0.0)
        & panel.valid_168h[t, u_idxs]
        & panel.valid_336h[t, u_idxs]
        & r2.valid_720h[t, u_idxs]
        & can_hold_all[t, u_idxs]
    )
    e_idxs = u_idxs[elig_local]
    if len(e_idxs) == 0:
        return np.array([], dtype=np.int64), np.array([], dtype=np.float64), 0, 0

    sig720 = panel.sigma_720[t, e_idxs]
    sig_ann = panel.sigma_ann[t, e_idxs]
    s3 = (
        np.tanh(panel.r_168h[t, e_idxs] / (sig720 * math.sqrt(168.0)))
        + np.tanh(panel.r_336h[t, e_idxs] / (sig720 * math.sqrt(336.0)))
        + np.tanh(r2.r_720h[t, e_idxs] / (sig720 * math.sqrt(720.0)))
    )
    v1440 = valid_1440h[t, e_idxs]
    t1440 = np.where(v1440, np.tanh(r_1440h[t, e_idxs] / (sig720 * math.sqrt(1440.0))), 0.0)
    cnt = np.where(v1440, 4.0, 3.0)
    s = (s3 + t1440) / cnt
    n_4h = int(np.sum(v1440))
    n_3h = int(len(e_idxs) - n_4h)

    cov_base = _get_sigma_r2_ann(panel, t, e_idxs, cov_cache)
    w_raw = s / sig_ann
    w_tgt = _vol_norm(w_raw, cov_base, SIGMA_TARGET_ANN)
    return e_idxs, w_tgt, n_4h, n_3h


def simulate_edge_r3(
    panel: PanelData,
    r2: R2Features,
    r_1440h: np.ndarray,
    valid_1440h: np.ndarray,
    edge_id: str,
    track: dict[str, Any],
    cost_regime: str,
    slice_name: str,
    cov_cache: dict[tuple[int, tuple[int, ...]], np.ndarray],
) -> tuple[dict[str, Any], np.ndarray]:
    """Run exact causal hour-by-hour simulation for E9_e6_weekly_rebal or E9b_e6_slow_horizons."""
    equity_start = float(track["equity"])
    univ_name = str(track["universe"])
    is_top30 = univ_name == "top30_pit"
    univ_mask_all = panel.in_top30 if is_top30 else panel.in_alt5
    can_hold_all = panel.can_hold_next_top30 if is_top30 else panel.can_hold_next_alt5

    if slice_name == "pretrain":
        s_idx, e_idx = panel.pretrain_start_idx, panel.pretrain_end_idx
    elif slice_name == "selection":
        s_idx, e_idx = panel.sel_start_idx, panel.sel_end_idx
    else:
        raise ValueError(f"Unsupported slice_name: {slice_name!r}")

    t_steps = e_idx - s_idx + 1
    years = t_steps / HOURS_PER_YEAR
    n_sym = len(panel.symbols)

    qty_exec = np.zeros(n_sym, dtype=np.float64)
    w_ideal_exec = np.zeros(n_sym, dtype=np.float64)
    last_fill_px = np.zeros(n_sym, dtype=np.float64)
    last_hs_bps = np.zeros(n_sym, dtype=np.float64)
    last_bs_bps = np.zeros(n_sym, dtype=np.float64)
    last_sig720 = np.zeros(n_sym, dtype=np.float64)
    equity = equity_start
    breaker = DailyLossBreaker(limit_frac=DAILY_BREAKER_FRAC, manual_reset_required=False)

    hourly_net_r = np.zeros(t_steps, dtype=np.float64)
    hourly_gross_r = np.zeros(t_steps, dtype=np.float64)
    eq_curve = np.empty(t_steps + 1, dtype=np.float64)
    eq_curve[0] = equity_start

    tot_price_pnl_actual = 0.0
    tot_price_pnl_ideal = 0.0
    tot_funding_drag = 0.0
    tot_fees = 0.0
    tot_spread = 0.0
    tot_slip = 0.0
    tot_traded_notional = 0.0
    tot_abs_dw = 0.0
    n_trades = 0
    n_fills_ohlc4 = 0
    n_fills_5m_fb = 0
    n_forced_closes = 0
    n_breaker_trips = 0
    n_rejected_orders = 0
    max_gross_ratio = 0.0
    gross_series = np.zeros(t_steps, dtype=np.float64)
    tot_4h_coin_days = 0
    tot_3h_coin_days = 0

    for step_i in range(t_steps):
        t = s_idx + step_i
        ts_now = int(panel.ts_ms[t])
        eq_before = equity
        if eq_before <= 0.0:
            eq_curve[step_i + 1] = equity
            continue

        # STEP A (RT-P2-02 FIX): Realize t-1 -> t holding PnL, funding, and unexpected halt/freeze/epoch liq AT bar t
        bar_price_pnl_actual = 0.0
        bar_price_pnl_ideal = 0.0
        bar_funding_drag = 0.0
        halt_liq_fee = 0.0
        halt_liq_spr = 0.0
        halt_liq_slp = 0.0

        if step_i > 0:
            held_in = np.flatnonzero(qty_exec != 0.0)
            if len(held_in) > 0:
                valid_in = panel.next_bar_contiguous_same_epoch[t - 1, held_in]
                hv = held_in[valid_in]
                if len(hv) > 0:
                    p0 = last_fill_px[hv]
                    p1 = panel.p_fill[t, hv]
                    bar_price_pnl_actual = float(np.sum(qty_exec[hv] * (p1 - p0)))
                    f_set = panel.funding_settles[t, hv]
                    if np.any(f_set):
                        hf = hv[f_set]
                        f_rate = np.where(np.isfinite(panel.funding_event_rate[t, hf]), panel.funding_event_rate[t, hf], 0.0)
                        mk = panel.mark_close[t, hf]
                        mk = np.where(np.isfinite(mk) & (mk > 0.0), mk, panel.p_fill[t, hf])
                        bar_funding_drag = float(np.sum(qty_exec[hf] * mk * f_rate))
                hbad = held_in[~valid_in]
                for g_np in hbad:
                    g = int(g_np)
                    px_liq = float(last_fill_px[g])
                    trd_not = abs(qty_exec[g]) * px_liq
                    _, f_f, s_f, sl_f = _compute_cost_components(
                        float(last_hs_bps[g]),
                        float(last_bs_bps[g]),
                        float(last_sig720[g]),
                        cost_regime,
                    )
                    halt_liq_fee += trd_not * f_f
                    halt_liq_spr += trd_not * s_f
                    halt_liq_slp += trd_not * sl_f
                    tot_traded_notional += trd_not
                    tot_abs_dw += trd_not / eq_before if eq_before > 0.0 else 0.0
                    n_trades += 1
                    n_forced_closes += 1
                    qty_exec[g] = 0.0
                    w_ideal_exec[g] = 0.0

            ideal_in = np.flatnonzero(w_ideal_exec != 0.0)
            if len(ideal_in) > 0:
                v_id = panel.next_bar_contiguous_same_epoch[t - 1, ideal_in]
                hi = ideal_in[v_id]
                if len(hi) > 0:
                    p0i = panel.p_fill[t - 1, hi]
                    p1i = panel.p_fill[t, hi]
                    ok_p = np.isfinite(p0i) & np.isfinite(p1i) & (p0i > 0.0) & (p1i > 0.0)
                    if np.any(ok_p):
                        ret_id = (p1i[ok_p] - p0i[ok_p]) / p0i[ok_p]
                        bar_price_pnl_ideal = float(eq_before * np.sum(w_ideal_exec[hi[ok_p]] * ret_id))
                w_ideal_exec[ideal_in[~v_id]] = 0.0

        equity = max(eq_before + bar_price_pnl_actual - bar_funding_drag - (halt_liq_fee + halt_liq_spr + halt_liq_slp), 0.0)
        if equity <= 0.0:
            tot_price_pnl_actual += bar_price_pnl_actual
            tot_price_pnl_ideal += bar_price_pnl_ideal
            tot_funding_drag += bar_funding_drag
            tot_fees += halt_liq_fee
            tot_spread += halt_liq_spr
            tot_slip += halt_liq_slp
            eq_curve[step_i + 1] = 0.0
            hourly_net_r[step_i] = -1.0
            hourly_gross_r[step_i] = (bar_price_pnl_actual - bar_funding_drag) / eq_before if eq_before > 0.0 else 0.0
            continue

        halted_now = breaker.update(ts_now, equity)

        u_mask = univ_mask_all[t] & panel.present[t] & np.isfinite(panel.p_fill[t]) & (panel.p_fill[t] > 0.0)
        u_idxs = np.flatnonzero(u_mask)
        held_idxs = np.flatnonzero(qty_exec != 0.0)

        forced_close_set: set[int] = set()
        for idx in held_idxs:
            if not can_hold_all[t, idx]:
                forced_close_set.add(int(idx))

        new_qty = qty_exec.copy()
        new_ideal_w = w_ideal_exec.copy()
        do_trade_idxs: set[int] = set(forced_close_set)
        target_w_full = np.zeros(n_sym, dtype=np.float64)
        p_t = panel.p_fill[t]
        cur_w_full = np.where(np.isfinite(p_t) & (p_t > 0.0), (qty_exec * p_t) / eq_before, 0.0)
        all_force_close = False

        if halted_now:
            if len(held_idxs) > 0:
                all_force_close = True
                for idx in held_idxs:
                    do_trade_idxs.add(int(idx))
                    target_w_full[idx] = 0.0
                    new_ideal_w[idx] = 0.0
        elif edge_id == "E9_e6_weekly_rebal" and panel.is_mon_00[t]:
            e_idxs, w_tgt = _compute_e6_base_vector(panel, r2, t, u_idxs, can_hold_all, asym_down=False, cov_cache=cov_cache)
            if len(e_idxs) > 0:
                delta = _buffer_kappa(panel, t, e_idxs, w_tgt, kappa_b=4.0)
                w_prev = cur_w_full[e_idxs]
                exec_mask = (np.abs(w_tgt - w_prev) > delta) | (w_tgt == 0.0) | ((w_tgt * w_prev < 0.0) & (np.abs(w_tgt) > delta))
                for loc_i, g_i in enumerate(e_idxs):
                    target_w_full[g_i] = w_tgt[loc_i]
                    if exec_mask[loc_i]:
                        do_trade_idxs.add(int(g_i))
                        new_ideal_w[g_i] = w_tgt[loc_i]
            e_set = set(int(x) for x in e_idxs)
            for idx in held_idxs:
                if int(idx) not in e_set:
                    target_w_full[idx] = 0.0
                    do_trade_idxs.add(int(idx))
                    new_ideal_w[idx] = 0.0

        elif edge_id == "E9b_e6_slow_horizons" and panel.is_day_00[t]:
            e_idxs, w_tgt, n_4h, n_3h = _compute_e9b_vector(panel, r2, r_1440h, valid_1440h, t, u_idxs, can_hold_all, cov_cache)
            tot_4h_coin_days += n_4h
            tot_3h_coin_days += n_3h
            if len(e_idxs) > 0:
                delta = _buffer_kappa(panel, t, e_idxs, w_tgt, kappa_b=6.0)
                w_prev = cur_w_full[e_idxs]
                exec_mask = (np.abs(w_tgt - w_prev) > delta) | (w_tgt == 0.0) | ((w_tgt * w_prev < 0.0) & (np.abs(w_tgt) > delta))
                for loc_i, g_i in enumerate(e_idxs):
                    target_w_full[g_i] = w_tgt[loc_i]
                    if exec_mask[loc_i]:
                        do_trade_idxs.add(int(g_i))
                        new_ideal_w[g_i] = w_tgt[loc_i]
            e_set = set(int(x) for x in e_idxs)
            for idx in held_idxs:
                if int(idx) not in e_set:
                    target_w_full[idx] = 0.0
                    do_trade_idxs.add(int(idx))
                    new_ideal_w[idx] = 0.0

        bar_cost_fee = 0.0
        bar_cost_spr = 0.0
        bar_cost_slp = 0.0

        if do_trade_idxs:
            if all_force_close:
                for g in do_trade_idxs:
                    if qty_exec[g] != 0.0:
                        px = float(panel.p_fill[t, g]) if (math.isfinite(panel.p_fill[t, g]) and panel.p_fill[t, g] > 0.0) else float(panel.ohlc4[t, g])
                        if not (math.isfinite(px) and px > 0.0):
                            px = float(panel.close[t, g])
                        trd_not = abs(qty_exec[g]) * px
                        _, f_f, s_f, sl_f = _compute_cost_components(
                            float(panel.tier_half_spread_bps[t, g]),
                            float(panel.tier_base_slip_bps[t, g]),
                            float(panel.sigma_720[t, g]),
                            cost_regime,
                        )
                        bar_cost_fee += trd_not * f_f
                        bar_cost_spr += trd_not * s_f
                        bar_cost_slp += trd_not * sl_f
                        tot_traded_notional += trd_not
                        tot_abs_dw += trd_not / eq_before if eq_before > 0.0 else 0.0
                        n_trades += 1
                        n_forced_closes += 1
                        if panel.fill_is_ohlc4[t, g]:
                            n_fills_ohlc4 += 1
                        elif panel.pbar_fallback_5m[t, g]:
                            n_fills_5m_fb += 1
                        new_qty[g] = 0.0
                        new_ideal_w[g] = 0.0
                n_breaker_trips += 1
            else:
                trade_list = sorted(do_trade_idxs)
                round_cands: list[int] = []
                for g in trade_list:
                    if g in forced_close_set or target_w_full[g] == 0.0:
                        new_qty[g] = 0.0
                        if g in forced_close_set:
                            n_forced_closes += 1
                            new_ideal_w[g] = 0.0
                    else:
                        round_cands.append(g)

                if round_cands and equity > 0.0:
                    kept_idxs = [int(i) for i in np.flatnonzero(new_qty != 0.0) if int(i) not in do_trade_idxs]
                    kept_gross = sum(
                        abs(new_qty[g]) * float(panel.p_fill[t, g])
                        for g in kept_idxs
                        if math.isfinite(panel.p_fill[t, g]) and panel.p_fill[t, g] > 0.0
                    )
                    avail_eq = max(equity - kept_gross, 0.0)
                    if avail_eq <= 0.0:
                        for g in round_cands:
                            new_qty[g] = 0.0
                            n_rejected_orders += 1
                        max_gross_ratio = max(max_gross_ratio, kept_gross / equity)
                    else:
                        n_rc = len(round_cands)
                        rc_p = [float(panel.p_fill[t, g]) for g in round_cands]
                        rc_sp = [panel.specs[g] for g in round_cands]
                        rc_a = np.array([(target_w_full[g] * equity / avail_eq) * float(n_rc) for g in round_cands], dtype=np.float64)
                        q_res = round_portfolio_no_leverage(rc_a, avail_eq, rc_p, rc_sp)
                        total_gross_ratio = (kept_gross + q_res["gross_notional_usdt"]) / equity
                        assert total_gross_ratio <= 1.0 + 1e-12, f"Leverage cap violated: {total_gross_ratio}"
                        max_gross_ratio = max(max_gross_ratio, float(total_gross_ratio))
                        for k, g in enumerate(round_cands):
                            new_qty[g] = float(q_res["qtys"][k])
                            if q_res["orders"][k]["rejected"]:
                                n_rejected_orders += 1

                changed_idxs = np.flatnonzero(np.abs(new_qty - qty_exec) > 1e-12)
                for g_np in changed_idxs:
                    g = int(g_np)
                    dq = abs(new_qty[g] - qty_exec[g])
                    px = float(panel.p_fill[t, g])
                    if not (math.isfinite(px) and px > 0.0):
                        px = float(panel.ohlc4[t, g])
                    if not (math.isfinite(px) and px > 0.0):
                        px = float(panel.close[t, g])
                    trd_not = dq * px
                    _, f_f, s_f, sl_f = _compute_cost_components(
                        float(panel.tier_half_spread_bps[t, g]),
                        float(panel.tier_base_slip_bps[t, g]),
                        float(panel.sigma_720[t, g]),
                        cost_regime,
                    )
                    bar_cost_fee += trd_not * f_f
                    bar_cost_spr += trd_not * s_f
                    bar_cost_slp += trd_not * sl_f
                    tot_traded_notional += trd_not
                    tot_abs_dw += trd_not / eq_before if eq_before > 0.0 else 0.0
                    n_trades += 1
                    if panel.fill_is_ohlc4[t, g]:
                        n_fills_ohlc4 += 1
                    elif panel.pbar_fallback_5m[t, g]:
                        n_fills_5m_fb += 1

        bar_total_tx_cost = halt_liq_fee + halt_liq_spr + halt_liq_slp + bar_cost_fee + bar_cost_spr + bar_cost_slp
        tot_fees += halt_liq_fee + bar_cost_fee
        tot_spread += halt_liq_spr + bar_cost_spr
        tot_slip += halt_liq_slp + bar_cost_slp

        qty_exec = new_qty
        w_ideal_exec = new_ideal_w

        held_now = np.flatnonzero(qty_exec != 0.0)
        if len(held_now) > 0:
            p0 = panel.p_fill[t, held_now]
            fin_h = np.isfinite(p0) & (p0 > 0.0)
            last_fill_px[held_now[fin_h]] = p0[fin_h]
            last_hs_bps[held_now] = panel.tier_half_spread_bps[t, held_now]
            last_bs_bps[held_now] = panel.tier_base_slip_bps[t, held_now]
            last_sig720[held_now] = np.where(np.isfinite(panel.sigma_720[t, held_now]), panel.sigma_720[t, held_now], 0.0)
            gross_now = float(np.sum(np.abs(qty_exec[held_now]) * np.where(fin_h, p0, 0.0)))
            gross_series[step_i] = gross_now / equity if equity > 0.0 else 0.0
            max_gross_ratio = max(max_gross_ratio, gross_series[step_i])

        tot_price_pnl_actual += bar_price_pnl_actual
        tot_price_pnl_ideal += bar_price_pnl_ideal
        tot_funding_drag += bar_funding_drag

        net_step_pnl = bar_price_pnl_actual - bar_total_tx_cost - bar_funding_drag
        equity = max(eq_before + net_step_pnl, 0.0)
        eq_curve[step_i + 1] = equity
        hourly_net_r[step_i] = net_step_pnl / eq_before if eq_before > 0.0 else 0.0
        hourly_gross_r[step_i] = (bar_price_pnl_actual - bar_funding_drag) / eq_before if eq_before > 0.0 else 0.0

    rounding_drag_usdt = tot_price_pnl_ideal - tot_price_pnl_actual
    pnl_summary = summarize_net_pnl(
        equity_start=equity_start,
        gross_pnl_usdt=tot_price_pnl_ideal,
        fees_usdt=tot_fees,
        spread_usdt=tot_spread,
        slippage_usdt=tot_slip,
        rounding_drag_usdt=rounding_drag_usdt,
        funding_usdt=tot_funding_drag,
        fixed_cost_usdt=0.0,
    )
    if equity > 0.0:
        assert abs((equity - equity_start) - pnl_summary["net_pnl_usdt"]) <= 1e-6

    net_log_growth_ann = -1e9 if pnl_summary["ruin"] else float((HOURS_PER_YEAR / t_steps) * math.log(max(equity, 1e-12) / equity_start))
    g_std = float(np.std(hourly_gross_r, ddof=1)) if t_steps > 1 else 0.0
    n_std = float(np.std(hourly_net_r, ddof=1)) if t_steps > 1 else 0.0
    gross_sharpe = float(math.sqrt(HOURS_PER_YEAR) * np.mean(hourly_gross_r) / g_std) if g_std > 1e-15 else 0.0
    net_sharpe = float(math.sqrt(HOURS_PER_YEAR) * np.mean(hourly_net_r) / n_std) if n_std > 1e-15 else 0.0
    realized_vol_ann = float(n_std * math.sqrt(HOURS_PER_YEAR))

    peaks = np.maximum.accumulate(eq_curve)
    max_dd_pct = float(np.max(np.where(peaks > 0.0, (peaks - eq_curve) / peaks, 1.0)) * 100.0)
    turnover_rt_per_yr = float((HOURS_PER_YEAR / t_steps) * 0.5 * tot_abs_dw)
    total_tx_usdt = tot_fees + tot_spread + tot_slip
    avg_cost_bps_rt = float((total_tx_usdt / (0.5 * tot_traded_notional)) * 1e4) if tot_traded_notional > 0.0 else 0.0
    ann_scale = 1.0 / (equity_start * years)
    be_sr_log = (
        compute_be_sr_log(
            fixed_drag_yr=0.0,
            turnover_drag_yr=total_tx_usdt * ann_scale,
            rounding_drag_yr=rounding_drag_usdt * ann_scale,
            funding_drag_yr=tot_funding_drag * ann_scale,
            sigma_ann=max(realized_vol_ann, 1e-6),
        )
        if realized_vol_ann > 1e-8
        else 0.0
    )

    months_len = t_steps / HOURS_PER_MONTH
    fixed_scenarios = {}
    for fc_mo in FIXED_COSTS_MONTHLY:
        fc_tot = fc_mo * months_len
        net_fc = pnl_summary["net_pnl_usdt"] - fc_tot
        fixed_scenarios[f"${int(fc_mo)}/mo"] = {
            "fixed_cost_usdt": round(fc_tot, 4),
            "net_pnl_usdt": round(net_fc, 4),
            "net_return_pct": round((net_fc / equity_start) * 100.0, 4),
            "ruin": bool(equity_start + net_fc <= 0.0),
        }

    sub_seed_id = hash_id_to_int(f"R3|{edge_id}|{track['track_id']}|{cost_regime}|{slice_name}")
    boot = _circular_block_boot_sharpe(
        hourly_net_r,
        block_len=BLOCK_LEN_H,
        n_boot=N_BOOT,
        seed=int(np.random.SeedSequence([SEED_P2_BOOT, sub_seed_id]).generate_state(1)[0]),
    )
    p_dd30 = _mc_p_dd30_12m(
        hourly_net_r,
        block_len=BLOCK_LEN_H,
        horizon_h=MC_HORIZON_H,
        n_paths=N_MC_PATHS,
        breaker_frac=DAILY_BREAKER_FRAC,
        seed=int(np.random.SeedSequence([SEED_P2_MC_DD, sub_seed_id]).generate_state(1)[0]),
    )

    tot_cd = tot_4h_coin_days + tot_3h_coin_days
    pct_4h = float(100.0 * tot_4h_coin_days / tot_cd) if tot_cd > 0 else None
    fill_fb_pct = float(100.0 * n_fills_ohlc4 / n_trades) if n_trades > 0 else 0.0
    result = {
        "edge_id": edge_id,
        "track_id": track["track_id"],
        "universe": univ_name,
        "account_size_usdt": equity_start,
        "cost_regime": cost_regime,
        "slice": slice_name,
        "t_valid_hours": t_steps,
        "years": round(years, 4),
        "n_indep_168h_blocks": round(t_steps / BLOCK_LEN_H, 2),
        "equity_start_usdt": equity_start,
        "equity_end_usdt": round(pnl_summary["equity_end_usdt"], 6),
        "net_pnl_usdt": round(pnl_summary["net_pnl_usdt"], 6),
        "net_return_pct": round(pnl_summary["net_return_pct"], 4),
        "net_log_growth_ann": round(net_log_growth_ann, 6),
        "price_actual_usdt": round(tot_price_pnl_actual, 6),
        "price_ideal_usdt": round(tot_price_pnl_ideal, 6),
        "rounding_drag_usdt": round(rounding_drag_usdt, 6),
        "funding_usdt_drag": round(tot_funding_drag, 6),
        "funding_income_usdt": round(-tot_funding_drag, 6),
        "fees_usdt": round(tot_fees, 6),
        "spread_usdt": round(tot_spread, 6),
        "slippage_usdt": round(tot_slip, 6),
        "total_tx_cost_usdt": round(total_tx_usdt, 6),
        "conservation_error_usdt": pnl_summary["conservation_error_usdt"],
        "gross_sharpe": round(gross_sharpe, 4),
        "net_sharpe": round(net_sharpe, 4),
        "gross_minus_net_sr_gap": round(gross_sharpe - net_sharpe, 4),
        "net_sharpe_ci_low": round(boot["boot_ci_low"], 4),
        "net_sharpe_ci_high": round(boot["boot_ci_high"], 4),
        "net_sharpe_l95": round(boot["boot_l95"], 4),
        "realized_vol_ann": round(realized_vol_ann, 4),
        "avg_gross_exposure": round(float(np.mean(gross_series)), 4),
        "max_gross_exposure": round(max_gross_ratio, 6),
        "pct_time_active": round(float(np.mean(gross_series > 1e-8) * 100.0), 2),
        "max_drawdown_pct": round(max_dd_pct, 4),
        "p_dd30_12m": round(p_dd30, 5),
        "turnover_rt_per_yr": round(turnover_rt_per_yr, 4),
        "avg_cost_bps_rt": round(avg_cost_bps_rt, 4),
        "be_sr_log": round(be_sr_log, 4),
        "n_trades": n_trades,
        "n_forced_close": n_forced_closes,
        "n_breaker_trips": n_breaker_trips,
        "n_rejected_min_notional": n_rejected_orders,
        "fill_fallback_ohlc4_count": n_fills_ohlc4,
        "fill_fallback_5m_vol0_count": n_fills_5m_fb,
        "fill_fallback_pct": round(fill_fb_pct, 4),
        "pct_active_coin_days_4h": round(pct_4h, 2) if pct_4h is not None else None,
        "fixed_cost_scenarios": fixed_scenarios,
        "ruin": bool(pnl_summary["ruin"]),
    }
    return result, hourly_net_r


def append_r3_trials_csv(r3_results: list[dict[str, Any]], trials_path: Path, k_nominal_sel: int) -> int:
    existing_rows = count_trials_rows(trials_path)
    date_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    rows: list[list[Any]] = []
    idx = existing_rows + 1
    metrics = (
        ("net_log_growth_ann", None, None),
        ("net_sharpe", "net_sharpe_ci_low", "net_sharpe_ci_high"),
        ("gross_sharpe", None, None),
        ("net_pnl_usdt", None, None),
        ("max_drawdown_pct", None, None),
        ("p_dd30_12m", None, None),
        ("turnover_rt_per_yr", None, None),
        ("avg_cost_bps_rt", None, None),
        ("dsr_running", None, None),
    )
    for r in r3_results:
        variant = f"{r['edge_id']}|{r['cost_regime']}"
        status = r.get("survival_verdict", "PRETRAIN_DIAG") if r["slice"] == "selection" else "PRETRAIN_DIAG"
        notes = (
            f"round=3;cost_regime={r['cost_regime']};K_nominal_sel={k_nominal_sel};"
            f"K_eff_sel={r.get('k_eff_selection', '')};realized_vol={r['realized_vol_ann']};"
            f"sr_gap={r['gross_minus_net_sr_gap']}"
        )
        for m_name, lo_k, hi_k in metrics:
            rows.append(
                [
                    f"P2R3-{idx:04d}",
                    "phase2_round3",
                    date_utc,
                    "portfolio_execution_engineer",
                    variant,
                    r["universe"],
                    int(r["account_size_usdt"]),
                    r["slice"],
                    m_name,
                    r.get(m_name, ""),
                    "" if lo_k is None else r.get(lo_k, ""),
                    "" if hi_k is None else r.get(hi_k, ""),
                    status,
                    notes,
                    "research/phase2/run_phase2_round3.py",
                ]
            )
            idx += 1

    return append_trials_rows(rows, trials_path)


def generate_r3_report(payload: dict[str, Any], out_path: Path) -> None:
    meta = payload["meta"]
    mt = payload["multiple_testing"]
    e6_anc = payload["e6_anchor_rows"]
    r1_anc = payload["r1_anchors_10k_taker1x"]
    r3_res = payload["results"]
    by_key = {(r["slice"], r["track_id"], r["cost_regime"], r["edge_id"]): r for r in r3_res}
    stop = payload["stopping_rule_check"]
    verdicts = payload["verdicts_10k_taker1x"]

    lines: list[str] = []
    lines.append("# Phase 2 Round 3 Report (FINAL Phase 2 Round) — Low-Turnover `E6` Variants")
    lines.append("")
    lines.append(f"- **Generated (UTC):** `{payload['generated_utc']}` (`measured`)")
    lines.append(f"- **Locked Pre-Registration:** [phase2_round3_prereg.md](file:///c:/Users/lgtm/Documents/trade/research/phase2/phase2_round3_prereg.md) (`SHA-256: {payload['prereg_sha256']}` — verified)")
    lines.append(f"- **Script:** [run_phase2_round3.py](file:///c:/Users/lgtm/Documents/trade/research/phase2/run_phase2_round3.py)")
    lines.append(f"- **Raw Results JSON:** [phase2_round3_results.json](file:///c:/Users/lgtm/Documents/trade/research/phase2/phase2_round3_results.json)")
    lines.append(f"- **Seal Check (`assert_unsealed`):** **`PASS`** — `max(open_time_ms) = {meta['max_open_time_ms']}` (`{meta['max_open_time_utc']}`) **<** `{meta['sealed_cutoff_ms']}` (`2023-12-18 00:00:00Z`) (`measured`)")
    lines.append(f"- **Cumulative Multiple Testing (`research/trials.parquet`):** Sanitized Selection **`K_nominal = {mt['k_nominal_selection_cumulative']}`** (`63` R1 + `36` R2 + `18` R3; `12` distinct non-null strategies), empirical `K_eff` (`acct_10k_top30 taker_1x` = **`{mt['k_eff_10k_1x_12_non_null']:.2f}`**, all `108` non-flat Selection = **`{mt['k_eff_all_non_null_selection']:.2f}`**); rows appended = `{mt['trials_rows_appended']}` (`measured`)")
    lines.append(f"- **Independent Sample Size:** Pre-training `T = 15,527h` (`~92.4` `168h` blocks, `1.772 yr`); Selection `T = 10,343h` (`~61.6` `168h` blocks, `1.181 yr`) (`measured`)")
    lines.append("- **Phase 2 Status:** **CLOSED** after Round 3 per locked pre-registration (no Round 4/5).")
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 1. Selection OOS Primary Gating Table — `acct_10k_top30`, `taker_1x`, `$0/mo` (Side-by-Side w/ R1 & R2 Anchors, `measured`)")
    lines.append("")
    lines.append("| Variant | Net PnL ($) | Net Ret | Ann LogG | Real Vol | Gross SR | Net SR | G−N Gap | 95% Boot CI | Max DD | P(DD≥30%) | Turn/yr | Tx Cost ($) | Fund Inc ($) | DSR (`K=117`) | Verdict |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
    for a in r1_anc:
        gap = a["gross_sharpe"] - a["net_sharpe"]
        lines.append(
            f"| *`{a['edge_id']}` (R1)* | {fmt_usdt(a['net_pnl_usdt'])} | {fmt_pct(a['net_return_pct'])} | {a['net_log_growth_ann']:+.4f} | "
            f"{a['sigma_ann_realized']*100:.1f}% | {a['gross_sharpe']:+.2f} | {a['net_sharpe']:+.2f} | {gap:.2f} | "
            f"[{a['net_sharpe_ci_low']:+.2f}, {a['net_sharpe_ci_high']:+.2f}] | {a['max_drawdown_pct']:.2f}% | {a['p_dd30_12m']*100:.2f}% | "
            f"{a['turnover_rt_per_yr']:.1f} | ${a['total_tx_cost_usdt']:.0f} | {fmt_usdt(a['funding_income_usdt'])} | *(K=63: {a['dsr_running']:.3f})* | **{a['survival_verdict']}** |"
        )
    e6_sel = e6_anc[("selection", "acct_10k_top30", "taker_1x")]
    lines.append(
        f"| *`E6_tsmom_volnorm_12` (R2)* | {fmt_usdt(e6_sel['net_pnl_usdt'])} | {fmt_pct(e6_sel['net_return_pct'])} | {e6_sel['net_log_growth_ann']:+.4f} | "
        f"{e6_sel['realized_vol_ann']*100:.1f}% | {e6_sel['gross_sharpe']:+.2f} | {e6_sel['net_sharpe']:+.2f} | {e6_sel['gross_sharpe']-e6_sel['net_sharpe']:.2f} | "
        f"[{e6_sel['net_sharpe_ci_low']:+.2f}, {e6_sel['net_sharpe_ci_high']:+.2f}] | {e6_sel['max_drawdown_pct']:.2f}% | {e6_sel['p_dd30_12m']*100:.2f}% | "
        f"{e6_sel['turnover_rt_per_yr']:.1f} | ${e6_sel['total_tx_cost_usdt']:.0f} | {fmt_usdt(e6_sel['funding_income_usdt'])} | *(K=99: {e6_sel['dsr_running']:.3f})* | **PASS** |"
    )
    for e in R3_EDGES:
        r = by_key[("selection", "acct_10k_top30", "taker_1x", e)]
        lines.append(
            f"| **`{e}`** | {fmt_usdt(r['net_pnl_usdt'])} | {fmt_pct(r['net_return_pct'])} | {r['net_log_growth_ann']:+.4f} | "
            f"{r['realized_vol_ann']*100:.1f}% | {r['gross_sharpe']:+.2f} | {r['net_sharpe']:+.2f} | {r['gross_minus_net_sr_gap']:.2f} | "
            f"[{r['net_sharpe_ci_low']:+.2f}, {r['net_sharpe_ci_high']:+.2f}] | {r['max_drawdown_pct']:.2f}% | {r['p_dd30_12m']*100:.2f}% | "
            f"{r['turnover_rt_per_yr']:.1f} | ${r['total_tx_cost_usdt']:.0f} | {fmt_usdt(r['funding_income_usdt'])} | {r['dsr_running']:.3f} | **{verdicts[e]}** |"
        )
    lines.append("")

    # Material improvement check
    lines.append("### Material Improvement Bar vs Round 2 Anchor `E6_tsmom_volnorm_12` (`phase2_round3_prereg.md` Sec 5.4)")
    lines.append("")
    lines.append(f"- **Anchor `E6`:** `NSR = +1.1586` (bar `>= +1.3086`); `LogG = +0.152258` (bar `>= +0.172258`); `G−N SR gap = 0.7049`.")
    lines.append(f"- **Best R3 `NSR`:** `{stop['best_r3_nsr_edge']}` = **`{stop['best_r3_nsr']:+.4f}`** (`pass_nsr_bar = {stop['pass_nsr_bar']}`)")
    lines.append(f"- **Best R3 `LogG`:** `{stop['best_r3_logg_edge']}` = **`{stop['best_r3_logg']:+.6f}`** (`pass_logg_bar = {stop['pass_logg_bar']}`)")
    lines.append(f"- **Strict Material Improvement (`pass_nsr_bar AND pass_logg_bar`):** **`{stop['material_improvement_strict']}`**")
    lines.append(f"- **`E9b` share of active coin-days using all `4` horizons (`{{168,336,720,1440}}h`):** Selection = **`{by_key[('selection','acct_10k_top30','taker_1x','E9b_e6_slow_horizons')]['pct_active_coin_days_4h']}%`**, Pre-training = **`{by_key[('pretrain','acct_10k_top30','taker_1x','E9b_e6_slow_horizons')]['pct_active_coin_days_4h']}%`** (`measured`).")
    lines.append("")

    # Paired bootstrap diffs
    lines.append("### Paired `168h` Circular Block-Bootstrap Differences (`acct_10k_top30`, `taker_1x`, Selection)")
    lines.append("")
    lines.append("| Pair | Δ Ann LogG | 95% CI | `P(ΔLogG>0)` | Δ Net SR | 95% CI | `P(ΔSR>0)` |")
    lines.append("| --- | ---: | :---: | ---: | ---: | :---: | ---: |")
    for p in payload["paired_diffs_selection"]:
        lines.append(
            f"| `{p['pair']}` | {p['delta_log_growth_ann']:+.4f} | [{p['logg_ci_low']:+.4f}, {p['logg_ci_high']:+.4f}] | {p['logg_p_gt_0']:.3f} | "
            f"{p['delta_net_sharpe']:+.2f} | [{p['sr_ci_low']:+.2f}, {p['sr_ci_high']:+.2f}] | {p['sr_p_gt_0']:.3f} |"
        )
    lines.append("")

    # Cost regime comparison
    lines.append("## 2. Selection Cost-Regime Comparison — `acct_10k_top30` (`taker_1x` vs `taker_2x` vs `maker_70`, `measured`)")
    lines.append("")
    lines.append("| Variant | `taker_1x` Net ($) / SR / LogG | `taker_2x` Net ($) / SR / LogG | `maker_70` Net ($) / SR / LogG *(info only)* |")
    lines.append("| --- | ---: | ---: | ---: |")
    e6_2x = e6_anc[("selection", "acct_10k_top30", "taker_2x")]
    e6_mk = e6_anc[("selection", "acct_10k_top30", "maker_70")]
    lines.append(
        f"| *`E6_tsmom_volnorm_12` (R2)* | {fmt_usdt(e6_sel['net_pnl_usdt'])} / {e6_sel['net_sharpe']:+.2f} / {e6_sel['net_log_growth_ann']:+.4f} | "
        f"{fmt_usdt(e6_2x['net_pnl_usdt'])} / {e6_2x['net_sharpe']:+.2f} / {e6_2x['net_log_growth_ann']:+.4f} | "
        f"{fmt_usdt(e6_mk['net_pnl_usdt'])} / {e6_mk['net_sharpe']:+.2f} / {e6_mk['net_log_growth_ann']:+.4f} |"
    )
    for e in R3_EDGES:
        r1 = by_key[("selection", "acct_10k_top30", "taker_1x", e)]
        r2 = by_key[("selection", "acct_10k_top30", "taker_2x", e)]
        rm = by_key[("selection", "acct_10k_top30", "maker_70", e)]
        lines.append(
            f"| **`{e}`** | {fmt_usdt(r1['net_pnl_usdt'])} / {r1['net_sharpe']:+.2f} / {r1['net_log_growth_ann']:+.4f} | "
            f"{fmt_usdt(r2['net_pnl_usdt'])} / {r2['net_sharpe']:+.2f} / {r2['net_log_growth_ann']:+.4f} | "
            f"{fmt_usdt(rm['net_pnl_usdt'])} / {rm['net_sharpe']:+.2f} / {rm['net_log_growth_ann']:+.4f} |"
        )
    lines.append("")

    # 1k and 100 alt5 tracks (side by side with E6)
    for trk_id, title in (
        ("acct_1k_top30", "## 3. Selection Account Track — `acct_1k_top30` (`1,000 USDT`, `taker_1x`, `measured`)"),
        ("acct_100_alt5", "## 4. Selection Account Track — `acct_100_alt5` (`100 USDT`, `alt5_pit`, `taker_1x`, `measured`)"),
    ):
        lines.append(title)
        lines.append("")
        lines.append("| Variant | Net PnL ($) | Net Ret | Ann LogG | Real Vol | Gross SR | Net SR | G−N Gap | Max DD | P(DD≥30%) | Turn/yr | Fund Inc ($) | Round Drag ($) | Rejected | Trades | `% Active` |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        ea = e6_anc[("selection", trk_id, "taker_1x")]
        lines.append(
            f"| *`E6_tsmom_volnorm_12` (R2)* | {fmt_usdt(ea['net_pnl_usdt'])} | {fmt_pct(ea['net_return_pct'])} | {ea['net_log_growth_ann']:+.4f} | "
            f"{ea['realized_vol_ann']*100:.1f}% | {ea['gross_sharpe']:+.2f} | {ea['net_sharpe']:+.2f} | {ea['gross_sharpe']-ea['net_sharpe']:.2f} | "
            f"{ea['max_drawdown_pct']:.2f}% | {ea['p_dd30_12m']*100:.2f}% | {ea['turnover_rt_per_yr']:.1f} | {fmt_usdt(ea['funding_income_usdt'])} | "
            f"{ea['rounding_drag_usdt']:+.2f} | {ea['n_rejected_min_notional']} | {ea['n_trades']} | {ea['pct_time_active']:.1f}% |"
        )
        for e in R3_EDGES:
            r = by_key[("selection", trk_id, "taker_1x", e)]
            lines.append(
                f"| **`{e}`** | {fmt_usdt(r['net_pnl_usdt'])} | {fmt_pct(r['net_return_pct'])} | {r['net_log_growth_ann']:+.4f} | "
                f"{r['realized_vol_ann']*100:.1f}% | {r['gross_sharpe']:+.2f} | {r['net_sharpe']:+.2f} | {r['gross_minus_net_sr_gap']:.2f} | "
                f"{r['max_drawdown_pct']:.2f}% | {r['p_dd30_12m']*100:.2f}% | {r['turnover_rt_per_yr']:.1f} | {fmt_usdt(r['funding_income_usdt'])} | "
                f"{r['rounding_drag_usdt']:+.2f} | {r['n_rejected_min_notional']} | {r['n_trades']} | {r['pct_time_active']:.1f}% |"
            )
        lines.append("")

    # Fixed infra cost table
    lines.append("## 5. Fixed Infrastructure Cost Scenarios — Selection `taker_1x` (`$0/$2/$5/$10/$20/mo`)")
    lines.append("")
    lines.append("| Track | Variant | `$0/mo` | `$2/mo` | `$5/mo` | `$10/mo` | `$20/mo` |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: |")
    for trk_id in ("acct_10k_top30", "acct_1k_top30", "acct_100_alt5"):
        for e in R3_EDGES:
            fc = by_key[("selection", trk_id, "taker_1x", e)]["fixed_cost_scenarios"]
            cols = [f"{fc[k]['net_pnl_usdt']:+,.2f} ({fc[k]['net_return_pct']:+.1f}%)" for k in ("$0/mo", "$2/mo", "$5/mo", "$10/mo", "$20/mo")]
            lines.append(f"| `{trk_id}` | `{e}` | " + " | ".join(cols) + " |")
    lines.append("")

    # Pre-training diagnostics side-by-side with E6
    lines.append("## 6. Pre-Training Diagnostics (`2021-01-01` → `2022-10-09 22:00Z`, `taker_1x`, Non-Gating)")
    lines.append("")
    lines.append("| Track | Variant | Net PnL ($) | Net Ret | Ann LogG | Real Vol | Gross SR | Net SR | G−N Gap | Max DD | P(DD≥30%) | Turn/yr | Fund Inc ($) | Trades |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for trk_id in ("acct_10k_top30", "acct_1k_top30", "acct_100_alt5"):
        ep = e6_anc[("pretrain", trk_id, "taker_1x")]
        lines.append(
            f"| `{trk_id}` | *`E6` (R2)* | {fmt_usdt(ep['net_pnl_usdt'])} | {fmt_pct(ep['net_return_pct'])} | {ep['net_log_growth_ann']:+.4f} | "
            f"{ep['realized_vol_ann']*100:.1f}% | {ep['gross_sharpe']:+.2f} | {ep['net_sharpe']:+.2f} | {ep['gross_sharpe']-ep['net_sharpe']:.2f} | "
            f"{ep['max_drawdown_pct']:.2f}% | {ep['p_dd30_12m']*100:.2f}% | {ep['turnover_rt_per_yr']:.1f} | {fmt_usdt(ep['funding_income_usdt'])} | {ep['n_trades']} |"
        )
        for e in R3_EDGES:
            r = by_key[("pretrain", trk_id, "taker_1x", e)]
            lines.append(
                f"| `{trk_id}` | **`{e}`** | {fmt_usdt(r['net_pnl_usdt'])} | {fmt_pct(r['net_return_pct'])} | {r['net_log_growth_ann']:+.4f} | "
                f"{r['realized_vol_ann']*100:.1f}% | {r['gross_sharpe']:+.2f} | {r['net_sharpe']:+.2f} | {r['gross_minus_net_sr_gap']:.2f} | "
                f"{r['max_drawdown_pct']:.2f}% | {r['p_dd30_12m']*100:.2f}% | {r['turnover_rt_per_yr']:.1f} | {fmt_usdt(r['funding_income_usdt'])} | {r['n_trades']} |"
            )
    lines.append("")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2 Round 3 (FINAL) backtests")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--skip-trials-append", action="store_true")
    args = parser.parse_args()

    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    prereg_sha = verify_prereg_lock()
    print(f"[1/4] Verified Round 3 prereg SHA-256 ({prereg_sha[:12]}...) & loading patched panel...", flush=True)
    panel, meta = load_panel_data()
    r2_feats = build_r2_features(panel)
    active_nf = panel.present & (~panel.is_frozen) & np.isfinite(panel.close) & (panel.close > 0.0) & (panel.contract_epoch >= 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_c = np.where(active_nf, np.log(panel.close), np.nan)
    r_1440h, valid_1440h = _rolling_epoch_log_ret(log_c, active_nf, panel.contract_epoch, 1440, min_active_frac=0.80)
    print(f"      Loaded panel + R2/1440h features ({time.time()-t0:.1f}s) | corrupt_pbar_replaced={meta['corrupt_pbar_replaced_count']}", flush=True)

    cov_cache_r2: dict[tuple[int, tuple[int, ...]], np.ndarray] = {}
    cov_cache_r1: dict[tuple[int, tuple[int, ...]], np.ndarray] = {}
    r3_results: list[dict[str, Any]] = []
    r3_sel_returns: dict[tuple[str, str, str], np.ndarray] = {}

    print("[2/4] Running Round 3: 2 slices x 3 tracks x 3 cost regimes x 2 variants = 36 sims...", flush=True)
    for sl in ("pretrain", "selection"):
        for trk in ACCOUNT_TRACKS:
            for cr in COST_REGIMES:
                for edge_id in R3_EDGES:
                    res, r_net = simulate_edge_r3(panel, r2_feats, r_1440h, valid_1440h, edge_id, trk, cr, sl, cov_cache_r2)
                    r3_results.append(res)
                    if sl == "selection":
                        r3_sel_returns[(trk["track_id"], cr, edge_id)] = r_net
            print(f"      Finished {sl} / {trk['track_id']} ({time.time()-t0:.1f}s elapsed)", flush=True)

    print("[3/4] Reading frozen R1/R2 anchors & replaying hourly returns (read-only) for K=117 DSR, K_eff & paired diffs...", flush=True)
    r1_json = json.loads(R1_RESULTS_JSON.read_text(encoding="utf-8"))
    r2_json = json.loads(R2_RESULTS_JSON.read_text(encoding="utf-8"))
    r1_anchors = [
        r for r in r1_json["results"]
        if r["slice"] == "selection" and r["track_id"] == "acct_10k_top30" and r["cost_regime"] == "taker_1x"
        and r["edge_id"] in ("E0_no_trade", "E1a_tsmom", "E1b_tsmom_longflat", "E5_mom_plus_funding")
    ]
    for a in r1_anchors:
        a["survival_verdict"] = r1_json["verdicts_10k_taker1x"][a["edge_id"]]
    e6_anchor_rows = {
        (r["slice"], r["track_id"], r["cost_regime"]): r
        for r in r2_json["results"]
        if r["edge_id"] == "E6_tsmom_volnorm_12"
    }

    # Replay R2 Selection with skip_stats=True (fast) and R1 Selection
    r2_sel_returns: dict[tuple[str, str, str], np.ndarray] = {}
    for trk in ACCOUNT_TRACKS:
        for cr in COST_REGIMES:
            for eid in R2_EDGES:
                _, rr = simulate_edge_r2(panel, r2_feats, eid, trk, cr, "selection", cov_cache_r2, skip_stats=True)
                r2_sel_returns[(trk["track_id"], cr, eid)] = rr

    r1_sel_returns: dict[tuple[str, str, str], np.ndarray] = {}
    for trk in ACCOUNT_TRACKS:
        for cr in COST_REGIMES:
            for eid in R1_EDGES:
                _, rr = simulate_edge_r1(panel, eid, trk, cr, "selection", cov_cache_r1)
                r1_sel_returns[(trk["track_id"], cr, eid)] = rr

    all_sel_ret = list(r1_sel_returns.values()) + list(r2_sel_returns.values()) + list(r3_sel_returns.values())
    all_non_null_ret = (
        [r for (_, _, eid), r in r1_sel_returns.items() if eid != "E0_no_trade"]
        + list(r2_sel_returns.values())
        + list(r3_sel_returns.values())
    )
    twelve_10k_1x = (
        [r1_sel_returns[("acct_10k_top30", "taker_1x", eid)] for eid in R1_EDGES if eid != "E0_no_trade"]
        + [r2_sel_returns[("acct_10k_top30", "taker_1x", eid)] for eid in R2_EDGES]
        + [r3_sel_returns[("acct_10k_top30", "taker_1x", eid)] for eid in R3_EDGES]
    )

    k_nominal_cum = len(all_sel_ret)  # 63 + 36 + 18 = 117
    k_eff_all = _compute_k_eff(all_non_null_ret)
    k_eff_10k_1x = _compute_k_eff(twelve_10k_1x)
    sr_hourly_all = [float(np.mean(a) / np.std(a, ddof=1)) if float(np.std(a, ddof=1)) > 1e-15 else 0.0 for a in all_sel_ret]
    var_sr_hourly = float(np.var(sr_hourly_all, ddof=1))

    by_r3_sel_10k_1x = {
        r["edge_id"]: r for r in r3_results
        if r["slice"] == "selection" and r["track_id"] == "acct_10k_top30" and r["cost_regime"] == "taker_1x"
    }
    verdicts = {e: classify_survival(by_r3_sel_10k_1x[e]) for e in R3_EDGES}
    for r in r3_results:
        if r["slice"] == "selection":
            dsr_info = _compute_dsr(r3_sel_returns[(r["track_id"], r["cost_regime"], r["edge_id"])], k_trials=k_nominal_cum, var_sr_hourly=var_sr_hourly)
            r["dsr_running"] = round(dsr_info["dsr"], 4)
            r["dsr_sr0_ann"] = round(dsr_info["sr_0_ann"], 4)
            r["ret_skew"] = round(dsr_info["skew"], 4)
            r["ret_excess_kurt"] = round(dsr_info["excess_kurt"], 4)
            r["k_nominal_selection"] = k_nominal_cum
            r["k_eff_selection"] = round(k_eff_all, 2)
            r["survival_verdict"] = (
                verdicts[r["edge_id"]]
                if (r["track_id"] == "acct_10k_top30" and r["cost_regime"] == "taker_1x")
                else f"{verdicts[r['edge_id']]}_ALT_TRACK"
            )
        else:
            r["dsr_running"] = ""
            r["survival_verdict"] = "PRETRAIN_DIAG"

    s_e6 = r2_sel_returns[("acct_10k_top30", "taker_1x", "E6_tsmom_volnorm_12")]
    s_e9 = r3_sel_returns[("acct_10k_top30", "taker_1x", "E9_e6_weekly_rebal")]
    s_e9b = r3_sel_returns[("acct_10k_top30", "taker_1x", "E9b_e6_slow_horizons")]
    paired_diffs = [
        paired_block_boot(s_e9, s_e6, "E9 - E6"),
        paired_block_boot(s_e9b, s_e6, "E9b - E6"),
        paired_block_boot(s_e9b, s_e9, "E9b - E9"),
    ]

    best_nsr_edge = max(R3_EDGES, key=lambda e: by_r3_sel_10k_1x[e]["net_sharpe"])
    best_logg_edge = max(R3_EDGES, key=lambda e: by_r3_sel_10k_1x[e]["net_log_growth_ann"])
    best_nsr = float(by_r3_sel_10k_1x[best_nsr_edge]["net_sharpe"])
    best_logg = float(by_r3_sel_10k_1x[best_logg_edge]["net_log_growth_ann"])
    pass_nsr_bar = best_nsr >= BAR_NSR_R3
    pass_logg_bar = best_logg >= BAR_LOGG_R3
    stopping = {
        "e6_anchor_nsr": E6_ANCHOR_NSR,
        "bar_nsr": round(BAR_NSR_R3, 4),
        "e6_anchor_logg": E6_ANCHOR_LOGG,
        "bar_logg": round(BAR_LOGG_R3, 6),
        "best_r3_nsr_edge": best_nsr_edge,
        "best_r3_nsr": best_nsr,
        "best_r3_logg_edge": best_logg_edge,
        "best_r3_logg": best_logg,
        "pass_nsr_bar": bool(pass_nsr_bar),
        "pass_logg_bar": bool(pass_logg_bar),
        "material_improvement_strict": bool(pass_nsr_bar and pass_logg_bar),
        "phase2_status": "CLOSED_FINAL_ROUND",
    }

    trials_appended = 0
    if not args.skip_trials_append:
        trials_appended = append_r3_trials_csv(r3_results, TRIALS_PARQUET, k_nominal_sel=k_nominal_cum)

    payload = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "prereg_sha256": prereg_sha,
        "seeds": {"SEED_P2_BOOT": SEED_P2_BOOT, "SEED_P2_MC_DD": SEED_P2_MC_DD},
        "meta": meta,
        "multiple_testing": {
            "k_nominal_selection_r1": len(r1_sel_returns),
            "k_nominal_selection_r2": len(r2_sel_returns),
            "k_nominal_selection_r3": len(r3_sel_returns),
            "k_nominal_selection_cumulative": k_nominal_cum,
            "k_eff_10k_1x_12_non_null": round(k_eff_10k_1x, 4),
            "k_eff_all_non_null_selection": round(k_eff_all, 4),
            "var_sr_hourly_selection": var_sr_hourly,
            "trials_rows_appended": trials_appended,
        },
        "stopping_rule_check": stopping,
        "verdicts_10k_taker1x": verdicts,
        "paired_diffs_selection": paired_diffs,
        "r1_anchors_10k_taker1x": r1_anchors,
        "e6_anchor_rows": e6_anchor_rows,
        "results": r3_results,
    }
    json_path = out_dir / "phase2_round3_results.json"
    md_path = out_dir / "phase2_round3_report.md"
    # Tuple keys aren't JSON serializable; convert for JSON only
    json_payload = dict(payload)
    json_payload["e6_anchor_rows"] = {f"{k[0]}|{k[1]}|{k[2]}": v for k, v in e6_anchor_rows.items()}
    json_path.write_text(json.dumps(json_payload, indent=2), encoding="utf-8")
    generate_r3_report(payload, md_path)

    print(f"[4/4] Done in {time.time()-t0:.1f}s! Wrote {json_path} & {md_path} (trials appended: {trials_appended})", flush=True)
    print("\n=== ROUND 3 (FINAL) SELECTION SUMMARY (acct_10k_top30, taker_1x, $0/mo) ===")
    e6_sel = e6_anchor_rows[("selection", "acct_10k_top30", "taker_1x")]
    print(
        f"  {'E6_tsmom_volnorm_12 (R2)':26s} | Net=${e6_sel['net_pnl_usdt']:+9.2f} ({e6_sel['net_return_pct']:+6.2f}%) | "
        f"LogG={e6_sel['net_log_growth_ann']:+.4f} | Vol={e6_sel['realized_vol_ann']*100:4.1f}% | "
        f"GSR={e6_sel['gross_sharpe']:+.2f} | NSR={e6_sel['net_sharpe']:+.2f} | Gap={e6_sel['gross_sharpe']-e6_sel['net_sharpe']:.2f} | "
        f"DD={e6_sel['max_drawdown_pct']:5.2f}% | Pdd30={e6_sel['p_dd30_12m']*100:5.2f}% | Turn={e6_sel['turnover_rt_per_yr']:4.1f}"
    )
    for e in R3_EDGES:
        r = by_r3_sel_10k_1x[e]
        print(
            f"  {e:26s} | Net=${r['net_pnl_usdt']:+9.2f} ({r['net_return_pct']:+6.2f}%) | "
            f"LogG={r['net_log_growth_ann']:+.4f} | Vol={r['realized_vol_ann']*100:4.1f}% | "
            f"GSR={r['gross_sharpe']:+.2f} | NSR={r['net_sharpe']:+.2f} | Gap={r['gross_minus_net_sr_gap']:.2f} | "
            f"DD={r['max_drawdown_pct']:5.2f}% | Pdd30={r['p_dd30_12m']*100:5.2f}% | Turn={r['turnover_rt_per_yr']:4.1f} | "
            f"DSR={r['dsr_running']:.3f} | {verdicts[e]}"
        )
    print(
        f"\nMaterial-improvement check vs E6: pass_nsr_bar={pass_nsr_bar} ({best_nsr:+.4f} vs {BAR_NSR_R3:+.4f}) | "
        f"pass_logg_bar={pass_logg_bar} ({best_logg:+.6f} vs {BAR_LOGG_R3:+.6f}) | strict={stopping['material_improvement_strict']}"
    )


if __name__ == "__main__":
    main()
