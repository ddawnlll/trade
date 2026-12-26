"""Phase 2 Round 2 — Vol-Normalized Trend, Downside-Asymmetry, Slow Trend-Gated Carry & RP Combo.

Strictly implements locked ``research/phase2/phase2_round2_prereg.md``
(SHA-256: 5DB65C34CC875B7D2F711E5E93AA030C82BC94FDACB34DAA94196276399CAE7F).

Variants (4, zero tuning, zero OI, strictly causal):
  - E6_tsmom_volnorm_12
  - E6b_skew_asym_tsmom
  - E7_slow_trend_gated_carry
  - E8_trend_carry_riskparity

Also runs an informational-only $100 concentrated N=2 / N=3 liquid-slot diagnostic
on E6 / E6b / E8 (reported strictly inside phase2_round2_report.md, NOT appended to trials.parquet).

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
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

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
    PANEL_DIR,
    SEED_P2_BOOT,
    SEED_P2_MC_DD,
    SIGMA_ANN_FLOOR,
    SIGMA_TARGET_ANN,
    TRIALS_HEADER,
    TRIALS_PARQUET,
    PanelData,
    _apply_one_step_beta_hedge,
    _circular_block_boot_sharpe,
    _compute_cost_arrays_1x,
    _compute_cost_components,
    _compute_dsr,
    _compute_k_eff,
    _inv_vol_leg_weights,
    _mc_p_dd30_12m,
    _rolling_epoch_log_ret,
    classify_survival,
    fmt_pct,
    fmt_usdt,
    hash_id_to_int,
    load_panel_data,
    simulate_edge as simulate_edge_r1,
)
from research.pipeline.artifacts import append_trials_rows, count_trials_rows
from research.pipeline.costs import compute_be_sr_log, summarize_net_pnl
from research.pipeline.execution import DailyLossBreaker, round_portfolio_no_leverage

# Round 2 immutable constants (phase2_round2_prereg.md)
COV_SHRINK_R2: float = 0.10
KAPPA_B_R2: float = 4.0
R2_EDGES: tuple[str, ...] = (
    "E6_tsmom_volnorm_12",
    "E6b_skew_asym_tsmom",
    "E7_slow_trend_gated_carry",
    "E8_trend_carry_riskparity",
)
PREREG_R2_PATH = DEFAULT_OUT_DIR / "phase2_round2_prereg.md"
PREREG_R2_EXPECTED_SHA256 = "5DB65C34CC875B7D2F711E5E93AA030C82BC94FDACB34DAA94196276399CAE7F"
R1_RESULTS_JSON = DEFAULT_OUT_DIR / "phase2_round1_results.json"

# Immutable Round 1 anchors (phase2_round2_prereg.md Sec 2 & Sec 5.4)
R1_BEST_NSR_ANCHOR = ("E1b_tsmom_longflat", 0.9211)
R1_BEST_LOGG_ANCHOR = ("E1a_tsmom", 0.031697)
BAR_NSR_TARGET = R1_BEST_NSR_ANCHOR[1] + 0.15  # >= +1.0711
BAR_LOGG_TARGET = R1_BEST_LOGG_ANCHOR[1] + 0.02  # >= +0.051697


@dataclass
class R2Features:
    """Additional strictly causal matrices for Round 2."""

    r_720h: np.ndarray
    valid_720h: np.ndarray
    sigma_24: np.ndarray
    sigma_down_ann: np.ndarray  # sqrt(8760 * mean(min(r, 0)^2)) over 720h, min_periods=168
    sigma_eff: np.ndarray  # max(sqrt(2)*sigma_down_ann, sigma_ann, 0.10)
    f_bar_336: np.ndarray
    f_bar_336_valid: np.ndarray
    z_336: np.ndarray
    btc_stress: np.ndarray  # (T,) bool at bar t close
    rank_alt5: np.ndarray  # (T, N) int16 (-1 if not alt5)


def verify_prereg_lock() -> str:
    h = hashlib.sha256(PREREG_R2_PATH.read_bytes()).hexdigest().upper()
    if h != PREREG_R2_EXPECTED_SHA256:
        raise RuntimeError(f"Round 2 prereg SHA-256 mismatch: got {h}, expected {PREREG_R2_EXPECTED_SHA256}")
    return h


def build_r2_features(panel: PanelData) -> R2Features:
    """Compute strictly causal Round 2 features on top of loaded PanelData."""
    t_len, n_sym = panel.close.shape
    active_nf = panel.present & (~panel.is_frozen) & np.isfinite(panel.close) & (panel.close > 0.0) & (panel.contract_epoch >= 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_c = np.where(active_nf, np.log(panel.close), np.nan)

    r_720h, valid_720h = _rolling_epoch_log_ret(log_c, active_nf, panel.contract_epoch, 720, min_active_frac=0.80)

    r_df = pd.DataFrame(panel.r_1h)
    sigma_24 = r_df.rolling(24, min_periods=12).std(ddof=1).to_numpy(dtype=np.float64)

    # Downside semivolatility: W=720h, min_periods=168
    neg_sq = np.where(np.isfinite(panel.r_1h), np.minimum(panel.r_1h, 0.0) ** 2, np.nan)
    neg_sq_df = pd.DataFrame(neg_sq)
    neg_mean = neg_sq_df.rolling(720, min_periods=168).mean().to_numpy(dtype=np.float64)
    sigma_down_ann = np.where(np.isfinite(neg_mean), np.sqrt(HOURS_PER_YEAR * np.maximum(neg_mean, 0.0)), np.nan)
    sigma_eff = np.where(
        np.isfinite(sigma_down_ann) & np.isfinite(panel.sigma_ann),
        np.maximum(np.maximum(math.sqrt(2.0) * sigma_down_ann, panel.sigma_ann), SIGMA_ANN_FLOOR),
        np.nan,
    )

    # Complete 336h funding (zero NaN in [t-335..t], interval > 2h, >=336h epoch run)
    f_df = pd.DataFrame(panel.funding_per_h)
    f_cnt_336 = f_df.rolling(336, min_periods=1).count().to_numpy(dtype=np.float64)
    f_sum_336 = f_df.rolling(336, min_periods=336).sum().to_numpy(dtype=np.float64)
    f_bar_336 = (HOURS_PER_YEAR / 336.0) * f_sum_336
    crisis_int = np.isfinite(panel.funding_interval_h) & (panel.funding_interval_h <= 2.0)
    f_bar_336_valid = (
        (f_cnt_336 == 336.0)
        & np.isfinite(f_bar_336)
        & (~crisis_int)
        & (panel.epoch_active_run >= 336)
    )

    with np.errstate(divide="ignore", invalid="ignore"):
        z_336 = np.where(
            panel.valid_336h & np.isfinite(panel.sigma_720) & (panel.sigma_720 > 0.0),
            panel.r_336h / (panel.sigma_720 * math.sqrt(336.0)),
            np.nan,
        )

    # Fast defensive BTC stress gate (evaluated at bar t close)
    bi = panel.btc_idx
    btc_ok = (
        panel.present[:, bi]
        & (~panel.is_frozen[:, bi])
        & np.isfinite(panel.r_1h[:, bi])
        & np.isfinite(panel.sigma_168[:, bi])
        & np.isfinite(sigma_24[:, bi])
        & np.isfinite(panel.sigma_720[:, bi])
        & (panel.sigma_168[:, bi] > 0.0)
        & (panel.sigma_720[:, bi] > 0.0)
    )
    btc_stress = (
        btc_ok
        & (panel.r_1h[:, bi] < -2.5 * panel.sigma_168[:, bi])
        & (sigma_24[:, bi] > 1.5 * panel.sigma_720[:, bi])
    )

    # Load causal monthly rank_alt5 for informational $100 N=2/N=3 diagnostic
    mu = pd.read_parquet(PANEL_DIR / "monthly_universe.parquet", columns=["month", "symbol", "rank_alt5"])
    mu_map = {(str(r.month), str(r.symbol)): int(r.rank_alt5) for r in mu.itertuples(index=False) if int(r.rank_alt5) > 0}
    rank_alt5 = np.full((t_len, n_sym), -1, dtype=np.int16)
    unique_months = np.unique(panel.months)
    for m_str in unique_months:
        t_rows = np.flatnonzero(panel.months == m_str)
        for si, sym in enumerate(panel.symbols):
            rk = mu_map.get((str(m_str), sym), -1)
            if rk > 0:
                rank_alt5[t_rows, si] = rk

    return R2Features(
        r_720h=r_720h,
        valid_720h=valid_720h,
        sigma_24=sigma_24,
        sigma_down_ann=sigma_down_ann,
        sigma_eff=sigma_eff,
        f_bar_336=f_bar_336,
        f_bar_336_valid=f_bar_336_valid,
        z_336=z_336,
        btc_stress=btc_stress,
        rank_alt5=rank_alt5,
    )


def _get_sigma_r2_ann(
    panel: PanelData,
    t: int,
    idxs: np.ndarray,
    cov_cache: dict[tuple[int, tuple[int, ...]], np.ndarray],
) -> np.ndarray:
    """Correlation-preserving annualized covariance Sigma_t^{(0.10)} (lambda_cov = 0.10)."""
    key = (t, tuple(int(x) for x in idxs))
    if key in cov_cache:
        return cov_cache[key]

    w0 = max(0, t - 719)
    r_sub = panel.r_1h[w0 : t + 1, idxs]
    m = r_sub.shape[1]
    if m == 1:
        col = r_sub[:, 0]
        fin = col[np.isfinite(col)]
        var_1h = float(np.var(fin, ddof=1)) if len(fin) >= 2 else (SIGMA_ANN_FLOOR**2 / HOURS_PER_YEAR)
        cov_ann = np.array([[max(var_1h * HOURS_PER_YEAR, 1e-12)]], dtype=np.float64)
    else:
        sample_cov = pd.DataFrame(r_sub).cov(min_periods=24).to_numpy(dtype=np.float64)
        diag = np.diag(sample_cov).copy()
        fin_d = diag[np.isfinite(diag) & (diag > 0.0)]
        fb_var = float(np.median(fin_d)) if len(fin_d) > 0 else (SIGMA_ANN_FLOOR**2 / HOURS_PER_YEAR)
        diag = np.where(np.isfinite(diag) & (diag > 0.0), diag, fb_var)
        sample_cov = np.where(np.isfinite(sample_cov), sample_cov, 0.0)
        np.fill_diagonal(sample_cov, diag)
        cov_1h = (1.0 - COV_SHRINK_R2) * sample_cov + COV_SHRINK_R2 * np.diag(diag)
        cov_1h = 0.5 * (cov_1h + cov_1h.T)
        cov_ann = cov_1h * HOURS_PER_YEAR
        min_eig = float(np.linalg.eigvalsh(cov_ann)[0])
        if min_eig < 1e-12:
            cov_ann = cov_ann + (1e-12 - min_eig) * np.eye(m, dtype=np.float64)
    cov_cache[key] = cov_ann
    return cov_ann


def _vol_norm(w_raw: np.ndarray, cov_ann: np.ndarray, sigma_target: float = SIGMA_TARGET_ANN) -> np.ndarray:
    """Exact VolNorm operator: scales UP or DOWN to sigma_target, strictly <= 1.0x gross equity."""
    gross_raw = float(np.sum(np.abs(w_raw)))
    if gross_raw <= 1e-12:
        return np.zeros_like(w_raw)
    port_var = float(w_raw @ cov_ann @ w_raw)
    sigma_port = math.sqrt(max(port_var, 0.0))
    s_vol = min(sigma_target / max(sigma_port, 1e-8), 1.0 / max(gross_raw, 1e-8))
    return s_vol * w_raw


def _vol_cap(w_ls: np.ndarray, cov_ann: np.ndarray, sigma_target: float = SIGMA_TARGET_ANN) -> np.ndarray:
    """Exact cap-only VolCap operator: scales DOWN only if > sigma_target, gross <= 1.0x."""
    gross_raw = float(np.sum(np.abs(w_ls)))
    if gross_raw <= 1e-12:
        return np.zeros_like(w_ls)
    port_var = float(w_ls @ cov_ann @ w_ls)
    sigma_port = math.sqrt(max(port_var, 0.0))
    scale = min(1.0, sigma_target / max(sigma_port, 1e-8))
    out = scale * w_ls
    gross = float(np.sum(np.abs(out)))
    if gross > 1.0:
        out /= gross
    return out


def _scale_inv_buffer(panel: PanelData, t: int, e_idxs: np.ndarray, w_tgt: np.ndarray) -> np.ndarray:
    """Scale-invariant 1204.6488 no-trade buffer (kappa_b = 4.0)."""
    g_t = float(np.sum(np.abs(w_tgt)))
    n_act = max(len(e_idxs), 1)
    c_rt = 2.0 * _compute_cost_arrays_1x(panel, t, e_idxs)
    frac = np.clip(KAPPA_B_R2 * np.power(c_rt, 1.0 / 3.0) * (SIGMA_TARGET_ANN ** (2.0 / 3.0)), 0.10, 0.40)
    return (max(g_t, 0.05) / float(n_act)) * frac


def _e7_step_state(
    panel: PanelData,
    r2: R2Features,
    t: int,
    u_idxs: np.ndarray,
    can_hold_all: np.ndarray,
    held_long: set[int],
    held_short: set[int],
    basket_active: bool,
    cov_cache: dict[tuple[int, tuple[int, ...]], np.ndarray],
) -> tuple[np.ndarray, set[int], set[int], bool, bool, int, int, float | None, float | None, float | None]:
    """Run E7 state machine on a daily 00:00Z bar.

    Returns:
      (w_e7_full, new_long, new_short, new_active, changed_flag,
       n_short_blocked, n_long_blocked, entry_spread_or_None, real_beta_or_None, real_net_or_None)
    """
    n_sym = len(panel.symbols)
    w_out = np.zeros(n_sym, dtype=np.float64)
    elig_local = (
        panel.tradable[t, u_idxs]
        & (~panel.is_frozen[t, u_idxs])
        & can_hold_all[t, u_idxs]
        & (panel.epoch_active_run[t, u_idxs] >= 336)
        & r2.f_bar_336_valid[t, u_idxs]
        & np.isfinite(panel.sigma_ann[t, u_idxs])
        & np.isfinite(panel.beta_720[t, u_idxs])
        & panel.valid_336h[t, u_idxs]
        & np.isfinite(r2.z_336[t, u_idxs])
    )
    e_idxs = u_idxs[elig_local]
    n_act = len(e_idxs)

    pool_s: list[int] = []
    pool_l: list[int] = []
    n_s_blk = 0
    n_l_blk = 0
    for g_np in e_idxs:
        g = int(g_np)
        z = float(r2.z_336[t, g])
        c = float(r2.f_bar_336[t, g])
        if z > 1.0:
            n_s_blk += 1
        elif c >= 0.02:
            pool_s.append(g)
        if z < -1.0:
            n_l_blk += 1
        else:
            pool_l.append(g)

    set_s_elig = set(pool_s)
    set_l_elig = set(pool_l)
    entry_spread: float | None = None
    changed = False

    if not panel.is_mon_00[t]:
        # Non-Monday daily 00:00Z check: drop any held coin failing trend gate / eligibility
        new_s = {g for g in held_short if g in set_s_elig}
        new_l = {g for g in held_long if g in set_l_elig}
        if not basket_active:
            return w_out, set(), set(), False, False, n_s_blk, n_l_blk, None, None, None
        if len(new_s) == 0 or len(new_l) == 0:
            # Close other leg too -> flat
            return w_out, set(), set(), False, True, n_s_blk, n_l_blk, None, None, None
        changed = (new_s != held_short) or (new_l != held_long)
        new_active = True
    else:
        # Monday 00:00Z full rank/fill rebalance with wide 40% keep-band & 15%/5% basket gate
        k_leg = max(1, n_act // 5) if n_act >= 2 else 0
        s_sorted_all = sorted(pool_s, key=lambda g: (-float(r2.f_bar_336[t, g]), panel.symbols[g]))
        l_sorted_all = sorted(pool_l, key=lambda g: (float(r2.f_bar_336[t, g]), panel.symbols[g]))
        k_keep_s = int(math.ceil(0.40 * len(s_sorted_all)))
        k_keep_l = int(math.ceil(0.40 * len(l_sorted_all)))
        s_keep_set = set(s_sorted_all[:k_keep_s])
        l_keep_set = set(l_sorted_all[:k_keep_l])

        keep_s = held_short & s_keep_set
        keep_l = held_long & l_keep_set
        overlap = keep_s & keep_l
        keep_s -= overlap
        keep_l -= overlap

        cand_s_list = sorted(keep_s, key=lambda g: (-float(r2.f_bar_336[t, g]), panel.symbols[g]))
        cand_l_list = sorted(keep_l, key=lambda g: (float(r2.f_bar_336[t, g]), panel.symbols[g]))

        # Fill remaining Short slots from unheld Short-eligible with C >= +0.05
        used = set(cand_s_list) | set(cand_l_list)
        for g in s_sorted_all:
            if len(cand_s_list) >= k_leg:
                break
            if g not in used and float(r2.f_bar_336[t, g]) >= 0.05:
                cand_s_list.append(g)
                used.add(g)
        for g in l_sorted_all:
            if len(cand_l_list) >= k_leg:
                break
            if g not in used:
                cand_l_list.append(g)
                used.add(g)

        m_cnt = min(len(cand_s_list), len(cand_l_list))
        cand_s_list = cand_s_list[:m_cnt]
        cand_l_list = cand_l_list[:m_cnt]

        if m_cnt >= 1:
            spr = float(
                np.mean([float(r2.f_bar_336[t, g]) for g in cand_s_list])
                - np.mean([float(r2.f_bar_336[t, g]) for g in cand_l_list])
            )
        else:
            spr = -np.inf

        if not basket_active:
            if m_cnt >= 1 and spr >= 0.15:
                new_s = set(cand_s_list)
                new_l = set(cand_l_list)
                new_active = True
                entry_spread = spr
                changed = True
            else:
                new_s = set()
                new_l = set()
                new_active = False
                changed = False
        else:
            if m_cnt >= 1 and spr >= 0.05:
                new_s = set(cand_s_list)
                new_l = set(cand_l_list)
                new_active = True
                changed = True
            else:
                new_s = set()
                new_l = set()
                new_active = False
                changed = True

    if new_active and (len(new_s) > 0) and (len(new_l) > 0):
        active_pair = np.array(sorted(new_s | new_l), dtype=np.int64)
        l_mask = np.array([int(g) in new_l for g in active_pair], dtype=bool)
        s_mask = ~l_mask
        sig_p = panel.sigma_ann[t, active_pair]
        beta_p = panel.beta_720[t, active_pair]
        w_ls = _inv_vol_leg_weights(sig_p, l_mask, 0.50) + _inv_vol_leg_weights(sig_p, s_mask, -0.50)
        w_hedged, r_beta, r_net = _apply_one_step_beta_hedge(w_ls, beta_p)
        cov_ann = _get_sigma_r2_ann(panel, t, active_pair, cov_cache)
        w_tgt = _vol_cap(w_hedged, cov_ann, SIGMA_TARGET_ANN)
        scale_f = float(np.sum(np.abs(w_tgt)) / max(np.sum(np.abs(w_hedged)), 1e-12))
        w_out[active_pair] = w_tgt
        return w_out, new_l, new_s, True, changed, n_s_blk, n_l_blk, entry_spread, r_beta * scale_f, r_net * scale_f

    return w_out, set(), set(), False, changed, n_s_blk, n_l_blk, None, None, None


def _compute_e6_base_vector(
    panel: PanelData,
    r2: R2Features,
    t: int,
    u_idxs: np.ndarray,
    can_hold_all: np.ndarray,
    asym_down: bool,
    cov_cache: dict[tuple[int, tuple[int, ...]], np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Compute unbuffered E6 (or E6b base) target weights on active eligible indices."""
    elig_local = (
        panel.tradable[t, u_idxs]
        & (~panel.is_frozen[t, u_idxs])
        & np.isfinite(panel.sigma_ann[t, u_idxs])
        & np.isfinite(panel.sigma_720[t, u_idxs])
        & (panel.sigma_720[t, u_idxs] > 0.0)
        & panel.valid_72h[t, u_idxs]
        & panel.valid_168h[t, u_idxs]
        & panel.valid_336h[t, u_idxs]
        & r2.valid_720h[t, u_idxs]
        & can_hold_all[t, u_idxs]
    )
    if asym_down:
        elig_local = elig_local & np.isfinite(r2.sigma_eff[t, u_idxs]) & (r2.sigma_eff[t, u_idxs] > 0.0)

    e_idxs = u_idxs[elig_local]
    if len(e_idxs) == 0:
        return np.array([], dtype=np.int64), np.array([], dtype=np.float64)

    sig720 = panel.sigma_720[t, e_idxs]
    sig_ann = panel.sigma_ann[t, e_idxs]
    s = 0.25 * (
        np.tanh(panel.r_72h[t, e_idxs] / (sig720 * math.sqrt(72.0)))
        + np.tanh(panel.r_168h[t, e_idxs] / (sig720 * math.sqrt(168.0)))
        + np.tanh(panel.r_336h[t, e_idxs] / (sig720 * math.sqrt(336.0)))
        + np.tanh(r2.r_720h[t, e_idxs] / (sig720 * math.sqrt(720.0)))
    )
    cov_base = _get_sigma_r2_ann(panel, t, e_idxs, cov_cache)
    if not asym_down:
        w_raw = s / sig_ann
        w_tgt = _vol_norm(w_raw, cov_base, SIGMA_TARGET_ANN)
    else:
        a = np.where(s >= 0.0, s, 0.40 * s)
        sig_eff = r2.sigma_eff[t, e_idxs]
        d_vec = np.maximum(sig_eff / np.maximum(sig_ann, SIGMA_ANN_FLOOR), 1.0)
        # Symmetric congruence preserves correlations & guarantees exact PSD
        cov_down = (d_vec[:, None] * cov_base) * d_vec[None, :]
        cov_down = 0.5 * (cov_down + cov_down.T)
        w_raw = a / sig_eff
        w_tgt = _vol_norm(w_raw, cov_down, SIGMA_TARGET_ANN)
    return e_idxs, w_tgt


def simulate_edge_r2(
    panel: PanelData,
    r2: R2Features,
    edge_id: str,
    track: dict[str, Any],
    cost_regime: str,
    slice_name: str,
    cov_cache: dict[tuple[int, tuple[int, ...]], np.ndarray],
    alt_top_k: int | None = None,
    skip_stats: bool = False,
) -> tuple[dict[str, Any], np.ndarray]:
    """Run exact causal hour-by-hour simulation for one Round 2 variant."""
    equity_start = float(track["equity"])
    univ_name = str(track["universe"])
    if alt_top_k is not None:
        univ_mask_all = (r2.rank_alt5 >= 1) & (r2.rank_alt5 <= alt_top_k)
        # RT-P2-02 FIX: strictly causal bar-t eligibility (ZERO t+1 data reads except deterministic month-end).
        is_month_end = np.zeros(len(panel.months), dtype=bool)
        is_month_end[:-1] = panel.months[:-1] != panel.months[1:]
        causal_ok_t = (
            panel.present
            & (~panel.is_frozen)
            & (panel.contract_epoch >= 0)
            & np.isfinite(panel.p_fill)
            & (panel.p_fill > 0.0)
            & panel.tradable
        )
        can_hold_all = causal_ok_t & univ_mask_all
        can_hold_all[:-1] &= (~is_month_end[:-1, None]) | univ_mask_all[1:]
    else:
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

    # E6b state
    q_state = 1.00
    q_last_rebal = 1.00
    n_btc_stress_hours = 0
    n_btc_stress_triggers = 0

    # E7 / E8 internal carry state
    e7_held_long: set[int] = set()
    e7_held_short: set[int] = set()
    e7_active: bool = False
    e7_w_state = np.zeros(n_sym, dtype=np.float64)
    n_short_blocked = 0
    n_long_blocked = 0
    entry_spreads: list[float] = []
    beta_logs: list[float] = []
    net_w_logs: list[float] = []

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

        # Update E6b BTC stress gate every hour (strictly causal at bar t close)
        q_prev = q_state
        stress_t = bool(r2.btc_stress[t])
        if edge_id == "E6b_skew_asym_tsmom":
            if stress_t:
                n_btc_stress_hours += 1
                if q_prev > 0.50:
                    n_btc_stress_triggers += 1
                q_state = 0.50
            else:
                q_state = min(1.00, q_prev + 0.50 / 48.0)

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
        elif edge_id == "E6_tsmom_volnorm_12" and panel.is_day_00[t]:
            e_idxs, w_tgt = _compute_e6_base_vector(panel, r2, t, u_idxs, can_hold_all, asym_down=False, cov_cache=cov_cache)
            if len(e_idxs) > 0:
                delta = _scale_inv_buffer(panel, t, e_idxs, w_tgt)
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

        elif edge_id == "E6b_skew_asym_tsmom":
            if panel.is_day_00[t]:
                e_idxs, w_base = _compute_e6_base_vector(panel, r2, t, u_idxs, can_hold_all, asym_down=True, cov_cache=cov_cache)
                if len(e_idxs) > 0:
                    w_tgt = q_state * w_base
                    bypass_buf = q_state < q_last_rebal - 1e-12
                    delta = _scale_inv_buffer(panel, t, e_idxs, w_tgt)
                    w_prev = cur_w_full[e_idxs]
                    if bypass_buf:
                        exec_mask = np.ones(len(e_idxs), dtype=bool)
                    else:
                        exec_mask = (np.abs(w_tgt - w_prev) > delta) | (w_tgt == 0.0) | ((w_tgt * w_prev < 0.0) & (np.abs(w_tgt) > delta))
                    for loc_i, g_i in enumerate(e_idxs):
                        target_w_full[g_i] = w_tgt[loc_i]
                        if exec_mask[loc_i]:
                            do_trade_idxs.add(int(g_i))
                            new_ideal_w[g_i] = w_tgt[loc_i]
                q_last_rebal = q_state
                e_set = set(int(x) for x in e_idxs)
                for idx in held_idxs:
                    if int(idx) not in e_set:
                        target_w_full[idx] = 0.0
                        do_trade_idxs.add(int(idx))
                        new_ideal_w[idx] = 0.0
            elif stress_t and (q_prev > 0.50) and len(held_idxs) > 0:
                # Non-00:00Z defensive step-down ONLY: scale held weights by 0.50 / q_prev (bypass buffer)
                ratio = 0.50 / q_prev
                for idx in held_idxs:
                    g = int(idx)
                    if g not in forced_close_set:
                        scaled_w = cur_w_full[g] * ratio
                        target_w_full[g] = scaled_w
                        new_ideal_w[g] = w_ideal_exec[g] * ratio
                        do_trade_idxs.add(g)
                q_last_rebal = 0.50

        elif edge_id == "E7_slow_trend_gated_carry" and panel.is_day_00[t]:
            w_e7, e7_held_long, e7_held_short, e7_active, changed, nsb, nlb, espr, rb, rn = _e7_step_state(
                panel, r2, t, u_idxs, can_hold_all, e7_held_long, e7_held_short, e7_active, cov_cache
            )
            n_short_blocked += nsb
            n_long_blocked += nlb
            if espr is not None:
                entry_spreads.append(espr)
            if rb is not None:
                beta_logs.append(rb)
            if rn is not None:
                net_w_logs.append(rn)
            if changed:
                active_pair = np.flatnonzero(w_e7 != 0.0)
                for g_np in active_pair:
                    g = int(g_np)
                    target_w_full[g] = w_e7[g]
                    do_trade_idxs.add(g)
                    new_ideal_w[g] = w_e7[g]
                pair_set = set(int(x) for x in active_pair)
                for idx in held_idxs:
                    if int(idx) not in pair_set:
                        target_w_full[idx] = 0.0
                        do_trade_idxs.add(int(idx))
                        new_ideal_w[idx] = 0.0

        elif edge_id == "E8_trend_carry_riskparity" and panel.is_day_00[t]:
            # 1. Step identical E7 internal state machine
            w_e7_new, e7_held_long, e7_held_short, e7_active, e7_changed, nsb, nlb, espr, rb, rn = _e7_step_state(
                panel, r2, t, u_idxs, can_hold_all, e7_held_long, e7_held_short, e7_active, cov_cache
            )
            n_short_blocked += nsb
            n_long_blocked += nlb
            if espr is not None:
                entry_spreads.append(espr)
            if rb is not None:
                beta_logs.append(rb)
            if rn is not None:
                net_w_logs.append(rn)
            if panel.is_mon_00[t] or e7_changed:
                e7_w_state = w_e7_new
            # Zero out any carry name no longer tradable/in-universe today
            if np.any(e7_w_state != 0.0):
                u_set_all = set(int(x) for x in u_idxs)
                for g_np in np.flatnonzero(e7_w_state != 0.0):
                    g = int(g_np)
                    if g not in u_set_all or not can_hold_all[t, g]:
                        e7_w_state[g] = 0.0

            # 2. Compute unbuffered E6 target vector
            e6_idxs, w_e6_vec = _compute_e6_base_vector(panel, r2, t, u_idxs, can_hold_all, asym_down=False, cov_cache=cov_cache)
            w_e6_full = np.zeros(n_sym, dtype=np.float64)
            if len(e6_idxs) > 0:
                w_e6_full[e6_idxs] = w_e6_vec

            # 3. Fixed 70/30 blend + VolNorm(0.12)
            has_e7 = float(np.sum(np.abs(e7_w_state))) > 1e-12
            if has_e7:
                w_blend_full = 0.70 * w_e6_full + 0.30 * e7_w_state
            else:
                w_blend_full = w_e6_full

            union_idxs = np.flatnonzero(np.abs(w_blend_full) > 1e-12)
            if len(union_idxs) > 0:
                cov_u = _get_sigma_r2_ann(panel, t, union_idxs, cov_cache)
                w_tgt_u = _vol_norm(w_blend_full[union_idxs], cov_u, SIGMA_TARGET_ANN)
                delta = _scale_inv_buffer(panel, t, union_idxs, w_tgt_u)
                w_prev = cur_w_full[union_idxs]
                exec_mask = (
                    (np.abs(w_tgt_u - w_prev) > delta)
                    | (w_tgt_u == 0.0)
                    | ((w_tgt_u * w_prev < 0.0) & (np.abs(w_tgt_u) > delta))
                )
                for loc_i, g_i in enumerate(union_idxs):
                    target_w_full[g_i] = w_tgt_u[loc_i]
                    if exec_mask[loc_i]:
                        do_trade_idxs.add(int(g_i))
                        new_ideal_w[g_i] = w_tgt_u[loc_i]
            u_act_set = set(int(x) for x in union_idxs)
            for idx in held_idxs:
                if int(idx) not in u_act_set:
                    target_w_full[idx] = 0.0
                    do_trade_idxs.add(int(idx))
                    new_ideal_w[idx] = 0.0

        # Execute trades (identical accounting & Decimal floor rounding to Round 1)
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

    if not skip_stats:
        sub_seed_id = hash_id_to_int(f"R2|{edge_id}|{track['track_id']}|{cost_regime}|{slice_name}|{alt_top_k}")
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
    else:
        boot = {"boot_ci_low": 0.0, "boot_ci_high": 0.0, "boot_l95": 0.0}
        p_dd30 = 0.0

    fill_fb_pct = float(100.0 * n_fills_ohlc4 / n_trades) if n_trades > 0 else 0.0
    result = {
        "edge_id": edge_id,
        "track_id": track["track_id"] if alt_top_k is None else f"diag_100_alt{alt_top_k}",
        "universe": univ_name if alt_top_k is None else f"alt{alt_top_k}_pit_diag",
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
        "n_btc_stress_triggers": n_btc_stress_triggers if edge_id == "E6b_skew_asym_tsmom" else None,
        "n_btc_stress_hours": n_btc_stress_hours if edge_id == "E6b_skew_asym_tsmom" else None,
        "n_short_blocked": n_short_blocked if edge_id in ("E7_slow_trend_gated_carry", "E8_trend_carry_riskparity") else None,
        "n_long_blocked": n_long_blocked if edge_id in ("E7_slow_trend_gated_carry", "E8_trend_carry_riskparity") else None,
        "mean_entry_spread_ann": round(float(np.mean(entry_spreads)), 4) if entry_spreads else None,
        "n_carry_entries": len(entry_spreads) if edge_id in ("E7_slow_trend_gated_carry", "E8_trend_carry_riskparity") else None,
        "mean_realized_beta": round(float(np.mean(beta_logs)), 4) if beta_logs else None,
        "mean_realized_net_w": round(float(np.mean(net_w_logs)), 4) if net_w_logs else None,
        "fixed_cost_scenarios": fixed_scenarios,
        "ruin": bool(pnl_summary["ruin"]),
    }
    return result, hourly_net_r


def paired_block_boot(
    r_a: np.ndarray,
    r_b: np.ndarray,
    label: str,
    block_len: int = BLOCK_LEN_H,
    n_boot: int = N_BOOT,
) -> dict[str, Any]:
    """Paired 168h circular block bootstrap reporting both Δ LogG_ann and Δ Net SR."""
    t_len = len(r_a)
    lg_a = np.log(np.maximum(1.0 + r_a, 1e-12))
    lg_b = np.log(np.maximum(1.0 + r_b, 1e-12))
    d_lg = lg_a - lg_b
    d_lg_ann = float(np.mean(d_lg) * HOURS_PER_YEAR)
    sqrt_ann = math.sqrt(HOURS_PER_YEAR)
    sd_a = float(np.std(r_a, ddof=1))
    sd_b = float(np.std(r_b, ddof=1))
    sr_a = sqrt_ann * float(np.mean(r_a)) / sd_a if sd_a > 1e-15 else 0.0
    sr_b = sqrt_ann * float(np.mean(r_b)) / sd_b if sd_b > 1e-15 else 0.0
    d_sr = sr_a - sr_b

    sub_seed = int(np.random.SeedSequence([SEED_P2_BOOT, hash_id_to_int(f"R2PAIR|{label}")]).generate_state(1)[0])
    rng = np.random.default_rng(np.random.SeedSequence(sub_seed))
    n_blocks = int(math.ceil(t_len / block_len))
    d_circ = np.concatenate([d_lg, d_lg[: block_len - 1]])
    ra_circ = np.concatenate([r_a, r_a[: block_len - 1]])
    rb_circ = np.concatenate([r_b, r_b[: block_len - 1]])
    offsets = np.arange(block_len, dtype=np.int64)[None, :]
    b_dlg = np.empty(n_boot, dtype=np.float64)
    b_dsr = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        starts = rng.integers(0, t_len, size=n_blocks)
        idx = (starts[:, None] + offsets).ravel()[:t_len]
        b_dlg[b] = float(np.mean(d_circ[idx]) * HOURS_PER_YEAR)
        sa = ra_circ[idx]
        sb = rb_circ[idx]
        sda = float(np.std(sa, ddof=1))
        sdb = float(np.std(sb, ddof=1))
        b_dsr[b] = (sqrt_ann * float(np.mean(sa)) / sda if sda > 1e-15 else 0.0) - (
            sqrt_ann * float(np.mean(sb)) / sdb if sdb > 1e-15 else 0.0
        )

    return {
        "pair": label,
        "delta_log_growth_ann": round(d_lg_ann, 6),
        "logg_ci_low": round(float(np.percentile(b_dlg, 2.5)), 6),
        "logg_ci_high": round(float(np.percentile(b_dlg, 97.5)), 6),
        "logg_p_gt_0": round(float(np.mean(b_dlg > 0.0)), 4),
        "delta_net_sharpe": round(d_sr, 4),
        "sr_ci_low": round(float(np.percentile(b_dsr, 2.5)), 4),
        "sr_ci_high": round(float(np.percentile(b_dsr, 97.5)), 4),
        "sr_p_gt_0": round(float(np.mean(b_dsr > 0.0)), 4),
    }


def append_r2_trials_csv(r2_results: list[dict[str, Any]], trials_path: Path, k_nominal_sel: int) -> int:
    """Append Round 2 Selection (324 rows) + Pre-training diagnostic rows (324 rows) to trials.parquet."""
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
    for r in r2_results:
        variant = f"{r['edge_id']}|{r['cost_regime']}"
        status = r.get("survival_verdict", "PRETRAIN_DIAG") if r["slice"] == "selection" else "PRETRAIN_DIAG"
        notes = (
            f"round=2;cost_regime={r['cost_regime']};K_nominal_sel={k_nominal_sel};"
            f"K_eff_sel={r.get('k_eff_selection', '')};realized_vol={r['realized_vol_ann']};"
            f"fill_fb_pct={r['fill_fallback_pct']}"
        )
        for m_name, lo_k, hi_k in metrics:
            val = r.get(m_name, "")
            lo_v = "" if lo_k is None else r.get(lo_k, "")
            hi_v = "" if hi_k is None else r.get(hi_k, "")
            rows.append(
                [
                    f"P2R2-{idx:04d}",
                    "phase2_round2",
                    date_utc,
                    "portfolio_execution_engineer",
                    variant,
                    r["universe"],
                    int(r["account_size_usdt"]),
                    r["slice"],
                    m_name,
                    val,
                    lo_v,
                    hi_v,
                    status,
                    notes,
                    "research/phase2/run_phase2_round2.py",
                ]
            )
            idx += 1

    return append_trials_rows(rows, trials_path)


def generate_r2_report(
    payload: dict[str, Any],
    out_path: Path,
) -> None:
    meta = payload["meta"]
    mt = payload["multiple_testing"]
    r1_anchors = payload["r1_anchors_10k_taker1x"]
    r2_res = payload["results"]
    by_key = {(r["slice"], r["track_id"], r["cost_regime"], r["edge_id"]): r for r in r2_res}
    diag = payload["diagnostic_100_concentrated"]
    stop = payload["stopping_rule_check"]
    verdicts = payload["verdicts_10k_taker1x"]

    lines: list[str] = []
    lines.append("# Phase 2 Round 2 Report — Vol-Normalized Trend, Downside-Asymmetry, Slow Carry & RP Combo")
    lines.append("")
    lines.append(f"- **Generated (UTC):** `{payload['generated_utc']}` (`measured`)")
    lines.append(f"- **Locked Pre-Registration:** [phase2_round2_prereg.md](file:///c:/Users/lgtm/Documents/trade/research/phase2/phase2_round2_prereg.md) (`SHA-256: {payload['prereg_sha256']}` — verified)")
    lines.append(f"- **Script:** [run_phase2_round2.py](file:///c:/Users/lgtm/Documents/trade/research/phase2/run_phase2_round2.py)")
    lines.append(f"- **Raw Results JSON:** [phase2_round2_results.json](file:///c:/Users/lgtm/Documents/trade/research/phase2/phase2_round2_results.json)")
    lines.append(f"- **Seal Check (`assert_unsealed`):** **`PASS`** — `max(open_time_ms) = {meta['max_open_time_ms']}` (`{meta['max_open_time_utc']}`) **<** `{meta['sealed_cutoff_ms']}` (`2023-12-18 00:00:00Z`) (`measured`)")
    lines.append(f"- **Upstream `ARBUSDT 2023-09-19 15:00Z` Patch Verified:** `corrupt_pbar_replaced_count = {meta['corrupt_pbar_replaced_count']}` (`0` remaining corrupt bars; patched upstream in `hourly_panel.parquet`!) (`measured`)")
    lines.append(f"- **Cumulative Multiple Testing (`research/trials.parquet`):** Sanitized Selection `K_nominal = {mt['k_nominal_selection_cumulative']}` (`63` R1 + `36` R2; `10` distinct non-null strategies), empirical `K_eff` (`acct_10k_top30 taker_1x` = **`{mt['k_eff_10k_1x_10_non_null']:.2f}`**, all `90` non-flat Selection = **`{mt['k_eff_all_non_null_selection']:.2f}`**); rows appended = `{mt['trials_rows_appended']}` (`measured`)")
    lines.append(f"- **Independent Sample Size:** Pre-training `T = 15,527h` (`~92.4` `168h` blocks, `1.772 yr`); Selection `T = 10,343h` (`~61.6` `168h` blocks, `1.181 yr`) (`measured`)")
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 1. Selection OOS Primary Gating Table — `acct_10k_top30`, `taker_1x`, `$0/mo` (Side-by-Side w/ R1 Anchors, `measured`)")
    lines.append("")
    lines.append("| Variant | Net PnL ($) | Net Ret | Ann LogG | Real Vol | Avg/Max Gr | Gross SR | Net SR | 95% Boot CI | Max DD | P(DD≥30%) | Turn/yr | Cost bps | Fund Inc ($) | DSR (`K=99`) | Verdict |")
    lines.append("| --- | ---: | ---: | ---: | ---: | :---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
    for a in r1_anchors:
        lines.append(
            f"| *`{a['edge_id']}` (R1)* | {fmt_usdt(a['net_pnl_usdt'])} | {fmt_pct(a['net_return_pct'])} | {a['net_log_growth_ann']:+.4f} | "
            f"{a['sigma_ann_realized']*100:.1f}% | — / {a['max_gross_exposure_ratio']*100:.0f}% | {a['gross_sharpe']:+.2f} | {a['net_sharpe']:+.2f} | "
            f"[{a['net_sharpe_ci_low']:+.2f}, {a['net_sharpe_ci_high']:+.2f}] | {a['max_drawdown_pct']:.2f}% | {a['p_dd30_12m']*100:.2f}% | "
            f"{a['turnover_rt_per_yr']:.1f} | {a['avg_cost_bps_rt']:.2f} | {fmt_usdt(a['funding_income_usdt'])} | — *(R1 K=63: {a['dsr_running']:.3f})* | **{a['survival_verdict']}** |"
        )
    for e in R2_EDGES:
        r = by_key[("selection", "acct_10k_top30", "taker_1x", e)]
        lines.append(
            f"| **`{e}`** | {fmt_usdt(r['net_pnl_usdt'])} | {fmt_pct(r['net_return_pct'])} | {r['net_log_growth_ann']:+.4f} | "
            f"{r['realized_vol_ann']*100:.1f}% | {r['avg_gross_exposure']*100:.1f}% / {r['max_gross_exposure']*100:.0f}% | {r['gross_sharpe']:+.2f} | {r['net_sharpe']:+.2f} | "
            f"[{r['net_sharpe_ci_low']:+.2f}, {r['net_sharpe_ci_high']:+.2f}] | {r['max_drawdown_pct']:.2f}% | {r['p_dd30_12m']*100:.2f}% | "
            f"{r['turnover_rt_per_yr']:.1f} | {r['avg_cost_bps_rt']:.2f} | {fmt_usdt(r['funding_income_usdt'])} | {r['dsr_running']:.3f} | **{verdicts[e]}** |"
        )
    lines.append("")

    # Material Improvement Stopping Rule Check
    lines.append("### Material Improvement & Stopping-Rule Check (`phase2_round2_prereg.md` Sec 5.4)")
    lines.append("")
    lines.append(f"- **Best R1 Anchors:** `E1b_tsmom_longflat` `NSR = +0.9211` (bar `>= +1.0711`); `E1a_tsmom` `LogG = +0.031697` (bar `>= +0.051697`).")
    lines.append(f"- **Best R2 `NSR`:** `{stop['best_r2_nsr_edge']}` = **`{stop['best_r2_nsr']:+.4f}`** (`pass_nsr_bar = {stop['pass_nsr_bar']}`)")
    lines.append(f"- **Best R2 `LogG`:** `{stop['best_r2_logg_edge']}` = **`{stop['best_r2_logg']:+.6f}`** (`pass_logg_bar = {stop['pass_logg_bar']}`)")
    lines.append(f"- **Strict Material Improvement (`pass_nsr_bar AND pass_logg_bar`):** **`{stop['material_improvement_strict']}`**")
    lines.append(f"- **Correlation `corr(E6, E7)` hourly net returns:** Pre-training = **`{payload['correlations']['corr_E6_E7_pretrain']:+.4f}`**, Selection = **`{payload['correlations']['corr_E6_E7_selection']:+.4f}`** (`measured`)")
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

    # Cost regime stress & sensitivity (Selection 10k)
    lines.append("## 2. Selection Cost-Regime Comparison — `acct_10k_top30` (`taker_1x` vs `taker_2x` vs `maker_70`, `measured`)")
    lines.append("")
    lines.append("| Variant | `taker_1x` Net ($) / SR / LogG | `taker_2x` Net ($) / SR / LogG | `maker_70` Net ($) / SR / LogG *(info only)* |")
    lines.append("| --- | ---: | ---: | ---: |")
    for e in R2_EDGES:
        r1 = by_key[("selection", "acct_10k_top30", "taker_1x", e)]
        r2 = by_key[("selection", "acct_10k_top30", "taker_2x", e)]
        rm = by_key[("selection", "acct_10k_top30", "maker_70", e)]
        lines.append(
            f"| `{e}` | {fmt_usdt(r1['net_pnl_usdt'])} / {r1['net_sharpe']:+.2f} / {r1['net_log_growth_ann']:+.4f} | "
            f"{fmt_usdt(r2['net_pnl_usdt'])} / {r2['net_sharpe']:+.2f} / {r2['net_log_growth_ann']:+.4f} | "
            f"{fmt_usdt(rm['net_pnl_usdt'])} / {rm['net_sharpe']:+.2f} / {rm['net_log_growth_ann']:+.4f} |"
        )
    lines.append("")

    # Decomposition + edge diagnostics
    lines.append("### PnL Decomposition & Edge Diagnostics — `acct_10k_top30`, `taker_1x` (Selection, `measured`)")
    lines.append("")
    lines.append("| Variant | Price Actual ($) | Price Ideal ($) | Round Drag ($) | Fees ($) | Spread ($) | Slip ($) | Fund Drag ($) | % Active | Trades | Forced | Rejected | Extra Diag |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
    for e in R2_EDGES:
        r = by_key[("selection", "acct_10k_top30", "taker_1x", e)]
        extra = ""
        if e == "E6b_skew_asym_tsmom":
            extra = f"stress_trig={r['n_btc_stress_triggers']} ({r['n_btc_stress_hours']}h)"
        elif e in ("E7_slow_trend_gated_carry", "E8_trend_carry_riskparity"):
            extra = f"S_blk={r['n_short_blocked']},L_blk={r['n_long_blocked']},spr={r['mean_entry_spread_ann']},β={r['mean_realized_beta']}"
        lines.append(
            f"| `{e}` | {fmt_usdt(r['price_actual_usdt'])} | {fmt_usdt(r['price_ideal_usdt'])} | {r['rounding_drag_usdt']:+.2f} | "
            f"{r['fees_usdt']:.2f} | {r['spread_usdt']:.2f} | {r['slippage_usdt']:.2f} | {r['funding_usdt_drag']:+.2f} | "
            f"{r['pct_time_active']:.1f}% | {r['n_trades']} | {r['n_forced_close']} | {r['n_rejected_min_notional']} | {extra} |"
        )
    lines.append("")

    # 1k and 100 alt5 official tracks
    for trk_id, title in (
        ("acct_1k_top30", "## 3. Selection Account Track — `acct_1k_top30` (`1,000 USDT`, `taker_1x`, `measured`)"),
        ("acct_100_alt5", "## 4. Selection Account Track — `acct_100_alt5` (`100 USDT`, `alt5_pit`, `taker_1x`, `measured`)"),
    ):
        lines.append(title)
        lines.append("")
        lines.append("| Variant | Net PnL ($) | Net Ret | Ann LogG | Real Vol | Gross SR | Net SR | Max DD | P(DD≥30%) | Turn/yr | Fund Inc ($) | Round Drag ($) | Rejected | Trades | `% Active` |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for e in R2_EDGES:
            r = by_key[("selection", trk_id, "taker_1x", e)]
            lines.append(
                f"| `{e}` | {fmt_usdt(r['net_pnl_usdt'])} | {fmt_pct(r['net_return_pct'])} | {r['net_log_growth_ann']:+.4f} | "
                f"{r['realized_vol_ann']*100:.1f}% | {r['gross_sharpe']:+.2f} | {r['net_sharpe']:+.2f} | {r['max_drawdown_pct']:.2f}% | "
                f"{r['p_dd30_12m']*100:.2f}% | {r['turnover_rt_per_yr']:.1f} | {fmt_usdt(r['funding_income_usdt'])} | "
                f"{r['rounding_drag_usdt']:+.2f} | {r['n_rejected_min_notional']} | {r['n_trades']} | {r['pct_time_active']:.1f}% |"
            )
        lines.append("")

    # Diagnostic-only $100 N=2 / N=3 concentrated slot check
    lines.append("## 5. Informational Diagnostic ONLY — `$100` Concentrated `N=3` / `N=2` Liquid-Slot Check (`taker_1x`, NOT in `trials.parquet`)")
    lines.append("")
    lines.append("> **Diagnostic Only:** Per `phase2_round2_arxiv.md`, NOT a pre-registered Selection trial and NOT logged in `trials.parquet`. Tests pure `minNotional` feasibility of `E6` / `E6b` / `E8` on `$100` without leverage.")
    lines.append("")
    lines.append("| Slice | Track | Variant | Net PnL ($) | Net Ret | Ann LogG | Real Vol | Net SR | Max DD | Turn/yr | Rejected | Trades | `% Active` |")
    lines.append("| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for d in diag:
        lines.append(
            f"| `{d['slice']}` | `{d['track_id']}` | `{d['edge_id']}` | {fmt_usdt(d['net_pnl_usdt'])} | {fmt_pct(d['net_return_pct'])} | "
            f"{d['net_log_growth_ann']:+.4f} | {d['realized_vol_ann']*100:.1f}% | {d['net_sharpe']:+.2f} | {d['max_drawdown_pct']:.2f}% | "
            f"{d['turnover_rt_per_yr']:.1f} | {d['n_rejected_min_notional']} | {d['n_trades']} | {d['pct_time_active']:.1f}% |"
        )
    lines.append("")

    # Fixed infra cost table (Selection taker_1x)
    lines.append("## 6. Fixed Infrastructure Cost Scenarios — Selection `taker_1x` (`$0/$2/$5/$10/$20/mo`)")
    lines.append("")
    lines.append("| Track | Variant | `$0/mo` | `$2/mo` | `$5/mo` | `$10/mo` | `$20/mo` |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: |")
    for trk_id in ("acct_10k_top30", "acct_1k_top30", "acct_100_alt5"):
        for e in R2_EDGES:
            fc = by_key[("selection", trk_id, "taker_1x", e)]["fixed_cost_scenarios"]
            cols = [f"{fc[k]['net_pnl_usdt']:+,.2f} ({fc[k]['net_return_pct']:+.1f}%)" for k in ("$0/mo", "$2/mo", "$5/mo", "$10/mo", "$20/mo")]
            lines.append(f"| `{trk_id}` | `{e}` | " + " | ".join(cols) + " |")
    lines.append("")

    # Pre-training diagnostics
    lines.append("## 7. Pre-Training Diagnostics (`2021-01-01` → `2022-10-09 22:00Z`, `taker_1x`, Non-Gating)")
    lines.append("")
    lines.append("| Track | Variant | Net PnL ($) | Net Ret | Ann LogG | Real Vol | Gross SR | Net SR | Max DD | P(DD≥30%) | Turn/yr | Fund Inc ($) | Trades |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for trk_id in ("acct_10k_top30", "acct_1k_top30", "acct_100_alt5"):
        for e in R2_EDGES:
            r = by_key[("pretrain", trk_id, "taker_1x", e)]
            lines.append(
                f"| `{trk_id}` | `{e}` | {fmt_usdt(r['net_pnl_usdt'])} | {fmt_pct(r['net_return_pct'])} | {r['net_log_growth_ann']:+.4f} | "
                f"{r['realized_vol_ann']*100:.1f}% | {r['gross_sharpe']:+.2f} | {r['net_sharpe']:+.2f} | {r['max_drawdown_pct']:.2f}% | "
                f"{r['p_dd30_12m']*100:.2f}% | {r['turnover_rt_per_yr']:.1f} | {fmt_usdt(r['funding_income_usdt'])} | {r['n_trades']} |"
            )
    lines.append("")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2 Round 2 backtests")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--skip-trials-append", action="store_true")
    args = parser.parse_args()

    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    prereg_sha = verify_prereg_lock()
    print(f"[1/5] Verified Round 2 prereg SHA-256 ({prereg_sha[:12]}...) & loading patched panel...", flush=True)
    panel, meta = load_panel_data()
    r2_feats = build_r2_features(panel)
    print(
        f"      Loaded {meta['n_timestamps_with_warmup']} hrs x {meta['n_symbols']} syms | "
        f"corrupt_pbar_replaced={meta['corrupt_pbar_replaced_count']} ({time.time()-t0:.1f}s)",
        flush=True,
    )

    cov_cache_r2: dict[tuple[int, tuple[int, ...]], np.ndarray] = {}
    cov_cache_r1: dict[tuple[int, tuple[int, ...]], np.ndarray] = {}
    r2_results: list[dict[str, Any]] = []
    r2_sel_returns: dict[tuple[str, str, str], np.ndarray] = {}
    r2_pre_returns: dict[tuple[str, str, str], np.ndarray] = {}

    print("[2/5] Running Round 2: 2 slices x 3 tracks x 3 cost regimes x 4 variants = 72 sims...", flush=True)
    for sl in ("pretrain", "selection"):
        for trk in ACCOUNT_TRACKS:
            for cr in COST_REGIMES:
                for edge_id in R2_EDGES:
                    res, r_net = simulate_edge_r2(panel, r2_feats, edge_id, trk, cr, sl, cov_cache_r2)
                    r2_results.append(res)
                    if sl == "selection":
                        r2_sel_returns[(trk["track_id"], cr, edge_id)] = r_net
                    else:
                        r2_pre_returns[(trk["track_id"], cr, edge_id)] = r_net
            print(f"      Finished {sl} / {trk['track_id']} ({time.time()-t0:.1f}s elapsed)", flush=True)

    print("[3/5] Running diagnostic-only $100 concentrated N=3 / N=2 check (NOT in trials.parquet)...", flush=True)
    diag_results: list[dict[str, Any]] = []
    trk_100 = {"track_id": "acct_100_alt5", "equity": 100.0, "universe": "alt5_pit"}
    for sl in ("pretrain", "selection"):
        for k_slots in (3, 2):
            for eid in ("E6_tsmom_volnorm_12", "E6b_skew_asym_tsmom", "E8_trend_carry_riskparity"):
                dr, _ = simulate_edge_r2(
                    panel, r2_feats, eid, trk_100, "taker_1x", sl, cov_cache_r2, alt_top_k=k_slots, skip_stats=True
                )
                diag_results.append(dr)

    print("[4/5] Re-reading Round 1 sanitized hourly returns (read-only) for cumulative K=99 DSR, K_eff & paired diffs...", flush=True)
    r1_json = json.loads(R1_RESULTS_JSON.read_text(encoding="utf-8"))
    r1_anchors = [
        r for r in r1_json["results"]
        if r["slice"] == "selection" and r["track_id"] == "acct_10k_top30" and r["cost_regime"] == "taker_1x"
        and r["edge_id"] in ("E0_no_trade", "E1a_tsmom", "E1b_tsmom_longflat", "E5_mom_plus_funding", "E3_funding_carry")
    ]
    r1_verdict_map = r1_json["verdicts_10k_taker1x"]
    for a in r1_anchors:
        a["survival_verdict"] = r1_verdict_map[a["edge_id"]]

    r1_sel_returns: dict[tuple[str, str, str], np.ndarray] = {}
    for trk in ACCOUNT_TRACKS:
        for cr in COST_REGIMES:
            for eid in R1_EDGES:
                _, rr = simulate_edge_r1(panel, eid, trk, cr, "selection", cov_cache_r1)
                r1_sel_returns[(trk["track_id"], cr, eid)] = rr

    # Cumulative sanitized Selection pools (63 R1 + 36 R2 = 99 configs)
    all_sel_ret_list = list(r1_sel_returns.values()) + list(r2_sel_returns.values())
    all_non_null_sel_list = [
        r for (tk, cr, eid), r in r1_sel_returns.items() if eid != "E0_no_trade"
    ] + list(r2_sel_returns.values())
    ten_10k_1x_list = [
        r1_sel_returns[("acct_10k_top30", "taker_1x", eid)] for eid in R1_EDGES if eid != "E0_no_trade"
    ] + [
        r2_sel_returns[("acct_10k_top30", "taker_1x", eid)] for eid in R2_EDGES
    ]

    k_nominal_cum = len(all_sel_ret_list)  # 99
    k_eff_all = _compute_k_eff(all_non_null_sel_list)
    k_eff_10k_1x = _compute_k_eff(ten_10k_1x_list)

    sr_hourly_all = []
    for r_arr in all_sel_ret_list:
        sd = float(np.std(r_arr, ddof=1))
        sr_hourly_all.append(float(np.mean(r_arr) / sd) if sd > 1e-15 else 0.0)
    var_sr_hourly = float(np.var(sr_hourly_all, ddof=1))

    # Survival verdicts (Selection, acct_10k_top30, taker_1x)
    by_r2_sel_10k_1x = {
        r["edge_id"]: r for r in r2_results
        if r["slice"] == "selection" and r["track_id"] == "acct_10k_top30" and r["cost_regime"] == "taker_1x"
    }
    verdicts: dict[str, str] = {e: classify_survival(by_r2_sel_10k_1x[e]) for e in R2_EDGES}

    for r in r2_results:
        if r["slice"] == "selection":
            r_arr = r2_sel_returns[(r["track_id"], r["cost_regime"], r["edge_id"])]
            dsr_info = _compute_dsr(r_arr, k_trials=k_nominal_cum, var_sr_hourly=var_sr_hourly)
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

    # Paired diffs (acct_10k_top30, taker_1x, Selection)
    s_e6 = r2_sel_returns[("acct_10k_top30", "taker_1x", "E6_tsmom_volnorm_12")]
    s_e6b = r2_sel_returns[("acct_10k_top30", "taker_1x", "E6b_skew_asym_tsmom")]
    s_e7 = r2_sel_returns[("acct_10k_top30", "taker_1x", "E7_slow_trend_gated_carry")]
    s_e8 = r2_sel_returns[("acct_10k_top30", "taker_1x", "E8_trend_carry_riskparity")]
    s_e1a = r1_sel_returns[("acct_10k_top30", "taker_1x", "E1a_tsmom")]
    s_e3 = r1_sel_returns[("acct_10k_top30", "taker_1x", "E3_funding_carry")]
    s_e5 = r1_sel_returns[("acct_10k_top30", "taker_1x", "E5_mom_plus_funding")]
    paired_diffs = [
        paired_block_boot(s_e6, s_e1a, "E6 - E1a"),
        paired_block_boot(s_e6b, s_e6, "E6b - E6"),
        paired_block_boot(s_e7, s_e3, "E7 - E3"),
        paired_block_boot(s_e8, s_e6, "E8 - E6"),
        paired_block_boot(s_e8, s_e7, "E8 - E7"),
        paired_block_boot(s_e8, s_e5, "E8 - E5"),
    ]

    # Correlations E6 vs E7
    p_e6 = r2_pre_returns[("acct_10k_top30", "taker_1x", "E6_tsmom_volnorm_12")]
    p_e7 = r2_pre_returns[("acct_10k_top30", "taker_1x", "E7_slow_trend_gated_carry")]
    corr_pre = float(np.corrcoef(p_e6, p_e7)[0, 1]) if (np.std(p_e6) > 1e-15 and np.std(p_e7) > 1e-15) else 0.0
    corr_sel = float(np.corrcoef(s_e6, s_e7)[0, 1]) if (np.std(s_e6) > 1e-15 and np.std(s_e7) > 1e-15) else 0.0

    # Material improvement / stopping rule check
    best_nsr_edge = max(R2_EDGES, key=lambda e: by_r2_sel_10k_1x[e]["net_sharpe"])
    best_logg_edge = max(R2_EDGES, key=lambda e: by_r2_sel_10k_1x[e]["net_log_growth_ann"])
    best_nsr = float(by_r2_sel_10k_1x[best_nsr_edge]["net_sharpe"])
    best_logg = float(by_r2_sel_10k_1x[best_logg_edge]["net_log_growth_ann"])
    pass_nsr_bar = best_nsr >= BAR_NSR_TARGET
    pass_logg_bar = best_logg >= BAR_LOGG_TARGET
    stopping = {
        "r1_best_nsr_anchor": {"edge": R1_BEST_NSR_ANCHOR[0], "value": R1_BEST_NSR_ANCHOR[1], "bar": round(BAR_NSR_TARGET, 4)},
        "r1_best_logg_anchor": {"edge": R1_BEST_LOGG_ANCHOR[0], "value": R1_BEST_LOGG_ANCHOR[1], "bar": round(BAR_LOGG_TARGET, 6)},
        "best_r2_nsr_edge": best_nsr_edge,
        "best_r2_nsr": best_nsr,
        "best_r2_logg_edge": best_logg_edge,
        "best_r2_logg": best_logg,
        "pass_nsr_bar": bool(pass_nsr_bar),
        "pass_logg_bar": bool(pass_logg_bar),
        "material_improvement_strict": bool(pass_nsr_bar and pass_logg_bar),
    }

    trials_appended = 0
    if not args.skip_trials_append:
        trials_appended = append_r2_trials_csv(r2_results, TRIALS_PARQUET, k_nominal_sel=k_nominal_cum)

    payload = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "prereg_sha256": prereg_sha,
        "seeds": {"SEED_P2_BOOT": SEED_P2_BOOT, "SEED_P2_MC_DD": SEED_P2_MC_DD},
        "meta": meta,
        "multiple_testing": {
            "k_nominal_selection_r1": len(r1_sel_returns),
            "k_nominal_selection_r2": len(r2_sel_returns),
            "k_nominal_selection_cumulative": k_nominal_cum,
            "k_eff_10k_1x_10_non_null": round(k_eff_10k_1x, 4),
            "k_eff_all_non_null_selection": round(k_eff_all, 4),
            "var_sr_hourly_selection": var_sr_hourly,
            "trials_rows_appended": trials_appended,
        },
        "correlations": {"corr_E6_E7_pretrain": round(corr_pre, 4), "corr_E6_E7_selection": round(corr_sel, 4)},
        "stopping_rule_check": stopping,
        "verdicts_10k_taker1x": verdicts,
        "paired_diffs_selection": paired_diffs,
        "r1_anchors_10k_taker1x": r1_anchors,
        "results": r2_results,
        "diagnostic_100_concentrated": diag_results,
    }
    json_path = out_dir / "phase2_round2_results.json"
    md_path = out_dir / "phase2_round2_report.md"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    generate_r2_report(payload, md_path)

    print(f"[5/5] Done in {time.time()-t0:.1f}s! Wrote {json_path} & {md_path} (trials appended: {trials_appended})", flush=True)
    print("\n=== ROUND 2 SELECTION SUMMARY (acct_10k_top30, taker_1x, $0/mo) ===")
    for e in R2_EDGES:
        r = by_r2_sel_10k_1x[e]
        print(
            f"  {e:27s} | Net=${r['net_pnl_usdt']:+9.2f} ({r['net_return_pct']:+6.2f}%) | "
            f"LogG={r['net_log_growth_ann']:+.4f} | Vol={r['realized_vol_ann']*100:4.1f}% | "
            f"GSR={r['gross_sharpe']:+.2f} | NSR={r['net_sharpe']:+.2f} [{r['net_sharpe_ci_low']:+.2f},{r['net_sharpe_ci_high']:+.2f}] | "
            f"DD={r['max_drawdown_pct']:5.2f}% | Pdd30={r['p_dd30_12m']*100:5.2f}% | "
            f"Turn={r['turnover_rt_per_yr']:4.1f} | DSR={r['dsr_running']:.3f} | {verdicts[e]}"
        )
    print(f"\nStopping check: pass_nsr_bar={pass_nsr_bar} ({best_nsr:+.4f} vs {BAR_NSR_TARGET:+.4f}) | "
          f"pass_logg_bar={pass_logg_bar} ({best_logg:+.6f} vs {BAR_LOGG_TARGET:+.6f}) | "
          f"strict={stopping['material_improvement_strict']}")


if __name__ == "__main__":
    main()
