"""Phase 4 — Portfolio Construction, Feasibility Tracks, 5 Stress Tests & Pre-Phase-5 DSR Gate.

Strictly implements locked ``research/phase4/phase4_preregistration.md``
(SHA-256 verified against ``research/phase4/phase4_preregistration.sha256`` at runtime).

Locked candidates (P0-P5, zero Selection tuning, zero OI, strictly causal):
  - P0_no_trade: Zero line baseline.
  - P1_e6_base: E6 ({72,168,336,720}h, VolNorm(0.12), daily 00:00Z, lambda_cov=0.10, kappa_b=4.0).
  - P2_e6_volcal_pretrain: E6 with sigma_target* calibrated STRICTLY on Pre-training
    over {0.08, 0.10, 0.12, 0.14, 0.16, 0.18, 0.20} maximizing net log growth
    s.t. P(DD>=30%, 12m) < 0.05 AND max trade-time gross <= 1.0x, then frozen for Selection.
  - P3_e6_e9b_blend: 50/50 risk-budget blend of unbuffered E6 + E9b -> VolNorm(0.12).
  - P4_e6_e1b_blend: 50/50 risk-budget blend of unbuffered E6 (L/S) + E1b (L/F pre-scaled VolNorm(0.12)) -> VolNorm(0.12).
  - P5_e6_e9_blend: 50/50 risk-budget blend of unbuffered E6 (daily 00:00Z) + E9 (weekly Mon 00:00Z) -> VolNorm(0.12).

Account/Feasibility Tracks (5):
  1. acct_10k_top30 (primary, counted in K_nominal)
  2. acct_1k_top30 (counted in K_nominal)
  3. acct_100_alt5_nosurv (canonical zero-survivorship $100, Decimal floor, counted in K_nominal)
  4. acct_100_alt5 (legacy live-filter continuity check only, excluded from K_nominal)
  5. Smallest Viable Account Matrix per candidate (P1-P5) across Order-Fit, Rebalanceable, and <=5%/yr fixed-cost tiers.

Mandatory Selection Stress Tests (5, SEED_P4_STRESS=20260401, SEED_P4_MC_DD=20260402):
  1. Doubled costs (2x) + 3x sensitivity + exact break-even cost multiplier m*.
  2. Delayed fills (+1h latency using p_bar_5m[t+1]).
  3. Flash crash (-30% 1h shock at peak-long-exposure bar) + standalone 25% daily-loss breaker unit test.
  4. Correlation -> 1.0 (covariance stress rho=1.0 + 10,000-path synchronized tail-shock MC |z_mkt|>2.0).
  5. Exchange downtime (6h and 24h unhedged freeze at peak sigma_EW(24) AND rolling worst-case 24h window).

Research code only — no live orders, no exchange keys, no real money.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import sys
import time
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import kurtosis as scipy_kurtosis
from scipy.stats import norm
from scipy.stats import skew as scipy_skew

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import research.phase2.run_phase2_edges as m_r1
import research.phase2.run_phase2_round2 as m_r2
import research.phase2.run_phase2_round3 as m_r3
from research.phase2.run_phase2_edges import (
    BLOCK_LEN_H,
    EDGES as R1_EDGES,
    FIXED_COSTS_MONTHLY,
    HOURS_PER_MONTH,
    HOURS_PER_YEAR,
    MC_HORIZON_H,
    N_BOOT,
    N_MC_PATHS,
    PANEL_DIR,
    SIGMA_ANN_FLOOR,
    SIGMA_TARGET_ANN,
    TRIALS_HEADER,
    TRIALS_PARQUET,
    PanelData,
    _circular_block_boot_sharpe,
    _compute_cost_arrays_1x,
    _compute_cost_components,
    _compute_dsr,
    _compute_k_eff,
    _rolling_epoch_log_ret,
    fmt_pct,
    fmt_usdt,
    hash_id_to_int,
    load_panel_data,
)
from research.phase2.run_phase2_postfix_check import load_alt5_nosurv_matrix, make_nosurv_panel
from research.phase2.run_phase2_round2 import (
    COV_SHRINK_R2,
    KAPPA_B_R2,
    R2_EDGES,
    R2Features,
    _compute_e6_base_vector,
    _get_sigma_r2_ann,
    _vol_norm,
    build_r2_features,
    paired_block_boot,
)
from research.phase2.run_phase2_round3 import R3_EDGES, _compute_e9b_vector
from research.pipeline.artifacts import append_trials_rows, count_trials_rows
from research.pipeline.costs import VIP0_TAKER_FEE, compute_be_sr_log, compute_one_way_cost, summarize_net_pnl
from research.pipeline.execution import DailyLossBreaker, round_order_decimal, round_portfolio_no_leverage
from research.pipeline.splits import HOUR_MS, assert_unsealed

# Phase 4 immutable constants
PHASE4_DIR = Path(__file__).resolve().parent
PREREG_PATH = PHASE4_DIR / "phase4_preregistration.md"
PREREG_SHA_PATH = PHASE4_DIR / "phase4_preregistration.sha256"

SEED_P4_STRESS: int = 20260401
SEED_P4_MC_DD: int = 20260402
DAILY_BREAKER_FRAC: float = 0.25
EULER_GAMMA: float = 0.5772156649015329
EXPECTED_TRIALS_BEFORE: int = 2511
K_NOMINAL_ENTERING: int = 162
P2_SIGMA_GRID: tuple[float, ...] = (0.08, 0.10, 0.12, 0.14, 0.16, 0.18, 0.20)
SMALLEST_VIABLE_SWEEP: tuple[float, ...] = (100.0, 250.0, 500.0, 1000.0, 2500.0, 5000.0, 10000.0, 25000.0)

CANDIDATES: tuple[str, ...] = (
    "P0_no_trade",
    "P1_e6_base",
    "P2_e6_volcal_pretrain",
    "P3_e6_e9b_blend",
    "P4_e6_e1b_blend",
    "P5_e6_e9_blend",
)
ACTIVE_CANDIDATES: tuple[str, ...] = tuple(c for c in CANDIDATES if c != "P0_no_trade")

PRIMARY_TRACKS: tuple[dict[str, Any], ...] = (
    {"track_id": "acct_10k_top30", "equity": 10_000.0, "universe": "top30_pit"},
    {"track_id": "acct_1k_top30", "equity": 1_000.0, "universe": "top30_pit"},
    {"track_id": "acct_100_alt5_nosurv", "equity": 100.0, "universe": "alt5_pit_nosurv"},
)
LEGACY_TRACK: dict[str, Any] = {"track_id": "acct_100_alt5", "equity": 100.0, "universe": "alt5_pit"}
COST_REGIMES: tuple[str, ...] = ("taker_1x", "taker_2x", "maker_70")


# ---------------------------------------------------------------------------
# Integrity & cost helpers
# ---------------------------------------------------------------------------

def verify_prereg_lock() -> str:
    """Verify phase4_preregistration.md SHA-256 against external .sha256 file."""
    expected = PREREG_SHA_PATH.read_text(encoding="utf-8").strip().split()[0].upper()
    actual = hashlib.sha256(PREREG_PATH.read_bytes()).hexdigest().upper()
    if actual != expected:
        raise RuntimeError(f"Phase 4 prereg SHA-256 mismatch: actual={actual} expected={expected}")
    return actual


def _cost_components_mult(
    half_spread_bps: float,
    base_slip_bps: float,
    vol_1h: float,
    regime: str,
    taker_mult_override: float | None = None,
) -> tuple[float, float, float, float]:
    """One-way cost components (total, fee, spread, slip) with optional exact multiplier override."""
    if taker_mult_override is not None:
        v = float(vol_1h) if (math.isfinite(vol_1h) and vol_1h >= 0.0) else 0.0
        c1 = compute_one_way_cost(
            half_spread_bps=half_spread_bps,
            base_slip_bps=base_slip_bps,
            regime_mult=1.0,
            vol_1h=v,
            k_vol=m_r1.K_VOL_SLIP,
            taker_fee=VIP0_TAKER_FEE,
        )
        m = float(taker_mult_override)
        return (
            m * c1,
            m * VIP0_TAKER_FEE,
            m * half_spread_bps * 1e-4,
            m * (base_slip_bps * 1e-4 + m_r1.K_VOL_SLIP * v),
        )
    if regime == "taker_3x":
        return _cost_components_mult(half_spread_bps, base_slip_bps, vol_1h, regime, taker_mult_override=3.0)
    return _compute_cost_components(half_spread_bps, base_slip_bps, vol_1h, regime)


def _buffer_delta(
    panel: PanelData,
    t: int,
    e_idxs: np.ndarray,
    w_tgt: np.ndarray,
    sigma_target: float,
    kappa_b: float = KAPPA_B_R2,
) -> np.ndarray:
    """Scale-invariant no-trade buffer (1204.6488) at given sigma_target and kappa_b."""
    g_t = float(np.sum(np.abs(w_tgt)))
    n_act = max(len(e_idxs), 1)
    c_rt = 2.0 * _compute_cost_arrays_1x(panel, t, e_idxs)
    frac = np.clip(kappa_b * np.power(c_rt, 1.0 / 3.0) * (sigma_target ** (2.0 / 3.0)), 0.10, 0.40)
    return (max(g_t, 0.05) / float(n_act)) * frac


def _cov_to_rho1(cov_ann: np.ndarray) -> np.ndarray:
    """Transform covariance matrix to rho = 1.0 off-diagonal correlation preserving marginal vols."""
    diag = np.maximum(np.diag(cov_ann), 1e-12)
    sd = np.sqrt(diag)
    cov_r1 = np.outer(sd, sd)
    cov_r1 = 0.5 * (cov_r1 + cov_r1.T)
    min_eig = float(np.linalg.eigvalsh(cov_r1)[0])
    if min_eig < 1e-12:
        cov_r1 = cov_r1 + (1e-12 - min_eig) * np.eye(cov_r1.shape[0], dtype=np.float64)
    return cov_r1


def _get_cov(
    panel: PanelData,
    t: int,
    idxs: np.ndarray,
    cov_cache: dict[tuple[int, tuple[int, ...]], np.ndarray],
    rho_one: bool = False,
) -> np.ndarray:
    cov_base = _get_sigma_r2_ann(panel, t, idxs, cov_cache)
    return _cov_to_rho1(cov_base) if rho_one else cov_base


# ---------------------------------------------------------------------------
# Unbuffered sleeve signal vectors (strictly causal)
# ---------------------------------------------------------------------------

def _compute_e6_sleeve(
    panel: PanelData,
    r2: R2Features,
    t: int,
    u_idxs: np.ndarray,
    can_hold_all: np.ndarray,
    cov_cache: dict[tuple[int, tuple[int, ...]], np.ndarray],
    sigma_target: float = SIGMA_TARGET_ANN,
    rho_one: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Unbuffered E6 ({72,168,336,720}h) scaled by VolNorm(sigma_target)."""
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
    cov_mat = _get_cov(panel, t, e_idxs, cov_cache, rho_one=rho_one)
    w_raw = s / sig_ann
    w_tgt = _vol_norm(w_raw, cov_mat, sigma_target)
    return e_idxs, w_tgt


def _compute_e9b_sleeve(
    panel: PanelData,
    r2: R2Features,
    r_1440h: np.ndarray,
    valid_1440h: np.ndarray,
    t: int,
    u_idxs: np.ndarray,
    can_hold_all: np.ndarray,
    cov_cache: dict[tuple[int, tuple[int, ...]], np.ndarray],
    sigma_target: float = SIGMA_TARGET_ANN,
    rho_one: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Unbuffered E9b ({168,336,720,1440}h, requiring {168,336,720}) scaled by VolNorm(sigma_target)."""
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
        return np.array([], dtype=np.int64), np.array([], dtype=np.float64)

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
    cov_mat = _get_cov(panel, t, e_idxs, cov_cache, rho_one=rho_one)
    w_raw = s / sig_ann
    w_tgt = _vol_norm(w_raw, cov_mat, sigma_target)
    return e_idxs, w_tgt


def _compute_e1b_sleeve(
    panel: PanelData,
    t: int,
    u_idxs: np.ndarray,
    can_hold_all: np.ndarray,
    cov_cache: dict[tuple[int, tuple[int, ...]], np.ndarray],
    sigma_target: float = SIGMA_TARGET_ANN,
    rho_one: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Unbuffered E1b L/F ({24,72,168,336}h, a=max(0,s)) pre-scaled by VolNorm(sigma_target)."""
    elig_local = (
        panel.tradable[t, u_idxs]
        & (~panel.is_frozen[t, u_idxs])
        & np.isfinite(panel.sigma_ann[t, u_idxs])
        & np.isfinite(panel.sigma_720[t, u_idxs])
        & (panel.sigma_720[t, u_idxs] > 0.0)
        & panel.valid_24h[t, u_idxs]
        & panel.valid_72h[t, u_idxs]
        & panel.valid_168h[t, u_idxs]
        & panel.valid_336h[t, u_idxs]
        & can_hold_all[t, u_idxs]
    )
    e_idxs = u_idxs[elig_local]
    n_act = len(e_idxs)
    if n_act == 0:
        return np.array([], dtype=np.int64), np.array([], dtype=np.float64)

    sig720 = panel.sigma_720[t, e_idxs]
    sig_ann = panel.sigma_ann[t, e_idxs]
    s = 0.25 * (
        np.tanh(panel.r_24h[t, e_idxs] / (sig720 * math.sqrt(24.0)))
        + np.tanh(panel.r_72h[t, e_idxs] / (sig720 * math.sqrt(72.0)))
        + np.tanh(panel.r_168h[t, e_idxs] / (sig720 * math.sqrt(168.0)))
        + np.tanh(panel.r_336h[t, e_idxs] / (sig720 * math.sqrt(336.0)))
    )
    a = np.maximum(0.0, s)
    if float(np.sum(np.abs(a))) <= 1e-12:
        return e_idxs, np.zeros(n_act, dtype=np.float64)
    w_raw = (sigma_target / sig_ann) * (a / float(n_act))
    cov_mat = _get_cov(panel, t, e_idxs, cov_cache, rho_one=rho_one)
    w_tgt = _vol_norm(w_raw, cov_mat, sigma_target)
    return e_idxs, w_tgt


# ---------------------------------------------------------------------------
# Fast vectorized MC drawdown with detailed diagnostics
# ---------------------------------------------------------------------------

def mc_dd_diagnostics(
    r: np.ndarray,
    block_len: int = BLOCK_LEN_H,
    horizon_h: int = MC_HORIZON_H,
    n_paths: int = N_MC_PATHS,
    breaker_frac: float = DAILY_BREAKER_FRAC,
    seed: int = SEED_P4_MC_DD,
) -> dict[str, float]:
    """10,000-path 168h circular block-bootstrap MC DD probability w/ 25% daily breaker."""
    t_len = len(r)
    if t_len == 0 or np.all(r == 0.0):
        return {
            "p_dd30_12m": 0.0,
            "median_max_dd_pct": 0.0,
            "p95_max_dd_pct": 0.0,
            "p99_max_dd_pct": 0.0,
            "breaker_trip_path_rate": 0.0,
        }
    assert horizon_h % 24 == 0
    n_days = horizon_h // 24
    n_blocks = int(math.ceil(horizon_h / block_len))
    r_circ = np.concatenate([r, r[: block_len - 1]])
    offsets = np.arange(block_len, dtype=np.int64)[None, :]
    rng = np.random.default_rng(np.random.SeedSequence(seed))

    max_dds = np.empty(n_paths, dtype=np.float64)
    breaker_paths = 0
    chunk = 500
    n_done = 0
    thresh_mult = 1.0 - breaker_frac
    while n_done < n_paths:
        m = min(chunk, n_paths - n_done)
        starts = rng.integers(0, t_len, size=(m, n_blocks))
        idx = (starts[:, :, None] + offsets[None, :, :]).reshape(m, -1)[:, :horizon_h]
        paths_r = r_circ[idx].reshape(m, n_days, 24)
        step_mult = np.maximum(1.0 + paths_r, 0.0)
        day_cum = np.cumprod(step_mult, axis=2)
        tripped_days = np.any(day_cum <= thresh_mult, axis=2)
        if np.any(tripped_days):
            breaker_paths += int(np.sum(np.any(tripped_days, axis=1)))
            p_ids, d_ids = np.nonzero(tripped_days)
            for p_i, d_i in zip(p_ids, d_ids):
                dc = day_cum[p_i, d_i]
                first_h = int(np.argmax(dc <= thresh_mult))
                if first_h < 23:
                    day_cum[p_i, d_i, first_h + 1 :] = dc[first_h]

        day_end = day_cum[:, :, -1]
        prev_eq = np.ones((m, n_days), dtype=np.float64)
        if n_days > 1:
            prev_eq[:, 1:] = np.cumprod(day_end[:, :-1], axis=1)
        eq = (prev_eq[:, :, None] * day_cum).reshape(m, horizon_h)
        peak = np.maximum.accumulate(eq, axis=1)
        max_dd = np.max(np.where(peak > 0.0, (peak - eq) / peak, 1.0), axis=1)
        max_dds[n_done : n_done + m] = max_dd
        n_done += m

    return {
        "p_dd30_12m": float(np.mean(max_dds >= 0.30)),
        "median_max_dd_pct": float(np.median(max_dds) * 100.0),
        "p95_max_dd_pct": float(np.percentile(max_dds, 95) * 100.0),
        "p99_max_dd_pct": float(np.percentile(max_dds, 99) * 100.0),
        "breaker_trip_path_rate": float(breaker_paths / n_paths),
    }


def _psr_k1(r: np.ndarray) -> float:
    """Probabilistic Sharpe Ratio vs benchmark 0 (K=1)."""
    return _compute_dsr(r, k_trials=1, var_sr_hourly=1.0)["dsr"]


def paired_block_boot_p4(
    r_a: np.ndarray,
    r_b: np.ndarray,
    block_len: int = BLOCK_LEN_H,
    n_boot: int = N_BOOT,
    seed: int = SEED_P4_STRESS,
) -> dict[str, float]:
    """Paired 168h circular block bootstrap using SEED_P4_STRESS for ΔLogG_ann and ΔNSR."""
    t_len = len(r_a)
    lg_a = np.log(np.maximum(1.0 + r_a, 1e-12))
    lg_b = np.log(np.maximum(1.0 + r_b, 1e-12))
    d_lg = lg_a - lg_b
    sqrt_ann = math.sqrt(HOURS_PER_YEAR)
    rng = np.random.default_rng(np.random.SeedSequence(seed))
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
        "delta_logg_ci_low": float(np.percentile(b_dlg, 2.5)),
        "delta_logg_ci_high": float(np.percentile(b_dlg, 97.5)),
        "p_delta_logg_gt0": float(np.mean(b_dlg > 0.0)),
        "delta_nsr_ci_low": float(np.percentile(b_dsr, 2.5)),
        "delta_nsr_ci_high": float(np.percentile(b_dsr, 97.5)),
        "p_delta_nsr_gt0": float(np.mean(b_dsr > 0.0)),
    }


# ---------------------------------------------------------------------------
# Unified Phase 4 causal portfolio simulator (supports ALL stress modes!)
# ---------------------------------------------------------------------------

def simulate_portfolio(
    panel: PanelData,
    r2: R2Features,
    r_1440h: np.ndarray,
    valid_1440h: np.ndarray,
    candidate_id: str,
    track: dict[str, Any],
    cost_regime: str,
    slice_name: str,
    cov_cache: dict[tuple[int, tuple[int, ...]], np.ndarray],
    *,
    sigma_target: float = SIGMA_TARGET_ANN,
    taker_mult_override: float | None = None,
    delay_1h: bool = False,
    rho_one: bool = False,
    crash_bar_global_t: int | None = None,
    crash_mult: float = 0.70,
    downtime_window: tuple[int, int] | None = None,  # [start_t, end_t_excl)
    passive_trim_cap: float | None = None,
    e9_weekday: int = 0,  # 0=Mon locked
    record_diagnostics: bool = False,
    skip_mc_boot: bool = False,
    mc_seed: int = SEED_P4_MC_DD,
    boot_seed: int = SEED_P4_STRESS,
) -> tuple[dict[str, Any], np.ndarray, dict[str, Any]]:
    """Run strictly causal hour-by-hour portfolio simulation for P0-P5."""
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

    # Zero-trade short-circuit for P0
    if candidate_id == "P0_no_trade":
        rr = np.zeros(t_steps, dtype=np.float64)
        months_len = t_steps / HOURS_PER_MONTH
        fixed_sc = {
            f"${int(mc)}/mo": summarize_net_pnl(
                equity_start=equity_start,
                gross_pnl_usdt=0.0,
                fees_usdt=0.0,
                spread_usdt=0.0,
                slippage_usdt=0.0,
                rounding_drag_usdt=0.0,
                funding_usdt=0.0,
                fixed_cost_usdt=mc * months_len,
            )
            for mc in FIXED_COSTS_MONTHLY
        }
        res = {
            "candidate_id": candidate_id,
            "track_id": track["track_id"],
            "universe": univ_name,
            "account_size_usdt": equity_start,
            "cost_regime": cost_regime,
            "slice": slice_name,
            "sigma_target": 0.0,
            "t_valid_hours": t_steps,
            "years": years,
            "n_indep_168h_blocks": float(t_steps / 168.0),
            "equity_start_usdt": equity_start,
            "equity_end_usdt": equity_start,
            "net_pnl_usdt": 0.0,
            "net_return_pct": 0.0,
            "net_log_growth_ann": 0.0,
            "gross_sharpe": 0.0,
            "net_sharpe": 0.0,
            "gross_minus_net_sr_gap": 0.0,
            "net_sharpe_ci_low": 0.0,
            "net_sharpe_ci_high": 0.0,
            "net_sharpe_l95_1s": 0.0,
            "realized_vol_ann": 0.0,
            "avg_gross_exposure": 0.0,
            "max_gross_exposure_trade_time": 0.0,
            "max_gross_exposure_hourly": 0.0,
            "pct_time_active": 0.0,
            "max_drawdown_pct": 0.0,
            "p_dd30_12m": 0.0,
            "mc_median_dd_pct": 0.0,
            "mc_p95_dd_pct": 0.0,
            "mc_breaker_trip_rate": 0.0,
            "turnover_rt_per_yr": 0.0,
            "avg_cost_bps_rt": 0.0,
            "be_sr_log": 0.0,
            "gross_price_pnl_ideal_usdt": 0.0,
            "price_pnl_actual_usdt": 0.0,
            "fees_usdt": 0.0,
            "spread_usdt": 0.0,
            "slippage_usdt": 0.0,
            "funding_income_usdt": 0.0,
            "rounding_drag_usdt": 0.0,
            "conservation_err_usdt": 0.0,
            "n_trades": 0,
            "n_forced_close": 0,
            "n_breaker_trips": 0,
            "n_rejected_min_notional": 0,
            "n_passive_trims": 0,
            "fill_fallback_ohlc4_count": 0,
            "fill_fallback_5m_vol0_count": 0,
            "fill_fallback_pct": 0.0,
            "fixed_cost_scenarios": fixed_sc,
            "ruin": False,
        }
        return res, rr, {}

    # Compute UTC weekday mask once for e9_weekday (0=Mon..6=Sun)
    utc_dow = ((panel.ts_ms // 86_400_000) + 3) % 7  # 1970-01-01 was Thu (3)
    is_e9_day_00 = panel.is_day_00 & (utc_dow == e9_weekday)

    # State variables
    qty_exec = np.zeros(n_sym, dtype=np.float64)
    w_ideal_exec = np.zeros(n_sym, dtype=np.float64)
    last_fill_px = np.zeros(n_sym, dtype=np.float64)
    last_hs_bps = np.zeros(n_sym, dtype=np.float64)
    last_bs_bps = np.zeros(n_sym, dtype=np.float64)
    last_sig720 = np.zeros(n_sym, dtype=np.float64)
    e9_held_w = np.zeros(n_sym, dtype=np.float64)  # unbuffered E9 sleeve held Tue-Sun

    # Optional +1h delayed order queue (decision at t close -> execute at t+1 p_fill)
    pending_order: tuple[set[int], np.ndarray, np.ndarray, set[int]] | None = None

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
    n_passive_trims = 0
    max_gross_trade = 0.0
    max_gross_hourly = 0.0
    gross_series = np.zeros(t_steps, dtype=np.float64)

    # Diagnostic tracking (optional, zero overhead when False)
    diag_n_days = 0
    diag_e1b_flat_days = 0
    diag_sleeve_corrs: list[float] = []
    diag_w_e6_prev = np.zeros(n_sym, dtype=np.float64)
    diag_w_s2_prev = np.zeros(n_sym, dtype=np.float64)
    diag_r_e6_sleeve = np.zeros(t_steps, dtype=np.float64)
    diag_r_s2_sleeve = np.zeros(t_steps, dtype=np.float64)
    diag_abs_dw_list: list[float] = []
    diag_n_act_list: list[int] = []
    diag_gross_long_pre = np.zeros(t_steps, dtype=np.float64)
    diag_gross_net_pre = np.zeros(t_steps, dtype=np.float64)
    diag_w_pre_list: list[tuple[np.ndarray, np.ndarray]] | None = [] if record_diagnostics else None
    diag_bar_non_price = np.zeros(t_steps, dtype=np.float64) if record_diagnostics else None
    shock_bar_info: dict[str, Any] = {}
    crash_active = False

    def _px_at(ti: int, gi: int) -> float:
        p = float(panel.p_fill[ti, gi])
        if not (math.isfinite(p) and p > 0.0):
            return p
        return p * crash_mult if (crash_active and crash_bar_global_t is not None and ti >= crash_bar_global_t) else p

    for step_i in range(t_steps):
        t = s_idx + step_i
        ts_now = int(panel.ts_ms[t])
        eq_before = equity
        if eq_before <= 0.0:
            eq_curve[step_i + 1] = 0.0
            continue

        in_downtime = (downtime_window is not None) and (downtime_window[0] <= t < downtime_window[1])

        # Record causal pre-bar exposure state right before realizing t-1 -> t return
        if step_i > 0:
            held_pre = np.flatnonzero(qty_exec != 0.0)
            if len(held_pre) > 0:
                p_prev_arr = np.array([_px_at(t - 1, int(g)) for g in held_pre], dtype=np.float64)
                w_pre_arr = (qty_exec[held_pre] * p_prev_arr) / eq_before
                if record_diagnostics:
                    diag_gross_long_pre[step_i] = float(np.sum(np.maximum(w_pre_arr, 0.0)))
                    diag_gross_net_pre[step_i] = float(np.sum(w_pre_arr))
                    assert diag_w_pre_list is not None
                    diag_w_pre_list.append((held_pre.copy(), w_pre_arr.copy()))
            elif record_diagnostics:
                assert diag_w_pre_list is not None
                diag_w_pre_list.append((np.array([], dtype=np.int64), np.array([], dtype=np.float64)))
        elif record_diagnostics:
            assert diag_w_pre_list is not None
            diag_w_pre_list.append((np.array([], dtype=np.int64), np.array([], dtype=np.float64)))

        # Activate permanent level-shift crash at bar t* right before realizing t*-1 -> t* return!
        if (crash_bar_global_t is not None) and (t == crash_bar_global_t):
            crash_active = True

        # STEP A (RT-P2-02 strict causality): realize t-1 -> t holding PnL, funding & unexpected halt liq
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
                    p1 = panel.p_fill[t, hv] * (crash_mult if crash_active else 1.0)
                    bar_price_pnl_actual = float(np.sum(qty_exec[hv] * (p1 - p0)))
                    f_set = panel.funding_settles[t, hv]
                    if np.any(f_set):
                        hf = hv[f_set]
                        f_rate = np.where(np.isfinite(panel.funding_event_rate[t, hf]), panel.funding_event_rate[t, hf], 0.0)
                        mk = panel.mark_close[t, hf]
                        mk = np.where(np.isfinite(mk) & (mk > 0.0), mk, panel.p_fill[t, hf])
                        mk = mk * (crash_mult if crash_active else 1.0)
                        bar_funding_drag = float(np.sum(qty_exec[hf] * mk * f_rate))

                    if record_diagnostics and candidate_id in ("P3_e6_e9b_blend", "P4_e6_e1b_blend", "P5_e6_e9_blend"):
                        # Realized unbuffered sleeve return proxy for correlation check
                        ok_sl = np.isfinite(panel.p_fill[t - 1, hv]) & (panel.p_fill[t - 1, hv] > 0.0) & np.isfinite(panel.p_fill[t, hv])
                        if np.any(ok_sl):
                            hvs = hv[ok_sl]
                            r_hvs = (panel.p_fill[t, hvs] - panel.p_fill[t - 1, hvs]) / panel.p_fill[t - 1, hvs]
                            diag_r_e6_sleeve[step_i] = float(np.sum(diag_w_e6_prev[hvs] * r_hvs))
                            diag_r_s2_sleeve[step_i] = float(np.sum(diag_w_s2_prev[hvs] * r_hvs))

                # Unexpected halt/freeze/epoch-exit liquidation (skip execution during exchange downtime)
                hbad = held_in[~valid_in]
                if (not in_downtime) and (len(hbad) > 0):
                    for g_np in hbad:
                        g = int(g_np)
                        px_liq = float(last_fill_px[g])
                        trd_not = abs(qty_exec[g]) * px_liq
                        _, f_f, s_f, sl_f = _cost_components_mult(
                            float(last_hs_bps[g]),
                            float(last_bs_bps[g]),
                            float(last_sig720[g]),
                            cost_regime,
                            taker_mult_override,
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
                    p0i = panel.p_fill[t - 1, hi] * (crash_mult if (crash_active and crash_bar_global_t is not None and (t - 1) >= crash_bar_global_t) else 1.0)
                    p1i = panel.p_fill[t, hi] * (crash_mult if crash_active else 1.0)
                    ok_p = np.isfinite(p0i) & np.isfinite(p1i) & (p0i > 0.0) & (p1i > 0.0)
                    if np.any(ok_p):
                        ret_id = (p1i[ok_p] - p0i[ok_p]) / p0i[ok_p]
                        bar_price_pnl_ideal = float(eq_before * np.sum(w_ideal_exec[hi[ok_p]] * ret_id))
                if not in_downtime:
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

        # External 25% UTC daily-loss breaker (runs outside any signal model; frozen during exchange downtime)
        if not in_downtime:
            halted_now = breaker.update(ts_now, equity)
        else:
            halted_now = False

        if (crash_bar_global_t is not None) and (t == crash_bar_global_t):
            shock_bar_info = {
                "shock_bar_ts_ms": ts_now,
                "shock_bar_utc": datetime.fromtimestamp(ts_now / 1000.0, tz=timezone.utc).isoformat(),
                "eq_before_usdt": eq_before,
                "eq_after_shock_usdt": equity,
                "single_bar_pnl_usdt": bar_price_pnl_actual - bar_funding_drag,
                "single_bar_ret_pct": ((bar_price_pnl_actual - bar_funding_drag) / eq_before) * 100.0 if eq_before > 0.0 else 0.0,
                "breaker_fired": bool(halted_now),
            }

        u_mask = univ_mask_all[t] & panel.present[t] & np.isfinite(panel.p_fill[t]) & (panel.p_fill[t] > 0.0)
        u_idxs = np.flatnonzero(u_mask)
        held_idxs = np.flatnonzero(qty_exec != 0.0)

        p_t_eff = panel.p_fill[t] * (crash_mult if crash_active else 1.0)
        cur_w_full = np.where(np.isfinite(p_t_eff) & (p_t_eff > 0.0), (qty_exec * p_t_eff) / equity, 0.0)

        new_qty = qty_exec.copy()
        new_ideal_w = w_ideal_exec.copy()
        do_trade_idxs: set[int] = set()
        target_w_full = np.zeros(n_sym, dtype=np.float64)
        forced_close_set: set[int] = set()
        all_force_close = False

        # If in exchange downtime, freeze ALL trading, exits, stops, and breaker liquidations!
        if in_downtime:
            bar_cost_fee = 0.0
            bar_cost_spr = 0.0
            bar_cost_slp = 0.0
        else:
            # First check forced closes (delisting / epoch / halt / universe exit)
            for idx in held_idxs:
                if not can_hold_all[t, idx]:
                    forced_close_set.add(int(idx))
                    do_trade_idxs.add(int(idx))

            # Update weekly E9 sleeve safely (Mon 00:00Z, forced exits hourly)
            if candidate_id == "P5_e6_e9_blend":
                if is_e9_day_00[t]:
                    e9_held_w.fill(0.0)
                    e9_i, e9_w = _compute_e6_sleeve(
                        panel, r2, t, u_idxs, can_hold_all, cov_cache, sigma_target=SIGMA_TARGET_ANN, rho_one=rho_one
                    )
                    if len(e9_i) > 0:
                        e9_held_w[e9_i] = e9_w
                else:
                    # Drop any sleeve coin no longer in universe / tradable / holdable
                    bad_e9 = np.flatnonzero(e9_held_w != 0.0)
                    if len(bad_e9) > 0:
                        u_set_b = set(int(x) for x in u_idxs)
                        for g_np in bad_e9:
                            g = int(g_np)
                            if (g not in u_set_b) or (not can_hold_all[t, g]):
                                e9_held_w[g] = 0.0

            if halted_now:
                pending_order = None
                if len(held_idxs) > 0:
                    all_force_close = True
                    for idx in held_idxs:
                        do_trade_idxs.add(int(idx))
                        target_w_full[idx] = 0.0
                        new_ideal_w[idx] = 0.0
            else:
                # If delay_1h, consume pending order decided at bar t-1 close using current bar t p_fill!
                if delay_1h and (pending_order is not None):
                    p_do, p_tgt, p_ideal, p_forced = pending_order
                    pending_order = None
                    for g in p_do:
                        if g not in forced_close_set and math.isfinite(p_t_eff[g]) and p_t_eff[g] > 0.0 and can_hold_all[t, g]:
                            do_trade_idxs.add(g)
                            target_w_full[g] = p_tgt[g]
                            new_ideal_w[g] = p_ideal[g]
                        elif g in held_idxs:
                            forced_close_set.add(g)
                            do_trade_idxs.add(g)
                            target_w_full[g] = 0.0
                            new_ideal_w[g] = 0.0
                    for g in p_forced:
                        if g in held_idxs:
                            forced_close_set.add(g)
                            do_trade_idxs.add(g)

                # Daily 00:00Z decision
                if panel.is_day_00[t]:
                    sig_t = sigma_target if candidate_id == "P2_e6_volcal_pretrain" else SIGMA_TARGET_ANN
                    dec_do: set[int] = set()
                    dec_tgt = np.zeros(n_sym, dtype=np.float64)
                    dec_ideal = new_ideal_w.copy()

                    w_e6_full = np.zeros(n_sym, dtype=np.float64)
                    w_s2_full = np.zeros(n_sym, dtype=np.float64)

                    if candidate_id in ("P1_e6_base", "P2_e6_volcal_pretrain"):
                        e_idxs, w_tgt = _compute_e6_sleeve(
                            panel, r2, t, u_idxs, can_hold_all, cov_cache, sigma_target=sig_t, rho_one=rho_one
                        )
                    elif candidate_id == "P3_e6_e9b_blend":
                        e6_i, e6_w = _compute_e6_sleeve(
                            panel, r2, t, u_idxs, can_hold_all, cov_cache, sigma_target=SIGMA_TARGET_ANN, rho_one=rho_one
                        )
                        s2_i, s2_w = _compute_e9b_sleeve(
                            panel, r2, r_1440h, valid_1440h, t, u_idxs, can_hold_all, cov_cache, sigma_target=SIGMA_TARGET_ANN, rho_one=rho_one
                        )
                        if len(e6_i) > 0:
                            w_e6_full[e6_i] = e6_w
                        if len(s2_i) > 0:
                            w_s2_full[s2_i] = s2_w
                        e_idxs = np.array(sorted(set(int(x) for x in e6_i) | set(int(x) for x in s2_i)), dtype=np.int64)
                        if len(e_idxs) > 0:
                            w_blend = 0.50 * w_e6_full[e_idxs] + 0.50 * w_s2_full[e_idxs]
                            cov_u = _get_cov(panel, t, e_idxs, cov_cache, rho_one=rho_one)
                            w_tgt = _vol_norm(w_blend, cov_u, SIGMA_TARGET_ANN)
                        else:
                            w_tgt = np.array([], dtype=np.float64)
                    elif candidate_id == "P4_e6_e1b_blend":
                        e6_i, e6_w = _compute_e6_sleeve(
                            panel, r2, t, u_idxs, can_hold_all, cov_cache, sigma_target=SIGMA_TARGET_ANN, rho_one=rho_one
                        )
                        s2_i, s2_w = _compute_e1b_sleeve(
                            panel, t, u_idxs, can_hold_all, cov_cache, sigma_target=SIGMA_TARGET_ANN, rho_one=rho_one
                        )
                        if len(e6_i) > 0:
                            w_e6_full[e6_i] = e6_w
                        if len(s2_i) > 0:
                            w_s2_full[s2_i] = s2_w
                        if record_diagnostics:
                            diag_n_days += 1
                            if float(np.sum(np.abs(w_s2_full))) <= 1e-12:
                                diag_e1b_flat_days += 1
                        e_idxs = np.array(sorted(set(int(x) for x in e6_i) | set(int(x) for x in s2_i)), dtype=np.int64)
                        if len(e_idxs) > 0:
                            w_blend = 0.50 * w_e6_full[e_idxs] + 0.50 * w_s2_full[e_idxs]
                            cov_u = _get_cov(panel, t, e_idxs, cov_cache, rho_one=rho_one)
                            w_tgt = _vol_norm(w_blend, cov_u, SIGMA_TARGET_ANN)
                        else:
                            w_tgt = np.array([], dtype=np.float64)
                    elif candidate_id == "P5_e6_e9_blend":
                        e6_i, e6_w = _compute_e6_sleeve(
                            panel, r2, t, u_idxs, can_hold_all, cov_cache, sigma_target=SIGMA_TARGET_ANN, rho_one=rho_one
                        )
                        if len(e6_i) > 0:
                            w_e6_full[e6_i] = e6_w
                        w_s2_full = e9_held_w.copy()
                        s2_i = np.flatnonzero(w_s2_full != 0.0)
                        e_idxs = np.array(sorted(set(int(x) for x in e6_i) | set(int(x) for x in s2_i)), dtype=np.int64)
                        if len(e_idxs) > 0:
                            w_blend = 0.50 * w_e6_full[e_idxs] + 0.50 * w_s2_full[e_idxs]
                            cov_u = _get_cov(panel, t, e_idxs, cov_cache, rho_one=rho_one)
                            w_tgt = _vol_norm(w_blend, cov_u, SIGMA_TARGET_ANN)
                        else:
                            w_tgt = np.array([], dtype=np.float64)
                    else:
                        raise ValueError(f"Unknown candidate_id: {candidate_id!r}")

                    if record_diagnostics and candidate_id in ("P3_e6_e9b_blend", "P4_e6_e1b_blend", "P5_e6_e9_blend"):
                        diag_w_e6_prev = w_e6_full.copy()
                        diag_w_s2_prev = w_s2_full.copy()
                        if len(e_idxs) > 1:
                            a1 = w_e6_full[e_idxs]
                            a2 = w_s2_full[e_idxs]
                            if float(np.std(a1)) > 1e-12 and float(np.std(a2)) > 1e-12:
                                diag_sleeve_corrs.append(float(np.corrcoef(a1, a2)[0, 1]))

                    if len(e_idxs) > 0:
                        if record_diagnostics:
                            diag_n_act_list.append(int(len(e_idxs)))
                        delta = _buffer_delta(panel, t, e_idxs, w_tgt, sigma_target=sig_t, kappa_b=KAPPA_B_R2)
                        w_prev = cur_w_full[e_idxs]
                        exec_mask = (np.abs(w_tgt - w_prev) > delta) | (w_tgt == 0.0) | ((w_tgt * w_prev < 0.0) & (np.abs(w_tgt) > delta))
                        for loc_i, g_i in enumerate(e_idxs):
                            dec_tgt[g_i] = w_tgt[loc_i]
                            if exec_mask[loc_i]:
                                dec_do.add(int(g_i))
                                dec_ideal[g_i] = w_tgt[loc_i]

                    e_set = set(int(x) for x in e_idxs)
                    for idx in held_idxs:
                        if int(idx) not in e_set:
                            dec_tgt[idx] = 0.0
                            dec_do.add(int(idx))
                            dec_ideal[idx] = 0.0

                    if delay_1h:
                        # Queue order for execution at bar t+1 p_fill (strictly no look-ahead)
                        if dec_do:
                            pending_order = (dec_do, dec_tgt, dec_ideal, set())
                    else:
                        do_trade_idxs |= dec_do
                        for g in dec_do:
                            target_w_full[g] = dec_tgt[g]
                            new_ideal_w[g] = dec_ideal[g]

                # Informational passive MTM drift trim check (RT-P2-05)
                if (passive_trim_cap is not None) and (not do_trade_idxs) and (not halted_now) and len(held_idxs) > 0:
                    cur_gross_now = float(np.sum(np.abs(cur_w_full[held_idxs])))
                    if cur_gross_now > passive_trim_cap:
                        scale_trim = 1.0 / cur_gross_now
                        for idx in held_idxs:
                            do_trade_idxs.add(int(idx))
                            target_w_full[idx] = cur_w_full[idx] * scale_trim
                            new_ideal_w[idx] = w_ideal_exec[idx] * scale_trim
                        n_passive_trims += 1

            bar_cost_fee = 0.0
            bar_cost_spr = 0.0
            bar_cost_slp = 0.0

            if do_trade_idxs:
                if all_force_close:
                    for g in do_trade_idxs:
                        if qty_exec[g] != 0.0:
                            px = float(p_t_eff[g]) if (math.isfinite(p_t_eff[g]) and p_t_eff[g] > 0.0) else float(panel.ohlc4[t, g]) * (crash_mult if crash_active else 1.0)
                            if not (math.isfinite(px) and px > 0.0):
                                px = float(panel.close[t, g]) * (crash_mult if crash_active else 1.0)
                            trd_not = abs(qty_exec[g]) * px
                            _, f_f, s_f, sl_f = _cost_components_mult(
                                float(panel.tier_half_spread_bps[t, g]),
                                float(panel.tier_base_slip_bps[t, g]),
                                float(panel.sigma_720[t, g]),
                                cost_regime,
                                taker_mult_override,
                            )
                            bar_cost_fee += trd_not * f_f
                            bar_cost_spr += trd_not * s_f
                            bar_cost_slp += trd_not * sl_f
                            tot_traded_notional += trd_not
                            dw_val = trd_not / equity if equity > 0.0 else 0.0
                            tot_abs_dw += dw_val
                            if record_diagnostics and dw_val > 1e-12:
                                diag_abs_dw_list.append(dw_val)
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
                            abs(new_qty[g]) * float(p_t_eff[g])
                            for g in kept_idxs
                            if math.isfinite(p_t_eff[g]) and p_t_eff[g] > 0.0
                        )
                        avail_eq = max(equity - kept_gross, 0.0)
                        if avail_eq <= 0.0:
                            for g in round_cands:
                                new_qty[g] = 0.0
                                n_rejected_orders += 1
                            max_gross_trade = max(max_gross_trade, kept_gross / equity)
                        else:
                            n_rc = len(round_cands)
                            rc_p = [float(p_t_eff[g]) for g in round_cands]
                            rc_sp = [panel.specs[g] for g in round_cands]
                            rc_a = np.array([(target_w_full[g] * equity / avail_eq) * float(n_rc) for g in round_cands], dtype=np.float64)
                            q_res = round_portfolio_no_leverage(rc_a, avail_eq, rc_p, rc_sp)
                            total_gross_ratio = (kept_gross + q_res["gross_notional_usdt"]) / equity
                            assert total_gross_ratio <= 1.0 + 1e-12, f"Leverage cap violated: {total_gross_ratio}"
                            max_gross_trade = max(max_gross_trade, float(total_gross_ratio))
                            for k, g in enumerate(round_cands):
                                new_qty[g] = float(q_res["qtys"][k])
                                if q_res["orders"][k]["rejected"]:
                                    n_rejected_orders += 1

                    changed_idxs = np.flatnonzero(np.abs(new_qty - qty_exec) > 1e-12)
                    for g_np in changed_idxs:
                        g = int(g_np)
                        dq = abs(new_qty[g] - qty_exec[g])
                        px = float(p_t_eff[g])
                        if not (math.isfinite(px) and px > 0.0):
                            px = float(panel.ohlc4[t, g]) * (crash_mult if crash_active else 1.0)
                        if not (math.isfinite(px) and px > 0.0):
                            px = float(panel.close[t, g]) * (crash_mult if crash_active else 1.0)
                        trd_not = dq * px
                        _, f_f, s_f, sl_f = _cost_components_mult(
                            float(panel.tier_half_spread_bps[t, g]),
                            float(panel.tier_base_slip_bps[t, g]),
                            float(panel.sigma_720[t, g]),
                            cost_regime,
                            taker_mult_override,
                        )
                        bar_cost_fee += trd_not * f_f
                        bar_cost_spr += trd_not * s_f
                        bar_cost_slp += trd_not * sl_f
                        tot_traded_notional += trd_not
                        dw_val = trd_not / equity if equity > 0.0 else 0.0
                        tot_abs_dw += dw_val
                        if record_diagnostics and dw_val > 1e-12:
                            diag_abs_dw_list.append(dw_val)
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
            p0 = p_t_eff[held_now]
            fin_h = np.isfinite(p0) & (p0 > 0.0)
            last_fill_px[held_now[fin_h]] = p0[fin_h]
            last_hs_bps[held_now] = panel.tier_half_spread_bps[t, held_now]
            last_bs_bps[held_now] = panel.tier_base_slip_bps[t, held_now]
            last_sig720[held_now] = np.where(np.isfinite(panel.sigma_720[t, held_now]), panel.sigma_720[t, held_now], 0.0)
            gross_now = float(np.sum(np.abs(qty_exec[held_now]) * np.where(fin_h, p0, 0.0)))
            gross_series[step_i] = gross_now / equity if equity > 0.0 else 0.0
            max_gross_hourly = max(max_gross_hourly, gross_series[step_i])
            if do_trade_idxs:
                max_gross_trade = max(max_gross_trade, gross_series[step_i])

        equity = max(equity - (bar_cost_fee + bar_cost_spr + bar_cost_slp), 0.0)
        eq_curve[step_i + 1] = equity
        hourly_net_r[step_i] = (equity - eq_before) / eq_before if eq_before > 0.0 else 0.0
        hourly_gross_r[step_i] = (bar_price_pnl_actual - bar_funding_drag) / eq_before if eq_before > 0.0 else 0.0
        if record_diagnostics and diag_bar_non_price is not None:
            diag_bar_non_price[step_i] = (-bar_funding_drag - bar_total_tx_cost) / eq_before if eq_before > 0.0 else 0.0

        tot_price_pnl_actual += bar_price_pnl_actual
        tot_price_pnl_ideal += bar_price_pnl_ideal
        tot_funding_drag += bar_funding_drag

    # Summary statistics
    equity_end = float(eq_curve[-1])
    net_pnl = equity_end - equity_start
    net_ret_pct = (net_pnl / equity_start) * 100.0 if equity_start > 0.0 else 0.0
    net_log_growth_ann = (math.log(equity_end / equity_start) / years) if (equity_end > 0.0 and equity_start > 0.0) else -10.0

    std_net = float(np.std(hourly_net_r, ddof=1)) if t_steps > 1 else 0.0
    std_gross = float(np.std(hourly_gross_r, ddof=1)) if t_steps > 1 else 0.0
    net_sr = float(np.mean(hourly_net_r) / std_net * math.sqrt(HOURS_PER_YEAR)) if std_net > 1e-15 else 0.0
    gross_sr = float(np.mean(hourly_gross_r) / std_gross * math.sqrt(HOURS_PER_YEAR)) if std_gross > 1e-15 else 0.0
    realized_vol_ann = float(std_net * math.sqrt(HOURS_PER_YEAR))

    peaks = np.maximum.accumulate(eq_curve)
    dds = np.where(peaks > 0.0, (peaks - eq_curve) / peaks, 1.0)
    max_dd_pct = float(np.max(dds) * 100.0)

    turnover_rt_per_yr = (0.5 * tot_abs_dw) / years if years > 0.0 else 0.0
    tot_tx_cost = tot_fees + tot_spread + tot_slip
    avg_cost_bps_rt = (2.0 * tot_tx_cost / tot_traded_notional * 1e4) if tot_traded_notional > 0.0 else 0.0
    rounding_drag = tot_price_pnl_ideal - tot_price_pnl_actual  # positive = drag
    funding_income = -tot_funding_drag
    ann_scale = 1.0 / (equity_start * years) if (equity_start > 0.0 and years > 0.0) else 0.0
    be_sr_log = (
        float(
            compute_be_sr_log(
                fixed_drag_yr=0.0,
                turnover_drag_yr=tot_tx_cost * ann_scale,
                rounding_drag_yr=rounding_drag * ann_scale,
                funding_drag_yr=tot_funding_drag * ann_scale,
                sigma_ann=max(realized_vol_ann, 1e-6),
            )
        )
        if realized_vol_ann > 1e-8
        else 0.0
    )

    pnl_recomp = tot_price_pnl_actual + funding_income - tot_tx_cost
    conservation_err = abs(pnl_recomp - net_pnl)

    if skip_mc_boot:
        ci_low, ci_high, l95_1s = 0.0, 0.0, 0.0
        mc_stats = {
            "p_dd30_12m": 0.0,
            "median_max_dd_pct": 0.0,
            "p95_max_dd_pct": 0.0,
            "p99_max_dd_pct": 0.0,
            "breaker_trip_path_rate": 0.0,
        }
    else:
        boot_res = _circular_block_boot_sharpe(
            hourly_net_r, block_len=BLOCK_LEN_H, n_boot=N_BOOT, seed=boot_seed
        )
        ci_low = float(boot_res["boot_ci_low"])
        ci_high = float(boot_res["boot_ci_high"])
        l95_1s = float(boot_res["boot_l95"])
        mc_stats = mc_dd_diagnostics(
            hourly_net_r, block_len=BLOCK_LEN_H, horizon_h=MC_HORIZON_H, n_paths=N_MC_PATHS, breaker_frac=DAILY_BREAKER_FRAC, seed=mc_seed
        )

    months_len = t_steps / HOURS_PER_MONTH
    fixed_sc = {
        f"${int(mc)}/mo": summarize_net_pnl(
            equity_start=equity_start,
            gross_pnl_usdt=tot_price_pnl_ideal,
            fees_usdt=tot_fees,
            spread_usdt=tot_spread,
            slippage_usdt=tot_slip,
            rounding_drag_usdt=rounding_drag,
            funding_usdt=tot_funding_drag,
            fixed_cost_usdt=mc * months_len,
        )
        for mc in FIXED_COSTS_MONTHLY
    }

    res: dict[str, Any] = {
        "candidate_id": candidate_id,
        "track_id": track["track_id"],
        "universe": univ_name,
        "account_size_usdt": equity_start,
        "cost_regime": cost_regime,
        "slice": slice_name,
        "sigma_target": float(sigma_target if candidate_id == "P2_e6_volcal_pretrain" else SIGMA_TARGET_ANN),
        "t_valid_hours": t_steps,
        "years": years,
        "n_indep_168h_blocks": float(t_steps / 168.0),
        "equity_start_usdt": equity_start,
        "equity_end_usdt": equity_end,
        "net_pnl_usdt": net_pnl,
        "net_return_pct": net_ret_pct,
        "net_log_growth_ann": net_log_growth_ann,
        "gross_sharpe": gross_sr,
        "net_sharpe": net_sr,
        "gross_minus_net_sr_gap": gross_sr - net_sr,
        "net_sharpe_ci_low": float(ci_low),
        "net_sharpe_ci_high": float(ci_high),
        "net_sharpe_l95_1s": float(l95_1s),
        "realized_vol_ann": realized_vol_ann,
        "avg_gross_exposure": float(np.mean(gross_series)),
        "max_gross_exposure_trade_time": float(max_gross_trade),
        "max_gross_exposure_hourly": float(max_gross_hourly),
        "pct_time_active": float(np.mean(gross_series > 1e-6) * 100.0),
        "max_drawdown_pct": max_dd_pct,
        "p_dd30_12m": mc_stats["p_dd30_12m"],
        "mc_median_dd_pct": mc_stats["median_max_dd_pct"],
        "mc_p95_dd_pct": mc_stats["p95_max_dd_pct"],
        "mc_breaker_trip_rate": mc_stats["breaker_trip_path_rate"],
        "turnover_rt_per_yr": turnover_rt_per_yr,
        "avg_cost_bps_rt": avg_cost_bps_rt,
        "be_sr_log": be_sr_log,
        "gross_price_pnl_ideal_usdt": tot_price_pnl_ideal,
        "price_pnl_actual_usdt": tot_price_pnl_actual,
        "fees_usdt": tot_fees,
        "spread_usdt": tot_spread,
        "slippage_usdt": tot_slip,
        "funding_income_usdt": funding_income,
        "rounding_drag_usdt": rounding_drag,
        "conservation_err_usdt": conservation_err,
        "n_trades": n_trades,
        "n_forced_close": n_forced_closes,
        "n_breaker_trips": n_breaker_trips,
        "n_rejected_min_notional": n_rejected_orders,
        "n_passive_trims": n_passive_trims,
        "fill_fallback_ohlc4_count": n_fills_ohlc4,
        "fill_fallback_5m_vol0_count": n_fills_5m_fb,
        "fill_fallback_pct": (100.0 * (n_fills_ohlc4 + n_fills_5m_fb) / n_trades) if n_trades > 0 else 0.0,
        "fixed_cost_scenarios": fixed_sc,
        "ruin": bool(equity_end <= 0.0),
    }

    diags: dict[str, Any] = {}
    if record_diagnostics:
        # Realized sleeve return correlation
        sl_ret_corr = None
        if float(np.std(diag_r_e6_sleeve)) > 1e-12 and float(np.std(diag_r_s2_sleeve)) > 1e-12:
            sl_ret_corr = float(np.corrcoef(diag_r_e6_sleeve, diag_r_s2_sleeve)[0, 1])
        diags = {
            "eq_curve": eq_curve,
            "diag_gross_long_pre": diag_gross_long_pre,
            "diag_gross_net_pre": diag_gross_net_pre,
            "diag_w_pre_list": diag_w_pre_list,
            "diag_bar_non_price": diag_bar_non_price,
            "abs_dw_q50": float(np.median(diag_abs_dw_list)) if diag_abs_dw_list else 0.0,
            "abs_dw_q25": float(np.percentile(diag_abs_dw_list, 25)) if diag_abs_dw_list else 0.0,
            "abs_dw_q75": float(np.percentile(diag_abs_dw_list, 75)) if diag_abs_dw_list else 0.0,
            "n_act_median": float(np.median(diag_n_act_list)) if diag_n_act_list else 0.0,
            "e1b_flat_days_pct": (100.0 * diag_e1b_flat_days / diag_n_days) if diag_n_days > 0 else None,
            "sleeve_weight_corr_mean": float(np.mean(diag_sleeve_corrs)) if diag_sleeve_corrs else None,
            "sleeve_return_corr": sl_ret_corr,
        }
    if shock_bar_info:
        diags["shock_bar_info"] = shock_bar_info
        diags["eq_curve"] = eq_curve
    elif downtime_window is not None:
        diags["eq_curve"] = eq_curve

    return res, hourly_net_r, diags


# ---------------------------------------------------------------------------
# Break-even cost multiplier solver m* (exact simulated bisection)
# ---------------------------------------------------------------------------

def solve_breakeven_cost_mult(
    panel: PanelData,
    r2: R2Features,
    r_1440h: np.ndarray,
    valid_1440h: np.ndarray,
    candidate_id: str,
    track: dict[str, Any],
    cov_cache: dict[tuple[int, tuple[int, ...]], np.ndarray],
    sigma_target: float,
    logg_1x: float,
    logg_2x: float,
    logg_3x: float,
) -> float:
    """Solve exact m* where net_log_growth_ann(m*) == 0.0 via bisection."""
    if logg_1x <= 0.0:
        # Check m=0 to see if even zero-cost is negative
        r0, _, _ = simulate_portfolio(
            panel, r2, r_1440h, valid_1440h, candidate_id, track, "taker_1x", "selection", cov_cache,
            sigma_target=sigma_target, taker_mult_override=0.0, skip_mc_boot=True
        )
        if r0["net_log_growth_ann"] <= 0.0:
            return 0.0
        lo, hi = 0.0, 1.0
    elif logg_2x <= 0.0:
        lo, hi = 1.0, 2.0
    elif logg_3x <= 0.0:
        lo, hi = 2.0, 3.0
    else:
        lo = 3.0
        hi = 5.0
        while hi <= 20.0:
            rh, _, _ = simulate_portfolio(
                panel, r2, r_1440h, valid_1440h, candidate_id, track, "taker_1x", "selection", cov_cache,
                sigma_target=sigma_target, taker_mult_override=hi, skip_mc_boot=True
            )
            if rh["net_log_growth_ann"] <= 0.0:
                break
            lo = hi
            hi *= 1.5
        else:
            return float(hi)

    for _ in range(18):
        mid = 0.5 * (lo + hi)
        rm, _, _ = simulate_portfolio(
            panel, r2, r_1440h, valid_1440h, candidate_id, track, "taker_1x", "selection", cov_cache,
            sigma_target=sigma_target, taker_mult_override=mid, skip_mc_boot=True
        )
        if rm["net_log_growth_ann"] > 0.0:
            lo = mid
        else:
            hi = mid
        if hi - lo < 5e-4:
            break
    return float(0.5 * (lo + hi))


# ---------------------------------------------------------------------------
# Dedicated external 25% daily-loss breaker unit test
# ---------------------------------------------------------------------------

def run_breaker_unit_test() -> dict[str, Any]:
    """Deterministic test: 0.95x long, -30% 1h shock (-28.5% equity) -> trips, flattens to 0, resets next UTC day."""
    eq0 = 10_000.0
    day0_ms = 1690000000000 - (1690000000000 % 86_400_000)  # exact 00:00Z
    breaker = DailyLossBreaker(limit_frac=DAILY_BREAKER_FRAC, manual_reset_required=False)

    # Hour 0: normal equity
    h0_halt = breaker.update(day0_ms, eq0)
    assert not h0_halt

    # Hour 1: 0.95x long suffers -30% 1h shock => -28.5% equity loss => 7,150 USDT
    pos_notional = 0.95 * eq0
    shock_pnl = -0.30 * pos_notional
    eq1 = eq0 + shock_pnl
    h1_halt = breaker.update(day0_ms + 3_600_000, eq1)
    assert h1_halt, "External 25% daily-loss breaker FAILED to fire on -28.5% intraday drop!"

    # Simulate external flattening to 0.0 and verify exposure remains 0 for rest of UTC day
    exposure = 0.0 if h1_halt else 0.95
    stayed_halted = True
    for h in range(2, 24):
        hh = breaker.update(day0_ms + h * 3_600_000, eq1)
        if not hh:
            stayed_halted = False
    assert stayed_halted, "Breaker did NOT stay frozen for rest of UTC day!"

    # Next UTC day 00:00Z: clean reset
    next_day_halt = breaker.update(day0_ms + 86_400_000, eq1)
    assert not next_day_halt, "Breaker did NOT reset on next UTC day 00:00Z!"

    return {
        "status": "PASS",
        "eq_start_usdt": eq0,
        "gross_long_ratio": 0.95,
        "shock_pct": -30.0,
        "single_bar_pnl_usdt": shock_pnl,
        "single_bar_ret_pct": (shock_pnl / eq0) * 100.0,
        "eq_after_shock_usdt": eq1,
        "breaker_fired_h1": bool(h1_halt),
        "exposure_after_fire": float(exposure),
        "stayed_frozen_rest_of_utc_day": bool(stayed_halted),
        "reset_next_utc_day_00z": bool(not next_day_halt),
    }


# ---------------------------------------------------------------------------
# Smallest Viable Account Matrix (Track 5)
# ---------------------------------------------------------------------------

def compute_smallest_viable_matrix(
    panel: PanelData,
    panel_ns: PanelData,
    r2: R2Features,
    r_1440h: np.ndarray,
    valid_1440h: np.ndarray,
    cov_cache: dict[tuple[int, tuple[int, ...]], np.ndarray],
    primary_10k_diags: dict[str, dict[str, Any]],
    primary_10k_res: dict[str, dict[str, Any]],
    p2_sigma_star: float,
) -> dict[str, Any]:
    """Compute Smallest Viable Account per candidate (P1-P5) on both top30_pit & alt5_pit_nosurv."""
    sel_s, sel_e = panel.sel_start_idx, panel.sel_end_idx

    # Gather median-bar smallest_valid_order_usdt & step_notional per coin across Selection
    def _basket_order_stats(pnl: PanelData, is_top30: bool) -> list[dict[str, Any]]:
        mask_u = pnl.in_top30 if is_top30 else pnl.in_alt5
        rows: list[dict[str, Any]] = []
        for si, sym in enumerate(pnl.symbols):
            active_t = np.flatnonzero(mask_u[sel_s : sel_e + 1, si] & np.isfinite(pnl.p_fill[sel_s : sel_e + 1, si]) & (pnl.p_fill[sel_s : sel_e + 1, si] > 0.0))
            if len(active_t) == 0:
                continue
            med_px = float(np.median(pnl.p_fill[sel_s + active_t, si]))
            sp = pnl.specs[si]
            ro = round_order_decimal(
                target_notional_usdt=Decimal("0"),
                price=Decimal(str(med_px)),
                min_notional=sp["min_notional"],
                lot_step=sp["lot_step"],
                mkt_lot_step=sp["mkt_lot_step"],
                lot_min_qty=sp["lot_min_qty"],
                mkt_lot_min_qty=sp["mkt_lot_min_qty"],
            )
            eff_step = float(ro["effective_step"])
            rows.append({
                "symbol": sym,
                "active_hours": int(len(active_t)),
                "median_price": med_px,
                "smallest_valid_order_usdt": float(ro["smallest_valid_order_usdt"]),
                "step_notional_usdt": eff_step * med_px,
            })
        rows.sort(key=lambda x: x["smallest_valid_order_usdt"])
        return rows

    stats_top30 = _basket_order_stats(panel, True)
    stats_alt5 = _basket_order_stats(panel_ns, False)

    def _compute_tiers(basket_rows: list[dict[str, Any]], g_avg: float, n_act: float, q50_dw: float, sigma_real: float) -> dict[str, Any]:
        svo = np.array([x["smallest_valid_order_usdt"] for x in basket_rows], dtype=np.float64)
        stpn = np.array([x["step_notional_usdt"] for x in basket_rows], dtype=np.float64)
        slot_frac = g_avg / max(n_act, 1.0)
        # Order-fit minimum: E * slot_frac >= svo_p80 (80% fit) and svo_max (100% fit)
        svo_p80 = float(np.percentile(svo, 80))
        svo_max = float(np.max(svo))
        svo_med = float(np.median(svo))
        stp_med = float(np.median(stpn))
        stp_max = float(np.max(stpn))

        e_order_fit_80 = (svo_p80 / slot_frac) if slot_frac > 1e-8 else float("inf")
        e_order_fit_100 = (svo_max / slot_frac) if slot_frac > 1e-8 else float("inf")

        # Rebalanceable minimum: svo <= E * q50_dw AND step_notional <= 0.05 * E * q50_dw
        dw_eff = max(q50_dw, 1e-6)
        e_rebal_med = max(svo_med / dw_eff, stp_med / (0.05 * dw_eff))
        e_rebal_max = max(svo_max / dw_eff, stp_max / (0.05 * dw_eff))
        # Standardized Phase 0 10% rebalance benchmark
        e_rebal_10pct_med = max(svo_med / 0.10, stp_med / (0.05 * 0.10))
        e_rebal_10pct_max = max(svo_max / 0.10, stp_max / (0.05 * 0.10))

        fixed_tiers: dict[str, Any] = {}
        for mc in FIXED_COSTS_MONTHLY:
            e_fixed_5pct = (12.0 * mc) / 0.05
            e_sr_drag_025 = ((12.0 * mc) / (0.25 * sigma_real)) if (mc > 0 and sigma_real > 1e-6) else 0.0
            fixed_tiers[f"${int(mc)}/mo"] = {
                "e_fixed_5pct_yr_usdt": e_fixed_5pct,
                "e_sr_drag_025_usdt": e_sr_drag_025,
                "combined_practical_usdt": max(e_order_fit_80, e_rebal_med, e_fixed_5pct),
                "combined_binding_100pct_usdt": max(e_order_fit_100, e_rebal_max, e_fixed_5pct),
            }

        return {
            "n_coins_seen": len(basket_rows),
            "slot_frac_g_over_n": slot_frac,
            "svo_median_usdt": svo_med,
            "svo_p80_usdt": svo_p80,
            "svo_max_usdt": svo_max,
            "max_coin_symbol": basket_rows[-1]["symbol"],
            "e_order_fit_80_usdt": e_order_fit_80,
            "e_order_fit_100_usdt": e_order_fit_100,
            "e_rebal_med_usdt": e_rebal_med,
            "e_rebal_max_usdt": e_rebal_max,
            "e_rebal_10pct_med_usdt": e_rebal_10pct_med,
            "e_rebal_10pct_max_usdt": e_rebal_10pct_max,
            "fixed_tiers": fixed_tiers,
        }

    per_candidate: dict[str, Any] = {}
    for cid in ACTIVE_CANDIDATES:
        d = primary_10k_diags[cid]
        r = primary_10k_res[cid]
        sig_t = p2_sigma_star if cid == "P2_e6_volcal_pretrain" else SIGMA_TARGET_ANN
        g_avg = r["avg_gross_exposure"]
        n_act_30 = max(d["n_act_median"], 1.0)
        q50_dw = max(d["abs_dw_q50"], 1e-6)
        sigma_real = r["realized_vol_ann"]

        t30 = _compute_tiers(stats_top30, g_avg, n_act_30, q50_dw, sigma_real)
        # For alt5_pit_nosurv, use N_act=5 (or simulated alt5 count)
        a5_sim_r, _, a5_sim_d = simulate_portfolio(
            panel_ns, r2, r_1440h, valid_1440h, cid,
            {"track_id": "acct_100_alt5_nosurv", "equity": 100.0, "universe": "alt5_pit_nosurv"},
            "taker_1x", "selection", cov_cache, sigma_target=sig_t, record_diagnostics=True, skip_mc_boot=True
        )
        n_act_5 = max(a5_sim_d["n_act_median"], 5.0)
        q50_dw_5 = max(a5_sim_d["abs_dw_q50"], q50_dw)
        t5 = _compute_tiers(stats_alt5, a5_sim_r["avg_gross_exposure"] if a5_sim_r["avg_gross_exposure"] > 0.05 else g_avg, n_act_5, q50_dw_5, sigma_real)

        # Simulation equity sweep on top30_pit (and alt5_pit_nosurv at $100/$250/$500/$1,000)
        sweep_top30: list[dict[str, Any]] = []
        for eq_s in SMALLEST_VIABLE_SWEEP:
            sr, _, _ = simulate_portfolio(
                panel, r2, r_1440h, valid_1440h, cid,
                {"track_id": f"sweep_top30_{int(eq_s)}", "equity": eq_s, "universe": "top30_pit"},
                "taker_1x", "selection", cov_cache, sigma_target=sig_t, skip_mc_boot=True
            )
            tot_orders = sr["n_trades"] + sr["n_rejected_min_notional"]
            sweep_top30.append({
                "equity_usdt": eq_s,
                "net_pnl_usdt": sr["net_pnl_usdt"],
                "net_return_pct": sr["net_return_pct"],
                "net_log_growth_ann": sr["net_log_growth_ann"],
                "net_sharpe": sr["net_sharpe"],
                "max_drawdown_pct": sr["max_drawdown_pct"],
                "n_trades": sr["n_trades"],
                "n_rejected_min_notional": sr["n_rejected_min_notional"],
                "pct_rejected": (100.0 * sr["n_rejected_min_notional"] / tot_orders) if tot_orders > 0 else 0.0,
                "rounding_drag_usdt": sr["rounding_drag_usdt"],
                "rounding_drag_pct": (sr["rounding_drag_usdt"] / eq_s) * 100.0,
                "avg_gross_exposure": sr["avg_gross_exposure"],
            })

        sweep_alt5: list[dict[str, Any]] = []
        for eq_s in (100.0, 250.0, 500.0, 1000.0):
            sr, _, _ = simulate_portfolio(
                panel_ns, r2, r_1440h, valid_1440h, cid,
                {"track_id": f"sweep_alt5_{int(eq_s)}", "equity": eq_s, "universe": "alt5_pit_nosurv"},
                "taker_1x", "selection", cov_cache, sigma_target=sig_t, skip_mc_boot=True
            )
            tot_orders = sr["n_trades"] + sr["n_rejected_min_notional"]
            sweep_alt5.append({
                "equity_usdt": eq_s,
                "net_pnl_usdt": sr["net_pnl_usdt"],
                "net_return_pct": sr["net_return_pct"],
                "net_sharpe": sr["net_sharpe"],
                "n_trades": sr["n_trades"],
                "n_rejected_min_notional": sr["n_rejected_min_notional"],
                "pct_rejected": (100.0 * sr["n_rejected_min_notional"] / tot_orders) if tot_orders > 0 else 0.0,
                "rounding_drag_usdt": sr["rounding_drag_usdt"],
                "rounding_drag_pct": (sr["rounding_drag_usdt"] / eq_s) * 100.0,
            })

        per_candidate[cid] = {
            "avg_gross_exposure_10k": g_avg,
            "n_act_median_top30": n_act_30,
            "q50_abs_dw_top30": q50_dw,
            "top30_pit": t30,
            "alt5_pit_nosurv": t5,
            "sweep_top30": sweep_top30,
            "sweep_alt5_nosurv": sweep_alt5,
        }

    return {
        "top30_basket_summary": {"n_coins": len(stats_top30), "top_5_largest_svo": stats_top30[-5:][::-1]},
        "alt5_nosurv_basket_summary": {"n_coins": len(stats_alt5), "top_5_largest_svo": stats_alt5[-5:][::-1]},
        "per_candidate": per_candidate,
    }


# ---------------------------------------------------------------------------
# Report writer
# ---------------------------------------------------------------------------

def write_report(payload: dict[str, Any], out_path: Path) -> None:
    by_prim = {(r["track_id"], r["cost_regime"], r["candidate_id"]): r for r in payload["results_primary"]}
    by_leg = {(r["cost_regime"], r["candidate_id"]): r for r in payload["results_info_legacy_alt5"]}
    mt = payload["multiple_testing"]
    p2c = payload["p2_pretrain_calibration"]
    st = payload["stress_tests"]
    sva = payload["smallest_viable_account"]["per_candidate"]
    lead = payload["lead_selection"]

    lines: list[str] = []
    lines.append("# Phase 4 Report — Portfolio Construction, Feasibility Tracks, 5 Stress Tests & Pre-Phase-5 DSR Gate")
    lines.append("")
    lines.append(f"- **Generated (UTC):** `{payload['generated_utc']}` (`measured`, elapsed `{payload['elapsed_s']:.1f}s`)")
    lines.append(f"- **Prereg SHA-256 Verified:** `{payload['prereg_sha256']}` (`PASS`, matches `phase4_preregistration.sha256`)")
    lines.append(f"- **Seal Check (`assert_unsealed`):** **`PASS`** — `max(open_time_ms) = {payload['meta']['max_open_time_ms']}` (`{payload['meta']['max_open_time_utc']}`) **<** `{payload['meta']['sealed_cutoff_ms']}`")
    lines.append(f"- **Inherited Fixes Verified:** `RT-P2-01` `2022-03` `top30_pit` = `{payload['meta']['march_2022_top30_count']}` coins, `alt5_pit_nosurv` = `{payload['meta']['march_2022_alt5_nosurv_count']}` coins; `corrupt_pbar_replaced_count = {payload['meta']['corrupt_pbar_replaced_count']}` (`measured`)")
    lines.append(f"- **Seeds (`assumed` locked):** `SEED_P4_STRESS = {payload['seeds']['SEED_P4_STRESS']}`, `SEED_P4_MC_DD = {payload['seeds']['SEED_P4_MC_DD']}`")
    lines.append(f"- **Pre-Phase-5 Lead Candidate:** **`{lead['lead_candidate']}`** — Honesty Status: **`{lead['honesty_tag']}`**")
    lines.append("")

    if lead["dsr_k216_lead"] < 0.50:
        lines.append("> [!CAUTION]")
        lines.append(f"> **`LOW_DSR_UNVALIDATED` — MANDATORY HONESTY WARNING:** Lead candidate `{lead['lead_candidate']}` achieves **`DSR(K_nominal=216) = {lead['dsr_k216_lead']*100:.2f}%`** (`DSR(K=223) = {lead['dsr_k223_lead']*100:.2f}%`, `PSR(K=1) = {lead['psr_k1_lead']*100:.2f}%`) on Selection (`1.181 yr`, `61.6` independent `168h` blocks). This is **BELOW `50%`** confidence of a true positive Sharpe after accounting for `K_nominal = 216` cumulative tests. **Do NOT unlock Final without explicit informed owner acknowledgment.**")
        lines.append("")

    lines.append("---")
    lines.append("")
    lines.append("## 1. Locked `P0–P5` Selection Results — `acct_10k_top30`, `taker_1x` (`measured`)")
    lines.append("")
    lines.append("| Candidate | `σ_tgt` | Net ($) | Net Ret | Ann LogG | Net SR (`95% CI`) | Gross SR | Max DD | `P(DD≥30%)` | Turn/yr | Cost bps RT | `G_avg` / `G_max_t` / `G_max_h` | `DSR(216)` | `DSR(223)` | `PSR(1)` | Status |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | --- |")
    for cid in CANDIDATES:
        r = by_prim[("acct_10k_top30", "taker_1x", cid)]
        ci_s = f"{r['net_sharpe']:+.4f} (`[{r['net_sharpe_ci_low']:+.2f}, {r['net_sharpe_ci_high']:+.2f}]`)" if cid != "P0_no_trade" else "+0.0000"
        lines.append(
            f"| `{cid}` | {r['sigma_target']:.2f} | {fmt_usdt(r['net_pnl_usdt'])} | {fmt_pct(r['net_return_pct'])} | {r['net_log_growth_ann']:+.4f} | "
            f"{ci_s} | {r['gross_sharpe']:+.4f} | {r['max_drawdown_pct']:.2f}% | {r['p_dd30_12m']*100:.2f}% | "
            f"{r['turnover_rt_per_yr']:.1f} | {r['avg_cost_bps_rt']:.2f} | "
            f"{r['avg_gross_exposure']:.2f} / {r['max_gross_exposure_trade_time']:.2f} / {r['max_gross_exposure_hourly']:.2f} | "
            f"{r['dsr_k216']*100:.2f}% | {r['dsr_k223']*100:.2f}% | {r['psr_k1']*100:.2f}% | `{r['honesty_status']}` |"
        )
    lines.append("")

    # Paired diffs vs P1
    lines.append("### Paired `168h` Circular Block-Bootstrap Diffs vs `P1_e6_base` (`acct_10k_top30`, `taker_1x`, `measured`)")
    lines.append("")
    lines.append("| Comparison | `ΔLogG` | `95% CI (ΔLogG)` | `P(ΔLogG > 0)` | `ΔNSR` | `95% CI (ΔNSR)` | `P(ΔNSR > 0)` |")
    lines.append("| --- | ---: | :---: | ---: | ---: | :---: | ---: |")
    for cid in ("P2_e6_volcal_pretrain", "P3_e6_e9b_blend", "P4_e6_e1b_blend", "P5_e6_e9_blend"):
        pd_r = payload["paired_diffs_vs_p1"][cid]
        lines.append(
            f"| `{cid} - P1` | {pd_r['delta_logg']:+.4f} | `[{pd_r['delta_logg_ci_low']:+.4f}, {pd_r['delta_logg_ci_high']:+.4f}]` | {pd_r['p_delta_logg_gt0']*100:.1f}% | "
            f"{pd_r['delta_nsr']:+.4f} | `[{pd_r['delta_nsr_ci_low']:+.4f}, {pd_r['delta_nsr_ci_high']:+.4f}]` | {pd_r['p_delta_nsr_gt0']*100:.1f}% |"
        )
    lines.append("")

    # Sleeve diagnostics & P5 weekday diagnostic & passive drift trim
    lines.append("### Portfolio Sleeve Diagnostics, `P5` Weekday Check & `RT-P2-05` Passive Trim (`measured`, informational)")
    lines.append("")
    for cid in ("P3_e6_e9b_blend", "P4_e6_e1b_blend", "P5_e6_e9_blend"):
        sd = payload["sleeve_diagnostics"][cid]
        flat_s = f", `E1b==0` days = `{sd['e1b_flat_days_pct']:.1f}%`" if sd.get("e1b_flat_days_pct") is not None else ""
        swc = f"{sd['sleeve_weight_corr_mean']:+.3f}" if sd.get("sleeve_weight_corr_mean") is not None else "n/a"
        src = f"{sd['sleeve_return_corr']:+.3f}" if sd.get("sleeve_return_corr") is not None else "n/a"
        lines.append(f"- **`{cid}`:** mean daily weight corr = `{swc}`, realized sleeve return corr = `{src}`{flat_s}.")
    pt = payload["p1_passive_trim_102"]
    lines.append(f"- **`P1` `1.02×` Passive-Drift Trim Check (`RT-P2-05`):** Net `{fmt_usdt(pt['net_pnl_usdt'])}` vs base `{fmt_usdt(by_prim[('acct_10k_top30','taker_1x','P1_e6_base')]['net_pnl_usdt'])}`, `NSR {pt['net_sharpe']:+.4f}`, trims fired = `{pt['n_passive_trims']}`, `max_gross_hourly = {pt['max_gross_exposure_hourly']:.4f}`.")
    p5w = payload["p5_weekday_diagnostic"]
    lines.append(f"- **`P5` Weekday Sensitivity Sweep (Mon–Sun, non-gating):** min = `{p5w['min_day']}` (`{fmt_usdt(p5w['min_net_usdt'])}`, `NSR {p5w['min_nsr']:+.3f}`), max = `{p5w['max_day']}` (`{fmt_usdt(p5w['max_net_usdt'])}`, `NSR {p5w['max_nsr']:+.3f}`), spread = **`{p5w['ratio_max_min']:.2f}×`** (`ΔNSR = {p5w['delta_nsr']:.3f}`) vs standalone `E9`'s `32.9×` (`ΔNSR = 0.74`). Mon remains locked!")
    lines.append("")

    # Section 2: P2 Pre-training Calibration
    lines.append("---")
    lines.append("")
    lines.append(f"## 2. `P2_e6_volcal_pretrain` — Strictly Pre-Training Calibration (`2021-01-01 → 2022-10-09 22:00Z`, `measured`)")
    lines.append("")
    lines.append(f"- **Selected & Frozen `σ_target*`:** **`{p2c['sigma_star']:.2f}`** (`fallback_flag = {p2c['fallback_used']}`)")
    lines.append("")
    lines.append("| `σ_target` | Pre Net ($) | Pre Ann LogG | Pre Net SR | Real Vol | Max DD | `P(DD≥30%, 12m)` | `G_max_trade` | `G_max_hourly` | Turn/yr | Feasible? |")
    lines.append("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |")
    for row in p2c["grid"]:
        mark = " **`*`**" if abs(row["sigma_target"] - p2c["sigma_star"]) < 1e-9 else ""
        lines.append(
            f"| {row['sigma_target']:.2f}{mark} | {fmt_usdt(row['net_pnl_usdt'])} | {row['net_log_growth_ann']:+.4f} | {row['net_sharpe']:+.4f} | "
            f"{row['realized_vol_ann']*100:.2f}% | {row['max_drawdown_pct']:.2f}% | {row['p_dd30_12m']*100:.2f}% | "
            f"{row['max_gross_exposure_trade_time']:.4f} | {row['max_gross_exposure_hourly']:.4f} | {row['turnover_rt_per_yr']:.1f} | "
            f"{'YES' if row['feasible'] else 'NO'} |"
        )
    lines.append("")

    # Section 3: Account Tracks & Cost Regimes
    lines.append("---")
    lines.append("")
    lines.append("## 3. All Account Tracks & Cost Regimes — Selection (`measured`)")
    lines.append("")
    lines.append("| Track | Capital | Universe | Candidate | `taker_1x` Net ($) / LogG / NSR / DD / Rej | `taker_2x` Net ($) / NSR | `maker_70` (info) Net ($) / NSR |")
    lines.append("| --- | ---: | --- | --- | ---: | ---: | ---: |")
    for trk in PRIMARY_TRACKS:
        tid = trk["track_id"]
        for cid in CANDIDATES:
            r1 = by_prim[(tid, "taker_1x", cid)]
            r2 = by_prim[(tid, "taker_2x", cid)]
            rm = by_prim[(tid, "maker_70", cid)]
            lines.append(
                f"| `{tid}` | ${int(trk['equity']):,} | `{trk['universe']}` | `{cid}` | "
                f"{fmt_usdt(r1['net_pnl_usdt'])} / {r1['net_log_growth_ann']:+.4f} / {r1['net_sharpe']:+.2f} / {r1['max_drawdown_pct']:.2f}% / {r1['n_rejected_min_notional']} | "
                f"{fmt_usdt(r2['net_pnl_usdt'])} / {r2['net_sharpe']:+.2f} | {fmt_usdt(rm['net_pnl_usdt'])} / {rm['net_sharpe']:+.2f} |"
            )
    lines.append("")
    lines.append("### Legacy Continuity Track `acct_100_alt5` (Informational Only — Excluded from `K_nominal`, `measured`)")
    lines.append("")
    lines.append("| Candidate | `alt5_pit` `taker_1x` Net ($) / NSR / DD | `alt5_pit_nosurv` `taker_1x` Net ($) / NSR / DD | `Δ (nosurv - pit)` ($) |")
    lines.append("| --- | ---: | ---: | ---: |")
    for cid in CANDIDATES:
        rl = by_leg[("taker_1x", cid)]
        rn = by_prim[("acct_100_alt5_nosurv", "taker_1x", cid)]
        lines.append(
            f"| `{cid}` | {fmt_usdt(rl['net_pnl_usdt'])} / {rl['net_sharpe']:+.2f} / {rl['max_drawdown_pct']:.2f}% | "
            f"{fmt_usdt(rn['net_pnl_usdt'])} / {rn['net_sharpe']:+.2f} / {rn['max_drawdown_pct']:.2f}% | {rn['net_pnl_usdt']-rl['net_pnl_usdt']:+.2f} |"
        )
    lines.append("")

    # Fixed infra costs on lead / P1 across $10k/$1k/$100
    lines.append("### Fixed Infra Cost Impact (`$0/$2/$5/$10/$20/mo`, `assumed`) — Selection `taker_1x` Net PnL (`measured`)")
    lines.append("")
    lines.append("| Track | Candidate | `$0/mo` | `$2/mo` | `$5/mo` | `$10/mo` | `$20/mo` |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: |")
    for trk in PRIMARY_TRACKS:
        tid = trk["track_id"]
        for cid in ("P1_e6_base", lead["lead_candidate"]) if lead["lead_candidate"] != "P1_e6_base" else ("P1_e6_base",):
            r = by_prim[(tid, "taker_1x", cid)]
            fc = r["fixed_cost_scenarios"]
            vals = [f"{fmt_usdt(fc[f'${m}/mo']['net_pnl_usdt'])} ({fmt_pct(fc[f'${m}/mo']['net_return_pct'])})" for m in (0, 2, 5, 10, 20)]
            lines.append(f"| `{tid}` | `{cid}` | {' | '.join(vals)} |")
    lines.append("")

    # Section 4: Smallest Viable Account
    lines.append("---")
    lines.append("")
    lines.append("## 4. Track 5 — Smallest Viable Account Matrix (`≤ 1.0×` Gross, `measured` on Live `exchangeInfo`)")
    lines.append("")
    lines.append("| Candidate | Univ | `E_order_fit(80%)` | `E_order_fit(100%)` | `E_rebal(med)` | `E_rebal(max)` | `Combined $0/mo` | `Combined $2/mo` | `Combined $5/mo` | `Combined $10/mo` | `Combined $20/mo` |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for cid in ACTIVE_CANDIDATES:
        for uk in ("top30_pit", "alt5_pit_nosurv"):
            u = sva[cid][uk]
            ft = u["fixed_tiers"]
            lines.append(
                f"| `{cid}` | `{uk}` | ${u['e_order_fit_80_usdt']:,.0f} | ${u['e_order_fit_100_usdt']:,.0f} | "
                f"${u['e_rebal_med_usdt']:,.0f} | ${u['e_rebal_max_usdt']:,.0f} | "
                f"${ft['$0/mo']['combined_practical_usdt']:,.0f} | ${ft['$2/mo']['combined_practical_usdt']:,.0f} | "
                f"${ft['$5/mo']['combined_practical_usdt']:,.0f} | ${ft['$10/mo']['combined_practical_usdt']:,.0f} | ${ft['$20/mo']['combined_practical_usdt']:,.0f} |"
            )
    lines.append("")
    lines.append("### Simulated Equity Sweep (`P1_e6_base`, `top30_pit`, `taker_1x`, Selection, `measured`)")
    lines.append("")
    lines.append("| Equity ($) | Net ($) | Net Ret | Net SR | Trades | Rejected | `% Rejected` | Round Drag ($) | Avg Gross |")
    lines.append("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for srow in sva["P1_e6_base"]["sweep_top30"]:
        lines.append(
            f"| ${srow['equity_usdt']:,.0f} | {fmt_usdt(srow['net_pnl_usdt'])} | {fmt_pct(srow['net_return_pct'])} | {srow['net_sharpe']:+.2f} | "
            f"{srow['n_trades']} | {srow['n_rejected_min_notional']} | {srow['pct_rejected']:.1f}% | {fmt_usdt(srow['rounding_drag_usdt'])} | {srow['avg_gross_exposure']:.2f} |"
        )
    lines.append("")

    # Section 5: ALL 5 Mandatory Stress Tests
    lines.append("---")
    lines.append("")
    lines.append("## 5. ALL `5` Mandatory Selection Stress Tests (`acct_10k_top30`, `measured`)")
    lines.append("")
    lines.append(f"- **External `25%` Daily-Loss Breaker Unit Test (`0.95×` long, `-30%` 1h shock → `-28.5%`):** **`{st['breaker_unit_test']['status']}`** (`fired={st['breaker_unit_test']['breaker_fired_h1']}`, `exposure_after={st['breaker_unit_test']['exposure_after_fire']}`, `frozen_rest_of_day={st['breaker_unit_test']['stayed_frozen_rest_of_utc_day']}`, `next_day_reset={st['breaker_unit_test']['reset_next_utc_day_00z']}`).")
    lines.append(f"- **Peak `σ_EW(24)` bar (`t_vol`):** `{st['downtime_meta']['t_vol_utc']}` (`σ_EW(24) = {st['downtime_meta']['t_vol_sigma24_pct']:.2f}%`/h).")
    lines.append(f"- **Tail-shock threshold (`|z_mkt| > 2.0`):** `{st['corr1_meta']['pct_tail_bars']:.2f}%` of Selection bars (`{st['corr1_meta']['n_tail_bars']}` / `{st['corr1_meta']['n_total_bars']}`).")
    lines.append("")

    lines.append("### Stress 1 & 2 — Cost Multipliers (`2×`, `3×`, Break-Even `m*`) & Delayed Fills (`+1h`)")
    lines.append("")
    lines.append("| Candidate | `1×` Net / LogG / NSR | `2×` Net / LogG / NSR | `3×` Net / LogG / NSR | Break-Even `m*` | `+1h` Delay Net / LogG / NSR | `ΔLogG (+1h)` | `ΔNSR (+1h)` |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for cid in ACTIVE_CANDIDATES:
        s1 = st["cost_stress"][cid]
        s2 = st["delay_1h"][cid]
        lines.append(
            f"| `{cid}` | {fmt_usdt(s1['1x']['net_pnl_usdt'])} / {s1['1x']['net_log_growth_ann']:+.4f} / {s1['1x']['net_sharpe']:+.2f} | "
            f"{fmt_usdt(s1['2x']['net_pnl_usdt'])} / {s1['2x']['net_log_growth_ann']:+.4f} / {s1['2x']['net_sharpe']:+.2f} | "
            f"{fmt_usdt(s1['3x']['net_pnl_usdt'])} / {s1['3x']['net_log_growth_ann']:+.4f} / {s1['3x']['net_sharpe']:+.2f} | "
            f"**`{s1['breakeven_m_star']:.3f}×`** | "
            f"{fmt_usdt(s2['net_pnl_usdt'])} / {s2['net_log_growth_ann']:+.4f} / {s2['net_sharpe']:+.2f} | "
            f"{s2['delta_logg_vs_base']:+.4f} | {s2['delta_nsr_vs_base']:+.4f} |"
        )
    lines.append("")

    lines.append("### Stress 3 — Flash Crash (`-30%` 1h Shock at Peak Long Exposure Bar `t*`)")
    lines.append("")
    lines.append("| Candidate | Shock Bar `t*` (UTC) | `G_long(t*)` | `G_net(t*)` | 1h Shock PnL ($ / %) | Post-Shock DD | Breaker Fired? | Final Net ($) | Recovery (d) |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | :---: | ---: | ---: |")
    for cid in ACTIVE_CANDIDATES:
        s3 = st["flash_crash"][cid]
        rec = f"{s3['recovery_days']:.1f}" if s3["recovery_days"] is not None else "Unrec."
        lines.append(
            f"| `{cid}` | `{s3['shock_bar_utc'][:16]}Z` | {s3['gross_long_at_tstar']:.3f} | {s3['gross_net_at_tstar']:+.3f} | "
            f"{fmt_usdt(s3['single_bar_pnl_usdt'])} / {s3['single_bar_ret_pct']:+.2f}% | {s3['max_drawdown_pct']:.2f}% | "
            f"{'YES' if s3['breaker_fired'] else 'NO'} | {fmt_usdt(s3['final_net_pnl_usdt'])} | {rec} |"
        )
    lines.append("")

    lines.append("### Stress 4 — Correlation → `1.0` (`Σ_t^{(ρ=1)}` + `10,000`-Path Synchronized Tail-Shock MC)")
    lines.append("")
    lines.append("| Candidate | `ρ=1` Cov Net ($) / LogG / NSR / Vol / DD | Base `P(DD≥30%)` | **`ρ=1` Tail `P(DD≥30%)`** | Tail Med / `95p` DD | Tail Breaker Rate |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
    for cid in ACTIVE_CANDIDATES:
        s4 = st["corr_one"][cid]
        cv = s4["cov_stress"]
        mc = s4["tail_shock_mc"]
        lines.append(
            f"| `{cid}` | {fmt_usdt(cv['net_pnl_usdt'])} / {cv['net_log_growth_ann']:+.4f} / {cv['net_sharpe']:+.2f} / {cv['realized_vol_ann']*100:.1f}% / {cv['max_drawdown_pct']:.2f}% | "
            f"{s4['base_p_dd30_12m']*100:.2f}% | **{mc['p_dd30_12m']*100:.2f}%** | {mc['median_max_dd_pct']:.1f}% / {mc['p95_max_dd_pct']:.1f}% | {mc['breaker_trip_path_rate']*100:.2f}% |"
        )
    lines.append("")

    lines.append("### Stress 5 — Exchange Downtime (`6h` & `24h` Unhedged Freeze)")
    lines.append("")
    lines.append("| Candidate | `t_vol` `6h` PnL ($ / %) | `t_vol` `6h` End Net | `t_vol` `24h` PnL ($ / %) | `t_vol` `24h` End Net | Worst Rolling `24h` Start (UTC) | Worst `24h` Loss ($ / %) |")
    lines.append("| --- | ---: | ---: | ---: | ---: | --- | ---: |")
    for cid in ACTIVE_CANDIDATES:
        s5 = st["downtime"][cid]
        lines.append(
            f"| `{cid}` | {fmt_usdt(s5['peak_vol_6h']['window_pnl_usdt'])} / {s5['peak_vol_6h']['window_ret_pct']:+.2f}% | {fmt_usdt(s5['peak_vol_6h']['end_net_pnl_usdt'])} | "
            f"{fmt_usdt(s5['peak_vol_24h']['window_pnl_usdt'])} / {s5['peak_vol_24h']['window_ret_pct']:+.2f}% | {fmt_usdt(s5['peak_vol_24h']['end_net_pnl_usdt'])} | "
            f"`{s5['worst_24h']['start_utc'][:16]}Z` | {fmt_usdt(s5['worst_24h']['window_pnl_usdt'])} / {s5['worst_24h']['window_ret_pct']:+.2f}% |"
        )
    lines.append("")

    # Section 6: Selection Pass Criteria & Multiple Testing Ledger
    lines.append("---")
    lines.append("")
    lines.append("## 6. Selection Pass Gate, Cumulative DSR & `trials.parquet` Ledger (`measured`)")
    lines.append("")
    lines.append("| Candidate | `LogG>0 & NSR>0` | `P(DD≥30%)<5%` | `2× LogG>0` | `+1h LogG>0` | Breaker Test | Passes Gate? | Honesty Tag |")
    lines.append("| --- | :---: | :---: | :---: | :---: | :---: | :---: | --- |")
    for cid in ACTIVE_CANDIDATES:
        g = payload["pass_gate"][cid]
        lines.append(
            f"| `{cid}` | {'PASS' if g['c1_pos_1x'] else 'FAIL'} | {'PASS' if g['c2_dd_lt_5pct'] else 'FAIL'} | "
            f"{'PASS' if g['c3_2x_pos'] else 'FAIL'} | {'PASS' if g['c4_delay_pos'] else 'FAIL'} | "
            f"{'PASS' if g['c5_breaker_pass'] else 'FAIL'} | **`{'PASS' if g['passes_all'] else 'FAIL'}`** | **`{g['honesty_status']}`** |"
        )
    lines.append("")
    lines.append(f"- **Cumulative `trials.parquet` rows:** `{mt['trials_total_rows_before']}` → **`{mt['trials_total_rows_after']}`** (`+{mt['trials_rows_appended']}` rows: `54` Selection configs × `9` metrics, `phase = {mt['phase_tag']}`, `slice = selection`).")
    lines.append(f"- **Cumulative sanitized Selection `K_nominal`:** **`{mt['k_nominal_selection']}`** (`162 + 54`); with `P2`'s `7` Pre-training grid points: **`K_nominal_w_grid = {mt['k_nominal_w_grid']}`**.")
    lines.append(f"- **Empirical `K_eff`:** Phase 2+4 (`10k_1x`) = **`{mt['k_eff_p2_p4_10k']:.4f}`**, Phase 2+4 (all non-null) = **`{mt['k_eff_p2_p4_all']:.4f}`**, Phase 4 only (`10k_1x`) = **`{mt['k_eff_p4_10k']:.4f}`** *(entering Phase 3 `K_eff_10k = {mt['k_eff_entering_p3_10k']:.4f}`, `K_eff_all = {mt['k_eff_entering_p3_all']:.4f}`; Phase 3 ML hourly returns were not persisted to disk)*.")
    lines.append(f"- **`var_sr_hourly` (`K=216`):** `{mt['var_sr_hourly']:.6e}` → Hurdle **`SR_0_ann(K=216) = {mt['sr0_ann_k216']:+.4f}`** | **`SR_0_ann(K=223) = {mt['sr0_ann_k223']:+.4f}`**.")
    lines.append(f"- **Zero-survivorship note (`K_eff` sensitivity for `{lead['lead_candidate']}`):** `DSR(K_eff=5) = {mt['lead_dsr_keff_sens']['K=5']*100:.2f}%`, `DSR(K_eff=9) = {mt['lead_dsr_keff_sens']['K=9']*100:.2f}%`, `DSR(K=216) = {lead['dsr_k216_lead']*100:.2f}%`, `DSR(K=223) = {lead['dsr_k223_lead']*100:.2f}%`.")
    lines.append("")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 4 portfolio evaluation & 5 mandatory stress tests.")
    parser.add_argument("--output-dir", type=Path, default=PHASE4_DIR, help="Directory for phase4_results.json and phase4_report.md")
    parser.add_argument("--skip-trials-append", action="store_true", help="Do not append rows to research/trials.parquet")
    args = parser.parse_args()

    out_dir: Path = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    print("[1/7] Verifying Phase 4 prereg SHA-256 lock & loading unsealed panel...", flush=True)
    prereg_sha = verify_prereg_lock()
    panel, meta = load_panel_data()
    assert_unsealed(panel.ts_ms)
    nosurv_mat = load_alt5_nosurv_matrix(panel)
    panel_ns = make_nosurv_panel(panel, nosurv_mat)
    r2_feats = build_r2_features(panel)

    active_nf = panel.present & (~panel.is_frozen) & np.isfinite(panel.close) & (panel.close > 0.0) & (panel.contract_epoch >= 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_c = np.where(active_nf, np.log(panel.close), np.nan)
    r_1440h, valid_1440h = _rolling_epoch_log_ret(log_c, active_nf, panel.contract_epoch, 1440, min_active_frac=0.80)

    # RT-P2-01 check on 2022-03
    m2203 = np.flatnonzero(panel.months == "2022-03")
    march_top30_cnt = int(np.sum(panel.in_top30[m2203[0]])) if len(m2203) > 0 else 0
    march_alt5_ns_cnt = int(np.sum(panel_ns.in_alt5[m2203[0]])) if len(m2203) > 0 else 0
    assert march_top30_cnt == 30 and march_alt5_ns_cnt == 5, f"RT-P2-01 check failed: top30={march_top30_cnt}, alt5_ns={march_alt5_ns_cnt}"

    cov_cache: dict[tuple[int, tuple[int, ...]], np.ndarray] = {}

    # ------------------------------------------------------------------
    # STEP 2: P2 Pre-training vol calibration (ZERO Selection peeking!)
    # ------------------------------------------------------------------
    print("[2/7] Calibrating P2 sigma_target strictly on Pre-training ({0.08..0.20})...", flush=True)
    trk_10k = PRIMARY_TRACKS[0]
    p2_grid_rows: list[dict[str, Any]] = []
    for sig_val in P2_SIGMA_GRID:
        r_pre, _, _ = simulate_portfolio(
            panel, r2_feats, r_1440h, valid_1440h,
            "P2_e6_volcal_pretrain", trk_10k, "taker_1x", "pretrain", cov_cache,
            sigma_target=sig_val, mc_seed=SEED_P4_MC_DD, boot_seed=SEED_P4_STRESS,
        )
        feas = bool((r_pre["p_dd30_12m"] < 0.05) and (r_pre["max_gross_exposure_trade_time"] <= 1.0 + 1e-12))
        p2_grid_rows.append({
            "sigma_target": float(sig_val),
            "net_pnl_usdt": r_pre["net_pnl_usdt"],
            "net_log_growth_ann": r_pre["net_log_growth_ann"],
            "net_sharpe": r_pre["net_sharpe"],
            "realized_vol_ann": r_pre["realized_vol_ann"],
            "max_drawdown_pct": r_pre["max_drawdown_pct"],
            "p_dd30_12m": r_pre["p_dd30_12m"],
            "max_gross_exposure_trade_time": r_pre["max_gross_exposure_trade_time"],
            "max_gross_exposure_hourly": r_pre["max_gross_exposure_hourly"],
            "turnover_rt_per_yr": r_pre["turnover_rt_per_yr"],
            "feasible": feas,
        })
        print(f"    sigma={sig_val:.2f}: Pre LogG={r_pre['net_log_growth_ann']:+.4f}, P(DD>=30%)={r_pre['p_dd30_12m']*100:.2f}%, G_max={r_pre['max_gross_exposure_trade_time']:.3f}, feas={feas}", flush=True)

    feasible_rows = [row for row in p2_grid_rows if row["feasible"]]
    if feasible_rows:
        # Maximize net_log_growth_ann, ties broken by smallest sigma_target
        best_p2 = max(feasible_rows, key=lambda x: (x["net_log_growth_ann"], -x["sigma_target"]))
        p2_sigma_star = float(best_p2["sigma_target"])
        p2_fallback = False
    else:
        p2_sigma_star = 0.08
        p2_fallback = True
    print(f"  -> Frozen P2 sigma_target* = {p2_sigma_star:.2f} (fallback={p2_fallback})", flush=True)

    # ------------------------------------------------------------------
    # STEP 3: Run all 6 candidates x 3 primary tracks x 3 cost regimes (+ legacy alt5)
    # ------------------------------------------------------------------
    print("[3/7] Running P0-P5 across all primary tracks & legacy continuity track (Selection)...", flush=True)
    results_primary: list[dict[str, Any]] = []
    sel_returns: dict[tuple[str, str, str], np.ndarray] = {}
    primary_10k_diags: dict[str, dict[str, Any]] = {}
    primary_10k_res: dict[str, dict[str, Any]] = {}

    for trk in PRIMARY_TRACKS:
        pnl_use = panel_ns if trk["universe"] == "alt5_pit_nosurv" else panel
        for cr in COST_REGIMES:
            for cid in CANDIDATES:
                rec_d = (trk["track_id"] == "acct_10k_top30") and (cr == "taker_1x") and (cid != "P0_no_trade")
                res, rr, dg = simulate_portfolio(
                    pnl_use, r2_feats, r_1440h, valid_1440h, cid, trk, cr, "selection", cov_cache,
                    sigma_target=p2_sigma_star if cid == "P2_e6_volcal_pretrain" else SIGMA_TARGET_ANN,
                    record_diagnostics=rec_d,
                    mc_seed=SEED_P4_MC_DD + hash_id_to_int(f"{trk['track_id']}|{cr}|{cid}") % 10000,
                    boot_seed=SEED_P4_STRESS + hash_id_to_int(f"{trk['track_id']}|{cr}|{cid}") % 10000,
                )
                results_primary.append(res)
                sel_returns[(trk["track_id"], cr, cid)] = rr
                if rec_d:
                    primary_10k_diags[cid] = dg
                    primary_10k_res[cid] = res
                    print(f"    [10k 1x] {cid:22s}: Net={fmt_usdt(res['net_pnl_usdt']):>10s} LogG={res['net_log_growth_ann']:+.4f} NSR={res['net_sharpe']:+.4f} DD={res['max_drawdown_pct']:.2f}% P30={res['p_dd30_12m']*100:.2f}% Turn={res['turnover_rt_per_yr']:.1f}", flush=True)

    # Legacy acct_100_alt5 continuity check (informational only, excluded from K_nominal)
    results_legacy: list[dict[str, Any]] = []
    for cr in COST_REGIMES:
        for cid in CANDIDATES:
            res_l, _, _ = simulate_portfolio(
                panel, r2_feats, r_1440h, valid_1440h, cid, LEGACY_TRACK, cr, "selection", cov_cache,
                sigma_target=p2_sigma_star if cid == "P2_e6_volcal_pretrain" else SIGMA_TARGET_ANN,
                skip_mc_boot=(cr != "taker_1x"),
            )
            results_legacy.append(res_l)

    # Paired 168h block-bootstrap diffs vs P1_e6_base (acct_10k_top30, taker_1x)
    r_p1 = sel_returns[("acct_10k_top30", "taker_1x", "P1_e6_base")]
    paired_diffs_vs_p1: dict[str, Any] = {}
    for cid in ("P2_e6_volcal_pretrain", "P3_e6_e9b_blend", "P4_e6_e1b_blend", "P5_e6_e9_blend"):
        rc = sel_returns[("acct_10k_top30", "taker_1x", cid)]
        pd_b = paired_block_boot_p4(rc, r_p1, block_len=BLOCK_LEN_H, n_boot=N_BOOT, seed=SEED_P4_STRESS + hash_id_to_int(cid + "|pair") % 1000)
        paired_diffs_vs_p1[cid] = {
            "delta_logg": float(primary_10k_res[cid]["net_log_growth_ann"] - primary_10k_res["P1_e6_base"]["net_log_growth_ann"]),
            "delta_logg_ci_low": pd_b["delta_logg_ci_low"],
            "delta_logg_ci_high": pd_b["delta_logg_ci_high"],
            "p_delta_logg_gt0": pd_b["p_delta_logg_gt0"],
            "delta_nsr": float(primary_10k_res[cid]["net_sharpe"] - primary_10k_res["P1_e6_base"]["net_sharpe"]),
            "delta_nsr_ci_low": pd_b["delta_nsr_ci_low"],
            "delta_nsr_ci_high": pd_b["delta_nsr_ci_high"],
            "p_delta_nsr_gt0": pd_b["p_delta_nsr_gt0"],
        }

    # Informational sleeve diagnostics, P1 1.02x passive-drift trim, and P5 weekday sensitivity sweep
    sleeve_diagnostics = {
        cid: {
            "e1b_flat_days_pct": primary_10k_diags[cid]["e1b_flat_days_pct"],
            "sleeve_weight_corr_mean": primary_10k_diags[cid]["sleeve_weight_corr_mean"],
            "sleeve_return_corr": primary_10k_diags[cid]["sleeve_return_corr"],
        }
        for cid in ("P3_e6_e9b_blend", "P4_e6_e1b_blend", "P5_e6_e9_blend")
    }
    p1_trim_res, _, _ = simulate_portfolio(
        panel, r2_feats, r_1440h, valid_1440h, "P1_e6_base", trk_10k, "taker_1x", "selection", cov_cache,
        passive_trim_cap=1.02, skip_mc_boot=True
    )
    dow_names = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
    p5_dow_rows = []
    for d_i, d_nm in enumerate(dow_names):
        rd, _, _ = simulate_portfolio(
            panel, r2_feats, r_1440h, valid_1440h, "P5_e6_e9_blend", trk_10k, "taker_1x", "selection", cov_cache,
            e9_weekday=d_i, skip_mc_boot=True
        )
        p5_dow_rows.append({"day": d_nm, "net_pnl_usdt": rd["net_pnl_usdt"], "net_sharpe": rd["net_sharpe"], "net_log_growth_ann": rd["net_log_growth_ann"]})
    min_w = min(p5_dow_rows, key=lambda x: x["net_pnl_usdt"])
    max_w = max(p5_dow_rows, key=lambda x: x["net_pnl_usdt"])
    p5_weekday_diagnostic = {
        "rows": p5_dow_rows,
        "min_day": min_w["day"], "min_net_usdt": min_w["net_pnl_usdt"], "min_nsr": min_w["net_sharpe"],
        "max_day": max_w["day"], "max_net_usdt": max_w["net_pnl_usdt"], "max_nsr": max_w["net_sharpe"],
        "ratio_max_min": float(max_w["net_pnl_usdt"] / min_w["net_pnl_usdt"]) if min_w["net_pnl_usdt"] > 0 else float("inf"),
        "delta_nsr": float(max(x["net_sharpe"] for x in p5_dow_rows) - min(x["net_sharpe"] for x in p5_dow_rows)),
    }

    # ------------------------------------------------------------------
    # STEP 4: ALL 5 Mandatory Stress Tests (Selection, acct_10k_top30)
    # ------------------------------------------------------------------
    print("[4/7] Running ALL 5 mandatory stress tests on P1-P5...", flush=True)
    breaker_unit = run_breaker_unit_test()
    assert breaker_unit["status"] == "PASS"

    sel_s, sel_e = panel.sel_start_idx, panel.sel_end_idx
    t_steps_sel = sel_e - sel_s + 1

    # Equal-weighted active top30_pit market return & causal sigmas for Stress 4 & 5
    top30_sel = panel.in_top30[sel_s : sel_e + 1] & np.isfinite(panel.r_1h[sel_s : sel_e + 1])
    with np.errstate(invalid="ignore"):
        r_mkt_sel = np.nanmean(np.where(top30_sel, panel.r_1h[sel_s : sel_e + 1], np.nan), axis=1)
    r_mkt_sel = np.where(np.isfinite(r_mkt_sel), r_mkt_sel, 0.0)
    # Full-history mkt series for strictly causal 720h & 24h rolling vol
    t_all_mask = panel.in_top30 & np.isfinite(panel.r_1h)
    with np.errstate(invalid="ignore"):
        r_mkt_all = np.nanmean(np.where(t_all_mask, panel.r_1h, np.nan), axis=1)
    r_mkt_all = np.where(np.isfinite(r_mkt_all), r_mkt_all, 0.0)
    r_mkt_s = pd.Series(r_mkt_all)
    sigma_mkt_720 = r_mkt_s.rolling(720, min_periods=24).std(ddof=1).shift(1).to_numpy(dtype=np.float64)[sel_s : sel_e + 1]
    sigma_ew_24 = r_mkt_s.rolling(24, min_periods=12).std(ddof=1).to_numpy(dtype=np.float64)[sel_s : sel_e + 1]
    # Pick t_vol such that [t_vol, t_vol + 24) fits completely inside Selection
    valid_tv = np.where(np.isfinite(sigma_ew_24[: t_steps_sel - 24]), sigma_ew_24[: t_steps_sel - 24], -1.0)
    t_vol_step = int(np.argmax(valid_tv))
    t_vol_global = sel_s + t_vol_step
    t_vol_utc = datetime.fromtimestamp(int(panel.ts_ms[t_vol_global]) / 1000.0, tz=timezone.utc).isoformat()

    z_mkt_sel = np.where(np.isfinite(sigma_mkt_720) & (sigma_mkt_720 > 1e-12), r_mkt_sel / sigma_mkt_720, 0.0)
    tail_mask = np.abs(z_mkt_sel) > 2.0

    by_prim_lookup = {(r["track_id"], r["cost_regime"], r["candidate_id"]): r for r in results_primary}

    cost_stress: dict[str, Any] = {}
    delay_stress: dict[str, Any] = {}
    crash_stress: dict[str, Any] = {}
    corr1_stress: dict[str, Any] = {}
    downtime_stress: dict[str, Any] = {}

    for cid in ACTIVE_CANDIDATES:
        sig_t = p2_sigma_star if cid == "P2_e6_volcal_pretrain" else SIGMA_TARGET_ANN
        r1x = by_prim_lookup[("acct_10k_top30", "taker_1x", cid)]
        r2x = by_prim_lookup[("acct_10k_top30", "taker_2x", cid)]

        # Stress 1: 2x, 3x, exact break-even m*
        r3x, _, _ = simulate_portfolio(
            panel, r2_feats, r_1440h, valid_1440h, cid, trk_10k, "taker_3x", "selection", cov_cache,
            sigma_target=sig_t, taker_mult_override=3.0, skip_mc_boot=True
        )
        m_star = solve_breakeven_cost_mult(
            panel, r2_feats, r_1440h, valid_1440h, cid, trk_10k, cov_cache, sig_t,
            r1x["net_log_growth_ann"], r2x["net_log_growth_ann"], r3x["net_log_growth_ann"]
        )
        cost_stress[cid] = {
            "1x": {k: r1x[k] for k in ("net_pnl_usdt", "net_log_growth_ann", "net_sharpe", "max_drawdown_pct", "p_dd30_12m", "avg_cost_bps_rt")},
            "2x": {k: r2x[k] for k in ("net_pnl_usdt", "net_log_growth_ann", "net_sharpe", "max_drawdown_pct", "p_dd30_12m", "avg_cost_bps_rt")},
            "3x": {k: r3x[k] for k in ("net_pnl_usdt", "net_log_growth_ann", "net_sharpe", "max_drawdown_pct", "avg_cost_bps_rt")},
            "breakeven_m_star": m_star,
        }

        # Stress 2: +1h delayed fills
        r_del, _, _ = simulate_portfolio(
            panel, r2_feats, r_1440h, valid_1440h, cid, trk_10k, "taker_1x", "selection", cov_cache,
            sigma_target=sig_t, delay_1h=True, skip_mc_boot=True
        )
        delay_stress[cid] = {
            "net_pnl_usdt": r_del["net_pnl_usdt"],
            "net_log_growth_ann": r_del["net_log_growth_ann"],
            "net_sharpe": r_del["net_sharpe"],
            "max_drawdown_pct": r_del["max_drawdown_pct"],
            "turnover_rt_per_yr": r_del["turnover_rt_per_yr"],
            "delta_logg_vs_base": float(r_del["net_log_growth_ann"] - r1x["net_log_growth_ann"]),
            "delta_nsr_vs_base": float(r_del["net_sharpe"] - r1x["net_sharpe"]),
        }

        # Stress 3: -30% 1h flash crash at peak-long-exposure bar t*
        dg = primary_10k_diags[cid]
        g_long_pre = dg["diag_gross_long_pre"]
        # Pick peak long exposure step (exclude step 0 where nothing is held)
        t_star_step = int(np.argmax(g_long_pre[1:])) + 1
        t_star_global = sel_s + t_star_step
        r_cr, _, d_cr = simulate_portfolio(
            panel, r2_feats, r_1440h, valid_1440h, cid, trk_10k, "taker_1x", "selection", cov_cache,
            sigma_target=sig_t, crash_bar_global_t=t_star_global, crash_mult=0.70, skip_mc_boot=True
        )
        s_info = d_cr["shock_bar_info"]
        eq_c = d_cr["eq_curve"]
        eq_pre_shock = s_info["eq_before_usdt"]
        rec_steps = np.flatnonzero(eq_c[t_star_step + 1 :] >= eq_pre_shock)
        recovery_days = float(rec_steps[0] / 24.0) if len(rec_steps) > 0 else None
        crash_stress[cid] = {
            "shock_bar_global_t": t_star_global,
            "shock_bar_utc": s_info["shock_bar_utc"],
            "gross_long_at_tstar": float(g_long_pre[t_star_step]),
            "gross_net_at_tstar": float(dg["diag_gross_net_pre"][t_star_step]),
            "single_bar_pnl_usdt": s_info["single_bar_pnl_usdt"],
            "single_bar_ret_pct": s_info["single_bar_ret_pct"],
            "breaker_fired": s_info["breaker_fired"],
            "max_drawdown_pct": r_cr["max_drawdown_pct"],
            "final_net_pnl_usdt": r_cr["net_pnl_usdt"],
            "recovery_days": recovery_days,
        }

        # Stress 4: Correlation -> 1.0 (a) covariance stress + (b) 10,000-path synchronized tail-shock MC
        r_rho1, _, _ = simulate_portfolio(
            panel, r2_feats, r_1440h, valid_1440h, cid, trk_10k, "taker_1x", "selection", cov_cache,
            sigma_target=sig_t, rho_one=True, skip_mc_boot=True
        )
        # Synchronized tail-shock return series: whenever |z_mkt[t]| > 2.0, replace held coin return with (sigma_i/sigma_mkt)*r_mkt
        rr_base = sel_returns[("acct_10k_top30", "taker_1x", cid)]
        rr_tail = rr_base.copy()
        w_pre_list = dg["diag_w_pre_list"]
        non_price_arr = dg["diag_bar_non_price"]
        for step_i in range(1, t_steps_sel):
            if tail_mask[step_i] and sigma_mkt_720[step_i] > 1e-12:
                h_idx, w_arr = w_pre_list[step_i]
                if len(h_idx) > 0:
                    ti = sel_s + step_i
                    sig_i = panel.sigma_720[ti - 1, h_idx]
                    sig_i = np.where(np.isfinite(sig_i) & (sig_i > 0.0), sig_i, sigma_mkt_720[step_i])
                    r_sync = (sig_i / sigma_mkt_720[step_i]) * r_mkt_sel[step_i]
                    rr_tail[step_i] = float(np.sum(w_arr * r_sync) + non_price_arr[step_i])

        mc_tail = mc_dd_diagnostics(
            rr_tail, block_len=BLOCK_LEN_H, horizon_h=MC_HORIZON_H, n_paths=N_MC_PATHS,
            breaker_frac=DAILY_BREAKER_FRAC, seed=SEED_P4_MC_DD + hash_id_to_int(cid + "|tail") % 1000
        )
        corr1_stress[cid] = {
            "cov_stress": {
                "net_pnl_usdt": r_rho1["net_pnl_usdt"],
                "net_log_growth_ann": r_rho1["net_log_growth_ann"],
                "net_sharpe": r_rho1["net_sharpe"],
                "realized_vol_ann": r_rho1["realized_vol_ann"],
                "avg_gross_exposure": r_rho1["avg_gross_exposure"],
                "max_gross_exposure_trade_time": r_rho1["max_gross_exposure_trade_time"],
                "max_drawdown_pct": r_rho1["max_drawdown_pct"],
            },
            "base_p_dd30_12m": r1x["p_dd30_12m"],
            "tail_shock_mc": mc_tail,
        }

        # Stress 5: Exchange downtime (6h & 24h at peak sigma_EW(24) + worst rolling 24h window)
        r_dt6, rr_dt6, d_dt6 = simulate_portfolio(
            panel, r2_feats, r_1440h, valid_1440h, cid, trk_10k, "taker_1x", "selection", cov_cache,
            sigma_target=sig_t, downtime_window=(t_vol_global, t_vol_global + 6), skip_mc_boot=True
        )
        r_dt24, rr_dt24, d_dt24 = simulate_portfolio(
            panel, r2_feats, r_1440h, valid_1440h, cid, trk_10k, "taker_1x", "selection", cov_cache,
            sigma_target=sig_t, downtime_window=(t_vol_global, t_vol_global + 24), skip_mc_boot=True
        )
        # Find worst rolling 24h window on baseline equity curve
        eq_b = dg["eq_curve"]
        ret_24 = (eq_b[24 : t_steps_sel + 1] - eq_b[: t_steps_sel - 23]) / np.maximum(eq_b[: t_steps_sel - 23], 1e-12)
        w24_step = int(np.argmin(ret_24))
        w24_global = sel_s + w24_step
        r_w24, _, d_w24 = simulate_portfolio(
            panel, r2_feats, r_1440h, valid_1440h, cid, trk_10k, "taker_1x", "selection", cov_cache,
            sigma_target=sig_t, downtime_window=(w24_global, w24_global + 24), skip_mc_boot=True
        )
        eq_6 = d_dt6["eq_curve"]
        eq_24 = d_dt24["eq_curve"]
        eq_w24 = d_w24["eq_curve"]

        def _win_stats(eq_arr: np.ndarray, st_i: int, length: int) -> dict[str, Any]:
            e0 = float(eq_arr[st_i])
            e1 = float(eq_arr[st_i + length])
            seg = eq_arr[st_i : st_i + length + 1]
            pk = np.maximum.accumulate(seg)
            mdd = float(np.max(np.where(pk > 0.0, (pk - seg) / pk, 1.0)) * 100.0)
            return {
                "start_utc": datetime.fromtimestamp(int(panel.ts_ms[sel_s + st_i]) / 1000.0, tz=timezone.utc).isoformat(),
                "window_pnl_usdt": e1 - e0,
                "window_ret_pct": ((e1 - e0) / e0 * 100.0) if e0 > 0.0 else 0.0,
                "window_max_dd_pct": mdd,
            }

        ws6 = _win_stats(eq_6, t_vol_step, 6)
        ws6["end_net_pnl_usdt"] = r_dt6["net_pnl_usdt"]
        ws6["end_net_sharpe"] = r_dt6["net_sharpe"]
        ws24 = _win_stats(eq_24, t_vol_step, 24)
        ws24["end_net_pnl_usdt"] = r_dt24["net_pnl_usdt"]
        ws24["end_net_sharpe"] = r_dt24["net_sharpe"]
        wsw24 = _win_stats(eq_w24, w24_step, 24)
        wsw24["end_net_pnl_usdt"] = r_w24["net_pnl_usdt"]
        downtime_stress[cid] = {
            "peak_vol_6h": ws6,
            "peak_vol_24h": ws24,
            "worst_24h": wsw24,
        }
        print(f"    [stress] {cid:22s}: m*={m_star:.3f}x | +1h LogG={r_del['net_log_growth_ann']:+.4f} | crash={s_info['single_bar_ret_pct']:+.2f}% (brk={s_info['breaker_fired']}) | rho1_tail P30={mc_tail['p_dd30_12m']*100:.2f}% | worst24h={wsw24['window_ret_pct']:+.2f}%", flush=True)

    # ------------------------------------------------------------------
    # STEP 5: Track 5 — Smallest Viable Account Matrix
    # ------------------------------------------------------------------
    print("[5/7] Computing Smallest Viable Account Matrix (Order-Fit, Rebal, Fixed-Cost, sweep)...", flush=True)
    smallest_viable = compute_smallest_viable_matrix(
        panel, panel_ns, r2_feats, r_1440h, valid_1440h, cov_cache,
        primary_10k_diags, primary_10k_res, p2_sigma_star
    )

    # ------------------------------------------------------------------
    # STEP 6: Cumulative DSR, K_eff & Strict Honesty Gate
    # ------------------------------------------------------------------
    print("[6/7] Computing cumulative DSR(K=216), DSR(K=223), empirical K_eff & Pass Gate...", flush=True)
    # Load all 162 prior sanitized Selection net_sharpe values directly from trials.parquet
    prior_rows = pd.read_parquet(TRIALS_PARQUET).to_dict("records")
    assert len(prior_rows) == EXPECTED_TRIALS_BEFORE, f"Expected {EXPECTED_TRIALS_BEFORE} rows in trials.parquet, got {len(prior_rows)}"
    sanitized_prior_phases = {"phase2_round1_sanitized", "phase2_round2", "phase2_round3", "phase3_stage1"}
    prior_sr_hourly = [
        float(row["metric_value"]) / math.sqrt(HOURS_PER_YEAR)
        for row in prior_rows
        if row["phase"] in sanitized_prior_phases and row["slice"] == "selection" and row["metric_name"] == "net_sharpe"
    ]
    assert len(prior_sr_hourly) == K_NOMINAL_ENTERING, f"Expected {K_NOMINAL_ENTERING} prior Selection configs, got {len(prior_sr_hourly)}"

    p4_sr_hourly = [
        float(np.mean(rr) / np.std(rr, ddof=1)) if float(np.std(rr, ddof=1)) > 1e-15 else 0.0
        for rr in sel_returns.values()
    ]
    assert len(p4_sr_hourly) == 54, f"Expected 54 Phase 4 Selection configs, got {len(p4_sr_hourly)}"
    all_216_sr_hourly = prior_sr_hourly + p4_sr_hourly
    k_nominal = len(all_216_sr_hourly)  # 216
    k_nominal_w_grid = k_nominal + len(P2_SIGMA_GRID)  # 223
    var_sr_hourly = float(np.var(all_216_sr_hourly, ddof=1))

    # Empirical K_eff from post-fix Phase 2 rule-based returns + Phase 4 returns
    # (Phase 3 ML hourly returns were not persisted to disk; disclosed explicitly!)
    cov_r1: dict[Any, Any] = {}
    p2_sel_10k_1x: list[np.ndarray] = []
    p2_sel_all: list[np.ndarray] = []
    for trk in PRIMARY_TRACKS:
        pnl_u = panel_ns if trk["universe"] == "alt5_pit_nosurv" else panel
        trk_eff = dict(trk)
        if trk_eff["universe"] == "alt5_pit_nosurv":
            trk_eff["universe"] = "alt5_pit"
        for cr in COST_REGIMES:
            for eid in R1_EDGES:
                _, rr = m_r1.simulate_edge(pnl_u, eid, trk_eff, cr, "selection", cov_r1)
                if eid != "E0_no_trade":
                    p2_sel_all.append(rr)
                    if trk["track_id"] == "acct_10k_top30" and cr == "taker_1x":
                        p2_sel_10k_1x.append(rr)
            for eid in R2_EDGES:
                _, rr = m_r2.simulate_edge_r2(pnl_u, r2_feats, eid, trk_eff, cr, "selection", cov_cache, skip_stats=True)
                p2_sel_all.append(rr)
                if trk["track_id"] == "acct_10k_top30" and cr == "taker_1x":
                    p2_sel_10k_1x.append(rr)
            for eid in R3_EDGES:
                _, rr = m_r3.simulate_edge_r3(pnl_u, r2_feats, r_1440h, valid_1440h, eid, trk_eff, cr, "selection", cov_cache)
                p2_sel_all.append(rr)
                if trk["track_id"] == "acct_10k_top30" and cr == "taker_1x":
                    p2_sel_10k_1x.append(rr)

    p4_nonnull_10k = [sel_returns[("acct_10k_top30", "taker_1x", c)] for c in ACTIVE_CANDIDATES]
    p4_nonnull_all = [rr for (_, _, c), rr in sel_returns.items() if c != "P0_no_trade"]
    k_eff_p4_10k = _compute_k_eff(p4_nonnull_10k)
    k_eff_p2_p4_10k = _compute_k_eff(p2_sel_10k_1x + p4_nonnull_10k)
    k_eff_p2_p4_all = _compute_k_eff(p2_sel_all + p4_nonnull_all)

    # Pass gate & DSR attachment per candidate
    pass_gate: dict[str, Any] = {}
    for cid in ACTIVE_CANDIDATES:
        r1x = by_prim_lookup[("acct_10k_top30", "taker_1x", cid)]
        r2x = by_prim_lookup[("acct_10k_top30", "taker_2x", cid)]
        rd = delay_stress[cid]
        c1 = bool(r1x["net_log_growth_ann"] > 0.0 and r1x["net_sharpe"] > 0.0)
        c2 = bool(r1x["p_dd30_12m"] < 0.05)
        c3 = bool(r2x["net_log_growth_ann"] > 0.0)
        c4 = bool(rd["net_log_growth_ann"] > 0.0)
        c5 = bool(breaker_unit["status"] == "PASS")
        passes = c1 and c2 and c3 and c4 and c5
        pass_gate[cid] = {
            "c1_pos_1x": c1,
            "c2_dd_lt_5pct": c2,
            "c3_2x_pos": c3,
            "c4_delay_pos": c4,
            "c5_breaker_pass": c5,
            "passes_all": passes,
        }

    # Attach DSR metrics to EVERY primary result row
    for r in results_primary:
        rr = sel_returns[(r["track_id"], r["cost_regime"], r["candidate_id"])]
        d216 = _compute_dsr(rr, k_trials=k_nominal, var_sr_hourly=var_sr_hourly)
        d223 = _compute_dsr(rr, k_trials=k_nominal_w_grid, var_sr_hourly=var_sr_hourly)
        d_ke10 = _compute_dsr(rr, k_trials=max(1, int(round(k_eff_p2_p4_10k))), var_sr_hourly=var_sr_hourly)
        d_keall = _compute_dsr(rr, k_trials=max(1, int(round(k_eff_p2_p4_all))), var_sr_hourly=var_sr_hourly)
        psr1 = _psr_k1(rr)
        r["dsr_k216"] = float(d216["dsr"])
        r["dsr_k223"] = float(d223["dsr"])
        r["dsr_keff_10k"] = float(d_ke10["dsr"])
        r["dsr_keff_all"] = float(d_keall["dsr"])
        r["psr_k1"] = float(psr1)
        r["sr0_ann_k216"] = float(d216["sr_0_ann"])
        r["sr0_ann_k223"] = float(d223["sr_0_ann"])
        r["ret_skew"] = float(d216["skew"])
        r["ret_excess_kurt"] = float(d216["excess_kurt"])
        if r["candidate_id"] == "P0_no_trade":
            r["honesty_status"] = "NULL_BASELINE"
        elif d216["dsr"] < 0.50:
            r["honesty_status"] = "LOW_DSR_UNVALIDATED"
        else:
            r["honesty_status"] = "PASS_CANDIDATE" if pass_gate[r["candidate_id"]]["passes_all"] else "FAIL_STRESS_GATE"

    for cid in ACTIVE_CANDIDATES:
        pass_gate[cid]["honesty_status"] = by_prim_lookup[("acct_10k_top30", "taker_1x", cid)]["honesty_status"]

    # Pre-Phase-5 lead selection (prereg Sec 5.3)
    passing_cids = [c for c in ACTIVE_CANDIDATES if pass_gate[c]["passes_all"]]
    if not passing_cids:
        lead_cid = "P0_no_trade"
    else:
        best_cid = max(passing_cids, key=lambda c: by_prim_lookup[("acct_10k_top30", "taker_1x", c)]["net_log_growth_ann"])
        if best_cid != "P1_e6_base" and pass_gate["P1_e6_base"]["passes_all"]:
            p_gt0 = paired_diffs_vs_p1[best_cid]["p_delta_logg_gt0"]
            lead_cid = best_cid if p_gt0 >= 0.50 else "P1_e6_base"
        else:
            lead_cid = best_cid

    r_lead = by_prim_lookup[("acct_10k_top30", "taker_1x", lead_cid)]
    rr_lead = sel_returns[("acct_10k_top30", "taker_1x", lead_cid)]
    lead_dsr_sens = {
        f"K={k}": float(_compute_dsr(rr_lead, k_trials=k, var_sr_hourly=var_sr_hourly)["dsr"])
        for k in (1, 5, 6, 8, 9, 10, k_nominal, k_nominal_w_grid)
    }
    sr0_ann_k216 = float(by_prim_lookup[("acct_10k_top30", "taker_1x", "P1_e6_base")]["sr0_ann_k216"])
    sr0_ann_k223 = float(by_prim_lookup[("acct_10k_top30", "taker_1x", "P1_e6_base")]["sr0_ann_k223"])

    # ------------------------------------------------------------------
    # STEP 7: Write JSON, Markdown Report & Append trials.parquet (last!)
    # ------------------------------------------------------------------
    print("[7/7] Writing phase4_results.json, phase4_report.md & appending trials.parquet...", flush=True)
    phase_tag = "phase4_portfolio"
    rows_to_append: list[dict[str, Any]] = []
    date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    trial_num = EXPECTED_TRIALS_BEFORE
    metric_order = (
        "net_log_growth_ann",
        "net_sharpe",
        "gross_sharpe",
        "net_pnl_usdt",
        "max_drawdown_pct",
        "p_dd30_12m",
        "turnover_rt_per_yr",
        "avg_cost_bps_rt",
        "dsr_running",
    )
    for r in results_primary:
        notes_str = (
            f"phase={phase_tag};cost_regime={r['cost_regime']};sigma_tgt={r['sigma_target']:.2f};"
            f"K_nominal_sel={k_nominal};K_w_grid={k_nominal_w_grid};"
            f"dsr_k223={r['dsr_k223']:.4f};psr_k1={r['psr_k1']:.4f};"
            f"K_eff_p2p4_10k={k_eff_p2_p4_10k:.2f};K_eff_p2p4_all={k_eff_p2_p4_all:.2f};"
            f"be_sr_log={r['be_sr_log']:.4f};realized_vol={r['realized_vol_ann']:.4f};fill_fb_pct={r['fill_fallback_pct']:.4f}"
        )
        m_vals = {
            "net_log_growth_ann": (r["net_log_growth_ann"], "", ""),
            "net_sharpe": (r["net_sharpe"], f"{r['net_sharpe_ci_low']:.4f}" if r["candidate_id"] != "P0_no_trade" else "", f"{r['net_sharpe_ci_high']:.4f}" if r["candidate_id"] != "P0_no_trade" else ""),
            "gross_sharpe": (r["gross_sharpe"], "", ""),
            "net_pnl_usdt": (r["net_pnl_usdt"], "", ""),
            "max_drawdown_pct": (r["max_drawdown_pct"], "", ""),
            "p_dd30_12m": (r["p_dd30_12m"], "", ""),
            "turnover_rt_per_yr": (r["turnover_rt_per_yr"], "", ""),
            "avg_cost_bps_rt": (r["avg_cost_bps_rt"], "", ""),
            "dsr_running": (r["dsr_k216"], "", ""),
        }
        for mn in metric_order:
            trial_num += 1
            mv, cil, cih = m_vals[mn]
            rows_to_append.append({
                "trial_id": f"P4PF-{trial_num:04d}",
                "phase": phase_tag,
                "date_utc": date_str,
                "author": "portfolio_execution",
                "variant_name": f"{r['candidate_id']}|{r['cost_regime']}",
                "universe": r["universe"],
                "account_size_usdt": int(round(r["account_size_usdt"])),
                "slice": "selection",
                "metric_name": mn,
                "metric_value": f"{float(mv):.6f}",
                "ci_low": cil,
                "ci_high": cih,
                "status": r["honesty_status"],
                "notes": notes_str,
                "code_ref": "research/phase4/run_phase4_portfolio.py",
            })

    assert len(rows_to_append) == 486, f"Expected 486 rows to append, got {len(rows_to_append)}"
    trials_after = EXPECTED_TRIALS_BEFORE if args.skip_trials_append else (EXPECTED_TRIALS_BEFORE + len(rows_to_append))

    payload: dict[str, Any] = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": float(time.time() - t_start),
        "prereg_sha256": prereg_sha,
        "seeds": {"SEED_P4_STRESS": SEED_P4_STRESS, "SEED_P4_MC_DD": SEED_P4_MC_DD},
        "meta": {
            "max_open_time_ms": int(meta["max_open_time_ms"]),
            "max_open_time_utc": meta["max_open_time_utc"],
            "sealed_cutoff_ms": int(meta["sealed_cutoff_ms"]),
            "corrupt_pbar_replaced_count": int(meta.get("corrupt_pbar_replaced_count", 0)),
            "march_2022_top30_count": march_top30_cnt,
            "march_2022_alt5_nosurv_count": march_alt5_ns_cnt,
        },
        "p2_pretrain_calibration": {
            "sigma_star": p2_sigma_star,
            "fallback_used": p2_fallback,
            "grid": p2_grid_rows,
        },
        "lead_selection": {
            "lead_candidate": lead_cid,
            "honesty_tag": r_lead["honesty_status"],
            "dsr_k216_lead": r_lead["dsr_k216"],
            "dsr_k223_lead": r_lead["dsr_k223"],
            "psr_k1_lead": r_lead["psr_k1"],
            "passing_candidates": passing_cids,
        },
        "multiple_testing": {
            "phase_tag": phase_tag,
            "k_nominal_entering": K_NOMINAL_ENTERING,
            "k_nominal_phase4": 54,
            "k_nominal_selection": k_nominal,
            "k_nominal_w_grid": k_nominal_w_grid,
            "k_eff_p4_10k": k_eff_p4_10k,
            "k_eff_p2_p4_10k": k_eff_p2_p4_10k,
            "k_eff_p2_p4_all": k_eff_p2_p4_all,
            "k_eff_entering_p3_10k": 5.1225,
            "k_eff_entering_p3_all": 8.4415,
            "var_sr_hourly": var_sr_hourly,
            "sr0_ann_k216": sr0_ann_k216,
            "sr0_ann_k223": sr0_ann_k223,
            "lead_dsr_keff_sens": lead_dsr_sens,
            "trials_total_rows_before": EXPECTED_TRIALS_BEFORE,
            "trials_rows_appended": 0 if args.skip_trials_append else len(rows_to_append),
            "trials_total_rows_after": trials_after,
        },
        "pass_gate": pass_gate,
        "paired_diffs_vs_p1": paired_diffs_vs_p1,
        "sleeve_diagnostics": sleeve_diagnostics,
        "p1_passive_trim_102": p1_trim_res,
        "p5_weekday_diagnostic": p5_weekday_diagnostic,
        "stress_tests": {
            "breaker_unit_test": breaker_unit,
            "cost_stress": cost_stress,
            "delay_1h": delay_stress,
            "flash_crash": crash_stress,
            "corr_one": corr1_stress,
            "corr1_meta": {
                "n_tail_bars": int(np.sum(tail_mask)),
                "n_total_bars": int(t_steps_sel),
                "pct_tail_bars": float(np.mean(tail_mask) * 100.0),
            },
            "downtime": downtime_stress,
            "downtime_meta": {
                "t_vol_global": t_vol_global,
                "t_vol_step": t_vol_step,
                "t_vol_utc": t_vol_utc,
                "t_vol_sigma24_pct": float(sigma_ew_24[t_vol_step] * 100.0),
            },
        },
        "smallest_viable_account": smallest_viable,
        "results_primary": results_primary,
        "results_info_legacy_alt5": results_legacy,
    }

    json_path = out_dir / "phase4_results.json"
    rep_path = out_dir / "phase4_report.md"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_report(payload, rep_path)

    if not args.skip_trials_append:
        # Strict final check right before appending!
        cur_n = count_trials_rows(TRIALS_PARQUET)
        assert cur_n == EXPECTED_TRIALS_BEFORE, f"Refusing append: expected {EXPECTED_TRIALS_BEFORE} rows, got {cur_n}"
        append_trials_rows(rows_to_append, TRIALS_PARQUET)
        # Post-append sanity check
        after_n = count_trials_rows(TRIALS_PARQUET)
        assert after_n == EXPECTED_TRIALS_BEFORE + 486, f"Post-append count mismatch: {after_n}"
        print(f"  -> Appended 486 rows to {TRIALS_PARQUET} (total data rows now {after_n})", flush=True)
    else:
        print("  -> --skip-trials-append set; trials.parquet untouched.", flush=True)

    print(f"DONE in {time.time() - t_start:.1f}s. Lead={lead_cid} ({r_lead['honesty_status']}, DSR_216={r_lead['dsr_k216']*100:.2f}%).", flush=True)
    print(f"  JSON:   {json_path}", flush=True)
    print(f"  Report: {rep_path}", flush=True)


if __name__ == "__main__":
    main()
