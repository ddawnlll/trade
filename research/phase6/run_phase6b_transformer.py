"""Phase 6 Stage 6B — PyTorch Causal Transformer (T1-T4) at 1x and 5x Leverage.

Strictly implements locked ``research/phase6/phase6_preregistration.md``
(SHA-256 verified against ``research/phase6/phase6_preregistration.sha256`` at runtime).

Locked 8 Stage 6B variants (zero Selection tuning, zero OI, single locked seed):
  - T1_xf_q_s12 / T1_xf_q_lev5x_s60:       Pinball Quantile Forecast (26,901 params)
  - T2_xf_pt_s12 / T2_xf_pt_lev5x_s60:     Direct L_log Policy warm-started from T1 (26,241 params)
  - T3_xf_cont_s12 / T3_xf_cont_lev5x_s60: Weekly Online Continual from T2 (slow EMA alpha=0.25)
  - T4_xf_res_s12 / T4_xf_res_lev5x_s60:   Zero-Init E6-Residual Policy (step 0 == E6 exactly)

Concurrency safety:
  - Supports ``--skip-trials-append`` + ``--pending-trials-out`` so Stage 6B NEVER
    writes to ``research/trials.parquet`` concurrently with Stage 6A.
  - Emits exact 432 ready-to-append rows (IDs P6B-3808..P6B-4239, exact 15-column
    schema from ``research.pipeline.artifacts``).

Research code only — no live orders, no exchange keys, no real money.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.phase2.run_phase2_edges import (
    BLOCK_LEN_H,
    FIXED_COSTS_MONTHLY,
    HOURS_PER_MONTH,
    HOURS_PER_YEAR,
    MC_HORIZON_H,
    N_BOOT,
    N_MC_PATHS,
    PANEL_DIR,
    TRIALS_PARQUET,
    PanelData,
    _circular_block_boot_sharpe,
    _compute_cost_arrays_1x,
    _compute_dsr,
    hash_id_to_int,
    load_panel_data,
)
from research.phase2.run_phase2_postfix_check import load_alt5_nosurv_matrix, make_nosurv_panel
from research.phase2.run_phase2_round2 import KAPPA_B_R2, R2Features, _get_sigma_r2_ann, build_r2_features
from research.phase4.run_phase4_portfolio import _psr_k1, mc_dd_diagnostics, paired_block_boot_p4
from research.phase4b.run_phase4b_leverage_rr import (
    DAILY_BREAKER_FRAC,
    LIQ_CLEARANCE_FEE,
    _buffer_delta,
    _cost_mult,
    build_tail_shock_market,
    check_cross_margin_liquidation,
    compute_exit_cost_components,
    compute_symbol_mmr_array,
    round_portfolio_gmax,
    vol_norm_gmax,
)
from research.pipeline.artifacts import TRIALS_COLUMNS, normalise_trials_frame, write_parquet_atomic
from research.pipeline.costs import summarize_net_pnl
from research.pipeline.execution import DailyLossBreaker
from research.pipeline.splits import HOUR_MS, SEALED_CUTOFF_MS, assert_unsealed
from research.pipeline.transformer_model import (
    EXPECTED_BACKBONE_PARAMS,
    EXPECTED_SCALAR_TOTAL_PARAMS,
    EXPECTED_T1_TOTAL_PARAMS,
    HORIZONS_P6,
    IN_DIM_P6,
    MAX_MISSING_FEATS_QUERY,
    QUANTILES_P6,
    SEED_P6_TORCH,
    SEQ_LEN_P6,
    CausalTradingTransformer,
    build_features_22,
    init_zero_residual_head,
)

# ---------------------------------------------------------------------------
# Locked Phase 6B Constants (phase6_preregistration.md)
# ---------------------------------------------------------------------------
PHASE6_DIR = Path(__file__).resolve().parent
PREREG_PATH = PHASE6_DIR / "phase6_preregistration.md"
PREREG_SHA_PATH = PHASE6_DIR / "phase6_preregistration.sha256"
PHASE4B_RESULTS_JSON = ROOT / "research" / "phase4b" / "phase4b_results.json"
PHASE4_RESULTS_JSON = ROOT / "research" / "phase4" / "phase4_results.json"
CHECKPOINTS_DIR = PHASE6_DIR / "checkpoints"

SEED_P6_BOOT: int = 20260602
SEED_P6_MC_DD: int = 20260603

# Training hyperparameters (exact locked values from prereg Sec 4.3)
SIGMA_ANN_FLOOR: float = 0.10
SIGMA_1H_FLOOR: float = SIGMA_ANN_FLOOR / math.sqrt(HOURS_PER_YEAR)

T1_STRIDE_H: int = 12
T1_BATCH_SIZE: int = 256
T1_EPOCHS: int = 6
T1_LR: float = 1e-3
T1_WD: float = 1e-2
GRAD_CLIP: float = 1.0

POLICY_CHUNK_DAYS: int = 32
POLICY_EPOCHS: int = 10
POLICY_LR: float = 3e-4
POLICY_WD: float = 1e-2
POLICY_EPS_C: float = 1e-4
POLICY_M_COST: float = 1.5
POLICY_LAMBDA_VAR: float = 0.5
POLICY_G_MAX: float = 1.0

T3_STEPS_PER_WEEK: int = 6
T3_LR: float = 1e-4
T3_WD: float = 1e-2
T3_L2_ANCHOR: float = 1e-3
T3_EMA_ALPHA: float = 0.25
T3_HALF_LIFE_DAYS: float = 30.0
T3_MATURITY_LAG_H: int = 26

T4_RES_SCALE: float = 0.50
T4_BETA_RES: float = 0.05

# Ledger & multiple-testing constants (prereg Sec 6)
TRIAL_ID_START_NUM: int = 3808  # P6B-3808..P6B-4239 (432 rows)
EXPECTED_ROWS_APPEND: int = 432
K_NOMINAL_EXITING: int = 354
K_AUDIT_EXITING: int = 361
PHASE_TAG_6B: str = "phase6b_transformer"

# Promotion gate anchors (prereg Sec 1.3 & 5.2, measured Selection acct_10k_top30 taker_1x)
P1_LOGG_10K: float = 0.1524
P1_NSR_10K: float = 1.1590
L3_LOGG_10K: float = 0.6634
L3_NSR_10K: float = 1.2978
BAR_A_SEL_MONTHLY_PCT: float = 10.0
BAR_A_SEL_LOGG: float = 1.1437
BAR_A_PRE_MONTHLY_PCT: float = 3.0
BAR_A_PRE_LOGG: float = 0.3547
MAX_P_DD30_GATE: float = 0.05

# Phase 3 tabular ML anchors (prereg Sec 1.3, Selection acct_10k_top30 taker_1x)
PHASE3_ML_ANCHORS: dict[str, dict[str, float]] = {
    "M1_ridge_14": {"net_pnl_usdt": -1631.43, "ann_log_growth": -0.1508, "net_sharpe": -1.0373, "max_dd_pct": 17.94, "p_dd30": 0.1666, "taker_2x_logg": -0.1842},
    "M2_ridge_18": {"net_pnl_usdt": -1198.60, "ann_log_growth": -0.1081, "net_sharpe": -0.7213, "max_dd_pct": 14.96, "p_dd30": 0.0857, "taker_2x_logg": -0.1922},
    "M3_lgbm_14":  {"net_pnl_usdt": -2027.16, "ann_log_growth": -0.1919, "net_sharpe": -1.3630, "max_dd_pct": 26.35, "p_dd30": 0.2339, "taker_2x_logg": -0.3194},
    "M4_lgbm_18":  {"net_pnl_usdt": -731.07,  "ann_log_growth": -0.0643, "net_sharpe": -0.4006, "max_dd_pct": 17.16, "p_dd30": 0.0365, "taker_2x_logg": -0.2141},
}

VARIANTS: tuple[str, ...] = (
    "T1_xf_q_s12",
    "T1_xf_q_lev5x_s60",
    "T2_xf_pt_s12",
    "T2_xf_pt_lev5x_s60",
    "T3_xf_cont_s12",
    "T3_xf_cont_lev5x_s60",
    "T4_xf_res_s12",
    "T4_xf_res_lev5x_s60",
)

VARIANT_CFG: dict[str, dict[str, Any]] = {
    "T1_xf_q_s12":          {"arm": "T1", "mode": "1x", "sigma_target": 0.12, "g_max": 1.0},
    "T1_xf_q_lev5x_s60":    {"arm": "T1", "mode": "5x", "sigma_target": 0.60, "g_max": 5.0},
    "T2_xf_pt_s12":         {"arm": "T2", "mode": "1x", "sigma_target": 0.12, "g_max": 1.0},
    "T2_xf_pt_lev5x_s60":   {"arm": "T2", "mode": "5x", "sigma_target": 0.60, "g_max": 5.0},
    "T3_xf_cont_s12":       {"arm": "T3", "mode": "1x", "sigma_target": 0.12, "g_max": 1.0},
    "T3_xf_cont_lev5x_s60": {"arm": "T3", "mode": "5x", "sigma_target": 0.60, "g_max": 5.0},
    "T4_xf_res_s12":        {"arm": "T4", "mode": "1x", "sigma_target": 0.12, "g_max": 1.0},
    "T4_xf_res_lev5x_s60":  {"arm": "T4", "mode": "5x", "sigma_target": 0.60, "g_max": 5.0},
}

TRACKS: tuple[dict[str, Any], ...] = (
    {"track_id": "acct_10k_top30", "equity": 10_000.0, "universe": "top30_pit"},
    {"track_id": "acct_1k_top30", "equity": 1_000.0, "universe": "top30_pit"},
    {"track_id": "acct_100_alt5_nosurv", "equity": 100.0, "universe": "alt5_pit_nosurv"},
)

COST_REGIMES: tuple[str, ...] = ("taker_1x", "taker_2x")


# ---------------------------------------------------------------------------
# Determinism, Prereg Lock & Data Loading (ZERO OI!)
# ---------------------------------------------------------------------------
def set_locked_determinism() -> None:
    torch.set_num_threads(6)
    torch.manual_seed(SEED_P6_TORCH)
    random.seed(SEED_P6_TORCH)
    np.random.seed(SEED_P6_TORCH)
    torch.use_deterministic_algorithms(True)


def verify_prereg_lock() -> str:
    expected = PREREG_SHA_PATH.read_text(encoding="utf-8").strip().split()[0].upper()
    actual = hashlib.sha256(PREREG_PATH.read_bytes()).hexdigest().upper()
    if actual != expected:
        raise RuntimeError(f"Phase 6 prereg SHA-256 mismatch: actual={actual} expected={expected}")
    return actual


def load_extra_panel_columns_no_oi(panel: PanelData) -> dict[str, np.ndarray]:
    """Load strictly non-OI columns required for 22 causal features."""
    t_len, n_sym = panel.present.shape
    ts_min = int(panel.ts_ms[0])

    col_names = [
        "trades",
        "time_to_next_funding",
        "quote_volume",
        "taker_buy_quote_volume",
        "premium_close",
        "funding_interval_h",
    ]
    # Hard zero-OI invariant
    assert not any("open_interest" in c.lower() or c.lower() == "oi" for c in col_names)
    out = {c: np.full((t_len, n_sym), np.nan, dtype=np.float64) for c in col_names}
    read_cols = ["open_time_ms", "symbol"] + col_names

    for pq_name in ("warmup_2020_12.parquet", "hourly_panel.parquet"):
        df = pd.read_parquet(PANEL_DIR / pq_name, columns=read_cols)
        assert_unsealed(df["open_time_ms"])
        max_ts = int(df["open_time_ms"].max())
        assert max_ts < SEALED_CUTOFF_MS, f"Sealed cutoff violated in {pq_name}: {max_ts}"
        t_idx = ((df["open_time_ms"].to_numpy(dtype=np.int64) - ts_min) // HOUR_MS).astype(np.int64)
        s_idx = df["symbol"].map(panel.sym_to_idx)
        valid = s_idx.notna().to_numpy()
        ti = t_idx[valid]
        si = s_idx[valid].to_numpy(dtype=np.int64)
        for c in col_names:
            out[c][ti, si] = df[c].to_numpy(dtype=np.float64)[valid]

    return out


# ---------------------------------------------------------------------------
# E6 Signal Matrix & Targets
# ---------------------------------------------------------------------------
def compute_e6_signal_matrix(panel: PanelData, r2: R2Features) -> np.ndarray:
    """Compute exact (T, N) E6 signal matrix (NaN wherever ineligible)."""
    sig720 = panel.sigma_720
    ok = (
        panel.tradable
        & (~panel.is_frozen)
        & np.isfinite(panel.sigma_ann)
        & np.isfinite(sig720)
        & (sig720 > 0.0)
        & panel.valid_72h
        & panel.valid_168h
        & panel.valid_336h
        & r2.valid_720h
    )
    out = np.full(panel.close.shape, np.nan, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        s = 0.25 * (
            np.tanh(panel.r_72h / (sig720 * math.sqrt(72.0)))
            + np.tanh(panel.r_168h / (sig720 * math.sqrt(168.0)))
            + np.tanh(panel.r_336h / (sig720 * math.sqrt(336.0)))
            + np.tanh(r2.r_720h / (sig720 * math.sqrt(720.0)))
        )
    out[ok] = s[ok]
    return out


def compute_t1_targets(panel: PanelData) -> np.ndarray:
    """Compute normalized p_bar_5m forward log-return targets (T, N, 3) for H={1, 4, 24}h.

    y_{t,h} = ln(p_bar_5m[t+h] / p_bar_5m[t]) / (sigma_1h_floored[t] * sqrt(h))
    where sigma_1h_floored = max(sigma_720, 0.10 / sqrt(8760)).
    """
    t_len, n_sym = panel.close.shape
    pb = panel.p_bar_5m
    ep = panel.contract_epoch
    sig_fl = np.maximum(panel.sigma_720, SIGMA_1H_FLOOR)
    y = np.full((t_len, n_sym, len(HORIZONS_P6)), np.nan, dtype=np.float32)

    for h_i, h in enumerate(HORIZONS_P6):
        if t_len <= h:
            continue
        with np.errstate(divide="ignore", invalid="ignore"):
            den = sig_fl[:-h] * math.sqrt(float(h))
            val = np.log(pb[h:] / pb[:-h]) / den
        ok = (
            np.isfinite(pb[:-h])
            & np.isfinite(pb[h:])
            & (pb[:-h] > 0.0)
            & (pb[h:] > 0.0)
            & np.isfinite(panel.sigma_720[:-h])
            & (panel.sigma_720[:-h] > 0.0)
            & (ep[:-h] >= 0)
            & (ep[:-h] == ep[h:])
        )
        # Ensure contiguous same-epoch across entire [t, t+h] window
        for k in range(1, h):
            ok &= (ep[:-h] == ep[k : t_len - h + k])
        y[:-h, :, h_i] = np.where(ok, val, np.nan).astype(np.float32)
    return y


def compute_daily_panel_data(
    panel: PanelData,
    x_std: np.ndarray,
    missing_count: np.ndarray,
    e6_mat: np.ndarray,
) -> dict[str, Any]:
    """Precompute daily 00:00Z cross-sectional tensors for fast policy training/eval.

    For each daily 00:00Z index ``d``:
      - ``active_mask[k, i]``: eligible tradable top30_pit symbol at bar ``d`` with
        ``missing_count[d, i] <= 5`` and finite ``sigma_720``.
      - ``r24[k, i]``: realized 24h ``p_bar_5m`` log return ``ln(p_bar_5m[d+24] / p_bar_5m[d])``
        within same ``contract_epoch``.
      - ``f24[k, i]``: cumulative 24h funding rate over bars ``d+1 .. d+24``
        (paid by longs when positive, so long net return is ``r24 - f24``).
      - ``c1w[k, i]``: actual one-way per-coin VIP 0 cost at bar ``d``.
      - ``target_end_ts_ms[k]``: ``panel.ts_ms[d + 24]`` (strict maturity timestamp!).
    """
    t_len, n_sym = panel.close.shape
    day_idxs = np.flatnonzero(panel.is_day_00)
    # Keep days with full L=64 causal lookback
    day_idxs = day_idxs[day_idxs >= SEQ_LEN_P6 - 1]
    n_days = len(day_idxs)

    # Pre-cache (n_days, n_sym, L, 22) float32 windows in RAM (fast CPU training!)
    # Size check: ~1080 * 60 * 64 * 22 * 4 bytes ~ 365 MB; keep compact via gather only for active coins or top30!
    # Wait: even better, only cache day_idxs >= pretrain_start_idx (~1080 days). On 50-60 symbols: ~300 MB.
    day_idxs = day_idxs[day_idxs >= panel.pretrain_start_idx]
    n_days = len(day_idxs)

    in_top30_day = panel.in_top30[day_idxs]
    active_base = (
        panel.present[day_idxs]
        & (~panel.is_frozen[day_idxs])
        & (panel.contract_epoch[day_idxs] >= 0)
        & (missing_count[day_idxs] <= MAX_MISSING_FEATS_QUERY)
        & np.isfinite(panel.sigma_720[day_idxs])
        & (panel.sigma_720[day_idxs] > 0.0)
    )

    r24 = np.zeros((n_days, n_sym), dtype=np.float32)
    f24 = np.zeros((n_days, n_sym), dtype=np.float32)
    c1w = np.zeros((n_days, n_sym), dtype=np.float32)
    has_label = np.zeros((n_days, n_sym), dtype=bool)
    e6_day = np.where(np.isfinite(e6_mat[day_idxs]), e6_mat[day_idxs], 0.0).astype(np.float32)
    e6_valid_day = np.isfinite(e6_mat[day_idxs])
    target_end_idx = np.minimum(day_idxs + 24, t_len - 1)
    target_end_ts_ms = panel.ts_ms[target_end_idx]

    pb = panel.p_bar_5m
    ep = panel.contract_epoch
    f_ev = np.where(panel.funding_settles & np.isfinite(panel.funding_event_rate), panel.funding_event_rate, 0.0)

    # Prefix sum for fast cumulative 24h funding
    f_cs = np.vstack([np.zeros((1, n_sym), dtype=np.float64), np.cumsum(f_ev, axis=0, dtype=np.float64)])

    for k, d in enumerate(day_idxs):
        # One-way cost at bar d for all symbols
        all_idx = np.arange(n_sym, dtype=np.int64)
        c1w[k] = _compute_cost_arrays_1x(panel, int(d), all_idx).astype(np.float32)
        if d + 24 < t_len:
            p0 = pb[d]
            p1 = pb[d + 24]
            same_ep = (ep[d] >= 0) & (ep[d] == ep[d + 24])
            # Check entire 24h span doesn't cross epoch
            for step in range(1, 24):
                same_ep &= (ep[d] == ep[d + step])
            ok = same_ep & np.isfinite(p0) & np.isfinite(p1) & (p0 > 0.0) & (p1 > 0.0)
            with np.errstate(divide="ignore", invalid="ignore"):
                rr = np.where(ok, np.log(p1 / p0), 0.0)
            r24[k] = rr.astype(np.float32)
            # Funding settled over (d, d+24] = bars d+1 .. d+24
            f24[k] = (f_cs[d + 25] - f_cs[d + 1]).astype(np.float32)
            has_label[k] = ok

    # Pre-train / Selection day index masks (strictly zero leakage across Purge Gap 1)
    purge1_start_ms = int(panel.ts_ms[panel.sel_start_idx]) - 24 * HOUR_MS
    pre_day_mask = (day_idxs >= panel.pretrain_start_idx) & (day_idxs <= panel.pretrain_end_idx) & (target_end_ts_ms < purge1_start_ms)
    sel_day_mask = (day_idxs >= panel.sel_start_idx) & (day_idxs <= panel.sel_end_idx)

    # Check exact memory footprint before caching all daily windows
    # x_std shape: (T, N, 22) float32; caching per day only when requested via helper avoids duplication
    return {
        "day_idxs": day_idxs,
        "day_ts_ms": panel.ts_ms[day_idxs],
        "target_end_idx": target_end_idx,
        "target_end_ts_ms": target_end_ts_ms,
        "in_top30": in_top30_day,
        "active_base": active_base,
        "train_mask": in_top30_day & active_base & has_label,
        "e6_day": e6_day,
        "e6_valid_day": e6_valid_day,
        "r24": r24,
        "f24": f24,
        "c1w": c1w,
        "has_label": has_label,
        "pre_day_mask": pre_day_mask,
        "sel_day_mask": sel_day_mask,
    }


def extract_windows_batch(x_std: np.ndarray, t_arr: np.ndarray, s_arr: np.ndarray, seq_len: int = SEQ_LEN_P6) -> torch.Tensor:
    """Gather (B, seq_len, 22) float32 causal windows ending at (t_arr[b], s_arr[b]) inclusive."""
    offsets = np.arange(-seq_len + 1, 1, dtype=np.int64)  # [-63, ..., 0]
    t_grid = t_arr[:, None] + offsets[None, :]
    s_grid = np.broadcast_to(s_arr[:, None], t_grid.shape)
    return torch.from_numpy(x_std[t_grid, s_grid])


def build_daily_windows_cache(x_std: np.ndarray, day_idxs: np.ndarray, train_mask: np.ndarray, pre_day_indices: np.ndarray) -> dict[int, tuple[np.ndarray, torch.Tensor]]:
    """Cache (s_valid, X_win[n_valid, L, 22]) per daily index for super-fast policy epochs."""
    cache: dict[int, tuple[np.ndarray, torch.Tensor]] = {}
    offsets = np.arange(-SEQ_LEN_P6 + 1, 1, dtype=np.int64)
    for k in pre_day_indices:
        s_valid = np.flatnonzero(train_mask[k])
        if len(s_valid) == 0:
            continue
        d = int(day_idxs[k])
        t_grid = d + offsets[None, :]
        s_grid = s_valid[:, None]
        xw = torch.from_numpy(x_std[t_grid, s_grid].copy())  # (n_valid, 64, 22)
        cache[int(k)] = (s_valid, xw)
    return cache


# ---------------------------------------------------------------------------
# Loss Functions (Exact Prereg Section 4.3)
# ---------------------------------------------------------------------------
def pinball_quantile_loss(preds: torch.Tensor, targets_3h: torch.Tensor, q_tensor: torch.Tensor) -> torch.Tensor:
    """Pinball loss over H={1, 4, 24}h and Q={0.02..0.98}.

    Args:
        preds: (B, 21) reshaped to (B, 3, 7)
        targets_3h: (B, 3) normalized returns
        q_tensor: (1, 1, 7) quantile levels
    """
    p = preds.view(-1, len(HORIZONS_P6), len(QUANTILES_P6))
    err = targets_3h.unsqueeze(-1) - p  # (B, 3, 7)
    loss = torch.maximum(q_tensor * err, (q_tensor - 1.0) * err)
    return loss.mean()


def compute_llog_chunk_loss(
    a_seq: torch.Tensor,          # (T_c, N) raw signals in (-1, 1)
    active_mask: torch.Tensor,    # (T_c, N) bool
    r24: torch.Tensor,            # (T_c, N)
    f24: torch.Tensor,            # (T_c, N)
    c1w: torch.Tensor,            # (T_c, N)
    a_prev_init: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact differentiable L_log loss over a chronological chunk of daily panels.

    L_log = -mean(ln(1 + clip(R_t, -0.95, +inf))) + lambda_var * Var(R_t)
    where R_t = sum_i [a_tilde_{i,t} * (r24 - f24) - m_cost * c1w * sqrt((a_tilde_t - a_tilde_{t-1})^2 + eps_c^2)]
    and G_max = 1.0 differentiable L1 normalization.
    """
    a_masked = a_seq * active_mask.to(a_seq.dtype)
    gross = a_masked.abs().sum(dim=1, keepdim=True)
    denom = torch.clamp(gross / POLICY_G_MAX, min=1.0)
    a_tilde = a_masked / denom  # (T_c, N)

    if a_prev_init is None:
        a_prev = torch.cat([torch.zeros_like(a_tilde[:1]), a_tilde[:-1]], dim=0)
    else:
        a_prev = torch.cat([a_prev_init.unsqueeze(0), a_tilde[:-1]], dim=0)

    # Pseudo-Huber turnover penalty on active coins (or coins held yesterday)
    da = a_tilde - a_prev
    turn_cost = POLICY_M_COST * c1w * torch.sqrt(da * da + POLICY_EPS_C * POLICY_EPS_C)
    # Apply cost on any symbol active today or yesterday so exits pay cost cleanly
    cost_mask = active_mask | (a_prev.abs() > 1e-12)
    r_day = (a_tilde * (r24 - f24) - turn_cost * cost_mask.to(a_seq.dtype)).sum(dim=1)

    r_clipped = torch.clamp(r_day, min=-0.95)
    mean_log = torch.log1p(r_clipped).mean()
    var_r = r_day.var(unbiased=False) if r_day.shape[0] > 1 else torch.zeros((), dtype=r_day.dtype, device=r_day.device)
    loss = -mean_log + POLICY_LAMBDA_VAR * var_r
    return loss, mean_log.detach(), a_tilde[-1].detach()


# ---------------------------------------------------------------------------
# T0 Causal-Mask & Future-Perturbation Invariance + T4 Step-0 Parity Tests
# ---------------------------------------------------------------------------
def run_t0_and_t4_unit_tests(
    panel: PanelData,
    r2: R2Features,
    extra_cols: dict[str, np.ndarray],
    x_std: np.ndarray,
    scaler: dict[str, Any],
    e6_mat: np.ndarray,
) -> dict[str, Any]:
    """Run mandatory T0 future-perturbation invariance tests & T4 step-0 E6 parity test."""
    results: dict[str, Any] = {}

    # 1. Verify exact parameter counts
    m_q = CausalTradingTransformer(head_type="quantile")
    m_s = CausalTradingTransformer(head_type="scalar")
    c_q = m_q.count_params()
    c_s = m_s.count_params()
    assert c_q["backbone"] == EXPECTED_BACKBONE_PARAMS, f"Backbone params {c_q['backbone']} != {EXPECTED_BACKBONE_PARAMS}"
    assert c_q["total"] == EXPECTED_T1_TOTAL_PARAMS, f"T1 params {c_q['total']} != {EXPECTED_T1_TOTAL_PARAMS}"
    assert c_s["total"] == EXPECTED_SCALAR_TOTAL_PARAMS, f"Scalar params {c_s['total']} != {EXPECTED_SCALAR_TOTAL_PARAMS}"
    results["param_counts"] = {"T1_quantile": c_q, "T2_T3_T4_scalar": c_s}

    # 2. T0 Causal-mask invariance across T1/T2/T3/T4 (perturb sequence tokens strictly > t_cut)
    torch.manual_seed(SEED_P6_TORCH)
    x_test = torch.randn(4, SEQ_LEN_P6, IN_DIM_P6, dtype=torch.float32)
    t_cut = 32
    x_pert = x_test.clone()
    x_pert[:, t_cut + 1 :, :] = x_pert[:, t_cut + 1 :, :] + 100.0
    mask_deltas: dict[str, float] = {}
    for label, mdl in (("T1", m_q), ("T2_T3", m_s)):
        mdl.eval()
        with torch.no_grad():
            o1 = mdl(x_test, return_all_steps=True)
            o2 = mdl(x_pert, return_all_steps=True)
            d_past = float((o1[:, : t_cut + 1, :] - o2[:, : t_cut + 1, :]).abs().max().item())
            d_fut = float((o1[:, t_cut + 1 :, :] - o2[:, t_cut + 1 :, :]).abs().max().item())
        assert d_past == 0.0, f"T0 causal mask failed for {label}: max|delta|={d_past}"
        assert d_fut > 0.0, f"T0 sanity failed for {label}: future perturbation had zero effect!"
        mask_deltas[label] = d_past
    results["t0_causal_mask_max_abs_delta"] = mask_deltas

    # 3. T0 Raw-panel future perturbation invariance through build_features_22 -> Transformer
    # Take a 1,500-bar slice across 3 symbols (including BTC) and corrupt bars strictly > p_cut
    cand = sorted(set([panel.btc_idx, 1, 2]))[:3]
    btc_loc = cand.index(panel.btc_idx)
    s0, s1 = 10_000, 11_500
    p_cut = 1_100

    class _MiniObj:
        pass

    def _sub_panel(corrupt_future: bool) -> tuple[Any, Any, dict[str, np.ndarray]]:
        p_sub = _MiniObj()
        r_sub = _MiniObj()
        for attr in ("open_", "high", "low", "close", "volume", "funding_per_h", "sigma_720", "sigma_ann", "r_72h", "r_168h", "r_336h"):
            arr = getattr(panel, attr)[s0:s1, cand].copy()
            if corrupt_future:
                arr[p_cut + 1 :] = arr[p_cut + 1 :] * 1.75 + 0.123
            setattr(p_sub, attr, arr)
        for attr in ("present", "is_frozen", "in_top30", "valid_72h", "valid_168h", "valid_336h"):
            setattr(p_sub, attr, getattr(panel, attr)[s0:s1, cand].copy())
        p_sub.contract_epoch = panel.contract_epoch[s0:s1, cand].copy()
        p_sub.ts_ms = panel.ts_ms[s0:s1].copy()
        p_sub.btc_idx = btc_loc
        p_sub.pretrain_start_idx = 0
        p_sub.pretrain_end_idx = 800
        r_sub.r_720h = r2.r_720h[s0:s1, cand].copy()
        r_sub.valid_720h = r2.valid_720h[s0:s1, cand].copy()
        if corrupt_future:
            r_sub.r_720h[p_cut + 1 :] += 5.0
        ext = {k: v[s0:s1, cand].copy() for k, v in extra_cols.items()}
        if corrupt_future:
            ext["quote_volume"][p_cut + 1 :] *= 3.0
            ext["taker_buy_quote_volume"][p_cut + 1 :] *= 0.2
            ext["premium_close"][p_cut + 1 :] += 0.01
            ext["trades"][p_cut + 1 :] *= 4.0
        return p_sub, r_sub, ext

    p_clean, r_clean, e_clean = _sub_panel(False)
    p_corr, r_corr, e_corr = _sub_panel(True)
    f_clean = build_features_22(
        p_clean, r_clean, e_clean["trades"], e_clean["time_to_next_funding"],
        e_clean["quote_volume"], e_clean["taker_buy_quote_volume"],
        e_clean["premium_close"], e_clean["funding_interval_h"],
        scaler_params=scaler,
    )
    f_corr = build_features_22(
        p_corr, r_corr, e_corr["trades"], e_corr["time_to_next_funding"],
        e_corr["quote_volume"], e_corr["taker_buy_quote_volume"],
        e_corr["premium_close"], e_corr["funding_interval_h"],
        scaler_params=scaler,
    )
    feat_diff = float(np.max(np.abs(f_clean["x_std"][: p_cut + 1] - f_corr["x_std"][: p_cut + 1])))
    assert feat_diff == 0.0, f"T0 raw-feature future leak detected: max|delta|={feat_diff}"

    # Pass window ending at p_cut through both T1 and T2/T4
    w_clean = torch.from_numpy(f_clean["x_std"][p_cut - SEQ_LEN_P6 + 1 : p_cut + 1].transpose(1, 0, 2).copy())
    w_corr = torch.from_numpy(f_corr["x_std"][p_cut - SEQ_LEN_P6 + 1 : p_cut + 1].transpose(1, 0, 2).copy())
    m_s.eval()
    m_q.eval()
    with torch.no_grad():
        end_diff_t1 = float((m_q(w_clean) - m_q(w_corr)).abs().max().item())
        end_diff_ts = float((m_s(w_clean) - m_s(w_corr)).abs().max().item())
    assert end_diff_t1 == 0.0 and end_diff_ts == 0.0
    results["t0_raw_feature_future_max_abs_delta"] = feat_diff
    results["t0_end_to_end_future_max_abs_delta"] = {"T1": end_diff_t1, "T2_T3_T4": end_diff_ts}

    # 4. T4 Step-0 exact E6 parity test
    m_t4 = CausalTradingTransformer(head_type="scalar")
    init_zero_residual_head(m_t4)
    m_t4.eval()
    with torch.no_grad():
        f_out = m_t4(torch.from_numpy(x_std[s0 : s0 + SEQ_LEN_P6, :5].transpose(1, 0, 2).copy())).squeeze(-1).numpy()
    e6_sample = np.where(np.isfinite(e6_mat[s0 + SEQ_LEN_P6 - 1, :5]), e6_mat[s0 + SEQ_LEN_P6 - 1, :5], 0.0)
    s_t4_step0 = np.clip(e6_sample + T4_RES_SCALE * np.tanh(f_out), -1.0, 1.0)
    t4_parity_diff = float(np.max(np.abs(s_t4_step0 - e6_sample)))
    assert t4_parity_diff == 0.0, f"T4 step-0 E6 parity failed: max|delta|={t4_parity_diff}"
    results["t4_step0_e6_parity_max_abs_delta"] = t4_parity_diff
    results["status"] = "PASS"
    return results


# ---------------------------------------------------------------------------
# Signal Inference Helper (Daily 00:00Z across entire unsealed timeline)
# ---------------------------------------------------------------------------
def infer_daily_signals_t1(
    model: CausalTradingTransformer,
    panel: PanelData,
    x_std: np.ndarray,
    missing_count: np.ndarray,
    day_idxs: np.ndarray,
) -> np.ndarray:
    """Compute frozen T1 quantile signal (T, N) populated at daily 00:00Z bars."""
    t_len, n_sym = panel.close.shape
    sig_mat = np.full((t_len, n_sym), np.nan, dtype=np.float64)
    model.eval()
    offsets = np.arange(-SEQ_LEN_P6 + 1, 1, dtype=np.int64)
    sig_fl = np.maximum(panel.sigma_720, SIGMA_1H_FLOOR)

    with torch.no_grad():
        for d in day_idxs:
            di = int(d)
            if di < SEQ_LEN_P6 - 1:
                continue
            ok = (
                panel.present[di]
                & (~panel.is_frozen[di])
                & (panel.contract_epoch[di] >= 0)
                & (missing_count[di] <= MAX_MISSING_FEATS_QUERY)
                & np.isfinite(panel.sigma_720[di])
                & (panel.sigma_720[di] > 0.0)
                & np.isfinite(panel.funding_per_h[di])
            )
            s_ok = np.flatnonzero(ok)
            if len(s_ok) == 0:
                continue
            t_grid = di + offsets[None, :]
            xw = torch.from_numpy(x_std[t_grid, s_ok[:, None]].copy())
            out = model(xw).numpy()  # (n_ok, 21)
            # H={1,4,24} -> h_i=2 (24h); Q={0.02,0.10,0.25,0.50,0.75,0.90,0.98} -> q25=2, q50=3, q75=4
            q25 = out[:, 2 * 7 + 2]
            q50 = out[:, 2 * 7 + 3]
            q75 = out[:, 2 * 7 + 4]
            f_24_norm = 24.0 * panel.funding_per_h[di, s_ok] / (sig_fl[di, s_ok] * math.sqrt(24.0))
            spread = np.maximum(q75 - q25, 0.25)
            s_val = np.clip((q50 - f_24_norm) / spread, -1.0, 1.0)
            sig_mat[di, s_ok] = s_val
    return sig_mat


def infer_daily_signals_scalar(
    model: CausalTradingTransformer,
    panel: PanelData,
    x_std: np.ndarray,
    missing_count: np.ndarray,
    day_idxs: np.ndarray,
    *,
    e6_mat: np.ndarray | None = None,
) -> np.ndarray:
    """Compute frozen scalar policy signal (T2/T3) or E6-residual signal (T4) at daily 00:00Z bars."""
    t_len, n_sym = panel.close.shape
    sig_mat = np.full((t_len, n_sym), np.nan, dtype=np.float64)
    model.eval()
    offsets = np.arange(-SEQ_LEN_P6 + 1, 1, dtype=np.int64)

    with torch.no_grad():
        for d in day_idxs:
            di = int(d)
            if di < SEQ_LEN_P6 - 1:
                continue
            ok = (
                panel.present[di]
                & (~panel.is_frozen[di])
                & (panel.contract_epoch[di] >= 0)
                & (missing_count[di] <= MAX_MISSING_FEATS_QUERY)
                & np.isfinite(panel.sigma_720[di])
                & (panel.sigma_720[di] > 0.0)
            )
            if e6_mat is not None:
                ok &= np.isfinite(e6_mat[di])
            s_ok = np.flatnonzero(ok)
            if len(s_ok) == 0:
                continue
            t_grid = di + offsets[None, :]
            xw = torch.from_numpy(x_std[t_grid, s_ok[:, None]].copy())
            u = model(xw).squeeze(-1).numpy()
            if e6_mat is None:
                sig_mat[di, s_ok] = np.tanh(u)
            else:
                sig_mat[di, s_ok] = np.clip(e6_mat[di, s_ok] + T4_RES_SCALE * np.tanh(u), -1.0, 1.0)
    return sig_mat


# ---------------------------------------------------------------------------
# Training Routines: T1, T2, T3, T4
# ---------------------------------------------------------------------------
def train_t1_pinball(
    panel: PanelData,
    x_std: np.ndarray,
    missing_count: np.ndarray,
    y_targets: np.ndarray,
) -> tuple[CausalTradingTransformer, dict[str, Any]]:
    """Train T1 Pinball Quantile Transformer on Pre-training top30_pit (stride=12h, 6 epochs)."""
    t0 = time.time()
    set_locked_determinism()
    rng = np.random.default_rng(SEED_P6_TORCH)

    pre_s = max(int(panel.pretrain_start_idx), SEQ_LEN_P6 - 1)
    pre_e = int(panel.pretrain_end_idx)
    # Stride 12h over Pre-training timestamps
    cand_t = np.arange(pre_s, pre_e + 1, T1_STRIDE_H, dtype=np.int64)
    # Strict zero-leak check: target bar t + max_h strictly before Purge Gap 1 (24h before sel_start_idx)
    purge1_start_ms = int(panel.ts_ms[panel.sel_start_idx]) - 24 * HOUR_MS
    cand_t = cand_t[panel.ts_ms[np.minimum(cand_t + max(HORIZONS_P6), len(panel.ts_ms) - 1)] < purge1_start_ms]

    t_list: list[np.ndarray] = []
    s_list: list[np.ndarray] = []
    for t_val in cand_t:
        tv = int(t_val)
        ok = (
            panel.in_top30[tv]
            & panel.present[tv]
            & (~panel.is_frozen[tv])
            & (panel.contract_epoch[tv] >= 0)
            & (missing_count[tv] <= MAX_MISSING_FEATS_QUERY)
            & np.all(np.isfinite(y_targets[tv]), axis=1)
        )
        s_ok = np.flatnonzero(ok)
        if len(s_ok) > 0:
            t_list.append(np.full(len(s_ok), tv, dtype=np.int64))
            s_list.append(s_ok)

    all_t = np.concatenate(t_list)
    all_s = np.concatenate(s_list)
    n_samples = len(all_t)
    print(f"  [T1] Pre-training samples (stride={T1_STRIDE_H}h): {n_samples:,} (t in [{cand_t[0]}, {cand_t[-1]}])", flush=True)

    model = CausalTradingTransformer(head_type="quantile")
    optimizer = torch.optim.AdamW(model.parameters(), lr=T1_LR, weight_decay=T1_WD)
    q_tensor = torch.tensor(QUANTILES_P6, dtype=torch.float32).view(1, 1, len(QUANTILES_P6))
    y_all_t = torch.from_numpy(y_targets[all_t, all_s].copy())

    epoch_losses: list[float] = []
    model.train()
    for ep in range(T1_EPOCHS):
        perm = rng.permutation(n_samples)
        sum_loss = 0.0
        n_batches = 0
        for start in range(0, n_samples, T1_BATCH_SIZE):
            idx = perm[start : start + T1_BATCH_SIZE]
            xb = extract_windows_batch(x_std, all_t[idx], all_s[idx], SEQ_LEN_P6)
            yb = y_all_t[idx]
            optimizer.zero_grad(set_to_none=True)
            preds = model(xb)
            loss = pinball_quantile_loss(preds, yb, q_tensor)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()
            sum_loss += float(loss.item())
            n_batches += 1
        ep_loss = sum_loss / max(n_batches, 1)
        epoch_losses.append(ep_loss)
        print(f"    [T1] Epoch {ep + 1}/{T1_EPOCHS} pinball_loss={ep_loss:.6f} (elapsed={time.time() - t0:.1f}s)", flush=True)

    info = {
        "n_samples": int(n_samples),
        "stride_h": T1_STRIDE_H,
        "batch_size": T1_BATCH_SIZE,
        "epochs": T1_EPOCHS,
        "lr": T1_LR,
        "weight_decay": T1_WD,
        "epoch_losses": epoch_losses,
        "final_loss": float(epoch_losses[-1]),
        "elapsed_s": float(time.time() - t0),
    }
    return model, info


def _forward_day_panel_tensor(
    model: CausalTradingTransformer,
    s_valid: np.ndarray,
    x_win: torch.Tensor,
    n_sym: int,
    *,
    e6_row: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Forward one daily panel through scalar model -> (sig_full[N], raw_res_sq_mean)."""
    u = model(x_win).squeeze(-1)  # (n_valid,)
    if e6_row is None:
        s_val = torch.tanh(u)
        res_pen = torch.zeros((), dtype=u.dtype, device=u.device)
    else:
        delta = T4_RES_SCALE * torch.tanh(u)
        s_val = torch.clamp(e6_row[s_valid] + delta, -1.0, 1.0)
        res_pen = (delta * delta).mean()
    sig_full = torch.zeros(n_sym, dtype=u.dtype, device=u.device)
    sig_full[s_valid] = s_val
    return sig_full, res_pen


def train_t2_policy(
    t1_model: CausalTradingTransformer,
    daily: dict[str, Any],
    day_win_cache: dict[int, tuple[np.ndarray, torch.Tensor]],
    n_sym: int,
) -> tuple[CausalTradingTransformer, dict[str, Any]]:
    """Train T2 Direct L_log Policy warm-started from T1 backbone (32-day chunks, 10 epochs)."""
    t0 = time.time()
    set_locked_determinism()

    model = CausalTradingTransformer(head_type="scalar")
    model.load_backbone_state_dict(t1_model.backbone_state_dict())
    optimizer = torch.optim.AdamW(model.parameters(), lr=POLICY_LR, weight_decay=POLICY_WD)

    pre_days = np.flatnonzero(daily["pre_day_mask"])
    pre_days = np.array([int(k) for k in pre_days if int(k) in day_win_cache], dtype=np.int64)
    chunks = [pre_days[i : i + POLICY_CHUNK_DAYS] for i in range(0, len(pre_days), POLICY_CHUNK_DAYS)]

    r24_t = torch.from_numpy(daily["r24"])
    f24_t = torch.from_numpy(daily["f24"])
    c1w_t = torch.from_numpy(daily["c1w"])
    act_t = torch.from_numpy(daily["train_mask"])

    print(f"  [T2] Pre-training daily panels: {len(pre_days)} days in {len(chunks)} chronological chunks (<= {POLICY_CHUNK_DAYS}d)", flush=True)

    epoch_losses: list[float] = []
    epoch_mean_logs: list[float] = []
    model.train()
    for ep in range(POLICY_EPOCHS):
        sum_loss = 0.0
        sum_ml = 0.0
        n_c = 0
        a_prev_end: torch.Tensor | None = None
        for ch in chunks:
            optimizer.zero_grad(set_to_none=True)
            a_rows: list[torch.Tensor] = []
            for k in ch:
                s_val_idx, xw = day_win_cache[int(k)]
                s_full, _ = _forward_day_panel_tensor(model, s_val_idx, xw, n_sym)
                a_rows.append(s_full)
            a_seq = torch.stack(a_rows, dim=0)
            loss, ml, last_a = compute_llog_chunk_loss(
                a_seq, act_t[ch], r24_t[ch], f24_t[ch], c1w_t[ch], a_prev_init=a_prev_end
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()
            a_prev_end = last_a
            sum_loss += float(loss.item())
            sum_ml += float(ml.item())
            n_c += 1
        ep_loss = sum_loss / max(n_c, 1)
        ep_ml = sum_ml / max(n_c, 1)
        epoch_losses.append(ep_loss)
        epoch_mean_logs.append(ep_ml)
        print(f"    [T2] Epoch {ep + 1}/{POLICY_EPOCHS} L_log={ep_loss:.6f} mean_log_r={ep_ml:+.6f} (elapsed={time.time() - t0:.1f}s)", flush=True)

    info = {
        "n_pretrain_days": int(len(pre_days)),
        "chunk_days": POLICY_CHUNK_DAYS,
        "n_chunks": int(len(chunks)),
        "epochs": POLICY_EPOCHS,
        "lr": POLICY_LR,
        "weight_decay": POLICY_WD,
        "m_cost": POLICY_M_COST,
        "eps_c": POLICY_EPS_C,
        "lambda_var": POLICY_LAMBDA_VAR,
        "epoch_losses": epoch_losses,
        "epoch_mean_log_r": epoch_mean_logs,
        "final_loss": float(epoch_losses[-1]),
        "elapsed_s": float(time.time() - t0),
    }
    return model, info


def train_t4_residual(
    daily: dict[str, Any],
    day_win_cache: dict[int, tuple[np.ndarray, torch.Tensor]],
    n_sym: int,
) -> tuple[CausalTradingTransformer, dict[str, Any]]:
    """Train T4 Zero-Init E6-Residual Transformer (step 0 == E6 exactly, beta_res=0.05)."""
    t0 = time.time()
    set_locked_determinism()

    model = CausalTradingTransformer(head_type="scalar")
    init_zero_residual_head(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=POLICY_LR, weight_decay=POLICY_WD)

    pre_days = np.flatnonzero(daily["pre_day_mask"])
    pre_days = np.array([int(k) for k in pre_days if int(k) in day_win_cache], dtype=np.int64)
    chunks = [pre_days[i : i + POLICY_CHUNK_DAYS] for i in range(0, len(pre_days), POLICY_CHUNK_DAYS)]

    r24_t = torch.from_numpy(daily["r24"])
    f24_t = torch.from_numpy(daily["f24"])
    c1w_t = torch.from_numpy(daily["c1w"])
    act_t = torch.from_numpy(daily["train_mask"] & daily["e6_valid_day"])
    e6_t = torch.from_numpy(daily["e6_day"])

    # Verify exact step-0 E6 equality on first day before any gradient step
    k0 = int(pre_days[0])
    s0_idx, xw0 = day_win_cache[k0]
    model.eval()
    with torch.no_grad():
        sig0, pen0 = _forward_day_panel_tensor(model, s0_idx, xw0, n_sym, e6_row=e6_t[k0])
        step0_diff = float((sig0[s0_idx] - e6_t[k0, s0_idx]).abs().max().item())
    assert step0_diff == 0.0, f"T4 step-0 residual parity violated: {step0_diff}"
    assert float(pen0.item()) == 0.0

    print(f"  [T4] Verified step-0 == E6 (max|diff|={step0_diff:.1f}); training {len(pre_days)} days in {len(chunks)} chunks", flush=True)

    epoch_losses: list[float] = []
    epoch_res_rms: list[float] = []
    model.train()
    for ep in range(POLICY_EPOCHS):
        sum_loss = 0.0
        sum_res = 0.0
        n_c = 0
        a_prev_end: torch.Tensor | None = None
        for ch in chunks:
            optimizer.zero_grad(set_to_none=True)
            a_rows: list[torch.Tensor] = []
            res_pens: list[torch.Tensor] = []
            for k in ch:
                s_val_idx, xw = day_win_cache[int(k)]
                s_full, r_pen = _forward_day_panel_tensor(model, s_val_idx, xw, n_sym, e6_row=e6_t[int(k)])
                a_rows.append(s_full)
                res_pens.append(r_pen)
            a_seq = torch.stack(a_rows, dim=0)
            llog, _, last_a = compute_llog_chunk_loss(
                a_seq, act_t[ch], r24_t[ch], f24_t[ch], c1w_t[ch], a_prev_init=a_prev_end
            )
            res_mean_sq = torch.stack(res_pens).mean()
            loss = llog + T4_BETA_RES * res_mean_sq
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()
            a_prev_end = last_a
            sum_loss += float(loss.item())
            sum_res += math.sqrt(max(float(res_mean_sq.item()), 0.0))
            n_c += 1
        ep_loss = sum_loss / max(n_c, 1)
        ep_rms = sum_res / max(n_c, 1)
        epoch_losses.append(ep_loss)
        epoch_res_rms.append(ep_rms)
        print(f"    [T4] Epoch {ep + 1}/{POLICY_EPOCHS} L_total={ep_loss:.6f} res_rms={ep_rms:.5f} (elapsed={time.time() - t0:.1f}s)", flush=True)

    info = {
        "step0_e6_max_abs_diff": step0_diff,
        "res_scale": T4_RES_SCALE,
        "beta_res": T4_BETA_RES,
        "n_pretrain_days": int(len(pre_days)),
        "chunk_days": POLICY_CHUNK_DAYS,
        "epochs": POLICY_EPOCHS,
        "lr": POLICY_LR,
        "weight_decay": POLICY_WD,
        "epoch_losses": epoch_losses,
        "epoch_res_rms": epoch_res_rms,
        "final_loss": float(epoch_losses[-1]),
        "final_res_rms": float(epoch_res_rms[-1]),
        "elapsed_s": float(time.time() - t0),
    }
    return model, info


def run_t3_weekly_continual(
    t2_model: CausalTradingTransformer,
    panel: PanelData,
    x_std: np.ndarray,
    missing_count: np.ndarray,
    daily: dict[str, Any],
    all_win_cache: dict[int, tuple[np.ndarray, torch.Tensor]],
) -> tuple[CausalTradingTransformer, np.ndarray, dict[str, Any]]:
    """Run T3 Weekly Online Continual Post-training strictly on matured labels <= t - 26h.

    Every Monday 00:00Z in Selection:
      - Assert all replay label end timestamps <= t_mon - 26h (zero look-ahead!).
      - Take 6 AdamW steps (lr=1e-4, wd=1e-2) on 50/50 replay buffer (half uniform,
        half 30d exponential recency half-life) of matured daily panels (using chunk of
        min(8, n_matured) sampled days per step — exact differentiable L_log + L2 anchor 1e-3).
      - Update slow EMA deployment copy: theta_bar = 0.75 * theta_bar + 0.25 * theta_w.
      - Deploy theta_bar for that Selection week [Mon .. Sun].
    """
    t0 = time.time()
    set_locked_determinism()
    rng = np.random.default_rng(SEED_P6_TORCH + 30)
    n_sym = len(panel.symbols)
    t_len = len(panel.ts_ms)

    # Working copy (theta_w) & slow EMA deployment copy (theta_bar)
    theta_w = CausalTradingTransformer(head_type="scalar")
    theta_w.load_state_dict(deepcopy(t2_model.state_dict()))
    theta_bar = CausalTradingTransformer(head_type="scalar")
    theta_bar.load_state_dict(deepcopy(t2_model.state_dict()))
    optimizer = torch.optim.AdamW(theta_w.parameters(), lr=T3_LR, weight_decay=T3_WD)

    r24_t = torch.from_numpy(daily["r24"])
    f24_t = torch.from_numpy(daily["f24"])
    c1w_t = torch.from_numpy(daily["c1w"])
    act_t = torch.from_numpy(daily["train_mask"])
    day_idxs = daily["day_idxs"]
    day_ts_ms = daily["day_ts_ms"]
    target_end_ts_ms = daily["target_end_ts_ms"]

    # Build eligible pool: all Pre-training + Selection days present in cache
    pool_ok = np.array([int(k) in all_win_cache for k in range(len(day_idxs))], dtype=bool)
    pool_ok &= (daily["pre_day_mask"] | daily["sel_day_mask"])
    pool_idxs = np.flatnonzero(pool_ok)

    # Identify Selection days & weekly Monday 00:00Z update points
    sel_days = np.flatnonzero(daily["sel_day_mask"])
    dow = pd.to_datetime(panel.ts_ms[day_idxs], unit="ms", utc=True).dayofweek.to_numpy()

    # Signal matrix: Pre-training uses frozen T2 (no future updates), Selection updates Mondays
    sig_mat = np.full((t_len, n_sym), np.nan, dtype=np.float64)
    offsets = np.arange(-SEQ_LEN_P6 + 1, 1, dtype=np.int64)

    def _infer_one_day(mdl: CausalTradingTransformer, di: int) -> None:
        ok = (
            panel.present[di]
            & (~panel.is_frozen[di])
            & (panel.contract_epoch[di] >= 0)
            & (missing_count[di] <= MAX_MISSING_FEATS_QUERY)
            & np.isfinite(panel.sigma_720[di])
            & (panel.sigma_720[di] > 0.0)
        )
        s_ok = np.flatnonzero(ok)
        if len(s_ok) == 0:
            return
        t_grid = di + offsets[None, :]
        xw = torch.from_numpy(x_std[t_grid, s_ok[:, None]].copy())
        mdl.eval()
        with torch.no_grad():
            u = mdl(xw).squeeze(-1).numpy()
        sig_mat[di, s_ok] = np.tanh(u)

    # Fill Pre-training daily signals with initial T2 (same as theta_bar at step 0)
    pre_days_all = np.flatnonzero(daily["pre_day_mask"])
    for k in pre_days_all:
        _infer_one_day(theta_bar, int(day_idxs[k]))

    weekly_logs: list[dict[str, Any]] = []
    n_updates = 0
    max_maturity_violation_ms = -10**18
    sample_batch_days = 16  # 8 uniform + 8 recency-weighted per AdamW step

    decay_lam = math.log(2.0) / T3_HALF_LIFE_DAYS

    for k in sel_days:
        ki = int(k)
        di = int(day_idxs[ki])
        t_now_ms = int(day_ts_ms[ki])

        # Weekly Monday 00:00Z update (strictly matured labels <= t_now_ms - 26h!)
        if dow[ki] == 0:
            cutoff_ms = t_now_ms - T3_MATURITY_LAG_H * HOUR_MS
            matured = pool_idxs[target_end_ts_ms[pool_idxs] <= cutoff_ms]
            # Hard zero-leak assertion on every single replay label
            assert len(matured) > 0, f"T3 found 0 matured days at {t_now_ms}"
            assert int(target_end_ts_ms[matured].max()) <= cutoff_ms, "T3 maturity guard violated!"
            # Also enforce label timestamp < SEALED_CUTOFF_MS
            assert int(target_end_ts_ms[matured].max()) < SEALED_CUTOFF_MS
            max_mat_gap = int(target_end_ts_ms[matured].max()) - cutoff_ms
            if max_mat_gap > max_maturity_violation_ms:
                max_maturity_violation_ms = max_mat_gap

            # Snapshot prior week weights for L2 anchor
            prev_params = [p.detach().clone() for p in theta_w.parameters()]

            # Recency weights (30d exponential half-life)
            age_days = np.maximum((t_now_ms - day_ts_ms[matured]).astype(np.float64) / (24.0 * HOUR_MS), 0.0)
            w_rec = np.exp(-decay_lam * age_days)
            w_rec = w_rec / np.sum(w_rec)

            half_b = sample_batch_days // 2
            theta_w.train()
            step_losses: list[float] = []
            for _step in range(T3_STEPS_PER_WEEK):
                idx_u = rng.choice(matured, size=half_b, replace=(len(matured) < half_b))
                idx_r = rng.choice(matured, size=half_b, replace=(len(matured) < half_b), p=w_rec)
                # Chronological order for clean turnover regularization inside sampled mini-panel
                chosen = np.sort(np.concatenate([idx_u, idx_r]))
                optimizer.zero_grad(set_to_none=True)
                a_rows: list[torch.Tensor] = []
                for mk in chosen:
                    s_val_idx, xw = all_win_cache[int(mk)]
                    s_full, _ = _forward_day_panel_tensor(theta_w, s_val_idx, xw, n_sym)
                    a_rows.append(s_full)
                a_seq = torch.stack(a_rows, dim=0)
                llog, _, _ = compute_llog_chunk_loss(a_seq, act_t[chosen], r24_t[chosen], f24_t[chosen], c1w_t[chosen])
                # L2 anchor to previous week weights
                l2_pen = torch.zeros((), dtype=llog.dtype)
                for p, p0 in zip(theta_w.parameters(), prev_params):
                    diff = p - p0
                    l2_pen = l2_pen + (diff * diff).sum()
                loss = llog + T3_L2_ANCHOR * l2_pen
                loss.backward()
                torch.nn.utils.clip_grad_norm_(theta_w.parameters(), GRAD_CLIP)
                optimizer.step()
                step_losses.append(float(loss.item()))

            # Slow EMA deployment update: theta_bar = 0.75 * theta_bar + 0.25 * theta_w
            with torch.no_grad():
                for p_ema, p_cur in zip(theta_bar.parameters(), theta_w.parameters()):
                    p_ema.mul_(1.0 - T3_EMA_ALPHA).add_(p_cur, alpha=T3_EMA_ALPHA)
                l2_shift = math.sqrt(
                    sum(float(((p - p0) ** 2).sum().item()) for p, p0 in zip(theta_w.parameters(), prev_params))
                )

            n_updates += 1
            weekly_logs.append({
                "week_idx": n_updates,
                "date_utc": datetime.fromtimestamp(t_now_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d"),
                "n_matured_days": int(len(matured)),
                "mean_loss": float(np.mean(step_losses)),
                "l2_shift": float(l2_shift),
            })

        # Emit daily signal from slow EMA copy theta_bar
        _infer_one_day(theta_bar, di)

    losses_arr = [w["mean_loss"] for w in weekly_logs]
    info = {
        "n_weekly_updates": int(n_updates),
        "steps_per_week": T3_STEPS_PER_WEEK,
        "lr": T3_LR,
        "weight_decay": T3_WD,
        "l2_anchor": T3_L2_ANCHOR,
        "ema_alpha": T3_EMA_ALPHA,
        "half_life_days": T3_HALF_LIFE_DAYS,
        "maturity_lag_h": T3_MATURITY_LAG_H,
        "max_target_minus_cutoff_ms": int(max_maturity_violation_ms),
        "loss_first_10w_mean": float(np.mean(losses_arr[:10])) if losses_arr else 0.0,
        "loss_last_10w_mean": float(np.mean(losses_arr[-10:])) if losses_arr else 0.0,
        "mean_l2_shift": float(np.mean([w["l2_shift"] for w in weekly_logs])) if weekly_logs else 0.0,
        "weekly_logs": weekly_logs,
        "elapsed_s": float(time.time() - t0),
    }
    print(
        f"  [T3] Completed {n_updates} weekly updates (loss first10={info['loss_first_10w_mean']:.5f} "
        f"-> last10={info['loss_last_10w_mean']:.5f}, max_mat_gap={max_maturity_violation_ms}ms, elapsed={info['elapsed_s']:.1f}s)",
        flush=True,
    )
    return theta_bar, sig_mat, info


# ---------------------------------------------------------------------------
# Exact Phase 4B Portfolio Simulator (Parameterized by Precomputed Signal Matrix)
# ---------------------------------------------------------------------------
def simulate_signal_phase4b(
    panel: PanelData,
    signal_mat: np.ndarray,
    mmr_arr: np.ndarray,
    variant_id: str,
    sigma_tgt: float,
    g_max: float,
    track: dict[str, Any],
    cost_regime: str,
    slice_name: str,
    cov_cache: dict[tuple[int, tuple[int, ...]], np.ndarray],
    *,
    skip_mc_boot: bool = False,
    tail_mask_override: np.ndarray | None = None,
    r_mkt_override: np.ndarray | None = None,
    sigma_mkt_override: np.ndarray | None = None,
    boot_seed: int = SEED_P6_BOOT,
    mc_seed: int = SEED_P6_MC_DD,
) -> tuple[dict[str, Any], np.ndarray]:
    """Exact Phase 4B daily 00:00Z VolNorm + buffer + Tier 1 MMR liquidation simulator."""
    cost_m = _cost_mult(cost_regime)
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
    months_len = t_steps / HOURS_PER_MONTH
    n_sym = len(panel.symbols)

    qty_exec = np.zeros(n_sym, dtype=np.float64)
    last_fill_px = np.zeros(n_sym, dtype=np.float64)
    last_hs_bps = np.zeros(n_sym, dtype=np.float64)
    last_bs_bps = np.zeros(n_sym, dtype=np.float64)
    last_sig720 = np.zeros(n_sym, dtype=np.float64)
    pos_dir = np.zeros(n_sym, dtype=np.int8)

    equity = equity_start
    ruin = False
    liquidations = 0
    breaker_trips = 0
    n_trades_orders = 0
    n_forced_closes = 0
    n_rejected_orders = 0
    n_fills_ohlc4 = 0
    n_fills_5m_fb = 0
    breaker = DailyLossBreaker(limit_frac=DAILY_BREAKER_FRAC, manual_reset_required=False)

    hourly_net_r = np.zeros(t_steps, dtype=np.float64)
    hourly_gross_r = np.zeros(t_steps, dtype=np.float64)
    hourly_non_price_r = np.zeros(t_steps, dtype=np.float64)
    w_pre_list: list[tuple[np.ndarray, np.ndarray]] = []
    eq_curve = np.empty(t_steps + 1, dtype=np.float64)
    eq_curve[0] = equity_start
    gross_series = np.zeros(t_steps, dtype=np.float64)

    tot_price_pnl = 0.0
    tot_funding_drag = 0.0
    tot_fees = 0.0
    tot_spread = 0.0
    tot_slip = 0.0
    tot_liq_clear = 0.0
    tot_traded_notional = 0.0
    tot_abs_dw = 0.0
    max_gross_trade = 0.0
    max_gross_hourly = 0.0
    min_margin_ratio_eq_over_mm = float("inf")

    need_tail = (not skip_mc_boot) and (tail_mask_override is not None)

    def _liquidate_all(t_bar: int, mark_arr: np.ndarray, eq_ref: float, bar_eq_before: float) -> float:
        nonlocal equity, ruin, liquidations, tot_fees, tot_spread, tot_slip, tot_liq_clear
        nonlocal tot_price_pnl, tot_traded_notional, tot_abs_dw, n_trades_orders, n_forced_closes
        held = np.flatnonzero(qty_exec != 0.0)
        tot_liq_cost = 0.0
        for g_np in held:
            g = int(g_np)
            px_m = float(mark_arr[g])
            if not (math.isfinite(px_m) and px_m > 0.0):
                px_m = float(last_fill_px[g])
            dp = float(qty_exec[g] * (px_m - last_fill_px[g]))
            trd_not = abs(qty_exec[g]) * px_m
            tot_c, f_f, s_f, sl_f = compute_exit_cost_components(
                float(panel.tier_half_spread_bps[t_bar, g]) if math.isfinite(panel.tier_half_spread_bps[t_bar, g]) else float(last_hs_bps[g]),
                float(panel.tier_base_slip_bps[t_bar, g]) if math.isfinite(panel.tier_base_slip_bps[t_bar, g]) else float(last_bs_bps[g]),
                float(panel.sigma_720[t_bar, g]) if math.isfinite(panel.sigma_720[t_bar, g]) else float(last_sig720[g]),
                cost_m,
                stressed_stop=True,
            )
            c_tx = trd_not * tot_c
            c_clr = trd_not * LIQ_CLEARANCE_FEE
            tot_price_pnl += dp
            tot_fees += trd_not * f_f
            tot_spread += trd_not * s_f
            tot_slip += trd_not * sl_f
            tot_liq_clear += c_clr
            tot_liq_cost += c_tx + c_clr
            tot_traded_notional += trd_not
            if bar_eq_before > 0.0:
                tot_abs_dw += trd_not / bar_eq_before
            n_trades_orders += 1
            n_forced_closes += 1
            qty_exec[g] = 0.0
            pos_dir[g] = 0
        liquidations += 1
        ruin = True
        equity = max(0.0, eq_ref - tot_liq_cost)
        return tot_liq_cost

    for step_i in range(t_steps):
        t = s_idx + step_i
        ts_now = int(panel.ts_ms[t])
        eq_before = equity

        if ruin or eq_before <= 0.0:
            eq_curve[step_i + 1] = equity
            if need_tail:
                w_pre_list.append((np.array([], dtype=np.int64), np.array([], dtype=np.float64)))
            continue

        if need_tail:
            if step_i > 0:
                hp = np.flatnonzero(qty_exec != 0.0)
                if len(hp) > 0:
                    w_pre_list.append((hp.copy(), ((qty_exec[hp] * last_fill_px[hp]) / eq_before).copy()))
                else:
                    w_pre_list.append((np.array([], dtype=np.int64), np.array([], dtype=np.float64)))
            else:
                w_pre_list.append((np.array([], dtype=np.int64), np.array([], dtype=np.float64)))

        bar_price_pnl = 0.0
        bar_funding_drag = 0.0
        bar_fee = 0.0
        bar_spr = 0.0
        bar_slp = 0.0

        # Intra-bar adverse cross-margin liquidation check
        if step_i > 0:
            held_liq = np.flatnonzero(qty_exec != 0.0)
            if len(held_liq) > 0:
                valid_cont = panel.next_bar_contiguous_same_epoch[t - 1, held_liq]
                h_adv = held_liq[valid_cont]
                if len(h_adv) > 0:
                    adv_px = np.where(pos_dir[h_adv] > 0, panel.low[t, h_adv], panel.high[t, h_adv])
                    adv_ok = np.isfinite(adv_px) & (adv_px > 0.0)
                    if np.any(adv_ok):
                        h_check = h_adv[adv_ok]
                        full_adv = last_fill_px.copy()
                        full_adv[h_check] = adv_px[adv_ok]
                        q_tmp = np.zeros(n_sym, dtype=np.float64)
                        q_tmp[h_check] = qty_exec[h_check]
                        is_liq, eq_adv, mm_adv, _ = check_cross_margin_liquidation(
                            q_tmp, last_fill_px, full_adv, eq_before, mmr_arr
                        )
                        if mm_adv > 0.0:
                            min_margin_ratio_eq_over_mm = min(min_margin_ratio_eq_over_mm, eq_adv / mm_adv)
                        if is_liq:
                            liq_cost = _liquidate_all(t, full_adv, eq_adv, eq_before)
                            eq_curve[step_i + 1] = equity
                            hourly_net_r[step_i] = (equity - eq_before) / eq_before if eq_before > 0.0 else -1.0
                            hourly_gross_r[step_i] = (eq_adv - eq_before) / eq_before if eq_before > 0.0 else 0.0
                            hourly_non_price_r[step_i] = -liq_cost / eq_before if eq_before > 0.0 else 0.0
                            continue

        # Realize t-1 -> t holding PnL, funding & unexpected halt liquidation
        if step_i > 0:
            held_in = np.flatnonzero(qty_exec != 0.0)
            if len(held_in) > 0:
                valid_in = panel.next_bar_contiguous_same_epoch[t - 1, held_in]
                hv = held_in[valid_in]
                if len(hv) > 0:
                    p0 = last_fill_px[hv]
                    p1 = panel.p_fill[t, hv]
                    bar_price_pnl += float(np.sum(qty_exec[hv] * (p1 - p0)))
                    f_set = panel.funding_settles[t, hv]
                    if np.any(f_set):
                        hf = hv[f_set]
                        f_rate = np.where(np.isfinite(panel.funding_event_rate[t, hf]), panel.funding_event_rate[t, hf], 0.0)
                        mk = panel.mark_close[t, hf]
                        mk = np.where(np.isfinite(mk) & (mk > 0.0), mk, panel.p_fill[t, hf])
                        bar_funding_drag += float(np.sum(qty_exec[hf] * mk * f_rate))

                hbad = held_in[~valid_in]
                for g_np in hbad:
                    g = int(g_np)
                    px_liq = float(last_fill_px[g])
                    trd_not = abs(qty_exec[g]) * px_liq
                    _, f_f, s_f, sl_f = compute_exit_cost_components(
                        float(last_hs_bps[g]), float(last_bs_bps[g]), float(last_sig720[g]),
                        cost_m, stressed_stop=True,
                    )
                    bar_fee += trd_not * f_f
                    bar_spr += trd_not * s_f
                    bar_slp += trd_not * sl_f
                    tot_traded_notional += trd_not
                    if eq_before > 0.0:
                        tot_abs_dw += trd_not / eq_before
                    n_trades_orders += 1
                    n_forced_closes += 1
                    qty_exec[g] = 0.0
                    pos_dir[g] = 0

        equity = max(eq_before + bar_price_pnl - bar_funding_drag - (bar_fee + bar_spr + bar_slp), 0.0)
        tot_price_pnl += bar_price_pnl
        tot_funding_drag += bar_funding_drag
        tot_fees += bar_fee
        tot_spread += bar_spr
        tot_slip += bar_slp

        held_surv = np.flatnonzero(qty_exec != 0.0)
        if len(held_surv) > 0:
            ps = panel.p_fill[t, held_surv]
            ok_ps = np.isfinite(ps) & (ps > 0.0)
            last_fill_px[held_surv[ok_ps]] = ps[ok_ps]

        if equity <= 0.0:
            ruin = True
            eq_curve[step_i + 1] = 0.0
            hourly_net_r[step_i] = -1.0
            hourly_gross_r[step_i] = (bar_price_pnl - bar_funding_drag) / eq_before if eq_before > 0.0 else 0.0
            hourly_non_price_r[step_i] = (-bar_funding_drag - (bar_fee + bar_spr + bar_slp)) / eq_before if eq_before > 0.0 else 0.0
            continue

        # Close-bar cross-margin liquidation check
        if len(held_surv) > 0:
            c_arr = panel.close[t]
            valid_c = np.isfinite(c_arr[held_surv]) & (c_arr[held_surv] > 0.0)
            if np.any(valid_c):
                hc = held_surv[valid_c]
                q_tmp = np.zeros(n_sym, dtype=np.float64)
                q_tmp[hc] = qty_exec[hc]
                is_liq_c, eq_c, mm_c, _ = check_cross_margin_liquidation(
                    q_tmp, last_fill_px, c_arr, equity, mmr_arr
                )
                if mm_c > 0.0:
                    min_margin_ratio_eq_over_mm = min(min_margin_ratio_eq_over_mm, eq_c / mm_c)
                if is_liq_c:
                    liq_cost_c = _liquidate_all(t, c_arr, eq_c, eq_before)
                    eq_curve[step_i + 1] = equity
                    hourly_net_r[step_i] = (equity - eq_before) / eq_before if eq_before > 0.0 else -1.0
                    hourly_gross_r[step_i] = (bar_price_pnl - bar_funding_drag) / eq_before if eq_before > 0.0 else 0.0
                    hourly_non_price_r[step_i] = (-bar_funding_drag - (bar_fee + bar_spr + bar_slp) - liq_cost_c) / eq_before if eq_before > 0.0 else 0.0
                    continue

        halted_now = breaker.update(ts_now, equity)

        u_mask = univ_mask_all[t] & panel.present[t] & np.isfinite(panel.p_fill[t]) & (panel.p_fill[t] > 0.0)
        u_idxs = np.flatnonzero(u_mask)
        held_idxs = np.flatnonzero(qty_exec != 0.0)
        p_t = panel.p_fill[t]

        trade_fee = 0.0
        trade_spr = 0.0
        trade_slp = 0.0
        did_trade_this_bar = False

        def _exec_close_one(g: int, stressed_exit: bool) -> None:
            nonlocal trade_fee, trade_spr, trade_slp, tot_traded_notional, tot_abs_dw
            nonlocal n_trades_orders, n_forced_closes, n_fills_ohlc4, n_fills_5m_fb
            px = float(p_t[g])
            if not (math.isfinite(px) and px > 0.0):
                px = float(panel.ohlc4[t, g])
            if not (math.isfinite(px) and px > 0.0):
                px = float(last_fill_px[g])
            trd_not = abs(qty_exec[g]) * px
            _, f_f, s_f, sl_f = compute_exit_cost_components(
                float(panel.tier_half_spread_bps[t, g]) if math.isfinite(panel.tier_half_spread_bps[t, g]) else float(last_hs_bps[g]),
                float(panel.tier_base_slip_bps[t, g]) if math.isfinite(panel.tier_base_slip_bps[t, g]) else float(last_bs_bps[g]),
                float(panel.sigma_720[t, g]) if math.isfinite(panel.sigma_720[t, g]) else float(last_sig720[g]),
                cost_m,
                stressed_stop=stressed_exit,
            )
            trade_fee += trd_not * f_f
            trade_spr += trd_not * s_f
            trade_slp += trd_not * sl_f
            tot_traded_notional += trd_not
            if equity > 0.0:
                tot_abs_dw += trd_not / equity
            n_trades_orders += 1
            n_forced_closes += 1
            if panel.fill_is_ohlc4[t, g]:
                n_fills_ohlc4 += 1
            elif panel.pbar_fallback_5m[t, g]:
                n_fills_5m_fb += 1
            qty_exec[g] = 0.0
            pos_dir[g] = 0

        if halted_now:
            if len(held_idxs) > 0:
                for g_np in held_idxs:
                    _exec_close_one(int(g_np), stressed_exit=True)
                breaker_trips += 1
        else:
            for g_np in held_idxs:
                g = int(g_np)
                if not can_hold_all[t, g]:
                    _exec_close_one(g, stressed_exit=False)

            if panel.is_day_00[t]:
                held_now_d = np.flatnonzero(qty_exec != 0.0)
                cur_w_full = np.where(np.isfinite(p_t) & (p_t > 0.0), (qty_exec * p_t) / equity, 0.0)

                elig = (
                    panel.tradable[t, u_idxs]
                    & (~panel.is_frozen[t, u_idxs])
                    & np.isfinite(panel.sigma_ann[t, u_idxs])
                    & np.isfinite(panel.sigma_720[t, u_idxs])
                    & (panel.sigma_720[t, u_idxs] > 0.0)
                    & np.isfinite(signal_mat[t, u_idxs])
                    & can_hold_all[t, u_idxs]
                )
                e_idxs = u_idxs[elig]
                target_w_full = np.zeros(n_sym, dtype=np.float64)
                do_trade: set[int] = set()
                if len(e_idxs) > 0:
                    s_vec = signal_mat[t, e_idxs]
                    sig_ann = panel.sigma_ann[t, e_idxs]
                    cov_mat = _get_sigma_r2_ann(panel, t, e_idxs, cov_cache)
                    w_raw = s_vec / sig_ann
                    w_tgt = vol_norm_gmax(w_raw, cov_mat, sigma_tgt, g_max)
                    delta = _buffer_delta(panel, t, e_idxs, w_tgt, sigma_target=sigma_tgt, kappa_b=KAPPA_B_R2)
                    w_prev = cur_w_full[e_idxs]
                    exec_mask = (
                        (np.abs(w_tgt - w_prev) > delta)
                        | (w_tgt == 0.0)
                        | ((w_tgt * w_prev < 0.0) & (np.abs(w_tgt) > delta))
                    )
                    for loc_i, g_i in enumerate(e_idxs):
                        g = int(g_i)
                        target_w_full[g] = w_tgt[loc_i]
                        if exec_mask[loc_i]:
                            do_trade.add(g)
                e_set = set(int(x) for x in e_idxs)
                for g_np in held_now_d:
                    g = int(g_np)
                    if g not in e_set:
                        target_w_full[g] = 0.0
                        do_trade.add(g)

                if do_trade:
                    old_qty = qty_exec.copy()
                    new_qty = qty_exec.copy()
                    round_cands: list[int] = []
                    for g in sorted(do_trade):
                        if target_w_full[g] == 0.0:
                            new_qty[g] = 0.0
                        else:
                            round_cands.append(g)

                    if round_cands:
                        kept_idxs = [int(i) for i in np.flatnonzero(new_qty != 0.0) if int(i) not in do_trade]
                        kept_gross = sum(
                            abs(new_qty[g]) * float(p_t[g])
                            for g in kept_idxs
                            if math.isfinite(p_t[g]) and p_t[g] > 0.0
                        )
                        avail_eq = max(g_max * equity - kept_gross, 0.0)
                        if avail_eq <= 0.0:
                            for g in round_cands:
                                new_qty[g] = 0.0
                                n_rejected_orders += 1
                            max_gross_trade = max(max_gross_trade, kept_gross / equity)
                        else:
                            tgt_nots = np.array([target_w_full[g] * equity for g in round_cands], dtype=np.float64)
                            q_res = round_portfolio_gmax(
                                tgt_nots, avail_eq, 1.0,
                                [float(p_t[g]) for g in round_cands],
                                [panel.specs[g] for g in round_cands],
                            )
                            tot_g_ratio = (kept_gross + q_res["gross_notional_usdt"]) / equity
                            assert tot_g_ratio <= g_max + 1e-12, f"G_max violated: {tot_g_ratio} > {g_max}"
                            max_gross_trade = max(max_gross_trade, float(tot_g_ratio))
                            for k, g in enumerate(round_cands):
                                new_qty[g] = float(q_res["qtys"][k])
                                if q_res["orders"][k]["rejected"]:
                                    n_rejected_orders += 1

                    changed = np.flatnonzero(np.abs(new_qty - old_qty) > 1e-12)
                    for g_np in changed:
                        did_trade_this_bar = True
                        g = int(g_np)
                        q_old = float(old_qty[g])
                        q_new = float(new_qty[g])
                        dq = abs(q_new - q_old)
                        px = float(p_t[g])
                        trd_not = dq * px
                        _, f_f, s_f, sl_f = compute_exit_cost_components(
                            float(panel.tier_half_spread_bps[t, g]),
                            float(panel.tier_base_slip_bps[t, g]),
                            float(panel.sigma_720[t, g]),
                            cost_m,
                            stressed_stop=False,
                        )
                        trade_fee += trd_not * f_f
                        trade_spr += trd_not * s_f
                        trade_slp += trd_not * sl_f
                        tot_traded_notional += trd_not
                        if equity > 0.0:
                            tot_abs_dw += trd_not / equity
                        n_trades_orders += 1
                        if panel.fill_is_ohlc4[t, g]:
                            n_fills_ohlc4 += 1
                        elif panel.pbar_fallback_5m[t, g]:
                            n_fills_5m_fb += 1
                        qty_exec[g] = q_new
                        pos_dir[g] = (1 if q_new > 0.0 else -1) if q_new != 0.0 else 0

        tot_fees += trade_fee
        tot_spread += trade_spr
        tot_slip += trade_slp

        held_after = np.flatnonzero(qty_exec != 0.0)
        if len(held_after) > 0:
            pa = p_t[held_after]
            fin_a = np.isfinite(pa) & (pa > 0.0)
            last_fill_px[held_after[fin_a]] = pa[fin_a]
            last_hs_bps[held_after] = panel.tier_half_spread_bps[t, held_after]
            last_bs_bps[held_after] = panel.tier_base_slip_bps[t, held_after]
            last_sig720[held_after] = np.where(np.isfinite(panel.sigma_720[t, held_after]), panel.sigma_720[t, held_after], 0.0)
            gross_now = float(np.sum(np.abs(qty_exec[held_after]) * np.where(fin_a, pa, 0.0)))
            gross_series[step_i] = gross_now / equity if equity > 0.0 else 0.0
            max_gross_hourly = max(max_gross_hourly, gross_series[step_i])
            if did_trade_this_bar:
                max_gross_trade = max(max_gross_trade, gross_series[step_i])

        equity = max(equity - (trade_fee + trade_spr + trade_slp), 0.0)
        eq_curve[step_i + 1] = equity
        hourly_net_r[step_i] = (equity - eq_before) / eq_before if eq_before > 0.0 else 0.0
        hourly_gross_r[step_i] = (bar_price_pnl - bar_funding_drag) / eq_before if eq_before > 0.0 else 0.0
        hourly_non_price_r[step_i] = (
            (-bar_funding_drag - (bar_fee + bar_spr + bar_slp) - (trade_fee + trade_spr + trade_slp)) / eq_before
            if eq_before > 0.0
            else 0.0
        )

    # Metrics
    equity_end = float(eq_curve[-1])
    net_pnl = equity_end - equity_start
    net_ret_pct = (net_pnl / equity_start) * 100.0 if equity_start > 0.0 else 0.0
    if equity_end > 0.0 and equity_start > 0.0:
        ann_log_growth = math.log(equity_end / equity_start) / years
        monthly_comp_pct = (math.exp(ann_log_growth / 12.0) - 1.0) * 100.0
    else:
        ann_log_growth = -10.0
        monthly_comp_pct = -100.0

    std_net = float(np.std(hourly_net_r, ddof=1)) if t_steps > 1 else 0.0
    std_gross = float(np.std(hourly_gross_r, ddof=1)) if t_steps > 1 else 0.0
    net_sr = float(np.mean(hourly_net_r) / std_net * math.sqrt(HOURS_PER_YEAR)) if std_net > 1e-15 else 0.0
    gross_sr = float(np.mean(hourly_gross_r) / std_gross * math.sqrt(HOURS_PER_YEAR)) if std_gross > 1e-15 else 0.0
    realized_vol_ann = float(std_net * math.sqrt(HOURS_PER_YEAR))

    peaks = np.maximum.accumulate(eq_curve)
    dds = np.where(peaks > 0.0, (peaks - eq_curve) / peaks, 1.0)
    max_dd_pct = float(np.max(dds) * 100.0)

    turnover_rt_per_yr = (0.5 * tot_abs_dw) / years if years > 0.0 else 0.0
    tot_tx_cost = tot_fees + tot_spread + tot_slip + tot_liq_clear
    avg_cost_bps_rt = (2.0 * tot_tx_cost / tot_traded_notional * 1e4) if tot_traded_notional > 0.0 else 0.0
    funding_income = -tot_funding_drag
    pnl_recomp = tot_price_pnl + funding_income - tot_tx_cost
    conservation_err = abs(pnl_recomp - net_pnl)

    kelly_gmax = float((max(net_sr, 0.0) ** 2) / 2.0)
    fixed_sc = {
        f"${int(mc)}/mo": summarize_net_pnl(
            equity_start=equity_start,
            gross_pnl_usdt=tot_price_pnl,
            fees_usdt=tot_fees + tot_liq_clear,
            spread_usdt=tot_spread,
            slippage_usdt=tot_slip,
            rounding_drag_usdt=0.0,
            funding_usdt=tot_funding_drag,
            fixed_cost_usdt=mc * months_len,
        )
        for mc in FIXED_COSTS_MONTHLY
    }
    # Add exact monthly_net_usdt / annual_net_usdt / annual_return_pct for convenience
    fixed_sc_ext: dict[str, Any] = {}
    for k_fc, d_fc in fixed_sc.items():
        np_fc = float(d_fc["net_pnl_usdt"])
        fixed_sc_ext[k_fc] = {
            **d_fc,
            "monthly_net_usdt": float(np_fc / months_len) if months_len > 0.0 else 0.0,
            "annual_net_usdt": float(np_fc / years) if years > 0.0 else 0.0,
            "annual_return_pct": float((np_fc / equity_start) / years * 100.0) if (equity_start > 0.0 and years > 0.0) else 0.0,
        }

    if skip_mc_boot:
        ci_low, ci_high, l95_1s = 0.0, 0.0, 0.0
        mc_base = {"p_dd30_12m": 0.0, "median_max_dd_pct": 0.0, "p95_max_dd_pct": 0.0, "p99_max_dd_pct": 0.0, "breaker_trip_path_rate": 0.0}
        mc_tail = {"p_dd30_12m": 0.0, "median_max_dd_pct": 0.0, "p95_max_dd_pct": 0.0, "p99_max_dd_pct": 0.0, "breaker_trip_path_rate": 0.0}
    else:
        b_seed = boot_seed + (hash_id_to_int(f"{slice_name}|{track['track_id']}|{cost_regime}|{variant_id}|boot") % 10000)
        m_seed_b = mc_seed + (hash_id_to_int(f"{slice_name}|{track['track_id']}|{cost_regime}|{variant_id}|mc") % 10000)
        m_seed_t = mc_seed + (hash_id_to_int(f"{slice_name}|{track['track_id']}|{cost_regime}|{variant_id}|tail") % 10000)
        boot_res = _circular_block_boot_sharpe(hourly_net_r, block_len=BLOCK_LEN_H, n_boot=N_BOOT, seed=b_seed)
        ci_low = float(boot_res["boot_ci_low"])
        ci_high = float(boot_res["boot_ci_high"])
        l95_1s = float(boot_res["boot_l95"])
        mc_base = mc_dd_diagnostics(
            hourly_net_r, block_len=BLOCK_LEN_H, horizon_h=MC_HORIZON_H, n_paths=N_MC_PATHS,
            breaker_frac=DAILY_BREAKER_FRAC, seed=m_seed_b
        )
        if need_tail and r_mkt_override is not None and sigma_mkt_override is not None:
            rr_tail = hourly_net_r.copy()
            for step_i in range(1, t_steps):
                if tail_mask_override[step_i] and sigma_mkt_override[step_i] > 1e-12:
                    h_idx, w_arr = w_pre_list[step_i]
                    if len(h_idx) > 0:
                        ti = s_idx + step_i
                        sig_i = panel.sigma_720[ti - 1, h_idx]
                        sig_i = np.where(np.isfinite(sig_i) & (sig_i > 0.0), sig_i, sigma_mkt_override[step_i])
                        r_sync = (sig_i / sigma_mkt_override[step_i]) * r_mkt_override[step_i]
                        rr_tail[step_i] = float(np.sum(w_arr * r_sync) + hourly_non_price_r[step_i])
            mc_tail = mc_dd_diagnostics(
                rr_tail, block_len=BLOCK_LEN_H, horizon_h=MC_HORIZON_H, n_paths=N_MC_PATHS,
                breaker_frac=DAILY_BREAKER_FRAC, seed=m_seed_t
            )
        else:
            mc_tail = {"p_dd30_12m": 0.0, "median_max_dd_pct": 0.0, "p95_max_dd_pct": 0.0, "p99_max_dd_pct": 0.0, "breaker_trip_path_rate": 0.0}

    cfg_v = VARIANT_CFG.get(variant_id, {"arm": "REF", "mode": "ref"})
    res: dict[str, Any] = {
        "variant_id": variant_id,
        "arm": cfg_v["arm"],
        "mode": cfg_v["mode"],
        "track_id": track["track_id"],
        "universe": univ_name,
        "account_size_usdt": equity_start,
        "cost_regime": cost_regime,
        "slice": slice_name,
        "in_sample_flag": bool(slice_name == "pretrain" and cfg_v["arm"] in ("T1", "T2", "T4")),
        "g_max": g_max,
        "sigma_target": sigma_tgt,
        "t_valid_hours": t_steps,
        "years": years,
        "months": months_len,
        "equity_start_usdt": equity_start,
        "equity_end_usdt": equity_end,
        "monthly_comp_return_pct": monthly_comp_pct,
        "ann_log_growth": ann_log_growth,
        "net_pnl_usdt": net_pnl,
        "net_return_pct": net_ret_pct,
        "net_sharpe": net_sr,
        "gross_sharpe": gross_sr,
        "net_sharpe_ci_low": ci_low,
        "net_sharpe_ci_high": ci_high,
        "net_sharpe_l95_1s": l95_1s,
        "realized_vol_ann": realized_vol_ann,
        "max_drawdown_pct": max_dd_pct,
        "p_dd30_12m": mc_base["p_dd30_12m"],
        "p_dd30_12m_tail_rho1": mc_tail["p_dd30_12m"],
        "liquidations": liquidations,
        "ruin": bool(ruin),
        "breaker_trips": breaker_trips,
        "turnover_rt_per_yr": turnover_rt_per_yr,
        "avg_cost_bps_rt": avg_cost_bps_rt,
        "kelly_ceiling_gmax": kelly_gmax,
        "avg_gross_exposure": float(np.mean(gross_series)),
        "max_gross_exposure_trade_time": float(max_gross_trade),
        "max_gross_exposure_hourly": float(max_gross_hourly),
        "min_eq_over_mm_ratio": None if not math.isfinite(min_margin_ratio_eq_over_mm) else float(min_margin_ratio_eq_over_mm),
        "price_pnl_usdt": tot_price_pnl,
        "funding_income_usdt": funding_income,
        "fees_usdt": tot_fees,
        "spread_usdt": tot_spread,
        "slippage_usdt": tot_slip,
        "liq_clearance_fee_usdt": tot_liq_clear,
        "conservation_err_usdt": conservation_err,
        "n_orders": n_trades_orders,
        "n_forced_close": n_forced_closes,
        "n_rejected_min_notional": n_rejected_orders,
        "fill_fallback_pct": (100.0 * (n_fills_ohlc4 + n_fills_5m_fb) / n_trades_orders) if n_trades_orders > 0 else 0.0,
        "fixed_cost_scenarios": fixed_sc_ext,
    }
    return res, hourly_net_r


# ---------------------------------------------------------------------------
# Report Writer
# ---------------------------------------------------------------------------
def write_report(payload: dict[str, Any], out_path: Path) -> None:
    by_sel = {(r["track_id"], r["cost_regime"], r["variant_id"]): r for r in payload["results_selection"]}
    by_pre = {(r["track_id"], r["cost_regime"], r["variant_id"]): r for r in payload["results_pretrain"]}
    bars = payload["evaluation_bars"]
    t0 = payload["unit_tests_t0_t4"]
    tr = payload["training"]
    mt = payload["multiple_testing"]
    pd_p1 = payload["paired_diffs"]["variants_minus_p1"]
    pd_l3 = payload["paired_diffs"]["variants_minus_l3"]
    pd_t3 = payload["paired_diffs"]["t3_minus_t2"]

    lines: list[str] = []
    lines.append("# Phase 6 Stage 6B Report — PyTorch Causal Transformer (`T1`–`T4` at `1×` and `5×`)")
    lines.append("")
    lines.append(f"- **Generated (UTC):** `{payload['generated_utc']}` (`measured`, elapsed `{payload['elapsed_s']:.1f}s`)")
    lines.append(f"- **Prereg SHA-256 Verified:** `{payload['prereg_sha256']}` (`PASS`, matches `phase6_preregistration.sha256`)")
    lines.append(f"- **Seal Check (`assert_unsealed`):** **`PASS`** — `max(open_time_ms) = {payload['meta']['max_open_time_ms']}` (`{payload['meta']['max_open_time_utc']}`) `< {payload['meta']['sealed_cutoff_ms']}` (`measured`)")
    lines.append(f"- **Zero OI:** **`PASS`** (zero Open Interest columns loaded or derived)")
    lines.append(f"- **`T0` Causal-Mask & Future-Perturbation Invariance:** **`PASS`** (`mask max|Δ|`: `T1={t0['t0_causal_mask_max_abs_delta']['T1']}`, `T2/T3={t0['t0_causal_mask_max_abs_delta']['T2_T3']}`; `raw_feat max|Δ|={t0['t0_raw_feature_future_max_abs_delta']}`; `end2end max|Δ|={t0['t0_end_to_end_future_max_abs_delta']}`)")
    lines.append(f"- **`T4` Step-0 `E6` Parity:** **`PASS`** (`max|s_T4 - s_E6| = {t0['t4_step0_e6_parity_max_abs_delta']}`)")
    lines.append(f"- **Simulator Parity Checks (`acct_10k_top30 taker_1x`):** `P1_e6_base` PnL = `+${payload['meta']['p1_replay_pnl']:.2f}` (err `${payload['meta']['p1_parity_err_usdt']:.4f}` vs `+$1,971.55`); `L3_e6_lev5x_s60` PnL = `+${payload['meta']['l3_replay_pnl']:.2f}` (err `${payload['meta']['l3_parity_err_usdt']:.4f}` vs `+$11,887.13`) (`measured`)")
    lines.append(f"- **Seeds (`assumed` locked):** `SEED_P6_TORCH={SEED_P6_TORCH}`, `SEED_P6_BOOT={SEED_P6_BOOT}`, `SEED_P6_MC_DD={SEED_P6_MC_DD}`")
    lines.append(f"- **Model Params (`measured`):** Backbone **`{t0['param_counts']['T1_quantile']['backbone']:,}`** | `T1` Quantile **`{t0['param_counts']['T1_quantile']['total']:,}`** | `T2/T3/T4` Scalar **`{t0['param_counts']['T2_T3_T4_scalar']['total']:,}`**")
    lines.append(f"- **Pending Ledger Artifact:** `phase6b_pending_trials.parquet` (`432` rows, IDs `P6B-3808..P6B-4239`, `DSR(K=354)` & `DSR(K=361)` computed; `trials.parquet` NOT modified per concurrency rule)")
    lines.append("")

    # Gate verdict summary
    p6_1x = [v for v in VARIANTS if bars["acct_10k_top30"][v]["p6_1x_pass"]]
    p6_5x = [v for v in VARIANTS if bars["acct_10k_top30"][v]["p6_5x_pass"]]
    bar_a = [v for v in VARIANTS if bars["acct_10k_top30"][v]["bar_a_pass"]]
    lines.append("> [!IMPORTANT]")
    lines.append(
        f"> **Honest Gate Verdicts (`acct_10k_top30`, Selection, `measured`):**\n"
        f"> - **`P6-1X` (beats `P1_e6_base`, `P30<5%` base & `ρ=1.0`, no ruin, `2×>0`):** **`{len(p6_1x)}/4` PASS** ({', '.join(p6_1x) if p6_1x else 'NONE'})\n"
        f"> - **`P6-5X` (beats `L3_e6_lev5x_s60`, no ruin, `2×>0`):** **`{len(p6_5x)}/4` PASS** ({', '.join(p6_5x) if p6_5x else 'NONE'})\n"
        f"> - **`BAR-A` (`+10.0%/mo` Sel, `>=+3.0%/mo` Pre [`IN_SAMPLE_PRETRAIN` caveat for T1/T2/T4], no ruin, `2×>0`):** **`{len(bar_a)}/8` PASS** ({', '.join(bar_a) if bar_a else 'NONE'})"
    )
    lines.append("")

    # Section 1: Training / Post-training Summary
    lines.append("## 1. Training & Post-Training Diagnostics (`measured`)")
    lines.append("")
    lines.append("| Arm | Samples / Updates | Schedule | First Loss | Final Loss | Runtime (`s`) | Notes |")
    lines.append("| --- | --- | --- | ---: | ---: | ---: | --- |")
    lines.append(f"| `T1` Pinball | `{tr['T1']['n_samples']:,}` bars | `6 ep, batch 256, lr=1e-3` | `{tr['T1']['epoch_losses'][0]:.5f}` | `{tr['T1']['final_loss']:.5f}` | `{tr['T1']['elapsed_s']:.1f}` | Pre-training `stride=12h` |")
    lines.append(f"| `T2` Direct `L_log` | `{tr['T2']['n_pretrain_days']}` days (`{tr['T2']['n_chunks']}` chunks) | `10 ep, lr=3e-4, m=1.5` | `{tr['T2']['epoch_losses'][0]:.5f}` | `{tr['T2']['final_loss']:.5f}` | `{tr['T2']['elapsed_s']:.1f}` | Warm-start `T1` backbone |")
    lines.append(f"| `T3` Online Continual | `{tr['T3']['n_weekly_updates']}` weekly updates | `6 steps/w, lr=1e-4, EMA=0.25` | `{tr['T3']['loss_first_10w_mean']:.5f}` (1st 10w) | `{tr['T3']['loss_last_10w_mean']:.5f}` (last 10w) | `{tr['T3']['elapsed_s']:.1f}` | Max mat gap `{tr['T3']['max_target_minus_cutoff_ms']} ms` (`<=0` ok) |")
    lines.append(f"| `T4` `E6`-Residual | `{tr['T4']['n_pretrain_days']}` days | `10 ep, lr=3e-4, β=0.05` | `{tr['T4']['epoch_losses'][0]:.5f}` | `{tr['T4']['final_loss']:.5f}` | `{tr['T4']['elapsed_s']:.1f}` | `res_rms={tr['T4']['final_res_rms']:.4f}`, step-0 `max|Δ|=0.0` |")
    lines.append("")

    # Section 2: Selection Primary Results (acct_10k_top30)
    lines.append("## 2. Selection Results — `acct_10k_top30` (`2022-10-12 → 2023-12-16`, `measured`)")
    lines.append("")
    lines.append("| Variant | Cost | Net PnL ($) | Ann LogG | Mo Comp (`%`) | Net SR (`95% CI`) | Max DD (`%`) | `P30` Base / `ρ=1` | Turn/yr | Liq / Brk | `DSR(354)` / `DSR(361)` |")
    lines.append("| --- | :---: | ---: | ---: | ---: | :---: | ---: | :---: | ---: | :---: | :---: |")
    for vid in VARIANTS:
        for cr in COST_REGIMES:
            r = by_sel[("acct_10k_top30", cr, vid)]
            lines.append(
                f"| `{vid}` | `{cr}` | `${r['net_pnl_usdt']:+,.2f}` | `{r['ann_log_growth']:+.4f}` | `{r['monthly_comp_return_pct']:+.2f}%` | "
                f"`{r['net_sharpe']:+.4f}` (`[{r['net_sharpe_ci_low']:+.2f}, {r['net_sharpe_ci_high']:+.2f}]`) | "
                f"`{r['max_drawdown_pct']:.2f}%` | `{r['p_dd30_12m']:.4f}` / `{r['p_dd30_12m_tail_rho1']:.4f}` | "
                f"`{r['turnover_rt_per_yr']:.1f}` | `{r['liquidations']}` / `{r['breaker_trips']}` | "
                f"`{r['dsr_k354']:.4f}` / `{r['dsr_k361']:.4f}` |"
            )
    lines.append("")

    # Section 3: Primary Owner Account (acct_100_alt5_nosurv) + Fixed Costs
    lines.append("## 3. Selection Results — `acct_100_alt5_nosurv` (`$100` Primary Owner Account, Zero Survivorship, `measured`)")
    lines.append("")
    lines.append("| Variant | Cost | Net PnL ($) | Ann LogG | Mo Comp (`%`) | Net SR | Max DD (`%`) | `P30` Base / `ρ=1` | Turn/yr | Liq / Brk | `$0/mo` Ann / `$2/mo` Ann / `$5/mo` Ann |")
    lines.append("| --- | :---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | :---: | :---: |")
    for vid in VARIANTS:
        for cr in COST_REGIMES:
            r = by_sel[("acct_100_alt5_nosurv", cr, vid)]
            fc = r["fixed_cost_scenarios"]
            lines.append(
                f"| `{vid}` | `{cr}` | `${r['net_pnl_usdt']:+,.2f}` | `{r['ann_log_growth']:+.4f}` | `{r['monthly_comp_return_pct']:+.2f}%` | "
                f"`{r['net_sharpe']:+.4f}` | `{r['max_drawdown_pct']:.2f}%` | `{r['p_dd30_12m']:.4f}` / `{r['p_dd30_12m_tail_rho1']:.4f}` | "
                f"`{r['turnover_rt_per_yr']:.1f}` | `{r['liquidations']}` / `{r['breaker_trips']}` | "
                f"`${fc['$0/mo']['annual_net_usdt']:+.2f} ({fc['$0/mo']['annual_return_pct']:+.1f}%)` / "
                f"`${fc['$2/mo']['annual_net_usdt']:+.2f} ({fc['$2/mo']['annual_return_pct']:+.1f}%)` / "
                f"`${fc['$5/mo']['annual_net_usdt']:+.2f} ({fc['$5/mo']['annual_return_pct']:+.1f}%)` |"
            )
    lines.append("")
    lines.append("*Full VPS tiers (`$0 / $2 / $5 / $10 / $20 / mo`) stored in `phase6b_results.json` under `fixed_cost_scenarios`.*")
    lines.append("")

    # Section 4: Selection Results acct_1k_top30 (concise)
    lines.append("## 4. Selection Results — `acct_1k_top30` (`taker_1x` & `taker_2x`, `measured`)")
    lines.append("")
    lines.append("| Variant | Cost | Net PnL ($) | Ann LogG | Mo Comp (`%`) | Net SR | Max DD (`%`) | `P30` Base / `ρ=1` | Liq / Brk |")
    lines.append("| --- | :---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |")
    for vid in VARIANTS:
        for cr in COST_REGIMES:
            r = by_sel[("acct_1k_top30", cr, vid)]
            lines.append(
                f"| `{vid}` | `{cr}` | `${r['net_pnl_usdt']:+,.2f}` | `{r['ann_log_growth']:+.4f}` | `{r['monthly_comp_return_pct']:+.2f}%` | "
                f"`{r['net_sharpe']:+.4f}` | `{r['max_drawdown_pct']:.2f}%` | `{r['p_dd30_12m']:.4f}` / `{r['p_dd30_12m_tail_rho1']:.4f}` | "
                f"`{r['liquidations']}` / `{r['breaker_trips']}` |"
            )
    lines.append("")

    # Section 5: Paired Bootstrap Diffs & Phase 3 ML Comparison
    lines.append("## 5. Paired `168h` Block-Bootstrap Comparisons (`acct_10k_top30`, `taker_1x`, `B=1,000`, `measured`)")
    lines.append("")
    lines.append("| Comparison | `ΔLogG` (`/yr`) | `ΔLogG` 95% CI | `P(ΔLogG>0)` | `ΔNSR` | `ΔNSR` 95% CI | `P(ΔNSR>0)` | `ΔMaxDD` (pp) |")
    lines.append("| --- | ---: | :---: | ---: | ---: | :---: | ---: | ---: |")
    for vid in [v for v in VARIANTS if VARIANT_CFG[v]["mode"] == "1x"]:
        d = pd_p1["acct_10k_top30"][vid]
        lines.append(
            f"| `{vid} − P1_e6_base` | `{d['delta_logg']:+.4f}` | `[{d['delta_logg_ci_low']:+.4f}, {d['delta_logg_ci_high']:+.4f}]` | `{d['p_delta_logg_gt0']:.3f}` | "
            f"`{d['delta_nsr']:+.4f}` | `[{d['delta_nsr_ci_low']:+.4f}, {d['delta_nsr_ci_high']:+.4f}]` | `{d['p_delta_nsr_gt0']:.3f}` | `{d['delta_max_dd_pp']:+.2f}` |"
        )
    for vid in [v for v in VARIANTS if VARIANT_CFG[v]["mode"] == "5x"]:
        d = pd_l3["acct_10k_top30"][vid]
        lines.append(
            f"| `{vid} − L3_e6_lev5x_s60` | `{d['delta_logg']:+.4f}` | `[{d['delta_logg_ci_low']:+.4f}, {d['delta_logg_ci_high']:+.4f}]` | `{d['p_delta_logg_gt0']:.3f}` | "
            f"`{d['delta_nsr']:+.4f}` | `[{d['delta_nsr_ci_low']:+.4f}, {d['delta_nsr_ci_high']:+.4f}]` | `{d['p_delta_nsr_gt0']:.3f}` | `{d['delta_max_dd_pp']:+.2f}` |"
        )
    for mode, v3, v2 in (("1x", "T3_xf_cont_s12", "T2_xf_pt_s12"), ("5x", "T3_xf_cont_lev5x_s60", "T2_xf_pt_lev5x_s60")):
        d = pd_t3["acct_10k_top30"][mode]
        lines.append(
            f"| `{v3} − {v2}` | `{d['delta_logg']:+.4f}` | `[{d['delta_logg_ci_low']:+.4f}, {d['delta_logg_ci_high']:+.4f}]` | `{d['p_delta_logg_gt0']:.3f}` | "
            f"`{d['delta_nsr']:+.4f}` | `[{d['delta_nsr_ci_low']:+.4f}, {d['delta_nsr_ci_high']:+.4f}]` | `{d['p_delta_nsr_gt0']:.3f}` | `{d['delta_max_dd_pp']:+.2f}` |"
        )
    lines.append("")
    lines.append("### Comparison vs Phase 3 Tabular ML Anchors (`acct_10k_top30`, `taker_1x`, `measured` [phase3_stage1_report.md](file:///c:/Users/lgtm/Documents/trade/research/phase3/phase3_stage1_report.md))")
    lines.append("- `M1_ridge_14`: `-$1,631.43`, LogG `-0.1508`, Net SR `-1.0373`, DD `17.94%`, `taker_2x` LogG `-0.1842`")
    lines.append("- `M3_lgbm_14`: `-$2,027.16`, LogG `-0.1919`, Net SR `-1.3630`, DD `26.35%`, `taker_2x` LogG `-0.3194`")
    lines.append("- `P1_e6_base` (`1×`): `+$1,971.55`, LogG `+0.1524`, Net SR `+1.1590`, DD `10.04%`, `taker_2x` LogG `+0.0560`")
    lines.append("- `L3_e6_lev5x_s60` (`5×`): `+$11,887.13`, LogG `+0.6634`, Net SR `+1.2978`, DD `41.76%`, `taker_2x` LogG `+0.2293`")
    lines.append("")

    # Section 6: Pre-training Slice (explicit IN_SAMPLE_PRETRAIN caveat!)
    lines.append("## 6. Pre-training Slice (`2021-01-01 → 2022-10-09`, `taker_1x`, `acct_10k_top30`, `measured`)")
    lines.append("")
    lines.append("> [!WARNING]")
    lines.append("> **`IN_SAMPLE_PRETRAIN`:** `T1`, `T2`, and `T4` were trained on Pre-training; `T3` was warm-started from `T2` (so Pre-training is identical to `T2` and NOT out-of-sample!). Judge generalization strictly on Selection above.")
    lines.append("")
    lines.append("| Variant | Flag | Net PnL ($) | Ann LogG | Mo Comp (`%`) | Net SR | Max DD (`%`) | Turn/yr |")
    lines.append("| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for vid in VARIANTS:
        r = by_pre[("acct_10k_top30", "taker_1x", vid)]
        lines.append(
            f"| `{vid}` | `IN_SAMPLE_PRETRAIN` | `${r['net_pnl_usdt']:+,.2f}` | `{r['ann_log_growth']:+.4f}` | "
            f"`{r['monthly_comp_return_pct']:+.2f}%` | `{r['net_sharpe']:+.4f}` | `{r['max_drawdown_pct']:.2f}%` | `{r['turnover_rt_per_yr']:.1f}` |"
        )
    lines.append("")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 6 Stage 6B — PyTorch Causal Transformer (T1-T4)")
    parser.add_argument("--skip-trials-append", action="store_true", help="Do NOT touch research/trials.parquet (required under concurrent Stage 6A).")
    parser.add_argument("--pending-trials-out", type=str, default=str(PHASE6_DIR / "phase6b_pending_trials.parquet"))
    args = parser.parse_args()

    t_start = time.time()
    set_locked_determinism()
    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=== Phase 6 Stage 6B: PyTorch Causal Transformer (T1-T4) ===", flush=True)
    prereg_sha = verify_prereg_lock()
    print(f"[1/8] Prereg SHA-256 verified: {prereg_sha}", flush=True)

    # 2. Load unsealed panel + non-OI extra cols + build 22 causal features
    print("[2/8] Loading unsealed panel & building 22 causal features (zero OI)...", flush=True)
    panel, meta = load_panel_data()
    assert_unsealed(int(meta["max_open_time_ms"]))
    assert int(panel.ts_ms.max()) < SEALED_CUTOFF_MS, "Seal guard failed on panel.ts_ms!"
    ns_mask = load_alt5_nosurv_matrix(panel)
    panel_ns = make_nosurv_panel(panel, ns_mask)
    r2_feats = build_r2_features(panel)
    extra_cols = load_extra_panel_columns_no_oi(panel)
    mmr_arr = compute_symbol_mmr_array(panel.symbols)
    cov_cache: dict[tuple[int, tuple[int, ...]], np.ndarray] = {}

    feat_bundle = build_features_22(
        panel,
        r2_feats,
        extra_cols["trades"],
        extra_cols["time_to_next_funding"],
        extra_cols["quote_volume"],
        extra_cols["taker_buy_quote_volume"],
        extra_cols["premium_close"],
        extra_cols["funding_interval_h"],
    )
    x_std: np.ndarray = feat_bundle["x_std"]
    missing_count: np.ndarray = feat_bundle["missing_count"]
    scaler: dict[str, Any] = feat_bundle["scaler"]
    (CHECKPOINTS_DIR / "scaler_pretrain.json").write_text(json.dumps(scaler, indent=2), encoding="utf-8")

    e6_mat = compute_e6_signal_matrix(panel, r2_feats)
    t1_targets = compute_t1_targets(panel)
    daily = compute_daily_panel_data(panel, x_std, missing_count, e6_mat)
    n_sym = len(panel.symbols)
    print(
        f"      x_std={x_std.shape} {x_std.dtype}, Pre-train days={int(daily['pre_day_mask'].sum())}, "
        f"Selection days={int(daily['sel_day_mask'].sum())}",
        flush=True,
    )

    # 3. T0 Causal-Mask & Future-Perturbation Invariance + T4 Step-0 E6 Parity
    print("[3/8] Running T0 causal future-perturbation invariance & T4 step-0 E6 parity tests...", flush=True)
    unit_tests = run_t0_and_t4_unit_tests(panel, r2_feats, extra_cols, x_std, scaler, e6_mat)
    print("      T0 & T4 unit tests PASSED (max|delta| == 0.0 across all checks).", flush=True)

    # 4. Simulator parity check vs P1_e6_base (+$1,971.55) & L3_e6_lev5x_s60 (+$11,887.13)
    print("[4/8] Verifying simulator parity vs P1_e6_base and L3_e6_lev5x_s60...", flush=True)
    tail_mask_sel, r_mkt_sel, sig_mkt_sel = build_tail_shock_market(panel, "selection")
    tail_mask_pre, r_mkt_pre, sig_mkt_pre = build_tail_shock_market(panel, "pretrain")

    p1_sel_returns: dict[str, np.ndarray] = {}
    l3_sel_returns: dict[str, np.ndarray] = {}
    p1_res_by_track: dict[str, dict[str, Any]] = {}
    l3_res_by_track: dict[str, dict[str, Any]] = {}
    for trk in TRACKS:
        tid = trk["track_id"]
        pnl_u = panel_ns if trk["universe"] == "alt5_pit_nosurv" else panel
        rp1, rrp1 = simulate_signal_phase4b(pnl_u, e6_mat, mmr_arr, "P1_e6_base", 0.12, 1.0, trk, "taker_1x", "selection", cov_cache, skip_mc_boot=True)
        rl3, rrl3 = simulate_signal_phase4b(pnl_u, e6_mat, mmr_arr, "L3_e6_lev5x_s60", 0.60, 5.0, trk, "taker_1x", "selection", cov_cache, skip_mc_boot=True)
        p1_sel_returns[tid] = rrp1
        l3_sel_returns[tid] = rrl3
        p1_res_by_track[tid] = rp1
        l3_res_by_track[tid] = rl3

    p1_err = abs(p1_res_by_track["acct_10k_top30"]["net_pnl_usdt"] - 1971.55)
    l3_err = abs(l3_res_by_track["acct_10k_top30"]["net_pnl_usdt"] - 11887.13)
    print(
        f"      P1_e6_base replay=${p1_res_by_track['acct_10k_top30']['net_pnl_usdt']:+,.2f} (err=${p1_err:.4f}); "
        f"L3_e6_lev5x_s60 replay=${l3_res_by_track['acct_10k_top30']['net_pnl_usdt']:+,.2f} (err=${l3_err:.4f})",
        flush=True,
    )
    assert p1_err < 0.05, f"P1 parity failed: err=${p1_err:.4f} >= $0.05"
    assert l3_err < 0.05, f"L3 parity failed: err=${l3_err:.4f} >= $0.05"

    # 5. Train & Post-Train T1 -> T2 -> T3 and T4
    print("[5/8] Training T1 (Pinball), T2 (Direct L_log), T4 (Zero-Init E6-Residual), T3 (Weekly Continual)...", flush=True)
    pre_day_idxs = np.flatnonzero(daily["pre_day_mask"])
    sel_day_idxs = np.flatnonzero(daily["sel_day_mask"])
    all_day_idxs = np.concatenate([pre_day_idxs, sel_day_idxs])
    all_win_cache = build_daily_windows_cache(x_std, daily["day_idxs"], daily["train_mask"], all_day_idxs)
    pre_win_cache = {k: all_win_cache[int(k)] for k in pre_day_idxs if int(k) in all_win_cache}

    t1_model, t1_info = train_t1_pinball(panel, x_std, missing_count, t1_targets)
    torch.save(t1_model.state_dict(), CHECKPOINTS_DIR / "t1_pinball.pt")

    t2_model, t2_info = train_t2_policy(t1_model, daily, pre_win_cache, n_sym)
    torch.save(t2_model.state_dict(), CHECKPOINTS_DIR / "t2_policy.pt")

    t4_model, t4_info = train_t4_residual(daily, pre_win_cache, n_sym)
    torch.save(t4_model.state_dict(), CHECKPOINTS_DIR / "t4_residual.pt")

    t3_model, sig_t3, t3_info = run_t3_weekly_continual(t2_model, panel, x_std, missing_count, daily, all_win_cache)
    torch.save(t3_model.state_dict(), CHECKPOINTS_DIR / "t3_continual_final.pt")

    # Infer frozen daily 00:00Z signals for T1, T2, T4
    eval_day_ts = daily["day_idxs"]
    sig_t1 = infer_daily_signals_t1(t1_model, panel, x_std, missing_count, eval_day_ts)
    sig_t2 = infer_daily_signals_scalar(t2_model, panel, x_std, missing_count, eval_day_ts)
    sig_t4 = infer_daily_signals_scalar(t4_model, panel, x_std, missing_count, eval_day_ts, e6_mat=e6_mat)

    sig_by_arm: dict[str, np.ndarray] = {"T1": sig_t1, "T2": sig_t2, "T3": sig_t3, "T4": sig_t4}

    # Save precomputed daily 00:00Z signals for independent Statistician / Red Team verification
    np.savez_compressed(
        PHASE6_DIR / "signals_phase6b.npz",
        day_idxs=eval_day_ts,
        day_ts_ms=daily["day_ts_ms"],
        symbols=np.array(panel.symbols, dtype=object),
        sig_T1=sig_t1[eval_day_ts].astype(np.float32),
        sig_T2=sig_t2[eval_day_ts].astype(np.float32),
        sig_T3=sig_t3[eval_day_ts].astype(np.float32),
        sig_T4=sig_t4[eval_day_ts].astype(np.float32),
        sig_E6=e6_mat[eval_day_ts].astype(np.float32),
    )
    print(f"      Saved checkpoints to {CHECKPOINTS_DIR} and signals_phase6b.npz.", flush=True)

    # Informational signal correlation vs E6 on Selection top30_pit
    sig_corrs: dict[str, float] = {}
    sel_e6_v = e6_mat[eval_day_ts[daily["sel_day_mask"]]]
    sel_t30 = panel.in_top30[eval_day_ts[daily["sel_day_mask"]]]
    for arm in ("T1", "T2", "T3", "T4"):
        sv = sig_by_arm[arm][eval_day_ts[daily["sel_day_mask"]]]
        m = sel_t30 & np.isfinite(sv) & np.isfinite(sel_e6_v)
        sig_corrs[arm] = float(np.corrcoef(sv[m], sel_e6_v[m])[0, 1]) if np.sum(m) > 2 else 0.0
    print(f"      Selection signal corr vs E6: { {k: round(v, 4) for k, v in sig_corrs.items()} }", flush=True)

    # 6. Evaluate all 8 variants x 3 tracks x 2 cost regimes on Selection AND Pre-training
    print("[6/8] Running Phase 4B simulator across 8 variants x 3 tracks x 2 costs (Sel + Pre)...", flush=True)
    results_selection: list[dict[str, Any]] = []
    results_pretrain: list[dict[str, Any]] = []
    sel_returns: dict[tuple[str, str, str], np.ndarray] = {}

    for trk in TRACKS:
        tid = trk["track_id"]
        pnl_u = panel_ns if trk["universe"] == "alt5_pit_nosurv" else panel
        for cr in COST_REGIMES:
            for vid in VARIANTS:
                cfg_v = VARIANT_CFG[vid]
                s_mat = sig_by_arm[cfg_v["arm"]]
                r_sel, rr_sel = simulate_signal_phase4b(
                    pnl_u, s_mat, mmr_arr, vid, cfg_v["sigma_target"], cfg_v["g_max"],
                    trk, cr, "selection", cov_cache,
                    skip_mc_boot=False,
                    tail_mask_override=tail_mask_sel,
                    r_mkt_override=r_mkt_sel,
                    sigma_mkt_override=sig_mkt_sel,
                )
                results_selection.append(r_sel)
                sel_returns[(tid, cr, vid)] = rr_sel

                r_pre, _ = simulate_signal_phase4b(
                    pnl_u, s_mat, mmr_arr, vid, cfg_v["sigma_target"], cfg_v["g_max"],
                    trk, cr, "pretrain", cov_cache,
                    skip_mc_boot=True,
                )
                results_pretrain.append(r_pre)

                if cr == "taker_1x" and tid in ("acct_10k_top30", "acct_100_alt5_nosurv"):
                    print(
                        f"      Sel {tid:20s} {vid:22s}: PnL=${r_sel['net_pnl_usdt']:+9.2f} "
                        f"LogG={r_sel['ann_log_growth']:+.4f} NSR={r_sel['net_sharpe']:+.4f} "
                        f"DD={r_sel['max_drawdown_pct']:5.2f}% P30={r_sel['p_dd30_12m']:.4f}/{r_sel['p_dd30_12m_tail_rho1']:.4f} "
                        f"Liq={r_sel['liquidations']} Brk={r_sel['breaker_trips']}",
                        flush=True,
                    )

    # 7. DSR(K=354/361), Paired 168h Block-Bootstrap Diffs & Promotion Gates
    print("[7/8] Computing DSR(K=354/361), paired diffs & P6-1X / P6-5X / BAR-A gates...", flush=True)
    prior_df = pd.read_parquet(TRIALS_PARQUET)
    sanitized_prior_phases = {
        "phase2_round1_sanitized",
        "phase2_round2",
        "phase2_round3",
        "phase3_stage1",
        "phase4_portfolio",
        "phase4b_leverage_rr",
    }
    has_p6a = bool((prior_df["phase"] == "phase6a_new_edges").any())
    phases_for_var = sanitized_prior_phases | ({"phase6a_new_edges"} if has_p6a else set())
    prior_sr_hourly = (
        prior_df.loc[
            prior_df["phase"].isin(phases_for_var)
            & (prior_df["slice"] == "selection")
            & (prior_df["metric_name"] == "net_sharpe"),
            "metric_value",
        ]
        .astype(float)
        .to_numpy()
        / math.sqrt(HOURS_PER_YEAR)
    ).tolist()
    p6b_sr_hourly = [
        float(np.mean(rr) / np.std(rr, ddof=1)) if float(np.std(rr, ddof=1)) > 1e-15 else 0.0
        for rr in sel_returns.values()
    ]
    all_sr = prior_sr_hourly + p6b_sr_hourly
    var_sr_hourly = float(np.var(all_sr, ddof=1))

    for r in results_selection:
        rr = sel_returns[(r["track_id"], r["cost_regime"], r["variant_id"])]
        d354 = _compute_dsr(rr, k_trials=K_NOMINAL_EXITING, var_sr_hourly=var_sr_hourly)
        d361 = _compute_dsr(rr, k_trials=K_AUDIT_EXITING, var_sr_hourly=var_sr_hourly)
        psr1 = _psr_k1(rr)
        r["dsr_k354"] = float(d354["dsr"])
        r["dsr_k361"] = float(d361["dsr"])
        r["psr_k1"] = float(psr1)
        r["sr0_ann_k354"] = float(d354["sr_0_ann"])
        r["honesty_status"] = "RUIN_LIQUIDATED" if r["ruin"] else ("LOW_DSR_UNVALIDATED" if r["dsr_k354"] < 0.50 else "PASS_DSR")

    by_sel = {(r["track_id"], r["cost_regime"], r["variant_id"]): r for r in results_selection}
    by_pre = {(r["track_id"], r["cost_regime"], r["variant_id"]): r for r in results_pretrain}

    variants_minus_p1: dict[str, dict[str, Any]] = {}
    variants_minus_l3: dict[str, dict[str, Any]] = {}
    t3_minus_t2: dict[str, dict[str, Any]] = {}
    for trk in TRACKS:
        tid = trk["track_id"]
        variants_minus_p1[tid] = {}
        variants_minus_l3[tid] = {}
        t3_minus_t2[tid] = {}
        rr_p1 = p1_sel_returns[tid]
        rr_l3 = l3_sel_returns[tid]
        rp1 = p1_res_by_track[tid]
        rl3 = l3_res_by_track[tid]
        for vid in VARIANTS:
            rr_v = sel_returns[(tid, "taker_1x", vid)]
            rv = by_sel[(tid, "taker_1x", vid)]
            if VARIANT_CFG[vid]["mode"] == "1x":
                pb = paired_block_boot_p4(
                    rr_v, rr_p1, block_len=BLOCK_LEN_H, n_boot=N_BOOT,
                    seed=SEED_P6_BOOT + (hash_id_to_int(f"{tid}|{vid}-P1") % 1000)
                )
                variants_minus_p1[tid][vid] = {
                    "delta_logg": float(rv["ann_log_growth"] - rp1["ann_log_growth"]),
                    "delta_nsr": float(rv["net_sharpe"] - rp1["net_sharpe"]),
                    "delta_max_dd_pp": float(rv["max_drawdown_pct"] - rp1["max_drawdown_pct"]),
                    **pb,
                }
            else:
                lb = paired_block_boot_p4(
                    rr_v, rr_l3, block_len=BLOCK_LEN_H, n_boot=N_BOOT,
                    seed=SEED_P6_BOOT + (hash_id_to_int(f"{tid}|{vid}-L3") % 1000)
                )
                variants_minus_l3[tid][vid] = {
                    "delta_logg": float(rv["ann_log_growth"] - rl3["ann_log_growth"]),
                    "delta_nsr": float(rv["net_sharpe"] - rl3["net_sharpe"]),
                    "delta_max_dd_pp": float(rv["max_drawdown_pct"] - rl3["max_drawdown_pct"]),
                    **lb,
                }
        for mode, v3, v2 in (("1x", "T3_xf_cont_s12", "T2_xf_pt_s12"), ("5x", "T3_xf_cont_lev5x_s60", "T2_xf_pt_lev5x_s60")):
            tb = paired_block_boot_p4(
                sel_returns[(tid, "taker_1x", v3)], sel_returns[(tid, "taker_1x", v2)],
                block_len=BLOCK_LEN_H, n_boot=N_BOOT,
                seed=SEED_P6_BOOT + (hash_id_to_int(f"{tid}|{v3}-{v2}") % 1000)
            )
            r3 = by_sel[(tid, "taker_1x", v3)]
            r2r = by_sel[(tid, "taker_1x", v2)]
            t3_minus_t2[tid][mode] = {
                "delta_logg": float(r3["ann_log_growth"] - r2r["ann_log_growth"]),
                "delta_nsr": float(r3["net_sharpe"] - r2r["net_sharpe"]),
                "delta_max_dd_pp": float(r3["max_drawdown_pct"] - r2r["max_drawdown_pct"]),
                **tb,
            }

    # Promotion gates
    evaluation_bars: dict[str, dict[str, Any]] = {}
    for trk in TRACKS:
        tid = trk["track_id"]
        evaluation_bars[tid] = {}
        for vid in VARIANTS:
            r1 = by_sel[(tid, "taker_1x", vid)]
            r2 = by_sel[(tid, "taker_2x", vid)]
            rp = by_pre[(tid, "taker_1x", vid)]
            is_1x = VARIANT_CFG[vid]["mode"] == "1x"
            p6_1x = bool(
                is_1x
                and r1["ann_log_growth"] > P1_LOGG_10K
                and r1["net_sharpe"] > P1_NSR_10K
                and r1["p_dd30_12m"] < MAX_P_DD30_GATE
                and r1["p_dd30_12m_tail_rho1"] < MAX_P_DD30_GATE
                and (not r1["ruin"])
                and r1["liquidations"] == 0
                and r2["ann_log_growth"] > 0.0
            )
            p6_5x = bool(
                (not is_1x)
                and r1["ann_log_growth"] > L3_LOGG_10K
                and r1["net_sharpe"] > L3_NSR_10K
                and (not r1["ruin"])
                and r1["liquidations"] == 0
                and r2["ann_log_growth"] > 0.0
            )
            bar_a = bool(
                r1["monthly_comp_return_pct"] >= BAR_A_SEL_MONTHLY_PCT
                and r1["ann_log_growth"] >= BAR_A_SEL_LOGG
                and (not r1["ruin"])
                and r1["liquidations"] == 0
                and r2["ann_log_growth"] > 0.0
                and rp["monthly_comp_return_pct"] >= BAR_A_PRE_MONTHLY_PCT
                and rp["ann_log_growth"] >= BAR_A_PRE_LOGG
            )
            evaluation_bars[tid][vid] = {
                "p6_1x_pass": p6_1x,
                "p6_5x_pass": p6_5x,
                "bar_a_pass": bar_a,
            }

    # 8. Write phase6b_results.json, phase6b_report.md, and phase6b_pending_trials.parquet (432 rows!)
    print("[8/8] Writing JSON, Markdown report & phase6b_pending_trials.parquet (432 rows)...", flush=True)
    date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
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
    rows_pending: list[dict[str, Any]] = []
    trial_num = TRIAL_ID_START_NUM - 1
    for r in results_selection:
        notes_str = (
            f"phase={PHASE_TAG_6B};arm={r['arm']};mode={r['mode']};cost_regime={r['cost_regime']};"
            f"g_max={r['g_max']:.1f};K_nominal_sel={K_NOMINAL_EXITING};K_audit={K_AUDIT_EXITING};"
            f"dsr_k361={r['dsr_k361']:.4f};psr_k1={r['psr_k1']:.4f};"
            f"monthly_comp_pct={r['monthly_comp_return_pct']:.4f};"
            f"liquidations={r['liquidations']};ruin={r['ruin']};breaker_trips={r['breaker_trips']};"
            f"p_dd30_tail_rho1={r['p_dd30_12m_tail_rho1']:.4f};seed_torch={SEED_P6_TORCH};"
            f"var_sr_incl_p6a={has_p6a}"
        )
        m_vals = {
            "net_log_growth_ann": (r["ann_log_growth"], "", ""),
            "net_sharpe": (r["net_sharpe"], f"{r['net_sharpe_ci_low']:.4f}", f"{r['net_sharpe_ci_high']:.4f}"),
            "gross_sharpe": (r["gross_sharpe"], "", ""),
            "net_pnl_usdt": (r["net_pnl_usdt"], "", ""),
            "max_drawdown_pct": (r["max_drawdown_pct"], "", ""),
            "p_dd30_12m": (r["p_dd30_12m"], "", ""),
            "turnover_rt_per_yr": (r["turnover_rt_per_yr"], "", ""),
            "avg_cost_bps_rt": (r["avg_cost_bps_rt"], "", ""),
            "dsr_running": (r["dsr_k354"], "", ""),
        }
        for mn in metric_order:
            trial_num += 1
            mv, cil, cih = m_vals[mn]
            rows_pending.append({
                "trial_id": f"P6B-{trial_num:04d}",
                "phase": PHASE_TAG_6B,
                "date_utc": date_str,
                "author": "ml_engineer",
                "variant_name": f"{r['variant_id']}|{r['cost_regime']}",
                "universe": r["universe"],
                "account_size_usdt": int(round(r["account_size_usdt"])),
                "slice": "selection",
                "metric_name": mn,
                "metric_value": float(mv),
                "ci_low": float(cil) if cil != "" else float("nan"),
                "ci_high": float(cih) if cih != "" else float("nan"),
                "status": r["honesty_status"],
                "notes": notes_str,
                "code_ref": "research/phase6/run_phase6b_transformer.py",
            })

    assert len(rows_pending) == EXPECTED_ROWS_APPEND, f"Expected {EXPECTED_ROWS_APPEND} rows, got {len(rows_pending)}"
    assert rows_pending[0]["trial_id"] == "P6B-3808" and rows_pending[-1]["trial_id"] == "P6B-4239"
    pending_df = normalise_trials_frame(pd.DataFrame(rows_pending), TRIALS_COLUMNS)
    pending_path = Path(args.pending_trials_out)
    write_parquet_atomic(pending_df, pending_path)
    print(f"      Wrote {len(pending_df)} pending rows ({rows_pending[0]['trial_id']}..{rows_pending[-1]['trial_id']}) to {pending_path}", flush=True)

    if not args.skip_trials_append:
        raise RuntimeError("Stage 6B safety guard: run with --skip-trials-append while Stage 6A runs concurrently.")

    payload: dict[str, Any] = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": float(time.time() - t_start),
        "prereg_sha256": prereg_sha,
        "seeds": {
            "SEED_P6_TORCH": SEED_P6_TORCH,
            "SEED_P6_BOOT": SEED_P6_BOOT,
            "SEED_P6_MC_DD": SEED_P6_MC_DD,
        },
        "meta": {
            "max_open_time_ms": int(meta["max_open_time_ms"]),
            "max_open_time_utc": meta["max_open_time_utc"],
            "sealed_cutoff_ms": int(meta["sealed_cutoff_ms"]),
            "p1_replay_pnl": float(p1_res_by_track["acct_10k_top30"]["net_pnl_usdt"]),
            "p1_parity_err_usdt": float(p1_err),
            "l3_replay_pnl": float(l3_res_by_track["acct_10k_top30"]["net_pnl_usdt"]),
            "l3_parity_err_usdt": float(l3_err),
            "zero_oi_verified": True,
            "signal_corr_vs_e6_sel_top30": sig_corrs,
        },
        "unit_tests_t0_t4": unit_tests,
        "training": {
            "T1": t1_info,
            "T2": t2_info,
            "T3": t3_info,
            "T4": t4_info,
        },
        "multiple_testing": {
            "phase_tag": PHASE_TAG_6B,
            "k_nominal_exiting": K_NOMINAL_EXITING,
            "k_audit_exiting": K_AUDIT_EXITING,
            "var_sr_hourly": var_sr_hourly,
            "var_sr_included_phase6a": has_p6a,
            "n_sr_configs_in_var": len(all_sr),
            "pending_trials_path": str(pending_path),
            "pending_rows": len(pending_df),
            "first_trial_id": rows_pending[0]["trial_id"],
            "last_trial_id": rows_pending[-1]["trial_id"],
            "trials_parquet_modified": False,
        },
        "phase3_ml_anchors": PHASE3_ML_ANCHORS,
        "p1_reference": {k: v for k, v in p1_res_by_track.items()},
        "l3_reference": {k: v for k, v in l3_res_by_track.items()},
        "paired_diffs": {
            "variants_minus_p1": variants_minus_p1,
            "variants_minus_l3": variants_minus_l3,
            "t3_minus_t2": t3_minus_t2,
        },
        "evaluation_bars": evaluation_bars,
        "results_selection": results_selection,
        "results_pretrain": results_pretrain,
    }

    json_path = PHASE6_DIR / "phase6b_results.json"
    rep_path = PHASE6_DIR / "phase6b_report.md"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_report(payload, rep_path)

    print(f"DONE in {time.time() - t_start:.1f}s.", flush=True)
    print(f"  JSON:    {json_path}", flush=True)
    print(f"  Report:  {rep_path}", flush=True)
    print(f"  Pending: {pending_path}", flush=True)


if __name__ == "__main__":
    main()
