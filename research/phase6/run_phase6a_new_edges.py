"""Phase 6 Stage 6A — Four New Orthogonal Causal Edges (N1-N4) at 1x and 5x.

Strictly implements locked ``research/phase6/phase6_preregistration.md``
(SHA-256 verified against ``research/phase6/phase6_preregistration.sha256`` at runtime).

Locked 8 Stage 6A variants (zero threshold tuning, zero OI features, strictly causal):
  1. N1_ofi_s12            (N1_ofi_trend,           1x: sigma_target=0.12, G_max=1.0)
  2. N1_ofi_lev5x_s60      (N1_ofi_trend,           5x: sigma_target=0.60, G_max=5.0)
  3. N2_basis_s12          (N2_basis_momentum,      1x: sigma_target=0.12, G_max=1.0)
  4. N2_basis_lev5x_s60    (N2_basis_momentum,      5x: sigma_target=0.60, G_max=5.0)
  5. N3_uncrowd_s12        (N3_uncrowded_trend,     1x: sigma_target=0.12, G_max=1.0)
  6. N3_uncrowd_lev5x_s60  (N3_uncrowded_trend,     5x: sigma_target=0.60, G_max=5.0)
  7. N4_btcspill_s12       (N4_btc_spillover_trend, 1x: sigma_target=0.12, G_max=1.0)
  8. N4_btcspill_lev5x_s60 (N4_btc_spillover_trend, 5x: sigma_target=0.60, G_max=5.0)

Reuses exact Phase 4B portfolio simulator mechanics:
  - Daily 00:00Z rebalance, VolNorm(lambda_cov=0.10), kappa_b=4.0, p_bar_5m[t+1]
  - Tier 1 MMR cross-margin liquidation (BTC/ETH 0.50%, alts 1.00%, 0.50% clearance fee)
  - External -25.0% UTC daily-loss breaker
  - Exact Decimal ROUND_FLOOR quantization
  - Paired 168h circular block bootstrap (B=1,000, SEED_P6_BOOT=20260602)
  - 10,000-path MC P(DD>=30%, 12m) base & rho=1.0 tail shock (SEED_P6_MC_DD=20260603)
  - Fixed infra costs: $0 / $2 / $5 / $10 / $20 / month

Hard constraints:
  - Final 50% (>= 2023-12-18 00:00:00Z, SEALED_CUTOFF_MS=1702857600000) STRICTLY SEALED.
  - Zero Open Interest (OI) columns loaded or derived.
  - Research code only — no live orders, no exchange keys, no real money.
"""

from __future__ import annotations

import argparse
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
    _compute_dsr,
    fmt_pct,
    fmt_usdt,
    hash_id_to_int,
    load_panel_data,
)
from research.phase2.run_phase2_postfix_check import load_alt5_nosurv_matrix, make_nosurv_panel
from research.phase2.run_phase2_round2 import (
    KAPPA_B_R2,
    R2Features,
    _get_sigma_r2_ann,
    build_r2_features,
)
from research.phase4.run_phase4_portfolio import (
    _psr_k1,
    mc_dd_diagnostics,
    paired_block_boot_p4,
)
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
from research.pipeline.artifacts import append_trials_rows, count_trials_rows
from research.pipeline.costs import summarize_net_pnl
from research.pipeline.execution import DailyLossBreaker
from research.pipeline.splits import HOUR_MS, PRETRAIN_START_MS, SEALED_CUTOFF_MS, assert_unsealed

# ---------------------------------------------------------------------------
# Phase 6 Stage 6A Immutable Constants & Locked Paths
# ---------------------------------------------------------------------------

PHASE6_DIR = Path(__file__).resolve().parent
PREREG_PATH = PHASE6_DIR / "phase6_preregistration.md"
PREREG_SHA_PATH = PHASE6_DIR / "phase6_preregistration.sha256"
PHASE4_RESULTS_JSON = ROOT / "research" / "phase4" / "phase4_results.json"
PHASE4B_RESULTS_JSON = ROOT / "research" / "phase4b" / "phase4b_results.json"

SEED_P6_BOOT: int = 20260602
SEED_P6_MC_DD: int = 20260603

EXPECTED_TRIALS_BEFORE: int = 3375
EXPECTED_ROWS_APPEND: int = 432
K_NOMINAL_ENTERING: int = 258
K_NOMINAL_NEW_6A: int = 48
K_NOMINAL_EXITING_6A: int = 306
K_NOMINAL_AUDIT_6A: int = 313
K_NOMINAL_FULL_P6_PROV: int = 354

BAR_A_SEL_MONTHLY_PCT: float = 10.0
BAR_A_SEL_LOGG: float = 12.0 * math.log(1.10)      # 1.143722
BAR_A_PRE_MONTHLY_PCT: float = 3.0
BAR_A_PRE_LOGG: float = 12.0 * math.log(1.03)      # 0.354706
P6_1X_MAX_PDD30: float = 0.05

# Reference gates from locked phase6_preregistration.md Sec 1.3 & 5.2 (also checked vs JSON)
P1_10K_REF_LOGG: float = 0.15240690175790603
P1_10K_REF_NSR: float = 1.1589695953552521
L3_10K_REF_LOGG: float = 0.663427
L3_10K_REF_NSR: float = 1.297768

VARIANTS_6A: tuple[str, ...] = (
    "N1_ofi_s12",
    "N1_ofi_lev5x_s60",
    "N2_basis_s12",
    "N2_basis_lev5x_s60",
    "N3_uncrowd_s12",
    "N3_uncrowd_lev5x_s60",
    "N4_btcspill_s12",
    "N4_btcspill_lev5x_s60",
)

VARIANT_CFG_6A: dict[str, dict[str, Any]] = {
    "N1_ofi_s12":            {"edge": "N1_ofi_trend",           "mode": "1x", "sigma_target": 0.12, "g_max": 1.0, "anchor": "P1_e6_base"},
    "N1_ofi_lev5x_s60":      {"edge": "N1_ofi_trend",           "mode": "5x", "sigma_target": 0.60, "g_max": 5.0, "anchor": "L3_e6_lev5x_s60"},
    "N2_basis_s12":          {"edge": "N2_basis_momentum",      "mode": "1x", "sigma_target": 0.12, "g_max": 1.0, "anchor": "P1_e6_base"},
    "N2_basis_lev5x_s60":    {"edge": "N2_basis_momentum",      "mode": "5x", "sigma_target": 0.60, "g_max": 5.0, "anchor": "L3_e6_lev5x_s60"},
    "N3_uncrowd_s12":        {"edge": "N3_uncrowded_trend",     "mode": "1x", "sigma_target": 0.12, "g_max": 1.0, "anchor": "P1_e6_base"},
    "N3_uncrowd_lev5x_s60":  {"edge": "N3_uncrowded_trend",     "mode": "5x", "sigma_target": 0.60, "g_max": 5.0, "anchor": "L3_e6_lev5x_s60"},
    "N4_btcspill_s12":       {"edge": "N4_btc_spillover_trend", "mode": "1x", "sigma_target": 0.12, "g_max": 1.0, "anchor": "P1_e6_base"},
    "N4_btcspill_lev5x_s60": {"edge": "N4_btc_spillover_trend", "mode": "5x", "sigma_target": 0.60, "g_max": 5.0, "anchor": "L3_e6_lev5x_s60"},
}

TRACKS: tuple[dict[str, Any], ...] = (
    {"track_id": "acct_10k_top30",       "equity": 10_000.0, "universe": "top30_pit"},
    {"track_id": "acct_1k_top30",        "equity": 1_000.0,  "universe": "top30_pit"},
    {"track_id": "acct_100_alt5_nosurv", "equity": 100.0,    "universe": "alt5_pit_nosurv"},
)

COST_REGIMES: tuple[str, ...] = ("taker_1x", "taker_2x")

# ---------------------------------------------------------------------------
# Prereg Lock & Extra Column Loader (Zero OI, Strictly Unsealed)
# ---------------------------------------------------------------------------

def verify_prereg_lock() -> str:
    """Verify phase6_preregistration.md SHA-256 matches phase6_preregistration.sha256."""
    expected = PREREG_SHA_PATH.read_text(encoding="utf-8").strip().split()[0].upper()
    actual = hashlib.sha256(PREREG_PATH.read_bytes()).hexdigest().upper()
    if actual != expected:
        raise RuntimeError(f"Phase 6 prereg SHA-256 mismatch: actual={actual} expected={expected}")
    return actual


@dataclass
class ExtraCols:
    """Extra aligned (T, N) matrices loaded strictly from unsealed panel + warmup (zero OI)."""

    quote_volume: np.ndarray
    taker_buy_quote_volume: np.ndarray
    premium_close: np.ndarray
    mark_close: np.ndarray
    funding_per_h: np.ndarray
    funding_interval_h: np.ndarray


def load_extra_columns(panel: PanelData) -> ExtraCols:
    """Load quote_volume & taker_buy_quote_volume aligned to PanelData (zero OI, sealed guard)."""
    hp_path = PANEL_DIR / "hourly_panel.parquet"
    wp_path = PANEL_DIR / "warmup_2020_12.parquet"
    extra_cols = ["open_time_ms", "symbol", "quote_volume", "taker_buy_quote_volume"]
    for c in extra_cols:
        assert "open_interest" not in c.lower() and not c.lower().startswith("oi_"), f"OI forbidden: {c}"

    hp = pd.read_parquet(hp_path, columns=extra_cols)
    wp = pd.read_parquet(wp_path, columns=extra_cols)
    assert_unsealed(hp["open_time_ms"])
    assert_unsealed(wp["open_time_ms"])
    assert int(hp["open_time_ms"].max()) < SEALED_CUTOFF_MS
    assert int(wp["open_time_ms"].max()) < PRETRAIN_START_MS

    df = pd.concat([wp, hp], ignore_index=True)
    del hp, wp
    ts_min = int(panel.ts_ms[0])
    t_len, n_sym = panel.close.shape
    t_idx = ((df["open_time_ms"].to_numpy(dtype=np.int64) - ts_min) // HOUR_MS).astype(np.int64)
    s_idx = df["symbol"].map(panel.sym_to_idx).to_numpy(dtype=np.int64)
    assert int(t_idx.min()) >= 0 and int(t_idx.max()) < t_len, "Extra col timestamp out of range!"

    qv = np.full((t_len, n_sym), np.nan, dtype=np.float64)
    tbqv = np.full((t_len, n_sym), np.nan, dtype=np.float64)
    qv[t_idx, s_idx] = df["quote_volume"].to_numpy(dtype=np.float64, na_value=np.nan)
    tbqv[t_idx, s_idx] = df["taker_buy_quote_volume"].to_numpy(dtype=np.float64, na_value=np.nan)

    return ExtraCols(
        quote_volume=qv,
        taker_buy_quote_volume=tbqv,
        premium_close=panel.premium_close,
        mark_close=panel.mark_close,
        funding_per_h=panel.funding_per_h,
        funding_interval_h=panel.funding_interval_h,
    )


# ---------------------------------------------------------------------------
# Same-Epoch Strictly Causal Rolling Helpers
# ---------------------------------------------------------------------------

def _epoch_change_flags(epoch: np.ndarray) -> np.ndarray:
    t_len, n_sym = epoch.shape
    ep_chg = np.zeros((t_len, n_sym), dtype=bool)
    ep_chg[1:] = epoch[1:] != epoch[:-1]
    return ep_chg


def _has_epoch_change_in_window(ep_chg: np.ndarray, window: int) -> np.ndarray:
    return pd.DataFrame(ep_chg.astype(np.int32)).rolling(window, min_periods=1).sum().to_numpy(dtype=np.float64) > 0.0


def _rolling_epoch_sum_cnt(
    arr: np.ndarray,
    epoch: np.ndarray,
    ep_chg: np.ndarray,
    window: int,
    min_cnt: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact same-epoch rolling sum & finite count over [t-window+1 .. t]."""
    t_len, n_sym = arr.shape
    df = pd.DataFrame(arr)
    r_cnt = df.rolling(window, min_periods=1).count().to_numpy(dtype=np.float64)
    r_sum = df.rolling(window, min_periods=min_cnt).sum().to_numpy(dtype=np.float64)
    has_chg = _has_epoch_change_in_window(ep_chg, window)

    out_sum = np.where((~has_chg) & (r_cnt >= float(min_cnt)) & (epoch >= 0), r_sum, np.nan)
    out_cnt = np.where((~has_chg) & (epoch >= 0), r_cnt, 0.0)

    slow_r, slow_c = np.nonzero(has_chg & (epoch >= 0))
    for ti, ji in zip(slow_r, slow_c):
        lo = max(0, int(ti) - window + 1)
        ep_cur = epoch[ti, ji]
        seg = arr[lo : ti + 1, ji]
        m = (epoch[lo : ti + 1, ji] == ep_cur) & np.isfinite(seg)
        cnt = int(np.sum(m))
        out_cnt[ti, ji] = float(cnt)
        if cnt >= min_cnt:
            out_sum[ti, ji] = float(np.sum(seg[m]))
    return out_sum, out_cnt


def _rolling_epoch_mean_std(
    arr: np.ndarray,
    epoch: np.ndarray,
    ep_chg: np.ndarray,
    window: int,
    min_cnt: int,
    *,
    need_std: bool = False,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Exact same-epoch rolling mean (and optional ddof=1 std) over [t-window+1 .. t]."""
    df = pd.DataFrame(arr)
    r_cnt = df.rolling(window, min_periods=1).count().to_numpy(dtype=np.float64)
    r_mean = df.rolling(window, min_periods=min_cnt).mean().to_numpy(dtype=np.float64)
    has_chg = _has_epoch_change_in_window(ep_chg, window)

    fast_ok = (~has_chg) & (r_cnt >= float(min_cnt)) & (epoch >= 0)
    out_mean = np.where(fast_ok, r_mean, np.nan)

    out_std: np.ndarray | None = None
    if need_std:
        r_std = df.rolling(window, min_periods=min_cnt).std(ddof=1).to_numpy(dtype=np.float64)
        out_std = np.where(fast_ok, r_std, np.nan)

    slow_r, slow_c = np.nonzero(has_chg & (epoch >= 0))
    for ti, ji in zip(slow_r, slow_c):
        lo = max(0, int(ti) - window + 1)
        ep_cur = epoch[ti, ji]
        seg = arr[lo : ti + 1, ji]
        m = (epoch[lo : ti + 1, ji] == ep_cur) & np.isfinite(seg)
        cnt = int(np.sum(m))
        if cnt >= min_cnt:
            vals = seg[m]
            out_mean[ti, ji] = float(np.mean(vals))
            if out_std is not None and cnt >= 2:
                out_std[ti, ji] = float(np.std(vals, ddof=1))
    return out_mean, out_std


# ---------------------------------------------------------------------------
# Exact Locked Stage 6A Causal Signal Builders (E6, N1, N2, N3, N4)
# ---------------------------------------------------------------------------

def build_e6_matrix(panel: PanelData, r2: R2Features) -> np.ndarray:
    """Exact locked E6 signal matrix matching run_phase4b_leverage_rr._compute_e6_signal_and_vol."""
    valid = (
        panel.present
        & (~panel.is_frozen)
        & np.isfinite(panel.sigma_720)
        & (panel.sigma_720 > 0.0)
        & panel.valid_72h
        & panel.valid_168h
        & panel.valid_336h
        & r2.valid_720h
    )
    sig720 = panel.sigma_720
    with np.errstate(divide="ignore", invalid="ignore"):
        s = 0.25 * (
            np.tanh(panel.r_72h / (sig720 * math.sqrt(72.0)))
            + np.tanh(panel.r_168h / (sig720 * math.sqrt(168.0)))
            + np.tanh(panel.r_336h / (sig720 * math.sqrt(336.0)))
            + np.tanh(r2.r_720h / (sig720 * math.sqrt(720.0)))
        )
    return np.where(valid & np.isfinite(s), s, np.nan)


def build_stage6a_signals(
    panel: PanelData,
    r2: R2Features,
    extra: ExtraCols,
) -> dict[str, Any]:
    """Compute exact strictly causal (T, N) signal matrices for E6 and N1-N4."""
    ep = panel.contract_epoch
    ep_chg = _epoch_change_flags(ep)
    active_nf = (
        panel.present
        & (~panel.is_frozen)
        & (ep >= 0)
        & np.isfinite(panel.close)
        & (panel.close > 0.0)
    )
    burn720 = panel.epoch_active_run >= 720

    s_e6 = build_e6_matrix(panel, r2)

    # ------------------------------------------------------------------
    # N1_ofi_trend (2602.00776, 2607.27070)
    # ------------------------------------------------------------------
    qv = extra.quote_volume
    tbqv = extra.taker_buy_quote_volume
    f_mask = active_nf & np.isfinite(qv) & (qv > 0.0) & np.isfinite(tbqv) & (tbqv >= 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        ofi_raw = np.where(f_mask, np.clip(2.0 * tbqv / qv - 1.0, -1.0, 1.0), np.nan)
    tbqv_clean = np.where(f_mask, tbqv, np.nan)
    qv_clean = np.where(f_mask, qv, np.nan)

    _, sig_ofi_720 = _rolling_epoch_mean_std(ofi_raw, ep, ep_chg, 720, 168, need_std=True)
    assert sig_ofi_720 is not None

    n1_terms: list[np.ndarray] = []
    for win_l in (72, 168, 336, 720):
        min_c = int(math.ceil(0.80 * win_l))
        sum_tb, cnt_tb = _rolling_epoch_sum_cnt(tbqv_clean, ep, ep_chg, win_l, min_c)
        sum_qv, _ = _rolling_epoch_sum_cnt(qv_clean, ep, ep_chg, win_l, min_c)
        with np.errstate(divide="ignore", invalid="ignore"):
            ok_l = (cnt_tb >= float(min_c)) & np.isfinite(sum_tb) & np.isfinite(sum_qv) & (sum_qv > 0.0)
            ofi_l = np.where(ok_l, np.clip(2.0 * sum_tb / sum_qv - 1.0, -1.0, 1.0), np.nan)
            s_eff = np.maximum(sig_ofi_720 * math.sqrt(4.0 / float(win_l)), 0.005)
            term = np.where(ok_l & np.isfinite(s_eff), np.tanh(ofi_l / s_eff), np.nan)
        n1_terms.append(term)
    s_n1_raw = 0.25 * (n1_terms[0] + n1_terms[1] + n1_terms[2] + n1_terms[3])
    s_n1 = np.where(burn720 & np.isfinite(sig_ofi_720) & np.isfinite(s_n1_raw), s_n1_raw, np.nan)

    # ------------------------------------------------------------------
    # N2_basis_momentum (2212.06888, 2310.11771, 2601.06084)
    # ------------------------------------------------------------------
    prem = extra.premium_close
    f_int = extra.funding_interval_h
    mk = extra.mark_close
    cl = panel.close

    p_mask = active_nf & np.isfinite(prem) & ((f_int > 2.0) | np.isnan(f_int))
    p_clip = np.where(p_mask, np.clip(prem, -0.05, 0.05), np.nan)
    b_mask = active_nf & np.isfinite(mk) & (mk > 0.0) & np.isfinite(cl) & (cl > 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        b_clip = np.where(b_mask, np.clip(np.log(cl / mk), -0.05, 0.05), np.nan)

    p_m72, _ = _rolling_epoch_mean_std(p_clip, ep, ep_chg, 72, int(math.ceil(0.80 * 72)))
    p_m168, _ = _rolling_epoch_mean_std(p_clip, ep, ep_chg, 168, int(math.ceil(0.80 * 168)))
    p_m336, _ = _rolling_epoch_mean_std(p_clip, ep, ep_chg, 336, int(math.ceil(0.80 * 336)))
    p_m720, p_s720 = _rolling_epoch_mean_std(p_clip, ep, ep_chg, 720, int(math.ceil(0.80 * 720)), need_std=True)
    assert p_s720 is not None

    b_m24, _ = _rolling_epoch_mean_std(b_clip, ep, ep_chg, 24, int(math.ceil(0.80 * 24)))
    b_m168, _ = _rolling_epoch_mean_std(b_clip, ep, ep_chg, 168, int(math.ceil(0.80 * 168)))
    _, b_s720 = _rolling_epoch_mean_std(b_clip, ep, ep_chg, 720, int(math.ceil(0.80 * 720)), need_std=True)
    assert b_s720 is not None

    with np.errstate(divide="ignore", invalid="ignore"):
        p_den = np.where(np.isfinite(p_s720), np.maximum(p_s720, 1e-4), np.nan)
        b_den = np.where(np.isfinite(b_s720), np.maximum(b_s720, 1e-4), np.nan)
        z_pm_72_336 = (p_m72 - p_m336) / p_den
        z_pm_168_720 = (p_m168 - p_m720) / p_den
        z_bm = (b_m24 - b_m168) / b_den
        t_pm_1 = np.tanh(z_pm_72_336)
        t_pm_2 = np.tanh(z_pm_168_720)
        t_bm = np.tanh(z_bm)
        s_n2_raw = 0.40 * t_pm_1 + 0.40 * t_pm_2 + 0.20 * t_bm
        n2_ok = (
            burn720
            & np.isfinite(t_pm_1)
            & np.isfinite(t_pm_2)
            & np.isfinite(t_bm)
            & np.isfinite(p_s720)
            & np.isfinite(b_s720)
        )
    s_n2 = np.where(n2_ok, s_n2_raw, np.nan)
    # Informational decomposition legs (NOT re-weighted, NOT added to trials.parquet)
    s_n2_leg_prem = np.where(n2_ok, 0.50 * t_pm_1 + 0.50 * t_pm_2, np.nan)
    s_n2_leg_mark = np.where(n2_ok, t_bm, np.nan)

    # ------------------------------------------------------------------
    # N3_uncrowded_trend (2601.06084, 2212.06888, 2607.27070, 2611.04533)
    # ------------------------------------------------------------------
    fph = extra.funding_per_h
    d_mask = active_nf & np.isfinite(fph) & (f_int > 2.0)
    f_clean = np.where(d_mask, fph, np.nan)

    f_m72, _ = _rolling_epoch_mean_std(f_clean, ep, ep_chg, 72, int(math.ceil(0.80 * 72)))
    f_m336, _ = _rolling_epoch_mean_std(f_clean, ep, ep_chg, 336, int(math.ceil(0.80 * 336)))
    _, f_s720 = _rolling_epoch_mean_std(f_clean, ep, ep_chg, 720, int(math.ceil(0.80 * 720)), need_std=True)
    assert f_s720 is not None

    with np.errstate(divide="ignore", invalid="ignore"):
        f_den = np.where(np.isfinite(f_s720), np.maximum(f_s720, 5e-6), np.nan)
        z_df = np.clip((f_m72 - f_m336) / f_den, -3.0, 3.0)
        z_p = np.clip((p_m72 - p_m720) / p_den, -3.0, 3.0)
        c_idx = 0.50 * z_df + 0.50 * z_p
        q_crowd = np.sign(s_e6) * c_idx
        damper_norm = np.clip(1.0 - 0.35 * np.maximum(0.0, q_crowd - 0.50), 0.20, 1.00)

    is_crisis_int = np.isfinite(f_int) & (f_int <= 2.0)
    damper = np.where(
        is_crisis_int & burn720 & np.isfinite(s_e6),
        0.50,
        np.where(burn720 & np.isfinite(s_e6) & np.isfinite(z_df) & np.isfinite(z_p), damper_norm, np.nan),
    )
    s_n3 = np.where(np.isfinite(damper) & np.isfinite(s_e6), damper * s_e6, np.nan)

    # ------------------------------------------------------------------
    # N4_btc_spillover_trend (1903.06033, 2205.00974, 2412.04263, 2611.04533)
    # Exact overlapping same-epoch Cov_720(r_i, r_BTC) / Var_720(r_BTC)
    # Computed at daily 00:00Z bars (plus diagnostic bars if requested) — exact!
    # ------------------------------------------------------------------
    t_len, n_sym = panel.close.shape
    btc_idx = panel.btc_idx
    s_n4 = np.full((t_len, n_sym), np.nan, dtype=np.float64)
    g72_mat = np.full((t_len, n_sym), np.nan, dtype=np.float64)
    rho_plus_mat = np.full((t_len, n_sym), np.nan, dtype=np.float64)
    k_corr_mat = np.full((t_len, n_sym), np.nan, dtype=np.float64)

    # BTCUSDT exact passthrough
    s_n4[:, btc_idx] = s_e6[:, btc_idx]
    k_corr_mat[:, btc_idx] = 1.0

    # Compute on all day_00 bars (every trade decision & correlation audit uses 00:00Z!)
    day00_idxs = np.flatnonzero(panel.is_day_00)
    r_1h = panel.r_1h
    r_btc_1h = r_1h[:, btc_idx]
    ep_btc = ep[:, btc_idx]
    btc_active = active_nf[:, btc_idx]
    r_btc_72 = panel.r_72h[:, btc_idx]
    sig_btc_720 = panel.sigma_720[:, btc_idx]

    for t in day00_idxs:
        if not btc_active[t]:
            continue
        se6_btc = float(s_e6[t, btc_idx])
        if not math.isfinite(se6_btc):
            continue
        if not panel.valid_72h[t, btc_idx]:
            continue
        rb72 = float(r_btc_72[t])
        sb720 = float(sig_btc_720[t])
        if not (math.isfinite(rb72) and math.isfinite(sb720) and sb720 > 0.0):
            continue

        lo = max(0, int(t) - 719)
        ep_b_cur = int(ep_btc[t])
        rb_win = r_btc_1h[lo : t + 1]
        b_ok_win = (ep_btc[lo : t + 1] == ep_b_cur) & np.isfinite(rb_win)

        # Eligible alt candidates at bar t
        alt_ok = (
            active_nf[t]
            & np.isfinite(s_e6[t])
            & panel.valid_72h[t]
            & np.isfinite(panel.r_72h[t])
            & np.isfinite(panel.sigma_720[t])
            & (panel.sigma_720[t] > 0.0)
        )
        alt_ok[btc_idx] = False
        alts = np.flatnonzero(alt_ok)
        if len(alts) == 0:
            continue

        ri_win = r_1h[lo : t + 1, alts]           # (W, M)
        ep_i_win = ep[lo : t + 1, alts]           # (W, M)
        ep_i_cur = ep[t, alts]                    # (M,)
        ov = b_ok_win[:, None] & (ep_i_win == ep_i_cur[None, :]) & np.isfinite(ri_win)
        cnt = np.sum(ov, axis=0)                  # (M,)
        keep = cnt >= 168
        if not np.any(keep):
            continue

        alts_k = alts[keep]
        ov_k = ov[:, keep].astype(np.float64)
        cnt_k = cnt[keep].astype(np.float64)
        ri_k = np.where(ov[:, keep], ri_win[:, keep], 0.0)
        rb_k = np.where(ov[:, keep], rb_win[:, None], 0.0)

        mean_i = np.sum(ri_k, axis=0) / cnt_k
        mean_b = np.sum(rb_k, axis=0) / cnt_k
        di = (ri_k - mean_i[None, :]) * ov_k
        db = (rb_k - mean_b[None, :]) * ov_k
        denom_df = cnt_k - 1.0
        cov_ib = np.sum(di * db, axis=0) / denom_df
        var_b = np.sum(db * db, axis=0) / denom_df

        beta_hat = np.clip(cov_ib / np.maximum(var_b, 1e-8), 0.0, 2.5)
        sig_i_k = panel.sigma_720[t, alts_k]
        rho_plus = np.clip((beta_hat * sb720) / np.maximum(sig_i_k, 1e-8), 0.0, 1.0)
        g72 = np.tanh((beta_hat * rb72 - panel.r_72h[t, alts_k]) / (sig_i_k * math.sqrt(72.0)))
        se6_i = s_e6[t, alts_k]
        s_raw = 0.55 * se6_i + 0.30 * rho_plus * se6_btc + 0.15 * g72
        hc_mask = (s_raw > 0.0) & (se6_btc < 0.0) & (rho_plus > 0.75)
        k_corr = np.where(hc_mask, 1.0 - 0.50 * (rho_plus - 0.75) / 0.25, 1.0)
        s_fin = np.clip(k_corr * s_raw, -1.0, 1.0)

        s_n4[t, alts_k] = s_fin
        g72_mat[t, alts_k] = g72
        rho_plus_mat[t, alts_k] = rho_plus
        k_corr_mat[t, alts_k] = k_corr

    return {
        "E6": s_e6,
        "N1_ofi_trend": s_n1,
        "N2_basis_momentum": s_n2,
        "N2_leg_premium": s_n2_leg_prem,
        "N2_leg_markbasis": s_n2_leg_mark,
        "N3_uncrowded_trend": s_n3,
        "N3_damper": damper,
        "N4_btc_spillover_trend": s_n4,
        "N4_g72": g72_mat,
        "N4_rho_plus": rho_plus_mat,
        "N4_k_corr": k_corr_mat,
    }


# ---------------------------------------------------------------------------
# T0-Style Future-Perturbation Causality Test on N1-N4
# ---------------------------------------------------------------------------

def run_causality_test(panel: PanelData, r2: R2Features, extra: ExtraCols) -> dict[str, Any]:
    """Perturb raw inputs strictly after cut_t and assert max |delta s(<=cut_t)| == 0.0."""
    cut_t = panel.sel_start_idx + 240  # day 00:00Z + 10d into Selection
    while not panel.is_day_00[cut_t]:
        cut_t += 1

    base = build_stage6a_signals(panel, r2, extra)

    # Create shallow views with copies mutated strictly at rows > cut_t
    panel_p = PanelData(**panel.__dict__)
    panel_p.close = panel.close.copy()
    panel_p.r_1h = panel.r_1h.copy()
    panel_p.r_72h = panel.r_72h.copy()
    panel_p.r_168h = panel.r_168h.copy()
    panel_p.r_336h = panel.r_336h.copy()
    panel_p.sigma_720 = panel.sigma_720.copy()
    panel_p.mark_close = panel.mark_close.copy()
    panel_p.premium_close = panel.premium_close.copy()
    panel_p.funding_per_h = panel.funding_per_h.copy()

    panel_p.close[cut_t + 1 :] *= 1.37
    panel_p.r_1h[cut_t + 1 :] += 0.15
    panel_p.r_72h[cut_t + 1 :] -= 0.25
    panel_p.r_168h[cut_t + 1 :] += 0.30
    panel_p.r_336h[cut_t + 1 :] -= 0.20
    panel_p.sigma_720[cut_t + 1 :] *= 2.5
    panel_p.mark_close[cut_t + 1 :] *= 0.80
    panel_p.premium_close[cut_t + 1 :] += 0.02
    panel_p.funding_per_h[cut_t + 1 :] += 0.001

    r2_p = R2Features(**r2.__dict__)
    r2_p.r_720h = r2.r_720h.copy()
    r2_p.r_720h[cut_t + 1 :] += 0.40

    extra_p = ExtraCols(
        quote_volume=extra.quote_volume.copy(),
        taker_buy_quote_volume=extra.taker_buy_quote_volume.copy(),
        premium_close=panel_p.premium_close,
        mark_close=panel_p.mark_close,
        funding_per_h=panel_p.funding_per_h,
        funding_interval_h=extra.funding_interval_h.copy(),
    )
    extra_p.quote_volume[cut_t + 1 :] *= 5.0
    extra_p.taker_buy_quote_volume[cut_t + 1 :] *= 0.1
    extra_p.funding_interval_h[cut_t + 1 :] = 1.0

    pert = build_stage6a_signals(panel_p, r2_p, extra_p)
    out: dict[str, Any] = {"cut_t": int(cut_t), "cut_ts_utc": datetime.fromtimestamp(int(panel.ts_ms[cut_t]) / 1000.0, tz=timezone.utc).isoformat()}
    for name in ("E6", "N1_ofi_trend", "N2_basis_momentum", "N3_uncrowded_trend", "N4_btc_spillover_trend"):
        a = base[name][: cut_t + 1]
        b = pert[name][: cut_t + 1]
        na_same = np.array_equal(np.isnan(a), np.isnan(b))
        fin = np.isfinite(a) & np.isfinite(b)
        max_d = float(np.max(np.abs(a[fin] - b[fin]))) if np.any(fin) else 0.0
        assert na_same and max_d == 0.0, f"CAUSALITY LEAK in {name}: na_same={na_same}, max_d={max_d}"
        out[name] = {"max_abs_delta": max_d, "nan_mask_identical": bool(na_same), "status": "PASS"}
    return out


# ---------------------------------------------------------------------------
# Unified Phase 6A Simulator (Exact Phase 4B lev_e6 Engine, Signal-Parameterized)
# ---------------------------------------------------------------------------

def simulate_signal_portfolio(
    panel: PanelData,
    sig_matrix: np.ndarray,
    mmr_arr: np.ndarray,
    variant_id: str,
    edge_name: str,
    sigma_tgt: float,
    g_max: float,
    track: dict[str, Any],
    cost_regime: str,
    slice_name: str,
    cov_cache: dict[tuple[int, tuple[int, ...]], np.ndarray],
    *,
    skip_mc_boot: bool = False,
    mc_tail_shock: bool = False,
    tail_mask_override: np.ndarray | None = None,
    r_mkt_override: np.ndarray | None = None,
    sigma_mkt_override: np.ndarray | None = None,
    boot_seed: int = SEED_P6_BOOT,
    mc_seed: int = SEED_P6_MC_DD,
    track_coin_pnl: set[int] | None = None,
) -> tuple[dict[str, Any], np.ndarray, dict[int, float]]:
    """Run exact Phase 4B daily 00:00Z cross-margin simulator for a given (T, N) signal matrix."""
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
    ep_pnl = np.zeros(n_sym, dtype=np.float64)

    closed_pnls: list[float] = []
    closed_reasons: list[str] = []
    coin_pnl_acc: dict[int, float] = {int(c): 0.0 for c in (track_coin_pnl or set())}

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

    def _close_episode(g: int, reason: str) -> None:
        closed_pnls.append(float(ep_pnl[g]))
        closed_reasons.append(reason)
        qty_exec[g] = 0.0
        ep_pnl[g] = 0.0

    def _liquidate_all_cross_margin(t_bar: int, mark_arr: np.ndarray, eq_ref: float, bar_eq_before: float) -> float:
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
            ep_pnl[g] += dp - c_tx - c_clr
            if g in coin_pnl_acc:
                coin_pnl_acc[g] += dp - c_tx - c_clr
            _close_episode(g, "LIQ")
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
            if mc_tail_shock:
                w_pre_list.append((np.array([], dtype=np.int64), np.array([], dtype=np.float64)))
            continue

        if mc_tail_shock:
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

        # Intra-bar adverse extreme cross-margin liquidation check
        if step_i > 0:
            held_liq = np.flatnonzero(qty_exec != 0.0)
            if len(held_liq) > 0:
                valid_cont = panel.next_bar_contiguous_same_epoch[t - 1, held_liq]
                h_adv = held_liq[valid_cont]
                if len(h_adv) > 0:
                    adv_px = np.where(qty_exec[h_adv] > 0.0, panel.low[t, h_adv], panel.high[t, h_adv])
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
                            liq_cost = _liquidate_all_cross_margin(t, full_adv, eq_adv, eq_before)
                            eq_curve[step_i + 1] = equity
                            hourly_net_r[step_i] = (equity - eq_before) / eq_before if eq_before > 0.0 else -1.0
                            hourly_gross_r[step_i] = (eq_adv - eq_before) / eq_before if eq_before > 0.0 else 0.0
                            hourly_non_price_r[step_i] = -liq_cost / eq_before if eq_before > 0.0 else 0.0
                            continue

        # Realize t-1 -> t holding PnL, funding & forced halt closes
        if step_i > 0:
            held_in = np.flatnonzero(qty_exec != 0.0)
            if len(held_in) > 0:
                valid_in = panel.next_bar_contiguous_same_epoch[t - 1, held_in]
                hv = held_in[valid_in]
                if len(hv) > 0:
                    p0 = last_fill_px[hv]
                    p1 = panel.p_fill[t, hv]
                    dp_vec = qty_exec[hv] * (p1 - p0)
                    bar_price_pnl += float(np.sum(dp_vec))
                    ep_pnl[hv] += dp_vec
                    for loc_k, g_np in enumerate(hv):
                        g_i = int(g_np)
                        if g_i in coin_pnl_acc:
                            coin_pnl_acc[g_i] += float(dp_vec[loc_k])

                    f_set = panel.funding_settles[t, hv]
                    if np.any(f_set):
                        hf = hv[f_set]
                        f_rate = np.where(np.isfinite(panel.funding_event_rate[t, hf]), panel.funding_event_rate[t, hf], 0.0)
                        mk = panel.mark_close[t, hf]
                        mk = np.where(np.isfinite(mk) & (mk > 0.0), mk, panel.p_fill[t, hf])
                        fd_vec = qty_exec[hf] * mk * f_rate
                        bar_funding_drag += float(np.sum(fd_vec))
                        ep_pnl[hf] -= fd_vec
                        for loc_k, g_np in enumerate(hf):
                            g_i = int(g_np)
                            if g_i in coin_pnl_acc:
                                coin_pnl_acc[g_i] -= float(fd_vec[loc_k])

                hbad = held_in[~valid_in]
                for g_np in hbad:
                    g = int(g_np)
                    px_liq = float(last_fill_px[g])
                    trd_not = abs(qty_exec[g]) * px_liq
                    _, f_f, s_f, sl_f = compute_exit_cost_components(
                        float(last_hs_bps[g]),
                        float(last_bs_bps[g]),
                        float(last_sig720[g]),
                        cost_m,
                        stressed_stop=True,
                    )
                    c_f, c_s, c_sl = trd_not * f_f, trd_not * s_f, trd_not * sl_f
                    bar_fee += c_f
                    bar_spr += c_s
                    bar_slp += c_sl
                    tot_traded_notional += trd_not
                    if eq_before > 0.0:
                        tot_abs_dw += trd_not / eq_before
                    n_trades_orders += 1
                    n_forced_closes += 1
                    ep_pnl[g] -= (c_f + c_s + c_sl)
                    if g in coin_pnl_acc:
                        coin_pnl_acc[g] -= (c_f + c_s + c_sl)
                    _close_episode(g, "FORCED")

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

        # Close-bar cross-margin liquidation check (marked at C_t)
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
                    liq_cost_c = _liquidate_all_cross_margin(t, c_arr, eq_c, eq_before)
                    eq_curve[step_i + 1] = equity
                    hourly_net_r[step_i] = (equity - eq_before) / eq_before if eq_before > 0.0 else -1.0
                    hourly_gross_r[step_i] = (bar_price_pnl - bar_funding_drag) / eq_before if eq_before > 0.0 else 0.0
                    hourly_non_price_r[step_i] = (-bar_funding_drag - (bar_fee + bar_spr + bar_slp) - liq_cost_c) / eq_before if eq_before > 0.0 else 0.0
                    continue

        # External -25% UTC daily-loss breaker
        halted_now = breaker.update(ts_now, equity)

        u_mask = univ_mask_all[t] & panel.present[t] & np.isfinite(panel.p_fill[t]) & (panel.p_fill[t] > 0.0)
        u_idxs = np.flatnonzero(u_mask)
        held_idxs = np.flatnonzero(qty_exec != 0.0)
        p_t = panel.p_fill[t]

        trade_fee = 0.0
        trade_spr = 0.0
        trade_slp = 0.0
        did_trade_this_bar = False

        def _exec_close_one(g: int, reason: str, stressed_exit: bool) -> None:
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
            c_f, c_s, c_sl = trd_not * f_f, trd_not * s_f, trd_not * sl_f
            trade_fee += c_f
            trade_spr += c_s
            trade_slp += c_sl
            tot_traded_notional += trd_not
            if equity > 0.0:
                tot_abs_dw += trd_not / equity
            n_trades_orders += 1
            if reason in ("FORCED", "BREAKER"):
                n_forced_closes += 1
            if panel.fill_is_ohlc4[t, g]:
                n_fills_ohlc4 += 1
            elif panel.pbar_fallback_5m[t, g]:
                n_fills_5m_fb += 1
            ep_pnl[g] -= (c_f + c_s + c_sl)
            if g in coin_pnl_acc:
                coin_pnl_acc[g] -= (c_f + c_s + c_sl)
            _close_episode(g, reason)

        if halted_now:
            if len(held_idxs) > 0:
                for g_np in held_idxs:
                    _exec_close_one(int(g_np), "BREAKER", stressed_exit=True)
                breaker_trips += 1
        else:
            for g_np in held_idxs:
                g = int(g_np)
                if not can_hold_all[t, g]:
                    _exec_close_one(g, "FORCED", stressed_exit=False)

            if panel.is_day_00[t]:
                held_now_d = np.flatnonzero(qty_exec != 0.0)
                cur_w_full = np.where(np.isfinite(p_t) & (p_t > 0.0), (qty_exec * p_t) / equity, 0.0)

                elig = (
                    panel.tradable[t, u_idxs]
                    & (~panel.is_frozen[t, u_idxs])
                    & np.isfinite(panel.sigma_ann[t, u_idxs])
                    & np.isfinite(panel.sigma_720[t, u_idxs])
                    & (panel.sigma_720[t, u_idxs] > 0.0)
                    & np.isfinite(sig_matrix[t, u_idxs])
                    & can_hold_all[t, u_idxs]
                )
                e_idxs = u_idxs[elig]
                target_w_full = np.zeros(n_sym, dtype=np.float64)
                do_trade: set[int] = set()
                if len(e_idxs) > 0:
                    s_vec = sig_matrix[t, e_idxs]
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
                        c_f, c_s, c_sl = trd_not * f_f, trd_not * s_f, trd_not * sl_f
                        c_tot = c_f + c_s + c_sl
                        trade_fee += c_f
                        trade_spr += c_s
                        trade_slp += c_sl
                        tot_traded_notional += trd_not
                        if equity > 0.0:
                            tot_abs_dw += trd_not / equity
                        n_trades_orders += 1
                        if panel.fill_is_ohlc4[t, g]:
                            n_fills_ohlc4 += 1
                        elif panel.pbar_fallback_5m[t, g]:
                            n_fills_5m_fb += 1
                        if g in coin_pnl_acc:
                            coin_pnl_acc[g] -= c_tot

                        if q_old != 0.0 and q_new == 0.0:
                            ep_pnl[g] -= c_tot
                            _close_episode(g, "REBAL")
                        elif q_old != 0.0 and q_new != 0.0 and (q_old * q_new < 0.0):
                            frac_close = abs(q_old) / dq
                            ep_pnl[g] -= c_tot * frac_close
                            _close_episode(g, "REBAL")
                            qty_exec[g] = q_new
                            ep_pnl[g] = -c_tot * (1.0 - frac_close)
                        elif q_old == 0.0 and q_new != 0.0:
                            qty_exec[g] = q_new
                            ep_pnl[g] = -c_tot
                        else:
                            qty_exec[g] = q_new
                            ep_pnl[g] -= c_tot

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
    conservation_err = abs((tot_price_pnl + funding_income - tot_tx_cost) - net_pnl)

    kelly_gmax = float((max(net_sr, 0.0) ** 2) / 2.0)
    kelly_monthly_pct = float((math.exp(kelly_gmax / 12.0) - 1.0) * 100.0)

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
            breaker_frac=DAILY_BREAKER_FRAC, seed=m_seed_b,
        )
        if mc_tail_shock and tail_mask_override is not None and r_mkt_override is not None and sigma_mkt_override is not None:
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
                breaker_frac=DAILY_BREAKER_FRAC, seed=m_seed_t,
            )
        else:
            mc_tail = {"p_dd30_12m": 0.0, "median_max_dd_pct": 0.0, "p95_max_dd_pct": 0.0, "p99_max_dd_pct": 0.0, "breaker_trip_path_rate": 0.0}

    res: dict[str, Any] = {
        "variant_id": variant_id,
        "edge": edge_name,
        "track_id": track["track_id"],
        "universe": univ_name,
        "account_size_usdt": equity_start,
        "cost_regime": cost_regime,
        "slice": slice_name,
        "g_max": g_max,
        "sigma_target": sigma_tgt,
        "t_valid_hours": t_steps,
        "years": years,
        "months": months_len,
        "n_indep_168h_blocks": float(t_steps / 168.0),
        "equity_start_usdt": equity_start,
        "equity_end_usdt": equity_end,
        "monthly_comp_return_pct": monthly_comp_pct,
        "ann_log_growth": ann_log_growth,
        "ann_return_pct": (math.exp(ann_log_growth) - 1.0) * 100.0 if ann_log_growth > -9.9 else -100.0,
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
        "mc_base": mc_base,
        "mc_tail_rho1": mc_tail,
        "liquidations": liquidations,
        "ruin": bool(ruin),
        "breaker_trips": breaker_trips,
        "n_closed_trades": len(closed_pnls),
        "trades_per_month": float(len(closed_pnls) / months_len) if months_len > 0.0 else 0.0,
        "turnover_rt_per_yr": turnover_rt_per_yr,
        "avg_cost_bps_rt": avg_cost_bps_rt,
        "kelly_ceiling_gmax": kelly_gmax,
        "kelly_ceiling_monthly_pct": kelly_monthly_pct,
        "avg_gross_exposure": float(np.mean(gross_series)),
        "max_gross_exposure_trade_time": float(max_gross_trade),
        "max_gross_exposure_hourly": float(max_gross_hourly),
        "min_eq_over_mm_ratio": None if not math.isfinite(min_margin_ratio_eq_over_mm) else float(min_margin_ratio_eq_over_mm),
        "pct_time_active": float(np.mean(gross_series > 1e-6) * 100.0),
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
        "fixed_cost_scenarios": fixed_sc,
    }
    return res, hourly_net_r, coin_pnl_acc


# ---------------------------------------------------------------------------
# Diagnostics: Signal Correlation vs E6 & N4 LUNA/FTT Stress Audit
# ---------------------------------------------------------------------------

def compute_signal_correlations(panel: PanelData, sigs: dict[str, Any]) -> dict[str, Any]:
    """Compute cross-sectional pooled correlation of N1-N4 vs E6 on daily 00:00Z top30_pit bars."""
    out: dict[str, Any] = {}
    names = ("E6", "N1_ofi_trend", "N2_basis_momentum", "N3_uncrowded_trend", "N4_btc_spillover_trend")
    for slice_name, s_idx, e_idx in (
        ("selection", panel.sel_start_idx, panel.sel_end_idx),
        ("pretrain", panel.pretrain_start_idx, panel.pretrain_end_idx),
    ):
        d_mask = panel.is_day_00[s_idx : e_idx + 1]
        u_mask = panel.in_top30[s_idx : e_idx + 1][d_mask] & panel.tradable[s_idx : e_idx + 1][d_mask]
        vecs = {nm: sigs[nm][s_idx : e_idx + 1][d_mask][u_mask] for nm in names}
        mat: dict[str, dict[str, float]] = {}
        vs_e6: dict[str, dict[str, Any]] = {}
        for a in names:
            mat[a] = {}
            for b in names:
                m = np.isfinite(vecs[a]) & np.isfinite(vecs[b])
                c = float(np.corrcoef(vecs[a][m], vecs[b][m])[0, 1]) if int(np.sum(m)) >= 10 else 0.0
                mat[a][b] = c
            if a != "E6":
                m = np.isfinite(vecs[a]) & np.isfinite(vecs["E6"])
                vs_e6[a] = {
                    "pearson_corr_e6": mat[a]["E6"],
                    "n_obs": int(np.sum(m)),
                    "elig_coverage_pct": float(np.mean(np.isfinite(vecs[a])) * 100.0),
                    "mean_abs_sig": float(np.nanmean(np.abs(vecs[a]))) if np.any(np.isfinite(vecs[a])) else 0.0,
                }
        out[slice_name] = {"vs_e6": vs_e6, "full_matrix": mat}
    return out


def compute_n4_stress_audit(
    panel: PanelData,
    sigs: dict[str, Any],
    pre_n4_r: np.ndarray,
    pre_e6_r: np.ndarray,
    sel_n4_r: np.ndarray,
    sel_e6_r: np.ndarray,
    coin_pnl_pre: dict[str, dict[int, float]],
    coin_pnl_sel: dict[str, dict[int, float]],
) -> dict[str, Any]:
    """Audit N4 vs E6 during May 2022 (LUNA) and Nov 2022 (FTT) episodes."""
    out: dict[str, Any] = {}
    episodes = (
        ("may_2022_luna", "2022-05", "LUNAUSDT", "pretrain", panel.pretrain_start_idx, panel.pretrain_end_idx, pre_n4_r, pre_e6_r, coin_pnl_pre),
        ("nov_2022_ftt",  "2022-11", "FTTUSDT",  "selection", panel.sel_start_idx,     panel.sel_end_idx,     sel_n4_r, sel_e6_r, coin_pnl_sel),
    )
    for ep_key, ym, sym, sl_name, s_idx, e_idx, r_n4, r_e6, cp_map in episodes:
        m_idx = np.flatnonzero(panel.months[s_idx : e_idx + 1] == ym)
        eq_n4 = np.cumprod(1.0 + r_n4[m_idx])
        eq_e6 = np.cumprod(1.0 + r_e6[m_idx])
        pk_n4 = np.maximum.accumulate(np.insert(eq_n4, 0, 1.0))
        pk_e6 = np.maximum.accumulate(np.insert(eq_e6, 0, 1.0))
        dd_n4 = float(np.max((pk_n4 - np.insert(eq_n4, 0, 1.0)) / pk_n4) * 100.0)
        dd_e6 = float(np.max((pk_e6 - np.insert(eq_e6, 0, 1.0)) / pk_e6) * 100.0)
        ret_n4 = float((eq_n4[-1] - 1.0) * 100.0)
        ret_e6 = float((eq_e6[-1] - 1.0) * 100.0)

        sym_info: dict[str, Any] = {"symbol": sym, "present_in_panel": sym in panel.sym_to_idx}
        if sym in panel.sym_to_idx:
            si = panel.sym_to_idx[sym]
            abs_m = s_idx + m_idx
            d_abs = abs_m[panel.is_day_00[abs_m] & panel.in_top30[abs_m, si]]
            if len(d_abs) > 0:
                g72_v = sigs["N4_g72"][d_abs, si]
                se6_v = sigs["E6"][d_abs, si]
                sn4_v = sigs["N4_btc_spillover_trend"][d_abs, si]
                kc_v = sigs["N4_k_corr"][d_abs, si]
                sym_info.update({
                    "top30_days": int(len(d_abs)),
                    "n_days_g72_pos": int(np.sum(np.isfinite(g72_v) & (g72_v > 0.0))),
                    "mean_g72": float(np.nanmean(g72_v)) if np.any(np.isfinite(g72_v)) else None,
                    "mean_e6_sig": float(np.nanmean(se6_v)) if np.any(np.isfinite(se6_v)) else None,
                    "mean_n4_sig": float(np.nanmean(sn4_v)) if np.any(np.isfinite(sn4_v)) else None,
                    "n_days_haircut_active": int(np.sum(np.isfinite(kc_v) & (kc_v < 0.999))),
                    "n_days_n4_flipped_long_vs_e6_short": int(np.sum((se6_v < 0.0) & (sn4_v > 0.0))),
                })
            sym_info["coin_slice_pnl_n4_usdt"] = float(cp_map["N4"].get(si, 0.0))
            sym_info["coin_slice_pnl_e6_usdt"] = float(cp_map["E6"].get(si, 0.0))

        out[ep_key] = {
            "month": ym,
            "slice": sl_name,
            "n_hours": int(len(m_idx)),
            "n4_month_ret_pct": ret_n4,
            "e6_month_ret_pct": ret_e6,
            "delta_ret_pp": ret_n4 - ret_e6,
            "n4_month_max_dd_pct": dd_n4,
            "e6_month_max_dd_pct": dd_e6,
            "coin_audit": sym_info,
        }
    return out


# ---------------------------------------------------------------------------
# Report Writer
# ---------------------------------------------------------------------------

def _fmt_opt(val: float | None, fmt: str) -> str:
    return "n/a" if val is None else format(val, fmt)


def write_report(payload: dict[str, Any], out_path: Path) -> None:
    by_sel = {(r["track_id"], r["cost_regime"], r["variant_id"]): r for r in payload["results_selection"]}
    by_pre = {(r["track_id"], r["cost_regime"], r["variant_id"]): r for r in payload["results_pretrain"]}
    refs = payload["reference_anchors"]
    gates = payload["gates"]
    mt = payload["multiple_testing"]
    pd_1x = payload["paired_diffs"]["v1x_minus_p1"]
    pd_5x = payload["paired_diffs"]["v5x_minus_l3"]
    pd_l3 = payload["paired_diffs"]["l3_minus_p1"]
    corrs = payload["signal_correlations"]
    n2_legs = payload["n2_leg_decomposition"]
    n4_str = payload["n4_stress_audit"]

    lines: list[str] = []
    lines.append("# Phase 6 Stage 6A Report — New Orthogonal Causal Edges (`N1`–`N4`) at `1×` & `5×`")
    lines.append("")
    lines.append(f"- **Generated (UTC):** `{payload['generated_utc']}` (`measured`, elapsed `{payload['elapsed_s']:.1f}s`)")
    lines.append(f"- **Prereg SHA-256 Verified:** `{payload['prereg_sha256']}` (`PASS`, matches `phase6_preregistration.sha256`)")
    lines.append(f"- **Seal Check (`assert_unsealed`):** **`PASS`** — `max(open_time_ms) = {payload['meta']['max_open_time_ms']}` (`{payload['meta']['max_open_time_utc']}`) `< {payload['meta']['sealed_cutoff_ms']}` (`measured`)")
    lines.append(f"- **Causality Perturbation Test (`N1`–`N4` + `E6`):** **`PASS`** — `max |Δs(<=cut_t)| == 0.0` across all 5 signal matrices (`measured`).")
    lines.append(f"- **Zero Open Interest (`OI`):** **`PASS`** — zero OI columns loaded or derived (`measured`).")
    lines.append(f"- **Simulator Parity Check (`acct_10k_top30`, `taker_1x`, Selection):** `P1_e6_base` `|ΔPnL| = ${payload['meta']['p1_parity_err_usdt']:.6f}` (`< $0.05` `PASS`); `L3_e6_lev5x_s60` `|ΔPnL| = ${payload['meta']['l3_parity_err_usdt']:.6f}` (`< $0.50` `PASS`).")
    lines.append(f"- **Seeds (`assumed` locked):** `SEED_P6_BOOT = {payload['seeds']['SEED_P6_BOOT']}`, `SEED_P6_MC_DD = {payload['seeds']['SEED_P6_MC_DD']}`")
    lines.append(f"- **Multiple-Testing Ledger (`trials.parquet`):** `{mt['trials_rows_before']}` → **`{mt['trials_rows_after']}`** data rows (`+{mt['trials_rows_appended']}`, `K_nominal = {mt['k_nominal_entering']} → {mt['k_nominal_selection']}`, audit `K = {mt['k_nominal_audit_grid']}`, provisional full-P6 `K = {mt['k_nominal_full_p6_prov']}`).")
    lines.append("")

    # Gate headline
    p1x_pass = [v for v in VARIANTS_6A if v.endswith("_s12") and gates["acct_10k_top30"][v]["p6_1x_pass"]]
    p5x_pass = [v for v in VARIANTS_6A if v.endswith("_lev5x_s60") and gates["acct_10k_top30"][v]["p6_5x_pass"]]
    ba_10k = [v for v in VARIANTS_6A if gates["acct_10k_top30"][v]["bar_a_pass"]]
    ba_100 = [v for v in VARIANTS_6A if gates["acct_100_alt5_nosurv"][v]["bar_a_pass"]]
    lines.append("> [!IMPORTANT]")
    lines.append(
        f"> **HONEST GATE VERDICTS (Selection, `taker_1x`, `measured`):**\n"
        f"> - **`P6-1X` (`acct_10k_top30`, beats `P1_e6_base` w/ `P30` base & `ρ=1 < 5%`, no ruin, `2× > 0`):** **`{len(p1x_pass)}/4` PASS** ({', '.join(p1x_pass) if p1x_pass else 'NONE'}).\n"
        f"> - **`P6-5X` (`acct_10k_top30`, beats `L3_e6_lev5x_s60`, no ruin, `2× > 0`):** **`{len(p5x_pass)}/4` PASS** ({', '.join(p5x_pass) if p5x_pass else 'NONE'}).\n"
        f"> - **`BAR-A` (`>= +10.0%/mo` Sel, no ruin, `2× > 0`, `>= +3.0%/mo` Pre):** "
        f"`acct_10k_top30` **`{len(ba_10k)}/8` PASS** ({', '.join(ba_10k) if ba_10k else 'NONE'}); "
        f"`acct_100_alt5_nosurv` **`{len(ba_100)}/8` PASS** ({', '.join(ba_100) if ba_100 else 'NONE'}).\n"
        f"> - **Max `DSR(K=306)` (`acct_10k_top30`, `taker_1x`):** **`{max(by_sel[('acct_10k_top30','taker_1x',v)]['dsr_k306'] for v in VARIANTS_6A)*100:.2f}%`** (< `50%` threshold)."
    )
    lines.append("")

    # 1. acct_10k_top30 Selection Table
    lines.append("---")
    lines.append("")
    lines.append("## 1. Selection Performance — `acct_10k_top30`, `taker_1x` & `taker_2x` (`14.17 mo`, `1.181 yr`, `measured`)")
    lines.append("")
    lines.append("| Variant | `G` | `1×` Mo% | `1×` LogG | `1×` Net ($) | `1×` Net % | `1×` Net SR (`95% CI`) | `1×` DD | `P30` b / `ρ=1` | Liq/Brk | Turn/yr | `2×` Mo% / LogG / Net ($) / SR | `DSR(306)` / `(313)` / `(354p)` | Gate |")
    lines.append("| --- | :-: | ---: | ---: | ---: | ---: | :---: | ---: | :---: | :---: | ---: | :---: | :---: | :---: |")
    for anc_id, g_lbl in (("P1_e6_base", "1×"), ("L3_e6_lev5x_s60", "5×")):
        a1 = refs[f"{anc_id}|acct_10k_top30|taker_1x"]
        a2 = refs[f"{anc_id}|acct_10k_top30|taker_2x"]
        lines.append(
            f"| **`{anc_id}` *(anchor)*** | `{g_lbl}` | `{a1['monthly_comp_return_pct']:+.2f}%` | `{a1['ann_log_growth']:+.4f}` | `{fmt_usdt(a1['net_pnl_usdt'])}` | `{fmt_pct(a1['net_return_pct'])}` | "
            f"`{a1['net_sharpe']:+.3f}` | `{a1['max_drawdown_pct']:.2f}%` | `{a1['p_dd30_12m']*100:.2f}% / {a1['p_dd30_12m_tail_rho1']*100:.2f}%` | `0/0` | `{a1['turnover_rt_per_yr']:.1f}` | "
            f"`{a2['monthly_comp_return_pct']:+.2f}% / {a2['ann_log_growth']:+.4f} / {fmt_usdt(a2['net_pnl_usdt'])} / {a2['net_sharpe']:+.2f}` | *`{a1['dsr_ref']*100:.2f}%`* | anchor |"
        )
    for vid in VARIANTS_6A:
        r1 = by_sel[("acct_10k_top30", "taker_1x", vid)]
        r2 = by_sel[("acct_10k_top30", "taker_2x", vid)]
        gt = gates["acct_10k_top30"][vid]
        glbl = f"1X:{'P' if gt['p6_1x_pass'] else 'F'}" if vid.endswith("_s12") else f"5X:{'P' if gt['p6_5x_pass'] else 'F'}"
        lines.append(
            f"| `{vid}` | `{r1['g_max']:.0f}×` | `{r1['monthly_comp_return_pct']:+.2f}%` | `{r1['ann_log_growth']:+.4f}` | `{fmt_usdt(r1['net_pnl_usdt'])}` | `{fmt_pct(r1['net_return_pct'])}` | "
            f"`{r1['net_sharpe']:+.3f}` (`[{r1['net_sharpe_ci_low']:+.2f},{r1['net_sharpe_ci_high']:+.2f}]`) | `{r1['max_drawdown_pct']:.2f}%` | `{r1['p_dd30_12m']*100:.2f}% / {r1['p_dd30_12m_tail_rho1']*100:.2f}%` | "
            f"`{r1['liquidations']}/{r1['breaker_trips']}` | `{r1['turnover_rt_per_yr']:.1f}` | "
            f"`{r2['monthly_comp_return_pct']:+.2f}% / {r2['ann_log_growth']:+.4f} / {fmt_usdt(r2['net_pnl_usdt'])} / {r2['net_sharpe']:+.2f}` | "
            f"`{r1['dsr_k306']*100:.2f}% / {r1['dsr_k313']*100:.2f}% / {r1['dsr_k354_prov']*100:.2f}%` | `{glbl} A:{'P' if gt['bar_a_pass'] else 'F'}` |"
        )
    lines.append("")

    # 2. Primary Owner Account ($100 alt5_pit_nosurv) & $1k Track
    lines.append("## 2. Owner Account (`acct_100_alt5_nosurv`, `$100` Zero-Survivorship) & `acct_1k_top30` (`measured`)")
    lines.append("")
    lines.append("| Track | Variant | `1×` Mo% | `1×` Ann% | `1×` LogG | `1×` Net ($) | `1×` Net% | `1×` SR | `1×` DD | `P30` b/`ρ=1` | Liq/Brk | Turn/yr | `2×` Mo% / Net ($) / SR | `DSR(306)` | `Rej` |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: | :---: | ---: | ---: |")
    for tid in ("acct_100_alt5_nosurv", "acct_1k_top30"):
        for anc_id in ("P1_e6_base", "L3_e6_lev5x_s60"):
            a1 = refs[f"{anc_id}|{tid}|taker_1x"]
            a2 = refs[f"{anc_id}|{tid}|taker_2x"]
            lines.append(
                f"| `{tid}` | **`{anc_id}` *(anchor)*** | `{a1['monthly_comp_return_pct']:+.2f}%` | `{(math.exp(a1['ann_log_growth'])-1)*100:+.2f}%` | `{a1['ann_log_growth']:+.4f}` | `{fmt_usdt(a1['net_pnl_usdt'])}` | `{fmt_pct(a1['net_return_pct'])}` | `{a1['net_sharpe']:+.2f}` | `{a1['max_drawdown_pct']:.2f}%` | `{a1['p_dd30_12m']*100:.1f}%/{a1['p_dd30_12m_tail_rho1']*100:.1f}%` | `0/0` | `{a1['turnover_rt_per_yr']:.1f}` | `{a2['monthly_comp_return_pct']:+.2f}% / {fmt_usdt(a2['net_pnl_usdt'])} / {a2['net_sharpe']:+.2f}` | *`{a1['dsr_ref']*100:.2f}%`* | `—` |"
            )
        for vid in VARIANTS_6A:
            r1 = by_sel[(tid, "taker_1x", vid)]
            r2 = by_sel[(tid, "taker_2x", vid)]
            lines.append(
                f"| `{tid}` | `{vid}` | `{r1['monthly_comp_return_pct']:+.2f}%` | `{r1['ann_return_pct']:+.2f}%` | `{r1['ann_log_growth']:+.4f}` | `{fmt_usdt(r1['net_pnl_usdt'])}` | `{fmt_pct(r1['net_return_pct'])}` | `{r1['net_sharpe']:+.2f}` | `{r1['max_drawdown_pct']:.2f}%` | `{r1['p_dd30_12m']*100:.1f}%/{r1['p_dd30_12m_tail_rho1']*100:.1f}%` | `{r1['liquidations']}/{r1['breaker_trips']}` | `{r1['turnover_rt_per_yr']:.1f}` | `{r2['monthly_comp_return_pct']:+.2f}% / {fmt_usdt(r2['net_pnl_usdt'])} / {r2['net_sharpe']:+.2f}` | `{r1['dsr_k306']*100:.2f}%` | `{r1['n_rejected_min_notional']}` |"
            )
    lines.append("")

    # 3. Fixed Infra Costs ($0/$2/$5/$10/$20/mo) — explicitly highlight $100 track!
    lines.append("## 3. Fixed Infrastructure Cost Impact (`$0 / $2 / $5 / $10 / $20 / month`, `assumed`) — Selection `taker_1x` (`measured`)")
    lines.append("")
    lines.append("| Track | Variant | `$0/mo` | `$2/mo` | `$5/mo` | `$10/mo` | `$20/mo` |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: |")
    for tid in ("acct_100_alt5_nosurv", "acct_1k_top30", "acct_10k_top30"):
        for vid in VARIANTS_6A:
            fc = by_sel[(tid, "taker_1x", vid)]["fixed_cost_scenarios"]
            vals = [f"{fmt_usdt(fc[f'${m}/mo']['net_pnl_usdt'])} ({fmt_pct(fc[f'${m}/mo']['net_return_pct'])})" for m in (0, 2, 5, 10, 20)]
            lines.append(f"| `{tid}` | `{vid}` | {' | '.join(vals)} |")
    lines.append("")

    # 4. Pre-training Slice Summary (BAR-A check)
    lines.append("## 4. Pre-Training Slice Summary (`2021-01-01 → 2022-10-09`, `21.26 mo`, `1.772 yr`, `BAR-A` Check, `measured`)")
    lines.append("")
    lines.append("| Track | Variant | `1×` Mo% | `1×` LogG | `1×` Net ($) | `1×` SR | `1×` DD | Liq/Brk | `2×` Mo% / Net ($) / SR | `Pre≥+3%/m` |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: |")
    for tid in ("acct_10k_top30", "acct_100_alt5_nosurv"):
        for vid in VARIANTS_6A:
            r1 = by_pre[(tid, "taker_1x", vid)]
            r2 = by_pre[(tid, "taker_2x", vid)]
            ok3 = r1["monthly_comp_return_pct"] >= BAR_A_PRE_MONTHLY_PCT
            lines.append(
                f"| `{tid}` | `{vid}` | `{r1['monthly_comp_return_pct']:+.2f}%` | `{r1['ann_log_growth']:+.4f}` | `{fmt_usdt(r1['net_pnl_usdt'])}` | `{r1['net_sharpe']:+.2f}` | `{r1['max_drawdown_pct']:.2f}%` | `{r1['liquidations']}/{r1['breaker_trips']}` | `{r2['monthly_comp_return_pct']:+.2f}% / {fmt_usdt(r2['net_pnl_usdt'])} / {r2['net_sharpe']:+.2f}` | `{'PASS' if ok3 else 'FAIL'}` |"
            )
    lines.append("")

    # 5. Paired 168h Block-Bootstrap Comparisons
    lines.append("## 5. Paired `168h` Circular Block-Bootstrap Diffs (`B = 1,000`, `SEED_P6_BOOT`, Selection `taker_1x`, `measured`)")
    lines.append("")
    lines.append("| Track | Comparison | `ΔLogG` | `95% CI (ΔLogG)` | `P(ΔLogG>0)` | `ΔNSR` | `95% CI (ΔNSR)` | `P(ΔNSR>0)` | `ΔMaxDD (pp)` |")
    lines.append("| --- | --- | ---: | :---: | ---: | ---: | :---: | ---: | ---: |")
    for tid in ("acct_10k_top30", "acct_100_alt5_nosurv"):
        dl = pd_l3[tid]
        lines.append(
            f"| `{tid}` | **`L3_5x − P1_1x` *(anchor)*** | `{dl['delta_logg']:+.4f}` | `[{dl['delta_logg_ci_low']:+.4f}, {dl['delta_logg_ci_high']:+.4f}]` | `{dl['p_delta_logg_gt0']*100:.1f}%` | "
            f"`{dl['delta_nsr']:+.4f}` | `[{dl['delta_nsr_ci_low']:+.4f}, {dl['delta_nsr_ci_high']:+.4f}]` | `{dl['p_delta_nsr_gt0']*100:.1f}%` | `{dl['delta_max_dd_pp']:+.2f}` |"
        )
        for vid in VARIANTS_6A:
            d = pd_1x[tid][vid] if vid.endswith("_s12") else pd_5x[tid][vid]
            anc = "P1" if vid.endswith("_s12") else "L3"
            lines.append(
                f"| `{tid}` | `{vid} − {anc}` | `{d['delta_logg']:+.4f}` | `[{d['delta_logg_ci_low']:+.4f}, {d['delta_logg_ci_high']:+.4f}]` | `{d['p_delta_logg_gt0']*100:.1f}%` | "
                f"`{d['delta_nsr']:+.4f}` | `[{d['delta_nsr_ci_low']:+.4f}, {d['delta_nsr_ci_high']:+.4f}]` | `{d['p_delta_nsr_gt0']*100:.1f}%` | `{d['delta_max_dd_pp']:+.2f}` |"
            )
    lines.append("")

    # 6. Informational Diagnostics: Signal Correlations, N2 Leg Decomposition, N4 LUNA/FTT Stress
    lines.append("## 6. Informational Diagnostics (Non-Gating, NOT Added to `trials.parquet`, `measured`)")
    lines.append("")
    lines.append("### 6.1 Causal Signal Correlation vs `E6` (`top30_pit` Daily `00:00Z`)")
    lines.append("")
    lines.append("| Signal | Selection `corr(N*, E6)` | Sel Coverage | Sel `E[|s|]` | Pre-Train `corr(N*, E6)` | Pre Coverage | Pre `E[|s|]` |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for nm in ("N1_ofi_trend", "N2_basis_momentum", "N3_uncrowded_trend", "N4_btc_spillover_trend"):
        cs = corrs["selection"]["vs_e6"][nm]
        cp = corrs["pretrain"]["vs_e6"][nm]
        lines.append(
            f"| `{nm}` | `{cs['pearson_corr_e6']:+.4f}` | `{cs['elig_coverage_pct']:.1f}%` | `{cs['mean_abs_sig']:.3f}` | "
            f"`{cp['pearson_corr_e6']:+.4f}` | `{cp['elig_coverage_pct']:.1f}%` | `{cp['mean_abs_sig']:.3f}` |"
        )
    lines.append("")

    lines.append("### 6.2 `N2_basis_momentum` Leg Decomposition (`acct_10k_top30`, Selection `taker_1x`, `1×`, Zero Re-Weighting)")
    lines.append("")
    lines.append("| Leg (Info Only) | Weight in `N2` | Mo% | Ann LogG | Net ($) | Net SR | Max DD | Turn/yr |")
    lines.append("| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for k, wlbl in (("N2_leg_premium", "0.80"), ("N2_leg_markbasis", "0.20")):
        lr = n2_legs[k]
        lines.append(
            f"| `{k}` | `{wlbl}` | `{lr['monthly_comp_return_pct']:+.2f}%` | `{lr['ann_log_growth']:+.4f}` | `{fmt_usdt(lr['net_pnl_usdt'])}` | `{lr['net_sharpe']:+.3f}` | `{lr['max_drawdown_pct']:.2f}%` | `{lr['turnover_rt_per_yr']:.1f}` |"
        )
    lines.append("")

    lines.append("### 6.3 `N4_btc_spillover_trend` Stress Audit — May 2022 (`LUNA`) & Nov 2022 (`FTT`) (`acct_10k_top30`, `1×`, `taker_1x`)")
    lines.append("")
    lines.append("| Episode | Slice | `N4` Mo Ret | `E6` Mo Ret | `ΔRet (pp)` | `N4` DD | `E6` DD | Coin `top30` d | `g72>0` d | `Flipped Long` d | `Coin PnL N4 / E6 ($)` |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |")
    for ep_k in ("may_2022_luna", "nov_2022_ftt"):
        ep = n4_str[ep_k]
        ca = ep["coin_audit"]
        lines.append(
            f"| `{ep_k}` | `{ep['slice']}` | `{ep['n4_month_ret_pct']:+.2f}%` | `{ep['e6_month_ret_pct']:+.2f}%` | `{ep['delta_ret_pp']:+.2f}` | "
            f"`{ep['n4_month_max_dd_pct']:.2f}%` | `{ep['e6_month_max_dd_pct']:.2f}%` | `{ca.get('top30_days', 0)}` | `{ca.get('n_days_g72_pos', 0)}` | "
            f"`{ca.get('n_days_n4_flipped_long_vs_e6_short', 0)}` | `{fmt_usdt(ca.get('coin_slice_pnl_n4_usdt', 0.0))} / {fmt_usdt(ca.get('coin_slice_pnl_e6_usdt', 0.0))}` |"
        )
    lines.append("")

    # 7. Integrity & Accounting Audit
    max_cons_err = max(r["conservation_err_usdt"] for r in payload["results_selection"] + payload["results_pretrain"])
    lines.append("## 7. Integrity & Conservation Audit (`measured`)")
    lines.append("")
    lines.append(f"- **Max PnL conservation error across all `96` runs:** `{max_cons_err:.2e} USDT`.")
    lines.append(f"- **`trials.parquet` entering rows:** `{mt['trials_rows_before']}` (`K_nominal = {mt['k_nominal_entering']}`); appended: `+{mt['trials_rows_appended']}`; total: **`{mt['trials_rows_after']}`** (`K_nominal = {mt['k_nominal_selection']}`, audit `K = {mt['k_nominal_audit_grid']}`).")
    lines.append(f"- **Note on `dsr_running`:** Stage 6A writes `dsr_k306` in `dsr_running` and stores `dsr_k313` + provisional `dsr_k354_prov` inside `notes`. Final Phase 6 `DSR(K=354/361)` is evaluated once Stage 6B completes.")
    lines.append("")

    out_path.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 6 Stage 6A (N1-N4 new causal edges)")
    parser.add_argument("--output-dir", type=Path, default=PHASE6_DIR, help="Output directory")
    parser.add_argument("--skip-trials-append", action="store_true", help="Do not append to trials.parquet")
    args = parser.parse_args()

    t_start = time.time()
    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Verify SHA-256 lock
    print("[1/8] Verifying phase6_preregistration.md SHA-256 lock...", flush=True)
    prereg_sha = verify_prereg_lock()
    print(f"  -> OK: SHA-256 = {prereg_sha}", flush=True)

    # 2. Load unsealed panel + extra columns + assert_unsealed()
    print("[2/8] Loading unsealed panel, extra columns (QV, TBQV), alt5_pit_nosurv & R2 features...", flush=True)
    panel, meta = load_panel_data()
    assert_unsealed(int(meta["max_open_time_ms"]))
    assert int(panel.ts_ms.max()) < SEALED_CUTOFF_MS, "Seal guard failed on panel.ts_ms!"
    extra = load_extra_columns(panel)
    ns_mask = load_alt5_nosurv_matrix(panel)
    panel_ns = make_nosurv_panel(panel, ns_mask)
    r2_feats = build_r2_features(panel)
    mmr_arr = compute_symbol_mmr_array(panel.symbols)
    cov_cache: dict[tuple[int, tuple[int, ...]], np.ndarray] = {}

    tail_mask_sel, r_mkt_sel, sig_mkt_sel = build_tail_shock_market(panel, "selection")

    # 3. Causality future-perturbation test (N1-N4 + E6)
    print("[3/8] Running future-perturbation causality test on E6 and N1-N4...", flush=True)
    causality_tests = run_causality_test(panel, r2_feats, extra)
    for k, v in causality_tests.items():
        if isinstance(v, dict):
            print(f"  -> {k}: {v['status']} (max|Δ|={v['max_abs_delta']})", flush=True)

    # 4. Build all locked Stage 6A causal signal matrices
    print("[4/8] Building strictly causal signal matrices (E6, N1-N4)...", flush=True)
    sigs = build_stage6a_signals(panel, r2_feats, extra)
    sig_corrs = compute_signal_correlations(panel, sigs)
    for nm, info in sig_corrs["selection"]["vs_e6"].items():
        print(f"  -> Sel corr({nm}, E6) = {info['pearson_corr_e6']:+.4f} (cov={info['elig_coverage_pct']:.1f}%)", flush=True)

    # 5. Load P1 & L3 reference anchors + exact parity sanity check
    print("[5/8] Loading P1 & L3 reference anchors & running simulator parity checks...", flush=True)
    p4_data = json.loads(PHASE4_RESULTS_JSON.read_text(encoding="utf-8"))
    p4b_data = json.loads(PHASE4B_RESULTS_JSON.read_text(encoding="utf-8"))
    ref_anchors: dict[str, dict[str, Any]] = {}

    for r in p4_data["results_primary"]:
        if r["candidate_id"] == "P1_e6_base" and r["cost_regime"] in COST_REGIMES:
            tid, cr = r["track_id"], r["cost_regime"]
            if tid not in ("acct_10k_top30", "acct_1k_top30", "acct_100_alt5_nosurv"):
                continue
            alg = float(r["net_log_growth_ann"])
            tail_p30 = (
                float(p4_data["stress_tests"]["corr_one"]["P1_e6_base"]["tail_shock_mc"]["p_dd30_12m"])
                if (tid == "acct_10k_top30" and cr == "taker_1x")
                else 0.0
            )
            ref_anchors[f"P1_e6_base|{tid}|{cr}"] = {
                "net_pnl_usdt": float(r["net_pnl_usdt"]),
                "net_return_pct": float(r["net_return_pct"]),
                "ann_log_growth": alg,
                "monthly_comp_return_pct": float((math.exp(alg / 12.0) - 1.0) * 100.0),
                "net_sharpe": float(r["net_sharpe"]),
                "max_drawdown_pct": float(r["max_drawdown_pct"]),
                "p_dd30_12m": float(r["p_dd30_12m"]),
                "p_dd30_12m_tail_rho1": tail_p30,
                "turnover_rt_per_yr": float(r["turnover_rt_per_yr"]),
                "dsr_ref": float(r["dsr_k216"]),
            }

    for r in p4b_data["results_selection"]:
        if r["variant_id"] == "L3_e6_lev5x_s60" and r["cost_regime"] in COST_REGIMES:
            tid, cr = r["track_id"], r["cost_regime"]
            ref_anchors[f"L3_e6_lev5x_s60|{tid}|{cr}"] = {
                "net_pnl_usdt": float(r["net_pnl_usdt"]),
                "net_return_pct": float(r["net_return_pct"]),
                "ann_log_growth": float(r["ann_log_growth"]),
                "monthly_comp_return_pct": float(r["monthly_comp_return_pct"]),
                "net_sharpe": float(r["net_sharpe"]),
                "max_drawdown_pct": float(r["max_drawdown_pct"]),
                "p_dd30_12m": float(r["p_dd30_12m"]),
                "p_dd30_12m_tail_rho1": float(r["p_dd30_12m_tail_rho1"]),
                "turnover_rt_per_yr": float(r["turnover_rt_per_yr"]),
                "dsr_ref": float(r["dsr_k258"]),
            }

    # Parity replays & paired-diff baseline return series across all 3 tracks
    p1_sel_returns: dict[str, np.ndarray] = {}
    l3_sel_returns: dict[str, np.ndarray] = {}
    p1_sel_res: dict[str, dict[str, Any]] = {}
    l3_sel_res: dict[str, dict[str, Any]] = {}
    stress_syms = {panel.sym_to_idx[s] for s in ("LUNAUSDT", "FTTUSDT") if s in panel.sym_to_idx}

    e6_coin_pnl_sel: dict[int, float] = {}
    for trk in TRACKS:
        tid = trk["track_id"]
        pnl_u = panel_ns if trk["universe"] == "alt5_pit_nosurv" else panel
        trk_eff = dict(trk)
        if trk_eff["universe"] == "alt5_pit_nosurv":
            trk_eff["universe"] = "alt5_pit"
        r_p1, rr_p1, cp_e6 = simulate_signal_portfolio(
            pnl_u, sigs["E6"], mmr_arr, "P1_parity", "E6", 0.12, 1.0, trk_eff, "taker_1x", "selection",
            cov_cache, skip_mc_boot=True, track_coin_pnl=(stress_syms if tid == "acct_10k_top30" else None),
        )
        r_l3, rr_l3, _ = simulate_signal_portfolio(
            pnl_u, sigs["E6"], mmr_arr, "L3_parity", "E6", 0.60, 5.0, trk_eff, "taker_1x", "selection",
            cov_cache, skip_mc_boot=True,
        )
        p1_sel_returns[tid], p1_sel_res[tid] = rr_p1, r_p1
        l3_sel_returns[tid], l3_sel_res[tid] = rr_l3, r_l3
        if tid == "acct_10k_top30":
            e6_coin_pnl_sel = cp_e6

    p1_parity_err = abs(p1_sel_res["acct_10k_top30"]["net_pnl_usdt"] - ref_anchors["P1_e6_base|acct_10k_top30|taker_1x"]["net_pnl_usdt"])
    l3_parity_err = abs(l3_sel_res["acct_10k_top30"]["net_pnl_usdt"] - ref_anchors["L3_e6_lev5x_s60|acct_10k_top30|taker_1x"]["net_pnl_usdt"])
    print(f"  -> P1 parity acct_10k_top30 taker_1x: sim=${p1_sel_res['acct_10k_top30']['net_pnl_usdt']:+,.2f} vs ref=${ref_anchors['P1_e6_base|acct_10k_top30|taker_1x']['net_pnl_usdt']:+,.2f} (|Δ|=${p1_parity_err:.6f})", flush=True)
    print(f"  -> L3 parity acct_10k_top30 taker_1x: sim=${l3_sel_res['acct_10k_top30']['net_pnl_usdt']:+,.2f} vs ref=${ref_anchors['L3_e6_lev5x_s60|acct_10k_top30|taker_1x']['net_pnl_usdt']:+,.2f} (|Δ|=${l3_parity_err:.6f})", flush=True)
    assert p1_parity_err < 0.05, f"P1 parity FAIL: {p1_parity_err} >= 0.05"
    assert l3_parity_err < 0.50, f"L3 parity FAIL: {l3_parity_err} >= 0.50"

    # Pre-training E6 replay on acct_10k_top30 for N4 May 2022 stress comparison
    _, e6_pre_r_10k, e6_coin_pnl_pre = simulate_signal_portfolio(
        panel, sigs["E6"], mmr_arr, "P1_pre_stress", "E6", 0.12, 1.0, TRACKS[0], "taker_1x", "pretrain",
        cov_cache, skip_mc_boot=True, track_coin_pnl=stress_syms,
    )

    # 6. Run all 8 variants x 3 tracks x 2 cost regimes x 2 slices (96 runs)
    print("[6/8] Running 8 Stage 6A variants x 3 tracks x 2 regimes x 2 slices (96 runs)...", flush=True)
    results_selection: list[dict[str, Any]] = []
    results_pretrain: list[dict[str, Any]] = []
    sel_returns: dict[tuple[str, str, str], np.ndarray] = {}
    n4_pre_r_10k = np.array([], dtype=np.float64)
    n4_sel_r_10k = np.array([], dtype=np.float64)
    n4_coin_pnl_pre: dict[int, float] = {}
    n4_coin_pnl_sel: dict[int, float] = {}

    for slice_name in ("pretrain", "selection"):
        is_sel = (slice_name == "selection")
        tgt_list = results_selection if is_sel else results_pretrain
        for trk in TRACKS:
            tid = trk["track_id"]
            pnl_u = panel_ns if trk["universe"] == "alt5_pit_nosurv" else panel
            trk_eff = dict(trk)
            if trk_eff["universe"] == "alt5_pit_nosurv":
                trk_eff["universe"] = "alt5_pit"
            for cr in COST_REGIMES:
                for vid in VARIANTS_6A:
                    cfg = VARIANT_CFG_6A[vid]
                    edge_nm = str(cfg["edge"])
                    track_c = stress_syms if (vid == "N4_btcspill_s12" and tid == "acct_10k_top30" and cr == "taker_1x") else None
                    r, rr, cp = simulate_signal_portfolio(
                        pnl_u, sigs[edge_nm], mmr_arr, vid, edge_nm,
                        float(cfg["sigma_target"]), float(cfg["g_max"]),
                        trk_eff, cr, slice_name, cov_cache,
                        skip_mc_boot=(not is_sel),
                        mc_tail_shock=is_sel,
                        tail_mask_override=(tail_mask_sel if is_sel else None),
                        r_mkt_override=(r_mkt_sel if is_sel else None),
                        sigma_mkt_override=(sig_mkt_sel if is_sel else None),
                        track_coin_pnl=track_c,
                    )
                    r["universe"] = trk["universe"]
                    tgt_list.append(r)
                    if is_sel:
                        sel_returns[(tid, cr, vid)] = rr
                    if vid == "N4_btcspill_s12" and tid == "acct_10k_top30" and cr == "taker_1x":
                        if is_sel:
                            n4_sel_r_10k = rr
                            n4_coin_pnl_sel = cp
                        else:
                            n4_pre_r_10k = rr
                            n4_coin_pnl_pre = cp
                    print(
                        f"  [{slice_name:9s} | {tid:20s} | {cr:8s} | {vid:22s}] "
                        f"Mo={r['monthly_comp_return_pct']:+6.2f}% Net={r['net_pnl_usdt']:+9.2f} SR={r['net_sharpe']:+5.2f} "
                        f"DD={r['max_drawdown_pct']:5.2f}% P30={r['p_dd30_12m']*100:5.1f}%/{r['p_dd30_12m_tail_rho1']*100:5.1f}% "
                        f"Liq={r['liquidations']} Brk={r['breaker_trips']}",
                        flush=True,
                    )

    # Informational N2 leg decomposition (acct_10k_top30, Selection, taker_1x, 1x — NOT in trials.parquet)
    print("  -> Running informational N2 leg decomposition (zero re-weighting)...", flush=True)
    n2_leg_decomp: dict[str, Any] = {}
    for leg_key in ("N2_leg_premium", "N2_leg_markbasis"):
        lr, _, _ = simulate_signal_portfolio(
            panel, sigs[leg_key], mmr_arr, leg_key, leg_key, 0.12, 1.0,
            TRACKS[0], "taker_1x", "selection", cov_cache, skip_mc_boot=True,
        )
        n2_leg_decomp[leg_key] = lr

    # Informational N4 stress audit (May 2022 LUNA & Nov 2022 FTT)
    n4_stress_audit = compute_n4_stress_audit(
        panel, sigs, n4_pre_r_10k, e6_pre_r_10k, n4_sel_r_10k, p1_sel_returns["acct_10k_top30"],
        {"N4": n4_coin_pnl_pre, "E6": e6_coin_pnl_pre},
        {"N4": n4_coin_pnl_sel, "E6": e6_coin_pnl_sel},
    )

    # 7. Cumulative DSR(K=306/313 + prov 354), paired bootstrap diffs & gates
    print("[7/8] Computing DSR(K=306/313, prov 354), paired 168h block-bootstrap diffs & gates...", flush=True)
    prior_rows = pd.read_parquet(TRIALS_PARQUET).to_dict("records")
    assert len(prior_rows) == EXPECTED_TRIALS_BEFORE, f"Expected {EXPECTED_TRIALS_BEFORE} rows in trials.parquet, got {len(prior_rows)}"
    sanitized_prior_phases = {
        "phase2_round1_sanitized", "phase2_round2", "phase2_round3",
        "phase3_stage1", "phase4_portfolio", "phase4b_leverage_rr",
    }
    prior_sr_hourly = [
        float(row["metric_value"]) / math.sqrt(HOURS_PER_YEAR)
        for row in prior_rows
        if row["phase"] in sanitized_prior_phases and row["slice"] == "selection" and row["metric_name"] == "net_sharpe"
    ]
    assert len(prior_sr_hourly) == K_NOMINAL_ENTERING, f"Expected {K_NOMINAL_ENTERING} prior Selection configs, got {len(prior_sr_hourly)}"

    p6a_sr_hourly = [
        float(np.mean(rr) / np.std(rr, ddof=1)) if float(np.std(rr, ddof=1)) > 1e-15 else 0.0
        for rr in sel_returns.values()
    ]
    assert len(p6a_sr_hourly) == K_NOMINAL_NEW_6A, f"Expected {K_NOMINAL_NEW_6A} new Stage 6A configs, got {len(p6a_sr_hourly)}"
    all_306_sr = prior_sr_hourly + p6a_sr_hourly
    var_sr_hourly = float(np.var(all_306_sr, ddof=1))

    for r in results_selection:
        rr = sel_returns[(r["track_id"], r["cost_regime"], r["variant_id"])]
        d306 = _compute_dsr(rr, k_trials=K_NOMINAL_EXITING_6A, var_sr_hourly=var_sr_hourly)
        d313 = _compute_dsr(rr, k_trials=K_NOMINAL_AUDIT_6A, var_sr_hourly=var_sr_hourly)
        d354p = _compute_dsr(rr, k_trials=K_NOMINAL_FULL_P6_PROV, var_sr_hourly=var_sr_hourly)
        psr1 = _psr_k1(rr)
        r["dsr_k306"] = float(d306["dsr"])
        r["dsr_k313"] = float(d313["dsr"])
        r["dsr_k354_prov"] = float(d354p["dsr"])
        r["psr_k1"] = float(psr1)
        r["sr0_ann_k306"] = float(d306["sr_0_ann"])
        r["honesty_status"] = "RUIN_LIQUIDATED" if r["ruin"] else ("LOW_DSR_UNVALIDATED" if r["dsr_k306"] < 0.50 else "PASS_DSR")

    by_sel = {(r["track_id"], r["cost_regime"], r["variant_id"]): r for r in results_selection}
    by_pre = {(r["track_id"], r["cost_regime"], r["variant_id"]): r for r in results_pretrain}

    v1x_minus_p1: dict[str, dict[str, Any]] = {}
    v5x_minus_l3: dict[str, dict[str, Any]] = {}
    l3_minus_p1: dict[str, Any] = {}

    for trk in TRACKS:
        tid = trk["track_id"]
        rr_p1 = p1_sel_returns[tid]
        rr_l3 = l3_sel_returns[tid]
        p1_ref = ref_anchors[f"P1_e6_base|{tid}|taker_1x"]
        l3_ref = ref_anchors[f"L3_e6_lev5x_s60|{tid}|taker_1x"]

        dl = paired_block_boot_p4(
            rr_l3, rr_p1, block_len=BLOCK_LEN_H, n_boot=N_BOOT,
            seed=SEED_P6_BOOT + (hash_id_to_int(f"{tid}|L3-P1") % 1000),
        )
        l3_minus_p1[tid] = {
            "delta_logg": float(l3_ref["ann_log_growth"] - p1_ref["ann_log_growth"]),
            "delta_nsr": float(l3_ref["net_sharpe"] - p1_ref["net_sharpe"]),
            "delta_max_dd_pp": float(l3_ref["max_drawdown_pct"] - p1_ref["max_drawdown_pct"]),
            **dl,
        }

        v1x_minus_p1[tid] = {}
        v5x_minus_l3[tid] = {}
        for vid in VARIANTS_6A:
            rr_v = sel_returns[(tid, "taker_1x", vid)]
            rv = by_sel[(tid, "taker_1x", vid)]
            if vid.endswith("_s12"):
                pd_v = paired_block_boot_p4(
                    rr_v, rr_p1, block_len=BLOCK_LEN_H, n_boot=N_BOOT,
                    seed=SEED_P6_BOOT + (hash_id_to_int(f"{tid}|{vid}-P1") % 1000),
                )
                v1x_minus_p1[tid][vid] = {
                    "delta_logg": float(rv["ann_log_growth"] - p1_ref["ann_log_growth"]),
                    "delta_nsr": float(rv["net_sharpe"] - p1_ref["net_sharpe"]),
                    "delta_max_dd_pp": float(rv["max_drawdown_pct"] - p1_ref["max_drawdown_pct"]),
                    **pd_v,
                }
            else:
                pd_v = paired_block_boot_p4(
                    rr_v, rr_l3, block_len=BLOCK_LEN_H, n_boot=N_BOOT,
                    seed=SEED_P6_BOOT + (hash_id_to_int(f"{tid}|{vid}-L3") % 1000),
                )
                v5x_minus_l3[tid][vid] = {
                    "delta_logg": float(rv["ann_log_growth"] - l3_ref["ann_log_growth"]),
                    "delta_nsr": float(rv["net_sharpe"] - l3_ref["net_sharpe"]),
                    "delta_max_dd_pp": float(rv["max_drawdown_pct"] - l3_ref["max_drawdown_pct"]),
                    **pd_v,
                }

    # Evaluate Gates P6-1X, P6-5X, BAR-A per track
    gates: dict[str, dict[str, Any]] = {}
    for trk in TRACKS:
        tid = trk["track_id"]
        gates[tid] = {}
        p1_r = ref_anchors[f"P1_e6_base|{tid}|taker_1x"]
        l3_r = ref_anchors[f"L3_e6_lev5x_s60|{tid}|taker_1x"]
        for vid in VARIANTS_6A:
            r1 = by_sel[(tid, "taker_1x", vid)]
            r2 = by_sel[(tid, "taker_2x", vid)]
            rp1 = by_pre[(tid, "taker_1x", vid)]
            no_ruin = bool((not r1["ruin"]) and r1["liquidations"] == 0)
            t2x_pos = bool(r2["ann_log_growth"] > 0.0)
            p6_1x = bool(
                vid.endswith("_s12")
                and r1["ann_log_growth"] > p1_r["ann_log_growth"]
                and r1["net_sharpe"] > p1_r["net_sharpe"]
                and r1["p_dd30_12m"] < P6_1X_MAX_PDD30
                and r1["p_dd30_12m_tail_rho1"] < P6_1X_MAX_PDD30
                and no_ruin
                and t2x_pos
            )
            p6_5x = bool(
                vid.endswith("_lev5x_s60")
                and r1["ann_log_growth"] > l3_r["ann_log_growth"]
                and r1["net_sharpe"] > l3_r["net_sharpe"]
                and no_ruin
                and t2x_pos
            )
            bar_a = bool(
                r1["monthly_comp_return_pct"] >= BAR_A_SEL_MONTHLY_PCT
                and r1["ann_log_growth"] >= BAR_A_SEL_LOGG
                and no_ruin
                and t2x_pos
                and rp1["monthly_comp_return_pct"] >= BAR_A_PRE_MONTHLY_PCT
                and rp1["ann_log_growth"] >= BAR_A_PRE_LOGG
            )
            gates[tid][vid] = {
                "p6_1x_pass": p6_1x,
                "p6_5x_pass": p6_5x,
                "bar_a_pass": bar_a,
                "no_ruin": no_ruin,
                "taker_2x_pos": t2x_pos,
                "pre_ge_3pct": bool(rp1["monthly_comp_return_pct"] >= BAR_A_PRE_MONTHLY_PCT),
            }

    # 8. Write JSON, Markdown Report & Atomically Append +432 rows to trials.parquet
    print("[8/8] Writing phase6a_results.json, phase6a_report.md & appending trials.parquet...", flush=True)
    phase_tag = "phase6a_new_edges"
    date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    rows_to_append: list[dict[str, Any]] = []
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
    for r in results_selection:
        notes_str = (
            f"phase={phase_tag};cost_regime={r['cost_regime']};edge={r['edge']};"
            f"g_max={r['g_max']:.1f};K_nominal_sel={K_NOMINAL_EXITING_6A};K_audit={K_NOMINAL_AUDIT_6A};"
            f"dsr_k313={r['dsr_k313']:.4f};dsr_k354_prov={r['dsr_k354_prov']:.4f};"
            f"psr_k1={r['psr_k1']:.4f};monthly_comp_pct={r['monthly_comp_return_pct']:.4f};"
            f"liquidations={r['liquidations']};ruin={r['ruin']};breaker_trips={r['breaker_trips']};"
            f"p_dd30_tail_rho1={r['p_dd30_12m_tail_rho1']:.4f}"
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
            "dsr_running": (r["dsr_k306"], "", ""),
        }
        for mn in metric_order:
            trial_num += 1
            mv, cil, cih = m_vals[mn]
            rows_to_append.append({
                "trial_id": f"P6A-{trial_num:04d}",
                "phase": phase_tag,
                "date_utc": date_str,
                "author": "portfolio_execution",
                "variant_name": f"{r['variant_id']}|{r['cost_regime']}",
                "universe": r["universe"],
                "account_size_usdt": int(round(r["account_size_usdt"])),
                "slice": "selection",
                "metric_name": mn,
                "metric_value": f"{float(mv):.6f}",
                "ci_low": cil,
                "ci_high": cih,
                "status": r["honesty_status"],
                "notes": notes_str,
                "code_ref": "research/phase6/run_phase6a_new_edges.py",
            })

    assert len(rows_to_append) == EXPECTED_ROWS_APPEND, f"Expected {EXPECTED_ROWS_APPEND} rows, got {len(rows_to_append)}"
    trials_after = EXPECTED_TRIALS_BEFORE if args.skip_trials_append else (EXPECTED_TRIALS_BEFORE + EXPECTED_ROWS_APPEND)

    payload: dict[str, Any] = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": float(time.time() - t_start),
        "prereg_sha256": prereg_sha,
        "seeds": {"SEED_P6_BOOT": SEED_P6_BOOT, "SEED_P6_MC_DD": SEED_P6_MC_DD},
        "meta": {
            "max_open_time_ms": int(meta["max_open_time_ms"]),
            "max_open_time_utc": meta["max_open_time_utc"],
            "sealed_cutoff_ms": int(meta["sealed_cutoff_ms"]),
            "p1_parity_err_usdt": float(p1_parity_err),
            "l3_parity_err_usdt": float(l3_parity_err),
            "p1_parity_sim_usdt": float(p1_sel_res["acct_10k_top30"]["net_pnl_usdt"]),
            "l3_parity_sim_usdt": float(l3_sel_res["acct_10k_top30"]["net_pnl_usdt"]),
        },
        "causality_tests": causality_tests,
        "reference_anchors": ref_anchors,
        "signal_correlations": sig_corrs,
        "n2_leg_decomposition": n2_leg_decomp,
        "n4_stress_audit": n4_stress_audit,
        "multiple_testing": {
            "phase_tag": phase_tag,
            "k_nominal_entering": K_NOMINAL_ENTERING,
            "k_nominal_new": K_NOMINAL_NEW_6A,
            "k_nominal_selection": K_NOMINAL_EXITING_6A,
            "k_nominal_audit_grid": K_NOMINAL_AUDIT_6A,
            "k_nominal_full_p6_prov": K_NOMINAL_FULL_P6_PROV,
            "var_sr_hourly": var_sr_hourly,
            "trials_rows_before": EXPECTED_TRIALS_BEFORE,
            "trials_rows_appended": 0 if args.skip_trials_append else EXPECTED_ROWS_APPEND,
            "trials_rows_after": trials_after,
        },
        "paired_diffs": {
            "v1x_minus_p1": v1x_minus_p1,
            "v5x_minus_l3": v5x_minus_l3,
            "l3_minus_p1": l3_minus_p1,
        },
        "gates": gates,
        "results_selection": results_selection,
        "results_pretrain": results_pretrain,
    }

    json_path = out_dir / "phase6a_results.json"
    rep_path = out_dir / "phase6a_report.md"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_report(payload, rep_path)

    if not args.skip_trials_append:
        cur_n = count_trials_rows(TRIALS_PARQUET)
        assert cur_n == EXPECTED_TRIALS_BEFORE, f"Refusing append: expected {EXPECTED_TRIALS_BEFORE} rows, got {cur_n}"
        append_trials_rows(rows_to_append, TRIALS_PARQUET)
        after_n = count_trials_rows(TRIALS_PARQUET)
        assert after_n == EXPECTED_TRIALS_BEFORE + EXPECTED_ROWS_APPEND, f"Post-append mismatch: {after_n}"
        print(f"  -> Appended {EXPECTED_ROWS_APPEND} rows to {TRIALS_PARQUET} (total data rows now {after_n})", flush=True)
    else:
        print("  -> --skip-trials-append set; trials.parquet untouched.", flush=True)

    print(f"DONE in {time.time() - t_start:.1f}s.", flush=True)
    print(f"  JSON:   {json_path}", flush=True)
    print(f"  Report: {rep_path}", flush=True)


if __name__ == "__main__":
    main()
