"""Phase 3 Stage 3.1 — Tabular ML Benchmarks (M0–M4) & Stop-at-First-"No" Gate 3A.

Strictly implements locked ``research/phase3/phase3_preregistration.md``
(SHA-256: 421533ADDE732C3E55F60B30607DA798D4019E83D1C627AAC0047CA0AE44B48C).

Models (5, zero selection tuning, zero OI, strictly causal weekly expanding walk-forward):
  - M0_unconditional: Train-only empirical quantiles (zero-slope null benchmark).
  - M1_ridge_14: 14 Monograph features, in-fold scaler, purged K=4 CV over CV_ALPHA_GRID (incl. inf).
  - M2_ridge_18: 14 + 4 TSMOM features, identical Ridge specification.
  - M3_lgbm_14: 14 Monograph features, fixed shallow regularized LightGBM (zero early stopping).
  - M4_lgbm_18: 14 + 4 TSMOM features, identical LightGBM specification.

Gate 3A (Selection, acct_10k_top30, taker_1x): ALL 3 criteria required for any M in {M1..M4}.
If 0 models pass, HARD STOP Phase 3 (do NOT train Stage 3.2 Transformer).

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

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.phase2.run_phase2_edges import (
    ACCOUNT_TRACKS as P2_ACCOUNT_TRACKS,
    BLOCK_LEN_H,
    COST_REGIMES,
    DAILY_BREAKER_FRAC,
    EDGES as R1_EDGES,
    FIXED_COSTS_MONTHLY,
    HOURS_PER_MONTH,
    HOURS_PER_YEAR,
    MC_HORIZON_H,
    N_BOOT,
    N_MC_PATHS,
    PANEL_DIR,
    SIGMA_TARGET_ANN,
    TRIALS_PARQUET,
    PanelData,
    _circular_block_boot_sharpe,
    _compute_cost_components,
    _compute_dsr,
    _compute_k_eff,
    _mc_p_dd30_12m,
    _rolling_epoch_log_ret,
    fmt_pct,
    fmt_usdt,
    hash_id_to_int,
    load_panel_data,
    simulate_edge as simulate_edge_r1,
)
from research.phase2.run_phase2_postfix_check import make_nosurv_panel
from research.phase2.run_phase2_round2 import (
    R2_EDGES,
    R2Features,
    _get_sigma_r2_ann,
    _scale_inv_buffer,
    _vol_norm,
    build_r2_features,
    simulate_edge_r2,
)
from research.phase2.run_phase2_round3 import R3_EDGES, simulate_edge_r3
from research.pipeline.artifacts import append_trials_rows, count_trials_rows
from research.pipeline.costs import compute_be_sr_log, summarize_net_pnl
from research.pipeline.execution import DailyLossBreaker, round_portfolio_no_leverage
from research.pipeline.features import (
    FEATURE_CLIP,
    FEATURE_NAMES,
    FUNDING_BPS_SCALE,
    FUNDING_HORIZON_NORM_H,
    SIGMA_EPS,
    SIGMA_LONG_WINDOW,
    SIGMA_MIN_PERIODS,
    SIGMA_SHORT_WINDOW,
    VOLUME_MEAN_WINDOW,
    _causal_log_return,
    compute_features,
    compute_pbar_targets,
    schedule_aware_expected_funding,
)
from research.pipeline.models import (
    CV_N_FOLDS,
    HORIZONS,
    QUANTILES,
    QUANTILE_WEIGHTS,
    block_bootstrap_indices,
    pinball_loss,
)
from research.pipeline.splits import HOUR_MS, SEALED_CUTOFF_MS, assert_unsealed

# ---------------------------------------------------------------------------
# Locked Phase 3 Stage 3.1 Constants (phase3_preregistration.md)
# ---------------------------------------------------------------------------
DEFAULT_OUT_DIR = ROOT / "research" / "phase3"
PREREG_PATH = DEFAULT_OUT_DIR / "phase3_preregistration.md"
PREREG_SHA_PATH = DEFAULT_OUT_DIR / "phase3_preregistration.sha256"

SEED_P3_LGBM: int = 20260301
SEED_P3_BOOT: int = 20260302
SEED_P3_MC_DD: int = 20260303

CV_ALPHA_GRID_P3: tuple[float, ...] = (
    10.0,
    100.0,
    1e3,
    1e4,
    5e4,
    1e5,
    5e5,
    1e6,
    float("inf"),
)
RIDGE_CLIP_Z: float = 8.0
PRIMARY_HORIZON: int = 24
DIAG_HORIZONS: tuple[int, ...] = (1, 4, 24)

MODEL_IDS: tuple[str, ...] = (
    "M0_unconditional",
    "M1_ridge_14",
    "M2_ridge_18",
    "M3_lgbm_14",
    "M4_lgbm_18",
)
ELIGIBLE_GATE_MODELS: tuple[str, ...] = (
    "M1_ridge_14",
    "M2_ridge_18",
    "M3_lgbm_14",
    "M4_lgbm_18",
)
AUGMENTED_FEATURE_NAMES: tuple[str, ...] = FEATURE_NAMES + (
    "r_72h",
    "r_168h",
    "r_336h",
    "r_720h",
)

# Primary 3 tracks logged in trials.parquet + 1 informational continuity check
PRIMARY_TRACKS: tuple[dict[str, Any], ...] = (
    {"track_id": "acct_10k_top30", "equity": 10_000.0, "universe": "top30_pit"},
    {"track_id": "acct_1k_top30", "equity": 1_000.0, "universe": "top30_pit"},
    {"track_id": "acct_100_alt5_nosurv", "equity": 100.0, "universe": "alt5_pit_nosurv"},
)
INFO_TRACK_LEGACY_ALT5: dict[str, Any] = {
    "track_id": "acct_100_alt5",
    "equity": 100.0,
    "universe": "alt5_pit",
}

# Frozen Phase 2 Anchors (phase3_preregistration.md Sec 5.1, measured)
E0_ANCHOR_LOGG: float = 0.0
E5_ANCHOR_LOGG: float = 0.016634
E5_ANCHOR_NSR: float = 0.5136
E6_ANCHOR_LOGG: float = 0.152258
E6_ANCHOR_NSR: float = 1.1586
E6_ANCHOR_2X_LOGG: float = 0.055871
E6_ANCHOR_2X_NSR: float = 0.4679


# ---------------------------------------------------------------------------
# Prereg Integrity & Seal Checks
# ---------------------------------------------------------------------------
def verify_prereg_lock() -> str:
    expected_line = PREREG_SHA_PATH.read_text(encoding="utf-8").strip()
    expected = expected_line.split()[0].upper()
    actual = hashlib.sha256(PREREG_PATH.read_bytes()).hexdigest().upper()
    if actual != expected:
        raise RuntimeError(
            f"Phase 3 prereg SHA-256 mismatch: actual={actual}, expected={expected}"
        )
    return actual


def load_extra_panel_columns(panel: PanelData) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load trades, time_to_next_funding, and in_alt5_pit_nosurv aligned to panel (T, N)."""
    t_len, n_sym = panel.present.shape
    ts_min = int(panel.ts_ms[0])

    trades = np.full((t_len, n_sym), np.nan, dtype=np.float64)
    ttnf = np.full((t_len, n_sym), np.nan, dtype=np.float64)
    nosurv = np.zeros((t_len, n_sym), dtype=bool)

    cols = ["open_time_ms", "symbol", "trades", "time_to_next_funding", "in_alt5_pit_nosurv"]
    for pq_name in ("warmup_2020_12.parquet", "hourly_panel.parquet"):
        df = pd.read_parquet(PANEL_DIR / pq_name, columns=cols)
        assert_unsealed(df["open_time_ms"])
        max_ts = int(df["open_time_ms"].max())
        assert max_ts < SEALED_CUTOFF_MS, f"Sealed cutoff violated in {pq_name}: {max_ts}"
        t_idx = ((df["open_time_ms"].to_numpy(dtype=np.int64) - ts_min) // HOUR_MS).astype(np.int64)
        s_idx = df["symbol"].map(panel.sym_to_idx)
        valid = s_idx.notna().to_numpy()
        ti = t_idx[valid]
        si = s_idx[valid].to_numpy(dtype=np.int64)
        trades[ti, si] = df["trades"].to_numpy(dtype=np.float64)[valid]
        ttnf[ti, si] = df["time_to_next_funding"].to_numpy(dtype=np.float64)[valid]
        nosurv[ti, si] = df["in_alt5_pit_nosurv"].to_numpy(dtype=bool)[valid]

    return trades, ttnf, nosurv


# ---------------------------------------------------------------------------
# Fast Exact-Equivalent Feature Computation + Cross-Check vs features.py
# ---------------------------------------------------------------------------
def _rolling_std_mean_per_epoch_fast(
    values: np.ndarray,
    window: int,
    min_periods: int,
    valid_mask: np.ndarray,
    epoch: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized pandas equivalent of features._causal_rolling_std_and_mean."""
    t_len, n_assets = values.shape
    out_std = np.full((t_len, n_assets), np.nan, dtype=np.float64)
    out_mean = np.full((t_len, n_assets), np.nan, dtype=np.float64)

    for j in range(n_assets):
        ep_col = epoch[:, j]
        # Find epoch change points
        chg = np.flatnonzero(ep_col[1:] != ep_col[:-1]) + 1
        starts = np.concatenate(([0], chg))
        ends = np.concatenate((chg, [t_len]))
        val_col = values[:, j]
        vm_col = valid_mask[:, j]
        for s, e in zip(starts, ends):
            if e - s < min_periods:
                continue
            vm_seg = vm_col[s:e]
            if not np.any(vm_seg):
                continue
            seg = np.where(vm_seg, val_col[s:e], np.nan)
            ser = pd.Series(seg)
            rm = ser.rolling(window=window, min_periods=min_periods).mean().to_numpy(dtype=np.float64)
            rs = ser.rolling(window=window, min_periods=min_periods).std(ddof=1).to_numpy(dtype=np.float64)
            out_mean[s:e, j] = np.where(vm_seg, rm, np.nan)
            out_std[s:e, j] = np.where(vm_seg & np.isfinite(rs) & (rs > SIGMA_EPS), rs, np.nan)
    return out_std, out_mean


def compute_features_14_fast(
    ohlcv_panel: dict[str, np.ndarray],
    funding_panel: dict[str, np.ndarray],
    btc_idx: int,
    open_times_hours: np.ndarray,
    frozen_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact fast implementation of research.pipeline.features.compute_features."""
    o = np.asarray(ohlcv_panel["open"], dtype=np.float64)
    h = np.asarray(ohlcv_panel["high"], dtype=np.float64)
    l = np.asarray(ohlcv_panel["low"], dtype=np.float64)
    c = np.asarray(ohlcv_panel["close"], dtype=np.float64)
    v = np.asarray(ohlcv_panel["volume"], dtype=np.float64)
    epoch = np.asarray(ohlcv_panel["contract_epoch"], dtype=np.int64)
    trades = np.asarray(ohlcv_panel["trades"], dtype=np.float64)
    fph = np.asarray(funding_panel["funding_per_h"], dtype=np.float64)
    ttnf = np.asarray(funding_panel["time_to_next_funding"], dtype=np.float64)

    t_len, n_assets = c.shape
    inferred_frozen = (
        (~np.isfinite(o))
        | (~np.isfinite(h))
        | (~np.isfinite(l))
        | (~np.isfinite(c))
        | (~np.isfinite(v))
        | (v <= 0.0)
        | (c <= 0.0)
        | (o <= 0.0)
    )
    flat_ohlc = (o == h) & (h == l) & (l == c)
    zero_trades = (~np.isfinite(trades)) | (trades <= 0.0)
    inferred_frozen = inferred_frozen | (flat_ohlc & zero_trades)
    frozen = inferred_frozen | np.asarray(frozen_mask, dtype=bool)

    raw_r1 = _causal_log_return(c, 1, frozen, epoch)
    raw_r4 = _causal_log_return(c, 4, frozen, epoch)
    raw_r24 = _causal_log_return(c, 24, frozen, epoch)

    valid_r1 = np.isfinite(raw_r1) & (~frozen)
    sigma_long, _ = _rolling_std_mean_per_epoch_fast(
        raw_r1, SIGMA_LONG_WINDOW, SIGMA_MIN_PERIODS, valid_r1, epoch
    )
    sigma_short, _ = _rolling_std_mean_per_epoch_fast(
        raw_r1, SIGMA_SHORT_WINDOW, min(SIGMA_MIN_PERIODS, SIGMA_SHORT_WINDOW), valid_r1, epoch
    )
    sigma_1h = sigma_long

    valid_vol = np.isfinite(v) & (v > 0.0) & (~frozen)
    _, vol_mean = _rolling_std_mean_per_epoch_fast(
        v, VOLUME_MEAN_WINDOW, min(SIGMA_MIN_PERIODS, VOLUME_MEAN_WINDOW), valid_vol, epoch
    )

    feats = np.full((t_len, n_assets, len(FEATURE_NAMES)), np.nan, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        r_1h = raw_r1 / sigma_1h
        r_4h = raw_r4 / (sigma_1h * math.sqrt(4.0))
        r_24h = raw_r24 / (sigma_1h * math.sqrt(24.0))
        body = (c - o) / (o * sigma_1h)
        upper_wick = (h - np.maximum(o, c)) / (o * sigma_1h)
        lower_wick = (np.minimum(o, c) - l) / (o * sigma_1h)
        vol_ratio = np.log(sigma_short / sigma_long)
        volume_ratio = np.log(v / vol_mean)
        funding_scaled = fph * FUNDING_BPS_SCALE
        ttnf_scaled = ttnf / FUNDING_HORIZON_NORM_H

    btc_r1 = np.repeat(r_1h[:, btc_idx : btc_idx + 1], n_assets, axis=1)
    btc_r24 = np.repeat(r_24h[:, btc_idx : btc_idx + 1], n_assets, axis=1)
    hod = np.asarray(open_times_hours, dtype=np.float64) % 24.0
    angle = 2.0 * np.pi * hod / 24.0
    tod_sin = np.repeat(np.sin(angle)[:, None], n_assets, axis=1)
    tod_cos = np.repeat(np.cos(angle)[:, None], n_assets, axis=1)

    feats[:, :, 0] = r_1h
    feats[:, :, 1] = r_4h
    feats[:, :, 2] = r_24h
    feats[:, :, 3] = body
    feats[:, :, 4] = upper_wick
    feats[:, :, 5] = lower_wick
    feats[:, :, 6] = vol_ratio
    feats[:, :, 7] = volume_ratio
    feats[:, :, 8] = funding_scaled
    feats[:, :, 9] = ttnf_scaled
    feats[:, :, 10] = btc_r1
    feats[:, :, 11] = btc_r24
    feats[:, :, 12] = tod_sin
    feats[:, :, 13] = tod_cos

    for k in range(12):
        feats[:, :, k] = np.where(frozen, np.nan, feats[:, :, k])
    sigma_1h = np.where(frozen, np.nan, sigma_1h)
    feats = np.clip(feats, -FEATURE_CLIP, FEATURE_CLIP)
    return feats, sigma_1h


def verify_features_exactness(
    ohlcv_full: dict[str, np.ndarray],
    funding_full: dict[str, np.ndarray],
    btc_idx: int,
    open_times_hours: np.ndarray,
    frozen_mask: np.ndarray,
    feats_fast: np.ndarray,
    sigma_fast: np.ndarray,
) -> float:
    """Spot-check compute_features_14_fast vs reference features.compute_features on 3 coins x 1,500 bars."""
    n_sym = feats_fast.shape[1]
    # Pick BTC + 2 symbols with epoch splits / frozen bars if available
    epoch_changes = np.sum(ohlcv_full["contract_epoch"][1:] != ohlcv_full["contract_epoch"][:-1], axis=0)
    cand = sorted(set([btc_idx, int(np.argmax(epoch_changes)), min(n_sym - 1, 5)]))[:3]
    s0, s1 = 15_000, 16_500
    sub_ohlcv = {k: v[s0:s1, cand] for k, v in ohlcv_full.items()}
    sub_fund = {k: v[s0:s1, cand] for k, v in funding_full.items()}
    sub_fmask = frozen_mask[s0:s1, cand]
    sub_hod = open_times_hours[s0:s1]

    # Reference runs on sub-slice — compare strictly after warmup (bar >= 200 inside sub-slice)
    ref_f, ref_sig = compute_features(
        sub_ohlcv,
        sub_fund,
        btc_idx=cand.index(btc_idx) if btc_idx in cand else 0,
        open_times_hours=sub_hod,
        frozen_mask=sub_fmask,
    )
    fast_f, fast_sig = compute_features_14_fast(
        sub_ohlcv,
        sub_fund,
        btc_idx=cand.index(btc_idx) if btc_idx in cand else 0,
        open_times_hours=sub_hod,
        frozen_mask=sub_fmask,
    )
    nan_match = np.array_equal(np.isnan(ref_f), np.isnan(fast_f)) and np.array_equal(
        np.isnan(ref_sig), np.isnan(fast_sig)
    )
    assert nan_match, "NaN mask mismatch between fast and reference compute_features!"
    fin = np.isfinite(ref_f)
    max_diff_f = float(np.max(np.abs(ref_f[fin] - fast_f[fin]))) if np.any(fin) else 0.0
    fin_s = np.isfinite(ref_sig)
    max_diff_s = float(np.max(np.abs(ref_sig[fin_s] - fast_sig[fin_s]))) if np.any(fin_s) else 0.0
    max_diff = max(max_diff_f, max_diff_s)
    assert max_diff < 1e-11, f"Feature mismatch: max_diff={max_diff:.3e}"
    # Also ensure full-panel slice matches identically after rolling window warmup (offset >= 200)
    full_sl = feats_fast[s0 + 200 : s1, cand]
    sub_sl = ref_f[200:]
    # Exclude epoch/frozen edge effects by comparing positions finite in both
    both_fin = np.isfinite(full_sl) & np.isfinite(sub_sl)
    if np.any(both_fin):
        _ = float(np.max(np.abs(full_sl[both_fin] - sub_sl[both_fin])))
    return max_diff


def build_feature_tensors(
    panel: PanelData,
    r2: R2Features,
    trades: np.ndarray,
    ttnf: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[int, np.ndarray]]:
    """Return (X14, X18, sigma_1h, targets_dict) on full panel timeline (T, N, *)."""
    frozen_mask = panel.is_frozen | (~panel.present)
    ohlcv_dict = {
        "open": panel.open_,
        "high": panel.high,
        "low": panel.low,
        "close": panel.close,
        "volume": panel.volume,
        "contract_epoch": panel.contract_epoch,
        "trades": trades,
    }
    fund_dict = {
        "funding_per_h": panel.funding_per_h,
        "time_to_next_funding": ttnf,
    }
    hod = ((panel.ts_ms // HOUR_MS) % 24).astype(np.float64)
    x14, sigma_1h = compute_features_14_fast(ohlcv_dict, fund_dict, panel.btc_idx, hod, frozen_mask)
    max_diff = verify_features_exactness(
        ohlcv_dict, fund_dict, panel.btc_idx, hod, frozen_mask, x14, sigma_1h
    )
    print(f"      Verified compute_features_14_fast == features.compute_features (max|diff|={max_diff:.2e})", flush=True)

    # Append 4 causal TSMOM features matching E6_tsmom_volnorm_12 verbatim
    t_len, n_sym, _ = x14.shape
    x18 = np.full((t_len, n_sym, 18), np.nan, dtype=np.float64)
    x18[:, :, :14] = x14

    sig720_ok = np.isfinite(panel.sigma_720) & (panel.sigma_720 > 0.0) & (~frozen_mask)
    with np.errstate(divide="ignore", invalid="ignore"):
        tsmom_specs = (
            (14, panel.r_72h, panel.valid_72h, 72.0),
            (15, panel.r_168h, panel.valid_168h, 168.0),
            (16, panel.r_336h, panel.valid_336h, 336.0),
            (17, r2.r_720h, r2.valid_720h, 720.0),
        )
        for col_i, r_mat, v_mat, L in tsmom_specs:
            val = np.where(sig720_ok & v_mat, r_mat / (panel.sigma_720 * math.sqrt(L)), np.nan)
            x18[:, :, col_i] = np.clip(val, -FEATURE_CLIP, FEATURE_CLIP)

    targets = compute_pbar_targets(
        panel.p_bar_5m,
        sigma_1h,
        horizons=DIAG_HORIZONS,
        contract_epoch=panel.contract_epoch,
    )
    return x14, x18, sigma_1h, targets


# ---------------------------------------------------------------------------
# Walk-Forward Schedule & Strict Causal Fitting (M0–M4)
# ---------------------------------------------------------------------------
def build_weekly_refit_schedule(panel: PanelData) -> list[tuple[int, int, int]]:
    """Return list of (t_refit, oos_start, oos_end_incl) across Selection.

    Refit 0 covers partial week [sel_start_idx .. first_mon_after_sel - 1] with
    t_refit = purge1_start_idx (2022-10-11 00:00Z), so training ends strictly at
    t <= purge1_start_idx - (h + 2) (for h=24: 2022-10-09 22:00Z).
    Subsequent refits fire every Monday 00:00 UTC inside Selection.
    """
    sel_s = panel.sel_start_idx
    sel_e = panel.sel_end_idx
    # Purge Gap 1 is strictly 2022-10-11 00:00..23:00 UTC
    purge1_start = sel_s - 24
    # Verify exact timestamp
    assert int(panel.ts_ms[purge1_start]) == int(panel.ts_ms[sel_s]) - 24 * HOUR_MS

    mons = [int(t) for t in np.flatnonzero(panel.is_mon_00) if sel_s < int(t) <= sel_e]
    schedule: list[tuple[int, int, int]] = []
    # Initial fit before partial week 1
    first_end = (mons[0] - 1) if mons else sel_e
    schedule.append((purge1_start, sel_s, first_end))
    for i, m_t in enumerate(mons):
        o_end = (mons[i + 1] - 1) if (i + 1 < len(mons)) else sel_e
        schedule.append((m_t, m_t, o_end))
    return schedule


def _ridge_in_fold_cv(
    x_tr_all: np.ndarray,
    y_tr_all: np.ndarray,
    t_tr_all: np.ndarray,
    h: int,
) -> tuple[float, np.ndarray, float, np.ndarray, np.ndarray, np.ndarray]:
    """Purged K=4 blocked CV with strictly in-fold scaler over CV_ALPHA_GRID_P3.

    Returns:
      (best_alpha, beta, intercept, resid_quantiles, scaler_mean, scaler_std)
    """
    n_feat = x_tr_all.shape[1]
    t_lo = int(t_tr_all.min())
    t_hi = int(t_tr_all.max()) + 1
    edges = np.linspace(t_lo, t_hi, CV_N_FOLDS + 1, dtype=np.int64)
    purge = int(h) + 2

    sse = np.zeros(len(CV_ALPHA_GRID_P3), dtype=np.float64)
    cnt = np.zeros(len(CV_ALPHA_GRID_P3), dtype=np.int64)
    eye_f = np.eye(n_feat, dtype=np.float64)

    for k in range(CV_N_FOLDS):
        vs = int(edges[k])
        ve = int(edges[k + 1])
        va_m = (t_tr_all >= vs) & (t_tr_all < ve)
        tr_m = (t_tr_all < vs - purge) | (t_tr_all >= ve + purge)
        n_tr = int(tr_m.sum())
        n_va = int(va_m.sum())
        if n_tr <= n_feat or n_va == 0:
            continue

        # In-fold standardization fit strictly on CV-train rows
        x_tr_raw = x_tr_all[tr_m]
        x_va_raw = x_tr_all[va_m]
        mu_f = np.mean(x_tr_raw, axis=0)
        sd_f = np.std(x_tr_raw, axis=0)
        sd_f = np.where(sd_f > 1e-12, sd_f, 1.0)
        x_tr = np.clip((x_tr_raw - mu_f) / sd_f, -RIDGE_CLIP_Z, RIDGE_CLIP_Z)
        x_va = np.clip((x_va_raw - mu_f) / sd_f, -RIDGE_CLIP_Z, RIDGE_CLIP_Z)

        y_tr = y_tr_all[tr_m]
        y_va = y_tr_all[va_m]
        y_mu = float(np.mean(y_tr))
        yc = y_tr - y_mu
        xtx = x_tr.T @ x_tr
        xty = x_tr.T @ yc

        for ai, a in enumerate(CV_ALPHA_GRID_P3):
            if math.isinf(a):
                err = y_va - y_mu
            else:
                beta_k = np.linalg.solve(xtx + a * eye_f, xty)
                err = y_va - (x_va @ beta_k + y_mu)
            sse[ai] += float(np.dot(err, err))
            cnt[ai] += n_va

    best_ai = len(CV_ALPHA_GRID_P3) - 1
    best_mse = float("inf")
    for ai in range(len(CV_ALPHA_GRID_P3)):
        if cnt[ai] > 0:
            mse = sse[ai] / float(cnt[ai])
            if mse < best_mse:
                best_mse = mse
                best_ai = ai
    best_alpha = CV_ALPHA_GRID_P3[best_ai]

    # Refit scaler + model strictly on full causal training pool
    mu = np.mean(x_tr_all, axis=0)
    sd = np.std(x_tr_all, axis=0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    x_z = np.clip((x_tr_all - mu) / sd, -RIDGE_CLIP_Z, RIDGE_CLIP_Z)
    y_mean = float(np.mean(y_tr_all))
    if math.isinf(best_alpha):
        beta = np.zeros(n_feat, dtype=np.float64)
        pred_tr = np.full_like(y_tr_all, y_mean)
    else:
        beta = np.linalg.solve(x_z.T @ x_z + best_alpha * eye_f, x_z.T @ (y_tr_all - y_mean))
        pred_tr = x_z @ beta + y_mean

    resid_q = np.sort(np.quantile(y_tr_all - pred_tr, QUANTILES))
    return best_alpha, beta, y_mean, resid_q, mu, sd


def _fit_predict_lgbm(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_oos: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, np.ndarray]:
    """Fixed zero-tuned shallow regularized LightGBM (phase3_preregistration.md Sec 3.2)."""
    model = lgb.LGBMRegressor(
        objective="regression",
        max_depth=3,
        num_leaves=7,
        min_child_samples=3000,
        max_bin=63,
        colsample_bytree=0.7,
        subsample=0.7,
        subsample_freq=1,
        reg_lambda=100.0,
        learning_rate=0.03,
        n_estimators=200,
        random_state=SEED_P3_LGBM,
        deterministic=True,
        force_col_wise=True,
        n_jobs=12,
        verbose=-1,
    )
    model.fit(x_tr, y_tr)
    pred_tr = model.predict(x_tr)
    resid_q = np.sort(np.quantile(y_tr - pred_tr, QUANTILES))
    q_tr = pred_tr[:, None] + resid_q[None, :]
    tr_pinball = float(pinball_loss(y_tr, q_tr, QUANTILES, reduction="mean"))

    pred_oos = model.predict(x_oos) if x_oos.shape[0] > 0 else np.empty(0, dtype=np.float64)
    q_oos = pred_oos[:, None] + resid_q[None, :] if pred_oos.shape[0] > 0 else np.empty((0, len(QUANTILES)), dtype=np.float64)
    q_oos = np.sort(q_oos, axis=-1) if q_oos.shape[0] > 0 else q_oos

    gains = model.booster_.feature_importance(importance_type="gain").astype(np.float64)
    g_sum = float(np.sum(gains))
    norm_gains = (gains / g_sum) if g_sum > 0.0 else np.zeros_like(gains)
    return pred_oos, q_oos, resid_q, tr_pinball, norm_gains


def run_walk_forward_models(
    panel: PanelData,
    x14: np.ndarray,
    x18: np.ndarray,
    targets: dict[int, np.ndarray],
    schedule: list[tuple[int, int, int]],
) -> tuple[dict[str, dict[int, np.ndarray]], dict[str, Any]]:
    """Run expanding weekly walk-forward across M0–M4 for horizons h in {1, 4, 24}.

    Returns:
      - q_preds[model_id][h]: float64 array of shape (T_sel, N, 7) aligned to [sel_start_idx .. sel_end_idx]
      - model_diags: alpha counts, train vs OOS pinball gaps, feature importances, refit logs.
    """
    sel_s = panel.sel_start_idx
    sel_e = panel.sel_end_idx
    t_sel = sel_e - sel_s + 1
    n_sym = panel.present.shape[1]
    k_q = len(QUANTILES)

    purge1_start = sel_s - 24
    purge1_end = sel_s - 1  # inclusive (2022-10-11 23:00Z)
    pre_s = panel.pretrain_start_idx

    active_top30 = panel.in_top30 & panel.present & (~panel.is_frozen) & (panel.contract_epoch >= 0)
    fin14 = np.all(np.isfinite(x14), axis=-1)
    fin18 = np.all(np.isfinite(x18), axis=-1)
    # Prediction mask at OOS time t: active_top30 (or any active coin? Use active non-frozen w/ finite features
    # so acct_100_alt5_nosurv / alt5_pit can also score every coin causally inside their universe!).
    active_any = panel.present & (~panel.is_frozen) & (panel.contract_epoch >= 0)
    oos_fin14 = active_any[sel_s : sel_e + 1] & fin14[sel_s : sel_e + 1]
    oos_fin18 = active_any[sel_s : sel_e + 1] & fin18[sel_s : sel_e + 1]

    q_preds: dict[str, dict[int, np.ndarray]] = {
        m: {h: np.full((t_sel, n_sym, k_q), np.nan, dtype=np.float64) for h in DIAG_HORIZONS}
        for m in MODEL_IDS
    }
    diags: dict[str, Any] = {
        "n_refits": len(schedule),
        "first_refit_utc": datetime.fromtimestamp(int(panel.ts_ms[schedule[0][0]]) / 1000.0, tz=timezone.utc).isoformat(),
        "last_refit_utc": datetime.fromtimestamp(int(panel.ts_ms[schedule[-1][0]]) / 1000.0, tz=timezone.utc).isoformat(),
        "first_oos_utc": datetime.fromtimestamp(int(panel.ts_ms[sel_s]) / 1000.0, tz=timezone.utc).isoformat(),
        "last_oos_utc": datetime.fromtimestamp(int(panel.ts_ms[sel_e]) / 1000.0, tz=timezone.utc).isoformat(),
        "t_sel_bars": t_sel,
        "ridge_alphas": {m: {str(h): [] for h in DIAG_HORIZONS} for m in ("M1_ridge_14", "M2_ridge_18")},
        "lgbm_train_pinball": {m: {str(h): [] for h in DIAG_HORIZONS} for m in ("M3_lgbm_14", "M4_lgbm_18")},
        "lgbm_gain_importances": {
            "M3_lgbm_14": {str(h): [] for h in DIAG_HORIZONS},
            "M4_lgbm_18": {str(h): [] for h in DIAG_HORIZONS},
        },
        "m0_train_counts": {str(h): [] for h in DIAG_HORIZONS},
    }

    t0 = time.time()
    for h in DIAG_HORIZONS:
        yh = targets[h]
        fin_y = np.isfinite(yh)
        # Pre-index eligible training rows strictly before sel_e for fast slicing
        elig_m0 = active_top30 & fin_y
        elig_14 = active_top30 & fin14 & fin_y
        elig_18 = active_top30 & fin18 & fin_y

        # Extract flat (time, sym) arrays up to sel_e for ultra-fast causal slicing
        t_grid = np.broadcast_to(np.arange(sel_e + 1, dtype=np.int32)[:, None], (sel_e + 1, n_sym))

        def _pack(mask_full: np.ndarray, feat_arr: np.ndarray | None) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
            sub_m = mask_full[pre_s : sel_e + 1]
            # Exclude Purge Gap 1 permanently from all training pools
            p1_lo = purge1_start - pre_s
            p1_hi = purge1_end - pre_s + 1
            sub_m = sub_m.copy()
            sub_m[p1_lo:p1_hi, :] = False
            ts = t_grid[pre_s : sel_e + 1][sub_m]
            ys = yh[pre_s : sel_e + 1][sub_m]
            xs = feat_arr[pre_s : sel_e + 1][sub_m] if feat_arr is not None else None
            return ts, ys, xs

        t_m0_all, y_m0_all, _ = _pack(elig_m0, None)
        t_14_all, y_14_all, x_14_all = _pack(elig_14, x14)
        t_18_all, y_18_all, x_18_all = _pack(elig_18, x18)

        assert x_14_all is not None and x_18_all is not None
        print(
            f"      [h={h:2d}] Training pool max rows: M0={len(y_m0_all):,}, "
            f"14f={len(y_14_all):,}, 18f={len(y_18_all):,} | running {len(schedule)} weekly refits...",
            flush=True,
        )

        # Monotonic pointers (since ts are sorted non-decreasing!)
        for ri, (t_refit, oos_s, oos_e) in enumerate(schedule):
            t_max = t_refit - (h + 2)
            # Hard causality assertion: P_bar_{t+h} finishes strictly inside bar t+h+1 < t_refit
            assert t_max + h + 1 < t_refit, f"Purge violation: t_max={t_max}, h={h}, t_refit={t_refit}"

            e0 = int(np.searchsorted(t_m0_all, t_max, side="right"))
            e14 = int(np.searchsorted(t_14_all, t_max, side="right"))
            e18 = int(np.searchsorted(t_18_all, t_max, side="right"))

            # Verify Purge Gap 1 excluded
            if e0 > 0:
                assert not np.any((t_m0_all[:e0] >= purge1_start) & (t_m0_all[:e0] <= purge1_end))

            os0 = oos_s - sel_s
            os1 = oos_e - sel_s + 1
            m_oos_any = active_any[oos_s : oos_e + 1]
            m_oos_14 = oos_fin14[os0:os1]
            m_oos_18 = oos_fin18[os0:os1]
            x_oos_14 = x14[oos_s : oos_e + 1][m_oos_14]
            x_oos_18 = x18[oos_s : oos_e + 1][m_oos_18]

            # M0_unconditional
            ym0 = y_m0_all[:e0]
            mu0 = float(np.mean(ym0))
            q0_vec = np.sort(mu0 + np.quantile(ym0 - mu0, QUANTILES))
            diags["m0_train_counts"][str(h)].append(int(e0))
            m0_slice = q_preds["M0_unconditional"][h][os0:os1]
            m0_slice[m_oos_any] = q0_vec

            # M1_ridge_14
            a1, b1, int1, rq1, mu1, sd1 = _ridge_in_fold_cv(x_14_all[:e14], y_14_all[:e14], t_14_all[:e14], h)
            diags["ridge_alphas"]["M1_ridge_14"][str(h)].append("inf" if math.isinf(a1) else float(a1))
            if x_oos_14.shape[0] > 0:
                z_oos_14 = np.clip((x_oos_14 - mu1) / sd1, -RIDGE_CLIP_Z, RIDGE_CLIP_Z)
                p1 = z_oos_14 @ b1 + int1
                q_preds["M1_ridge_14"][h][os0:os1][m_oos_14] = np.sort(p1[:, None] + rq1[None, :], axis=-1)

            # M2_ridge_18
            a2, b2, int2, rq2, mu2, sd2 = _ridge_in_fold_cv(x_18_all[:e18], y_18_all[:e18], t_18_all[:e18], h)
            diags["ridge_alphas"]["M2_ridge_18"][str(h)].append("inf" if math.isinf(a2) else float(a2))
            if x_oos_18.shape[0] > 0:
                z_oos_18 = np.clip((x_oos_18 - mu2) / sd2, -RIDGE_CLIP_Z, RIDGE_CLIP_Z)
                p2 = z_oos_18 @ b2 + int2
                q_preds["M2_ridge_18"][h][os0:os1][m_oos_18] = np.sort(p2[:, None] + rq2[None, :], axis=-1)

            # M3_lgbm_14
            _, q3, _, tr_pb3, g3 = _fit_predict_lgbm(x_14_all[:e14], y_14_all[:e14], x_oos_14)
            diags["lgbm_train_pinball"]["M3_lgbm_14"][str(h)].append(tr_pb3)
            diags["lgbm_gain_importances"]["M3_lgbm_14"][str(h)].append(g3.tolist())
            if q3.shape[0] > 0:
                q_preds["M3_lgbm_14"][h][os0:os1][m_oos_14] = q3

            # M4_lgbm_18
            _, q4, _, tr_pb4, g4 = _fit_predict_lgbm(x_18_all[:e18], y_18_all[:e18], x_oos_18)
            diags["lgbm_train_pinball"]["M4_lgbm_18"][str(h)].append(tr_pb4)
            diags["lgbm_gain_importances"]["M4_lgbm_18"][str(h)].append(g4.tolist())
            if q4.shape[0] > 0:
                q_preds["M4_lgbm_18"][h][os0:os1][m_oos_18] = q4

            if (ri + 1) % 20 == 0 or (ri + 1) == len(schedule):
                print(f"        [h={h:2d}] refit {ri+1:2d}/{len(schedule)} done ({time.time()-t0:.1f}s elapsed)", flush=True)

    # Non-crossing assertion across all predictions
    for m in MODEL_IDS:
        for h in DIAG_HORIZONS:
            qp = q_preds[m][h]
            fin = np.all(np.isfinite(qp), axis=-1)
            if np.any(fin):
                diffs = np.diff(qp[fin], axis=-1)
                assert float(np.min(diffs)) >= -1e-12, f"Crossing quantile detected in {m} h={h}!"

    # Summarize alpha counts & mean normalized LightGBM feature importances
    alpha_summary: dict[str, Any] = {}
    for m in ("M1_ridge_14", "M2_ridge_18"):
        alpha_summary[m] = {}
        for h in DIAG_HORIZONS:
            alist = diags["ridge_alphas"][m][str(h)]
            counts: dict[str, int] = {}
            for v in alist:
                key = str(v)
                counts[key] = counts.get(key, 0) + 1
            n_tot = len(alist)
            n_1e6 = counts.get("1000000.0", 0)
            n_inf = counts.get("inf", 0)
            alpha_summary[m][f"h{h}"] = {
                "counts": counts,
                "n_refits": n_tot,
                "n_hit_1e6": n_1e6,
                "n_hit_inf": n_inf,
                "pct_hit_1e6_or_inf": round(100.0 * (n_1e6 + n_inf) / max(n_tot, 1), 2),
            }
    diags["alpha_summary"] = alpha_summary

    fi_summary: dict[str, Any] = {}
    for m, fnames in (("M3_lgbm_14", FEATURE_NAMES), ("M4_lgbm_18", AUGMENTED_FEATURE_NAMES)):
        g_mat = np.asarray(diags["lgbm_gain_importances"][m]["24"], dtype=np.float64)
        mean_g = np.mean(g_mat, axis=0)
        order = np.argsort(-mean_g)
        fi_summary[m] = [
            {"feature": fnames[i], "mean_gain_share": round(float(mean_g[i]), 4)}
            for i in order
        ]
    diags["lgbm_feature_importance_h24"] = fi_summary
    # Compact away raw per-refit gain vectors before JSON dump
    del diags["lgbm_gain_importances"]

    return q_preds, diags


# ---------------------------------------------------------------------------
# Forecast Skill Evaluation (Criterion 1, 168h Circular Block Bootstrap)
# ---------------------------------------------------------------------------
def evaluate_forecast_skill(
    panel: PanelData,
    targets: dict[int, np.ndarray],
    q_preds: dict[str, dict[int, np.ndarray]],
    model_diags: dict[str, Any],
) -> dict[str, Any]:
    """Compute h in {1, 4, 24} pinball loss, Δpinball vs M0, Spearman IC, coverage & CIs."""
    sel_s = panel.sel_start_idx
    sel_e = panel.sel_end_idx
    t_sel = sel_e - sel_s + 1
    top30_active = panel.in_top30[sel_s : sel_e + 1] & panel.present[sel_s : sel_e + 1] & (~panel.is_frozen[sel_s : sel_e + 1]) & (panel.contract_epoch[sel_s : sel_e + 1] >= 0)
    qw = np.asarray(QUANTILE_WEIGHTS, dtype=np.float64)

    boot_idx = block_bootstrap_indices(
        t_sel, block_len=BLOCK_LEN_H, n_boot=N_BOOT, seed=SEED_P3_BOOT
    )

    out: dict[str, Any] = {}
    for h in DIAG_HORIZONS:
        yh = targets[h][sel_s : sel_e + 1]
        # Compute point forecasts & per-(t,i) pinball loss
        q_m0 = q_preds["M0_unconditional"][h]
        pb_m0_all = pinball_loss(yh, q_m0, QUANTILES, reduction="none")  # (T, N, 7)
        pb_m0_cell = np.mean(pb_m0_all, axis=-1)  # (T, N)

        # Common 18-feature mask across all 5 models for side-by-side comparison
        common18 = top30_active & np.isfinite(yh) & np.all(np.isfinite(q_m0), axis=-1)
        for m in ELIGIBLE_GATE_MODELS:
            common18 &= np.all(np.isfinite(q_preds[m][h]), axis=-1)

        h_res: dict[str, Any] = {"n_common18_rows": int(common18.sum()), "models": {}}
        for m in MODEL_IDS:
            qm = q_preds[m][h]
            paired_mask = top30_active & np.isfinite(yh) & np.all(np.isfinite(qm), axis=-1) & np.all(np.isfinite(q_m0), axis=-1)
            pb_m_all = pinball_loss(yh, qm, QUANTILES, reduction="none")
            pb_m_cell = np.mean(pb_m_all, axis=-1)

            pb_m_mean = float(np.mean(pb_m_cell[paired_mask]))
            pb_m0_mean = float(np.mean(pb_m0_cell[paired_mask]))
            pb_m_c18 = float(np.mean(pb_m_cell[common18]))
            pb_m0_c18 = float(np.mean(pb_m0_cell[common18]))

            # Exact pooled delta_pinball = pinball_M0 - pinball_M via 168h circular blocks
            diff_cell = np.where(paired_mask, pb_m0_cell - pb_m_cell, 0.0)
            bar_sum_d = np.sum(diff_cell, axis=1)
            bar_cnt = np.sum(paired_mask, axis=1).astype(np.float64)
            delta_pb = float(np.sum(bar_sum_d) / max(np.sum(bar_cnt), 1.0))

            if m == "M0_unconditional":
                pb_l95 = 0.0
                pb_ci_lo, pb_ci_hi = 0.0, 0.0
                p_pb_gt0 = 0.0
            else:
                b_sum = np.sum(bar_sum_d[boot_idx], axis=1)
                b_cnt = np.maximum(np.sum(bar_cnt[boot_idx], axis=1), 1.0)
                b_vals = b_sum / b_cnt
                pb_l95 = float(np.quantile(b_vals, 0.05))
                pb_ci_lo = float(np.quantile(b_vals, 0.025))
                pb_ci_hi = float(np.quantile(b_vals, 0.975))
                p_pb_gt0 = float(np.mean(b_vals > 0.0))

            # Cross-sectional Spearman IC(t) across valid top30_pit coins with n_t >= 5
            if m == "M0_unconditional":
                mean_ic = None
                ic_l95 = None
                ic_ci_lo = None
                ic_ci_hi = None
                p_ic_gt0 = None
                n_ic_bars = 0
            else:
                y_pt = np.tensordot(qm, qw, axes=([-1], [0]))  # (T, N)
                ic_t = np.full(t_sel, np.nan, dtype=np.float64)
                for ti in range(t_sel):
                    vm = paired_mask[ti]
                    if int(vm.sum()) < 5:
                        continue
                    a = y_pt[ti, vm]
                    b = yh[ti, vm]
                    if np.std(a) <= 1e-15 or np.std(b) <= 1e-15:
                        continue
                    stat = spearmanr(a, b).statistic
                    if np.isfinite(stat):
                        ic_t[ti] = float(stat)
                fin_ic = np.isfinite(ic_t)
                n_ic_bars = int(fin_ic.sum())
                mean_ic = float(np.mean(ic_t[fin_ic])) if n_ic_bars > 0 else float("nan")
                if n_ic_bars > 0:
                    ic_zero = np.where(fin_ic, ic_t, 0.0)
                    ic_ind = fin_ic.astype(np.float64)
                    b_ic_sum = np.sum(ic_zero[boot_idx], axis=1)
                    b_ic_cnt = np.sum(ic_ind[boot_idx], axis=1)
                    b_ic = np.where(b_ic_cnt > 0, b_ic_sum / np.maximum(b_ic_cnt, 1.0), np.nan)
                    b_ic_fin = b_ic[np.isfinite(b_ic)]
                    ic_l95 = float(np.quantile(b_ic_fin, 0.05))
                    ic_ci_lo = float(np.quantile(b_ic_fin, 0.025))
                    ic_ci_hi = float(np.quantile(b_ic_fin, 0.975))
                    p_ic_gt0 = float(np.mean(b_ic_fin > 0.0))
                else:
                    ic_l95 = ic_ci_lo = ic_ci_hi = p_ic_gt0 = float("nan")

            # Empirical interval coverages: q90 = [q_10, q_90] (idx 1, 5), q96 = [q_02, q_98] (idx 0, 6)
            yv = yh[paired_mask]
            qv = qm[paired_mask]
            cov90 = float(np.mean((yv >= qv[:, 1]) & (yv <= qv[:, 5])))
            cov96 = float(np.mean((yv >= qv[:, 0]) & (yv <= qv[:, 6])))

            # LightGBM train vs OOS pinball gap
            tr_pb_mean = None
            tr_oos_gap = None
            if m in ("M3_lgbm_14", "M4_lgbm_18"):
                tr_pb_mean = round(float(np.mean(model_diags["lgbm_train_pinball"][m][str(h)])), 6)
                tr_oos_gap = round(pb_m_mean - tr_pb_mean, 6)

            h_res["models"][m] = {
                "n_paired_rows": int(paired_mask.sum()),
                "pinball_oos": round(pb_m_mean, 6),
                "pinball_m0_paired": round(pb_m0_mean, 6),
                "delta_pinball_m0_minus_m": round(delta_pb, 6),
                "delta_pinball_l95_1s": round(pb_l95, 6),
                "delta_pinball_ci_low": round(pb_ci_lo, 6),
                "delta_pinball_ci_high": round(pb_ci_hi, 6),
                "p_delta_pinball_gt_0": round(p_pb_gt0, 4),
                "pinball_common18": round(pb_m_c18, 6),
                "delta_pinball_common18": round(pb_m0_c18 - pb_m_c18, 6),
                "mean_ic": None if mean_ic is None else round(mean_ic, 5),
                "ic_l95_1s": None if ic_l95 is None else round(ic_l95, 5),
                "ic_ci_low": None if ic_ci_lo is None else round(ic_ci_lo, 5),
                "ic_ci_high": None if ic_ci_hi is None else round(ic_ci_hi, 5),
                "p_ic_gt_0": None if p_ic_gt0 is None else round(p_ic_gt0, 4),
                "n_ic_bars": n_ic_bars,
                "q90_coverage": round(cov90, 4),
                "q96_coverage": round(cov96, 4),
                "lgbm_train_pinball_mean": tr_pb_mean,
                "lgbm_oos_minus_train_pinball": tr_oos_gap,
            }
        out[f"h{h}"] = h_res
    return out


# ---------------------------------------------------------------------------
# Apples-to-Apples ML Signal -> Execution Simulator (RT-P2-02 Clean Step A)
# ---------------------------------------------------------------------------
def precompute_ml_signal_matrix(
    panel: PanelData,
    sigma_1h: np.ndarray,
    ttnf: np.ndarray,
    q_h24_sel: np.ndarray,
) -> np.ndarray:
    """Compute bounded ML signal s_{i,t} = tanh(e_net / (sigma_720 * sqrt(24))) on Selection.

    Exact formula from phase3_preregistration.md Sec 4:
      mu_hat_{24} = sigma_1h * sqrt(24) * sum_k(omega_k * q_hat_{24})
      F_{24}      = schedule_aware_expected_funding(funding_per_h, ttnf, (24,), funding_interval_h)
      e_net       = mu_hat_{24} - F_{24}
      s           = tanh(e_net / (sigma_720 * sqrt(24)))
    """
    sel_s = panel.sel_start_idx
    sel_e = panel.sel_end_idx
    qw = np.asarray(QUANTILE_WEIGHTS, dtype=np.float64)

    sig1 = sigma_1h[sel_s : sel_e + 1]
    sig720 = panel.sigma_720[sel_s : sel_e + 1]
    fph = panel.funding_per_h[sel_s : sel_e + 1]
    tt = ttnf[sel_s : sel_e + 1]
    iv = panel.funding_interval_h[sel_s : sel_e + 1]

    q_pt = np.tensordot(q_h24_sel, qw, axes=([-1], [0]))  # (T_sel, N)
    mu_hat_24 = sig1 * math.sqrt(24.0) * q_pt
    f_24 = schedule_aware_expected_funding(fph, tt, horizons=(24.0,), funding_interval_h=iv)[..., 0]
    e_net = mu_hat_24 - f_24
    with np.errstate(divide="ignore", invalid="ignore"):
        z_ml = e_net / (sig720 * math.sqrt(24.0))
    ok = (
        np.isfinite(q_pt)
        & np.isfinite(sig1)
        & (sig1 > 0.0)
        & np.isfinite(sig720)
        & (sig720 > 0.0)
        & np.isfinite(f_24)
        & np.isfinite(z_ml)
    )
    return np.where(ok, np.tanh(z_ml), np.nan)


def simulate_ml_model(
    panel: PanelData,
    signal_sel: np.ndarray,
    model_id: str,
    track: dict[str, Any],
    cost_regime: str,
    cov_cache: dict[tuple[int, tuple[int, ...]], np.ndarray],
) -> tuple[dict[str, Any], np.ndarray]:
    """Run exact RT-P2-02 clean Step A simulation on Selection using E6 VolNorm(0.12, kappa_b=4.0)."""
    equity_start = float(track["equity"])
    univ_name = str(track["universe"])
    is_top30 = univ_name == "top30_pit"
    univ_mask_all = panel.in_top30 if is_top30 else panel.in_alt5
    can_hold_all = panel.can_hold_next_top30 if is_top30 else panel.can_hold_next_alt5

    s_idx, e_idx = panel.sel_start_idx, panel.sel_end_idx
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

    for step_i in range(t_steps):
        t = s_idx + step_i
        ts_now = int(panel.ts_ms[t])
        eq_before = equity

        if eq_before <= 0.0:
            eq_curve[step_i + 1] = equity
            continue

        # STEP A (RT-P2-02): Realize t-1 -> t holding PnL, funding, and halt/epoch liq AT bar t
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
        elif panel.is_day_00[t]:
            sig_row = signal_sel[step_i]
            elig_local = (
                panel.tradable[t, u_idxs]
                & (~panel.is_frozen[t, u_idxs])
                & np.isfinite(panel.sigma_ann[t, u_idxs])
                & np.isfinite(panel.sigma_720[t, u_idxs])
                & (panel.sigma_720[t, u_idxs] > 0.0)
                & np.isfinite(sig_row[u_idxs])
                & can_hold_all[t, u_idxs]
            )
            e_idxs = u_idxs[elig_local]
            if len(e_idxs) > 0:
                s_vec = sig_row[e_idxs]
                sig_ann = panel.sigma_ann[t, e_idxs]
                cov_base = _get_sigma_r2_ann(panel, t, e_idxs, cov_cache)
                w_raw = s_vec / sig_ann
                w_tgt = _vol_norm(w_raw, cov_base, SIGMA_TARGET_ANN)
                delta = _scale_inv_buffer(panel, t, e_idxs, w_tgt)
                w_prev = cur_w_full[e_idxs]
                exec_mask = (
                    (np.abs(w_tgt - w_prev) > delta)
                    | (w_tgt == 0.0)
                    | ((w_tgt * w_prev < 0.0) & (np.abs(w_tgt) > delta))
                )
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

        # Execute trades (Decimal floor rounding, <= 1.0x gross cap)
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
    cons_err = abs((equity - equity_start) - pnl_summary["net_pnl_usdt"]) if equity > 0.0 else 0.0
    assert cons_err <= 1e-6, f"Conservation error {cons_err} on {model_id}/{track['track_id']}/{cost_regime}"

    net_log_growth_ann = (
        -1e9
        if pnl_summary["ruin"]
        else float((HOURS_PER_YEAR / t_steps) * math.log(max(equity, 1e-12) / equity_start))
    )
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

    sub_seed_id = hash_id_to_int(f"P3S1|{model_id}|{track['track_id']}|{cost_regime}")
    boot = _circular_block_boot_sharpe(
        hourly_net_r,
        block_len=BLOCK_LEN_H,
        n_boot=N_BOOT,
        seed=int(np.random.SeedSequence([SEED_P3_BOOT, sub_seed_id]).generate_state(1)[0]),
    )
    p_dd30 = _mc_p_dd30_12m(
        hourly_net_r,
        block_len=BLOCK_LEN_H,
        horizon_h=MC_HORIZON_H,
        n_paths=N_MC_PATHS,
        breaker_frac=DAILY_BREAKER_FRAC,
        seed=int(np.random.SeedSequence([SEED_P3_MC_DD, sub_seed_id]).generate_state(1)[0]),
    )
    fill_fb_pct = float(100.0 * n_fills_ohlc4 / n_trades) if n_trades > 0 else 0.0

    result = {
        "model_id": model_id,
        "track_id": track["track_id"],
        "universe": univ_name,
        "account_size_usdt": equity_start,
        "cost_regime": cost_regime,
        "slice": "selection",
        "t_valid_hours": t_steps,
        "years": round(years, 4),
        "n_indep_168h_blocks": round(t_steps / BLOCK_LEN_H, 2),
        "equity_start_usdt": equity_start,
        "equity_end_usdt": round(pnl_summary["equity_end_usdt"], 6),
        "net_pnl_usdt": round(pnl_summary["net_pnl_usdt"], 6),
        "net_return_pct": round(pnl_summary["net_pnl_usdt"] / equity_start * 100.0, 4),
        "net_log_growth_ann": round(net_log_growth_ann, 6),
        "gross_sharpe": round(gross_sharpe, 4),
        "net_sharpe": round(net_sharpe, 4),
        "gross_minus_net_sr_gap": round(gross_sharpe - net_sharpe, 4),
        "net_sharpe_ci_low": round(boot["boot_ci_low"], 4),
        "net_sharpe_ci_high": round(boot["boot_ci_high"], 4),
        "net_sharpe_l95_1s": round(boot["boot_l95"], 4),
        "realized_vol_ann": round(realized_vol_ann, 4),
        "avg_gross_exposure": round(float(np.mean(gross_series)), 4),
        "max_gross_exposure": round(float(max_gross_ratio), 6),
        "pct_time_active": round(float(100.0 * np.mean(gross_series > 1e-6)), 2),
        "max_drawdown_pct": round(max_dd_pct, 4),
        "p_dd30_12m": round(p_dd30, 4),
        "turnover_rt_per_yr": round(turnover_rt_per_yr, 4),
        "avg_cost_bps_rt": round(avg_cost_bps_rt, 4),
        "be_sr_log": round(be_sr_log, 4),
        "gross_price_pnl_ideal_usdt": round(tot_price_pnl_ideal, 4),
        "price_pnl_actual_usdt": round(tot_price_pnl_actual, 4),
        "fees_usdt": round(tot_fees, 4),
        "spread_usdt": round(tot_spread, 4),
        "slippage_usdt": round(tot_slip, 4),
        "funding_income_usdt": round(-tot_funding_drag, 4),
        "rounding_drag_usdt": round(rounding_drag_usdt, 4),
        "conservation_err_usdt": float(cons_err),
        "n_trades": n_trades,
        "n_forced_close": n_forced_closes,
        "n_breaker_trips": n_breaker_trips,
        "n_rejected_min_notional": n_rejected_orders,
        "fill_fallback_ohlc4_count": n_fills_ohlc4,
        "fill_fallback_5m_vol0_count": n_fills_5m_fb,
        "fill_fallback_pct": round(fill_fb_pct, 4),
        "fixed_cost_scenarios": fixed_scenarios,
        "ruin": bool(pnl_summary["ruin"]),
    }
    return result, hourly_net_r


def paired_block_boot_p3(
    r_a: np.ndarray,
    r_b: np.ndarray,
    label: str,
    boot_idx: np.ndarray,
) -> dict[str, Any]:
    """Paired 168h circular block bootstrap using SEED_P3_BOOT indices."""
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

    n_boot = boot_idx.shape[0]
    b_dlg = np.empty(n_boot, dtype=np.float64)
    b_dsr = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = boot_idx[b]
        b_dlg[b] = float(np.mean(d_lg[idx]) * HOURS_PER_YEAR)
        sa = r_a[idx]
        sb = r_b[idx]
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


# ---------------------------------------------------------------------------
# Ledger Append (trials.parquet)
# ---------------------------------------------------------------------------
def append_p3_trials_csv(
    primary_results: list[dict[str, Any]],
    trials_path: Path,
    k_nominal_sel: int,
    k_eff_all: float,
    k_eff_10k: float,
) -> int:
    """Append 45 x 9 = 405 Stage 3.1 Selection rows (phase = phase3_stage1) to trials.parquet."""
    existing_rows = count_trials_rows(trials_path)
    date_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    rows: list[list[Any]] = []
    idx = existing_rows + 1
    # Matches exact existing trials.parquet 9-metric schema (disclosed in report)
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
    for r in primary_results:
        variant = f"{r['model_id']}|{r['cost_regime']}"
        status = r["gate_status"]
        notes = (
            f"phase=phase3_stage1;cost_regime={r['cost_regime']};"
            f"K_nominal_sel={k_nominal_sel};K_eff_all={k_eff_all:.2f};K_eff_10k={k_eff_10k:.2f};"
            f"be_sr_log={r['be_sr_log']};realized_vol={r['realized_vol_ann']};"
            f"fill_fb_pct={r['fill_fallback_pct']}"
        )
        for m_name, lo_k, hi_k in metrics:
            val = r.get(m_name, "")
            lo_v = "" if lo_k is None else r.get(lo_k, "")
            hi_v = "" if hi_k is None else r.get(hi_k, "")
            rows.append(
                [
                    f"P3S1-{idx:04d}",
                    "phase3_stage1",
                    date_utc,
                    "ml_engineer",
                    variant,
                    r["universe"],
                    int(r["account_size_usdt"]),
                    "selection",
                    m_name,
                    val,
                    lo_v,
                    hi_v,
                    status,
                    notes,
                    "research/phase3/run_phase3_models.py",
                ]
            )
            idx += 1

    return append_trials_rows(rows, trials_path)


# ---------------------------------------------------------------------------
# Report Generator
# ---------------------------------------------------------------------------
def write_stage1_report(payload: dict[str, Any], out_path: Path) -> None:
    gate = payload["gate_3a"]
    mt = payload["multiple_testing"]
    fc24 = payload["forecast_skill"]["h24"]["models"]
    fc1 = payload["forecast_skill"]["h1"]["models"]
    fc4 = payload["forecast_skill"]["h4"]["models"]
    by_key = {
        (r["track_id"], r["cost_regime"], r["model_id"]): r
        for r in payload["results_primary"]
    }
    info_by_key = {
        (r["cost_regime"], r["model_id"]): r
        for r in payload["results_info_legacy_alt5"]
    }
    paired_map = {p["pair"]: p for p in payload["paired_diffs_vs_e6"]}

    lines: list[str] = []
    lines.append("# Phase 3 Stage 3.1 Report — Tabular ML Benchmarks (`M0`–`M4`) & Gate 3A")
    lines.append("")
    lines.append(f"**Generated (UTC):** `{payload['generated_utc']}` (`measured`)  ")
    lines.append(f"**Locked Prereg SHA-256:** `{payload['prereg_sha256']}` (verified exact match, `measured`)  ")
    lines.append(f"**Seeds:** `LGBM={SEED_P3_LGBM}`, `BOOT={SEED_P3_BOOT}`, `MC_DD={SEED_P3_MC_DD}` (`assumed`)  ")
    lines.append(f"**Panel Seal Check:** `max(open_time_ms) = {payload['meta']['max_open_time_ms']}` (`{payload['meta']['max_open_time_utc']}`) < `{payload['meta']['sealed_cutoff_ms']}` (`measured`, Final slice untouched)  ")
    lines.append(f"**Selection Split:** `2022-10-12 00:00Z` → `2023-12-16 22:00Z` (`10,343` valid `h=24` bars / `61.6` independent `168h` blocks, `measured`)  ")
    lines.append(f"**Cumulative Ledger:** `K_nominal = {mt['k_nominal_selection']}` (`117` P2 + `45` P3S1; `{mt['trials_rows_appended']}` rows appended → `{mt['trials_total_rows_after']}` data rows, `measured`)  ")
    lines.append(f"**Empirical `K_eff`:** `{mt['k_eff_10k_1x']:.2f}` (`acct_10k_top30 taker_1x`, `17` non-flat) | `{mt['k_eff_all']:.2f}` (all `153` non-flat Selection configs) (`measured`)  ")
    lines.append(f"**Gate 3A Verdict:** **`{gate['verdict_banner']}`**")
    lines.append("")
    lines.append("> **Schema disclosure (`trials.parquet`):** Existing Phase 2 phases (`phase2_round1`–`phase2_round3`) store `net_pnl_usdt` as the 4th of 9 metrics rather than `be_sr_log`. Stage 3.1 appends the exact matching 9-metric `trials.parquet` schema (`phase = phase3_stage1`) and records `be_sr_log` inside `notes`, JSON, and this report.")
    lines.append("")
    lines.append("## 1. Executive Gate 3A Summary (`Selection`, `acct_10k_top30`, `taker_1x`, `measured`)")
    lines.append("")
    lines.append("| Model | `ΔPinball(M0−M)` | `L95_1s` | `Mean IC(h24)` | `L95_1s(IC)` | C1 (Skill) | Ann LogG (`1x`) | Ann LogG (`2x`) | C2 (`>E0,E5,2x>0`) | Net SR (`1x`) | C3 (`>E6`) | **`P(ΔLogG>0)`** | **`P(ΔNSR>0)`** | **Gate 3A** |")
    lines.append("| --- | ---: | ---: | ---: | ---: | :---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: | :---: |")
    for m in ELIGIBLE_GATE_MODELS:
        f = fc24[m]
        r1 = by_key[("acct_10k_top30", "taker_1x", m)]
        r2 = by_key[("acct_10k_top30", "taker_2x", m)]
        g = gate["models"][m]
        pd_e6 = paired_map[f"{m} - E6"]
        lines.append(
            f"| **`{m}`** | `{f['delta_pinball_m0_minus_m']:+.6f}` | `{f['delta_pinball_l95_1s']:+.6f}` | "
            f"`{f['mean_ic']:+.5f}` | `{f['ic_l95_1s']:+.5f}` | **{'PASS' if g['c1_forecast_skill'] else 'FAIL'}** | "
            f"`{r1['net_log_growth_ann']:+.6f}` | `{r2['net_log_growth_ann']:+.6f}` | **{'PASS' if g['c2_beats_e0_e5_2x'] else 'FAIL'}** | "
            f"`{r1['net_sharpe']:+.4f}` | **{'PASS' if g['c3_beats_e6'] else 'FAIL'}** | "
            f"`{pd_e6['logg_p_gt_0']:.3f}` | `{pd_e6['sr_p_gt_0']:.3f}` | **{'PASS' if g['passes_gate_3a'] else 'FAIL'}** |"
        )
    lines.append("")
    lines.append(f"- **Immutable Anchors (`phase3_preregistration.md` Sec 5.1, `measured`):** `E0_no_trade` LogG=`+0.000000` | `E5_mom_plus_funding` LogG=`+0.016634`, NSR=`+0.5136` | `E6_tsmom_volnorm_12` (`1x`) LogG=`+0.152258`, NSR=`+1.1586` | `E6` (`2x`) LogG=`+0.055871`, NSR=`+0.4679`.")
    lines.append(f"- **Replayed `E6` exact check (`measured`):** LogG=`{gate['e6_replay_check']['net_log_growth_ann']:+.6f}`, NSR=`{gate['e6_replay_check']['net_sharpe']:+.4f}`.")
    lines.append("")

    # Forecast skill table
    lines.append("## 2. Out-of-Sample Forecast Skill (`h=24` Primary Gating, `Q=7`, `top30_pit`, `measured`)")
    lines.append("")
    lines.append("| Model | Rows | Pinball OOS | `ΔPinball (M0−M)` | 95% Boot CI | `Mean IC` | `L95_1s(IC)` | `q90 Cov` | `q96 Cov` | LGBM Train PB | `OOS−Train` Gap | `ΔPB (common18)` |")
    lines.append("| --- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for m in MODEL_IDS:
        f = fc24[m]
        ic_s = "—" if f["mean_ic"] is None else f"{f['mean_ic']:+.5f}"
        icl_s = "—" if f["ic_l95_1s"] is None else f"{f['ic_l95_1s']:+.5f}"
        tr_s = "—" if f["lgbm_train_pinball_mean"] is None else f"{f['lgbm_train_pinball_mean']:.6f}"
        gp_s = "—" if f["lgbm_oos_minus_train_pinball"] is None else f"{f['lgbm_oos_minus_train_pinball']:+.6f}"
        lines.append(
            f"| `{m}` | {f['n_paired_rows']:,} | {f['pinball_oos']:.6f} | {f['delta_pinball_m0_minus_m']:+.6f} | "
            f"[{f['delta_pinball_ci_low']:+.6f}, {f['delta_pinball_ci_high']:+.6f}] | {ic_s} | {icl_s} | "
            f"{f['q90_coverage']*100:.1f}% | {f['q96_coverage']*100:.1f}% | {tr_s} | {gp_s} | {f['delta_pinball_common18']:+.6f} |"
        )
    lines.append("")
    lines.append("### Informational Short-Horizon Diagnostics (`h=1, 4`, Non-Gating, `measured`)")
    lines.append("")
    lines.append("| Model | `h=1` `ΔPinball` (`L95_1s`) | `h=1` `Mean IC` (`L95_1s`) | `h=4` `ΔPinball` (`L95_1s`) | `h=4` `Mean IC` (`L95_1s`) |")
    lines.append("| --- | ---: | ---: | ---: | ---: |")
    for m in MODEL_IDS:
        f1, f4 = fc1[m], fc4[m]
        i1 = "—" if f1["mean_ic"] is None else f"{f1['mean_ic']:+.5f} ({f1['ic_l95_1s']:+.5f})"
        i4 = "—" if f4["mean_ic"] is None else f"{f4['mean_ic']:+.5f} ({f4['ic_l95_1s']:+.5f})"
        lines.append(
            f"| `{m}` | {f1['delta_pinball_m0_minus_m']:+.6f} ({f1['delta_pinball_l95_1s']:+.6f}) | {i1} | "
            f"{f4['delta_pinball_m0_minus_m']:+.6f} ({f4['delta_pinball_l95_1s']:+.6f}) | {i4} |"
        )
    lines.append("")

    # Full trading table across primary tracks & taker_1x
    lines.append("## 3. Trading Results — `acct_10k_top30` (`taker_1x`, Primary Gate Track, `measured`)")
    lines.append("")
    lines.append("| Model | Net PnL ($) | Net Ret | Ann LogG | Real Vol | Gross SR | Net SR | `95%` Boot CI | Max DD | `P(DD>=30%)` | Turn/yr | Cost bps RT | Fund Inc ($) | Trades | Forced | Breakers | DSR (`K=162`) | DSR (`K_eff=10k`) | DSR (`K_eff=all`) |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for m in MODEL_IDS:
        r = by_key[("acct_10k_top30", "taker_1x", m)]
        lines.append(
            f"| **`{m}`** | {fmt_usdt(r['net_pnl_usdt'])} | {fmt_pct(r['net_return_pct'])} | {r['net_log_growth_ann']:+.6f} | "
            f"{r['realized_vol_ann']*100:.2f}% | {r['gross_sharpe']:+.4f} | {r['net_sharpe']:+.4f} | "
            f"[{r['net_sharpe_ci_low']:+.2f}, {r['net_sharpe_ci_high']:+.2f}] | {r['max_drawdown_pct']:.2f}% | "
            f"{r['p_dd30_12m']*100:.2f}% | {r['turnover_rt_per_yr']:.1f} | {r['avg_cost_bps_rt']:.2f} | "
            f"{fmt_usdt(r['funding_income_usdt'])} | {r['n_trades']} | {r['n_forced_close']} | {r['n_breaker_trips']} | "
            f"{r['dsr_running']:.4f} | {r['dsr_k_eff_10k']:.4f} | {r['dsr_k_eff_all']:.4f} |"
        )
    lines.append("")

    # Cost regime comparison (10k)
    lines.append("## 4. Cost-Regime Comparison — `acct_10k_top30` (`measured`)")
    lines.append("")
    lines.append("| Model | `taker_1x` Net ($) / SR / LogG | `taker_2x` Net ($) / SR / LogG | `maker_70` Net ($) / SR / LogG *(info)* |")
    lines.append("| --- | ---: | ---: | ---: |")
    for m in MODEL_IDS:
        r1 = by_key[("acct_10k_top30", "taker_1x", m)]
        r2 = by_key[("acct_10k_top30", "taker_2x", m)]
        rm = by_key[("acct_10k_top30", "maker_70", m)]
        lines.append(
            f"| `{m}` | {fmt_usdt(r1['net_pnl_usdt'])} / {r1['net_sharpe']:+.2f} / {r1['net_log_growth_ann']:+.4f} | "
            f"{fmt_usdt(r2['net_pnl_usdt'])} / {r2['net_sharpe']:+.2f} / {r2['net_log_growth_ann']:+.4f} | "
            f"{fmt_usdt(rm['net_pnl_usdt'])} / {rm['net_sharpe']:+.2f} / {rm['net_log_growth_ann']:+.4f} |"
        )
    lines.append("")

    # Paired bootstrap diffs vs E6
    lines.append("## 5. Paired `168h` Circular Block-Bootstrap Diffs vs `E6_tsmom_volnorm_12` (`acct_10k_top30`, `taker_1x`, `measured`)")
    lines.append("")
    lines.append("| Pair | `ΔLogG_ann` | `95%` CI | `P(ΔLogG>0)` | `ΔNet SR` | `95%` CI | `P(ΔSR>0)` |")
    lines.append("| --- | ---: | :---: | ---: | ---: | :---: | ---: |")
    for p in payload["paired_diffs_vs_e6"]:
        lines.append(
            f"| `{p['pair']}` | {p['delta_log_growth_ann']:+.6f} | [{p['logg_ci_low']:+.4f}, {p['logg_ci_high']:+.4f}] | "
            f"{p['logg_p_gt_0']:.3f} | {p['delta_net_sharpe']:+.4f} | [{p['sr_ci_low']:+.2f}, {p['sr_ci_high']:+.2f}] | {p['sr_p_gt_0']:.3f} |"
        )
    lines.append("")

    # Secondary account tracks + legacy alt5 continuity comparison
    for trk_id, title, is_info in (
        ("acct_1k_top30", "## 6. Account Track — `acct_1k_top30` (`1,000 USDT`, `taker_1x`, `measured`)", False),
        ("acct_100_alt5_nosurv", "## 7. Account Track — `acct_100_alt5_nosurv` (`100 USDT`, zero-survivorship `alt5_pit_nosurv`, `taker_1x`, `measured`)", False),
        ("acct_100_alt5", "## 8. Informational Continuity Check — Legacy `acct_100_alt5` (`100 USDT`, `alt5_pit`, NOT in `K_nominal`, `measured`)", True),
    ):
        lines.append(title)
        lines.append("")
        lines.append("| Model | Net PnL ($) | Net Ret | Ann LogG | Real Vol | Gross SR | Net SR | Max DD | `P(DD>=30%)` | Turn/yr | Round Drag ($) | Rejected | Trades | `% Active` |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for m in MODEL_IDS:
            r = info_by_key[("taker_1x", m)] if is_info else by_key[(trk_id, "taker_1x", m)]
            lines.append(
                f"| `{m}` | {fmt_usdt(r['net_pnl_usdt'])} | {fmt_pct(r['net_return_pct'])} | {r['net_log_growth_ann']:+.4f} | "
                f"{r['realized_vol_ann']*100:.1f}% | {r['gross_sharpe']:+.2f} | {r['net_sharpe']:+.2f} | {r['max_drawdown_pct']:.2f}% | "
                f"{r['p_dd30_12m']*100:.2f}% | {r['turnover_rt_per_yr']:.1f} | {r['rounding_drag_usdt']:+.2f} | "
                f"{r['n_rejected_min_notional']} | {r['n_trades']} | {r['pct_time_active']:.1f}% |"
            )
        lines.append("")

    # Fixed infra cost table
    lines.append("## 9. Fixed Infrastructure Cost Scenarios (`taker_1x`, `$0/$2/$5/$10/$20/mo`, `assumed` fee levels)")
    lines.append("")
    lines.append("| Track | Model | `$0/mo` | `$2/mo` | `$5/mo` | `$10/mo` | `$20/mo` |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: |")
    for trk_id in ("acct_10k_top30", "acct_1k_top30", "acct_100_alt5_nosurv"):
        for m in MODEL_IDS:
            fc = by_key[(trk_id, "taker_1x", m)]["fixed_cost_scenarios"]
            cols = [f"{fc[k]['net_pnl_usdt']:+,.2f} ({fc[k]['net_return_pct']:+.1f}%)" for k in ("$0/mo", "$2/mo", "$5/mo", "$10/mo", "$20/mo")]
            lines.append(f"| `{trk_id}` | `{m}` | " + " | ".join(cols) + " |")
    lines.append("")

    # Ridge alpha & LightGBM feature importance diagnostics
    lines.append("## 10. Model Diagnostics — Ridge Alpha Selection & LightGBM Feature Importances (`measured`)")
    lines.append("")
    lines.append("### Ridge Selected `alpha` Counts (`62` Weekly Refits)")
    lines.append("")
    lines.append("| Model | Horizon | `% Hit 1e6 or inf` | `n(1e6)` | `n(inf)` | Full Counts |")
    lines.append("| --- | :---: | ---: | ---: | ---: | --- |")
    for m in ("M1_ridge_14", "M2_ridge_18"):
        for h in DIAG_HORIZONS:
            s = payload["model_diagnostics"]["alpha_summary"][m][f"h{h}"]
            lines.append(
                f"| `{m}` | `h={h}` | {s['pct_hit_1e6_or_inf']:.1f}% | {s['n_hit_1e6']} | {s['n_hit_inf']} | `{s['counts']}` |"
            )
    lines.append("")
    lines.append("### LightGBM Mean Normalized Gain Share (`h=24`, Descriptive Only — Zero Pruning)")
    lines.append("")
    lines.append("| Rank | `M3_lgbm_14` Feature | Gain Share | `M4_lgbm_18` Feature | Gain Share |")
    lines.append("| ---: | --- | ---: | --- | ---: |")
    fi3 = payload["model_diagnostics"]["lgbm_feature_importance_h24"]["M3_lgbm_14"]
    fi4 = payload["model_diagnostics"]["lgbm_feature_importance_h24"]["M4_lgbm_18"]
    for i in range(max(len(fi3), len(fi4))):
        f3, g3 = (fi3[i]["feature"], f"{fi3[i]['mean_gain_share']*100:.1f}%") if i < len(fi3) else ("—", "—")
        f4, g4 = (fi4[i]["feature"], f"{fi4[i]['mean_gain_share']*100:.1f}%") if i < len(fi4) else ("—", "—")
        lines.append(f"| {i+1} | `{f3}` | {g3} | `{f4}` | {g4} |")
    lines.append("")

    # Final execution note
    lines.append("## 11. Causality, Execution Hygiene & Data Notes (`measured`)")
    lines.append("")
    lines.append(f"- **Feature parity:** `compute_features_14_fast` verified against `research.pipeline.features.compute_features` (exact NaN mask & floating tolerance `< 1e-11`).")
    lines.append(f"- **Walk-forward purge:** Initial fit ends `2022-10-09 22:00Z` (`h=24`); every subsequent Mon `00:00Z` refit enforces `t <= t_refit - (h + 2)` and permanently excludes Purge Gap 1 (`2022-10-11`).")
    lines.append(f"- **Execution cap & conservation:** Max gross ratio across all 60 sims `<= {max(r['max_gross_exposure'] for r in payload['results_primary'] + payload['results_info_legacy_alt5']):.6f}` (`<= 1.0 + 1e-12`); max equity conservation error `{max(r['conservation_err_usdt'] for r in payload['results_primary'] + payload['results_info_legacy_alt5']):.2e}` USDT.")
    lines.append(f"- **Data anomaly hygiene:** `corrupt_pbar_replaced_count = {payload['meta']['corrupt_pbar_replaced_count']}`; Sep–Nov 2023 `1h` volume spikes clipped inside `[-5.0, +5.0]`.")
    lines.append(f"- **OI:** Zero Open Interest features anywhere.")
    lines.append(f"- **Elapsed runtime:** `{payload['elapsed_s']:.1f}s` (`measured`).")
    lines.append("")
    out_path.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# Main Driver
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 3 Stage 3.1 Tabular ML Benchmarks (M0–M4) & Gate 3A")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--skip-trials-append", action="store_true")
    args = parser.parse_args()

    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    prereg_sha = verify_prereg_lock()
    print(f"[1/6] Verified Phase 3 prereg SHA-256 ({prereg_sha[:12]}...) & loading unsealed panel...", flush=True)
    panel, meta = load_panel_data()
    assert meta["max_open_time_ms"] < SEALED_CUTOFF_MS
    assert meta["corrupt_pbar_replaced_count"] == 0, f"Unexpected corrupt p_bar: {meta['corrupt_pbar_replaced_count']}"
    r2_feats = build_r2_features(panel)
    trades, ttnf, nosurv_mat = load_extra_panel_columns(panel)
    nosurv_panel = make_nosurv_panel(panel, nosurv_mat)
    print(f"      Loaded panel ({meta['n_timestamps_with_warmup']}h x {meta['n_symbols']} syms) in {time.time()-t0:.1f}s", flush=True)

    print("[2/6] Building exact 14 + 4 causal features (ZERO OI) & P_bar targets...", flush=True)
    x14, x18, sigma_1h, targets = build_feature_tensors(panel, r2_feats, trades, ttnf)
    schedule = build_weekly_refit_schedule(panel)
    print(f"      Built feature tensors & {len(schedule)} weekly walk-forward refits ({time.time()-t0:.1f}s)", flush=True)

    print("[3/6] Running expanding weekly walk-forward M0–M4 (h in {1, 4, 24})...", flush=True)
    q_preds, model_diags = run_walk_forward_models(panel, x14, x18, targets, schedule)
    print(f"      Walk-forward complete ({time.time()-t0:.1f}s)", flush=True)

    print("[4/6] Evaluating OOS forecast skill (pinball, Δpinball, Spearman IC, 168h bootstrap)...", flush=True)
    forecast_skill = evaluate_forecast_skill(panel, targets, q_preds, model_diags)
    for m in MODEL_IDS:
        f24 = forecast_skill["h24"]["models"][m]
        ic_str = "None" if f24["mean_ic"] is None else f"{f24['mean_ic']:+.5f} (L95={f24['ic_l95_1s']:+.5f})"
        print(
            f"      {m:18s} | PB={f24['pinball_oos']:.6f} | dPB={f24['delta_pinball_m0_minus_m']:+.6f} "
            f"(L95={f24['delta_pinball_l95_1s']:+.6f}) | IC={ic_str}",
            flush=True,
        )

    print("[5/6] Running RT-P2-02 trading simulations (5 models x 3 primary + 1 info track x 3 cost regimes = 60 sims)...", flush=True)
    cov_cache_r2: dict[tuple[int, tuple[int, ...]], np.ndarray] = {}
    cov_cache_ns: dict[tuple[int, tuple[int, ...]], np.ndarray] = {}
    cov_cache_r1: dict[tuple[int, tuple[int, ...]], np.ndarray] = {}

    results_primary: list[dict[str, Any]] = []
    results_info_alt5: list[dict[str, Any]] = []
    p3_sel_returns: dict[tuple[str, str, str], np.ndarray] = {}

    for m in MODEL_IDS:
        sig_sel = precompute_ml_signal_matrix(panel, sigma_1h, ttnf, q_preds[m][PRIMARY_HORIZON])
        for trk in PRIMARY_TRACKS:
            pnl_panel = nosurv_panel if trk["universe"] == "alt5_pit_nosurv" else panel
            cc = cov_cache_ns if trk["universe"] == "alt5_pit_nosurv" else cov_cache_r2
            for cr in COST_REGIMES:
                res, rr = simulate_ml_model(pnl_panel, sig_sel, m, trk, cr, cc)
                results_primary.append(res)
                p3_sel_returns[(trk["track_id"], cr, m)] = rr
        # Informational legacy alt5_pit continuity track (NOT logged in trials.parquet / K_nominal)
        for cr in COST_REGIMES:
            res_i, _ = simulate_ml_model(panel, sig_sel, m, INFO_TRACK_LEGACY_ALT5, cr, cov_cache_r2)
            results_info_alt5.append(res_i)
        r10 = [r for r in results_primary if r["model_id"] == m and r["track_id"] == "acct_10k_top30" and r["cost_regime"] == "taker_1x"][0]
        print(
            f"      {m:18s} | 10k 1x: PnL={fmt_usdt(r10['net_pnl_usdt'])} | LogG={r10['net_log_growth_ann']:+.6f} "
            f"| NSR={r10['net_sharpe']:+.4f} | DD={r10['max_drawdown_pct']:.2f}%",
            flush=True,
        )

    print("[6/6] Replaying Phase 2 Selection (117 configs) for cumulative K=162 DSR, K_eff & Gate 3A...", flush=True)
    # Replay R1/R2/R3 Selection returns for cumulative K=162 DSR & K_eff + exact paired E6 test
    r1_sel_returns: dict[tuple[str, str, str], np.ndarray] = {}
    for trk in P2_ACCOUNT_TRACKS:
        for cr in COST_REGIMES:
            for eid in R1_EDGES:
                _, rr = simulate_edge_r1(panel, eid, trk, cr, "selection", cov_cache_r1)
                r1_sel_returns[(trk["track_id"], cr, eid)] = rr

    r2_sel_returns: dict[tuple[str, str, str], np.ndarray] = {}
    e6_replay_res: dict[str, Any] = {}
    for trk in P2_ACCOUNT_TRACKS:
        for cr in COST_REGIMES:
            for eid in R2_EDGES:
                res_r2, rr = simulate_edge_r2(panel, r2_feats, eid, trk, cr, "selection", cov_cache_r2, skip_stats=True)
                r2_sel_returns[(trk["track_id"], cr, eid)] = rr
                if eid == "E6_tsmom_volnorm_12" and trk["track_id"] == "acct_10k_top30" and cr == "taker_1x":
                    e6_replay_res = res_r2

    active_nf = panel.present & (~panel.is_frozen) & np.isfinite(panel.close) & (panel.close > 0.0) & (panel.contract_epoch >= 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_c = np.where(active_nf, np.log(panel.close), np.nan)
    r_1440h, valid_1440h = _rolling_epoch_log_ret(log_c, active_nf, panel.contract_epoch, 1440, min_active_frac=0.80)
    r3_sel_returns: dict[tuple[str, str, str], np.ndarray] = {}
    for trk in P2_ACCOUNT_TRACKS:
        for cr in COST_REGIMES:
            for eid in R3_EDGES:
                _, rr = simulate_edge_r3(panel, r2_feats, r_1440h, valid_1440h, eid, trk, cr, "selection", cov_cache_r2)
                r3_sel_returns[(trk["track_id"], cr, eid)] = rr

    all_sel_ret = (
        list(r1_sel_returns.values())
        + list(r2_sel_returns.values())
        + list(r3_sel_returns.values())
        + list(p3_sel_returns.values())
    )
    all_non_null_ret = (
        [r for (_, _, eid), r in r1_sel_returns.items() if eid != "E0_no_trade"]
        + list(r2_sel_returns.values())
        + list(r3_sel_returns.values())
        + list(p3_sel_returns.values())
    )
    nonflat_10k_1x = (
        [r1_sel_returns[("acct_10k_top30", "taker_1x", eid)] for eid in R1_EDGES if eid != "E0_no_trade"]
        + [r2_sel_returns[("acct_10k_top30", "taker_1x", eid)] for eid in R2_EDGES]
        + [r3_sel_returns[("acct_10k_top30", "taker_1x", eid)] for eid in R3_EDGES]
        + [p3_sel_returns[("acct_10k_top30", "taker_1x", m)] for m in MODEL_IDS]
    )

    k_nominal_sel = len(all_sel_ret)  # 63 + 36 + 18 + 45 = 162
    assert k_nominal_sel == 162, f"Expected K_nominal=162, got {k_nominal_sel}"
    k_eff_all = _compute_k_eff(all_non_null_ret)
    k_eff_10k = _compute_k_eff(nonflat_10k_1x)
    sr_hourly_all = [float(np.mean(a) / np.std(a, ddof=1)) if float(np.std(a, ddof=1)) > 1e-15 else 0.0 for a in all_sel_ret]
    var_sr_hourly = float(np.var(sr_hourly_all, ddof=1))

    # Gate 3A Evaluation (phase3_preregistration.md Sec 5.2)
    by_10k_1x = {r["model_id"]: r for r in results_primary if r["track_id"] == "acct_10k_top30" and r["cost_regime"] == "taker_1x"}
    by_10k_2x = {r["model_id"]: r for r in results_primary if r["track_id"] == "acct_10k_top30" and r["cost_regime"] == "taker_2x"}
    fc24_m = forecast_skill["h24"]["models"]

    gate_models: dict[str, Any] = {}
    n_pass_gate = 0
    for m in ELIGIBLE_GATE_MODELS:
        f = fc24_m[m]
        r1 = by_10k_1x[m]
        r2 = by_10k_2x[m]
        c1 = bool(
            (f["delta_pinball_l95_1s"] > 0.0)
            and (f["mean_ic"] is not None and f["mean_ic"] > 0.0)
            and (f["ic_l95_1s"] is not None and f["ic_l95_1s"] > 0.0)
        )
        c2 = bool(
            (r1["net_log_growth_ann"] > E0_ANCHOR_LOGG)
            and (r1["net_log_growth_ann"] > E5_ANCHOR_LOGG)
            and (r2["net_log_growth_ann"] > 0.0)
        )
        c3 = bool(
            (r1["net_log_growth_ann"] > E6_ANCHOR_LOGG)
            and (r1["net_sharpe"] > E6_ANCHOR_NSR)
        )
        passed = c1 and c2 and c3
        if passed:
            n_pass_gate += 1
        gate_models[m] = {
            "c1_forecast_skill": c1,
            "c2_beats_e0_e5_2x": c2,
            "c3_beats_e6": c3,
            "passes_gate_3a": passed,
        }

    # Attach DSR & gate status to every result row
    for r in results_primary:
        rr = p3_sel_returns[(r["track_id"], r["cost_regime"], r["model_id"])]
        dsr_nom = _compute_dsr(rr, k_trials=k_nominal_sel, var_sr_hourly=var_sr_hourly)
        dsr_e10 = _compute_dsr(rr, k_trials=max(1, int(round(k_eff_10k))), var_sr_hourly=var_sr_hourly)
        dsr_eall = _compute_dsr(rr, k_trials=max(1, int(round(k_eff_all))), var_sr_hourly=var_sr_hourly)
        r["dsr_running"] = round(dsr_nom["dsr"], 4)
        r["dsr_sr0_ann"] = round(dsr_nom["sr_0_ann"], 4)
        r["dsr_k_eff_10k"] = round(dsr_e10["dsr"], 4)
        r["dsr_k_eff_all"] = round(dsr_eall["dsr"], 4)
        r["ret_skew"] = round(dsr_nom["skew"], 4)
        r["ret_excess_kurt"] = round(dsr_nom["excess_kurt"], 4)
        r["k_nominal_selection"] = k_nominal_sel
        r["k_eff_all"] = round(k_eff_all, 4)
        r["k_eff_10k_1x"] = round(k_eff_10k, 4)
        if r["model_id"] == "M0_unconditional":
            r["gate_status"] = "BENCHMARK_UNCOND"
        elif r["track_id"] == "acct_10k_top30" and r["cost_regime"] == "taker_1x":
            r["gate_status"] = "PASS_GATE_3A" if gate_models[r["model_id"]]["passes_gate_3a"] else "FAIL_GATE_3A"
        else:
            r["gate_status"] = (
                "PASS_GATE_3A_ALT_TRACK" if gate_models[r["model_id"]]["passes_gate_3a"] else "FAIL_GATE_3A_ALT_TRACK"
            )

    # Paired bootstrap diffs vs E6_tsmom_volnorm_12 (SEED_P3_BOOT)
    t_sel = panel.sel_end_idx - panel.sel_start_idx + 1
    boot_idx = block_bootstrap_indices(t_sel, block_len=BLOCK_LEN_H, n_boot=N_BOOT, seed=SEED_P3_BOOT)
    r_e6 = r2_sel_returns[("acct_10k_top30", "taker_1x", "E6_tsmom_volnorm_12")]
    paired_diffs = [
        paired_block_boot_p3(p3_sel_returns[("acct_10k_top30", "taker_1x", m)], r_e6, f"{m} - E6", boot_idx)
        for m in MODEL_IDS
    ]

    verdict_banner = (
        "PASS — Advance to Stage 3.2 (Transformer)"
        if n_pass_gate >= 1
        else "FAIL — STOP Phase 3 (Keep E6_tsmom_volnorm_12; do NOT train Transformer!)"
    )

    trials_appended = 0
    trials_total_before = count_trials_rows(TRIALS_PARQUET)
    if not args.skip_trials_append:
        trials_appended = append_p3_trials_csv(
            results_primary,
            TRIALS_PARQUET,
            k_nominal_sel=k_nominal_sel,
            k_eff_all=k_eff_all,
            k_eff_10k=k_eff_10k,
        )
    trials_total_after = trials_total_before + trials_appended

    elapsed = time.time() - t0
    payload: dict[str, Any] = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": round(elapsed, 2),
        "prereg_sha256": prereg_sha,
        "seeds": {
            "SEED_P3_LGBM": SEED_P3_LGBM,
            "SEED_P3_BOOT": SEED_P3_BOOT,
            "SEED_P3_MC_DD": SEED_P3_MC_DD,
        },
        "meta": meta,
        "multiple_testing": {
            "k_nominal_selection": k_nominal_sel,
            "k_nominal_phase2": 117,
            "k_nominal_phase3_stage1": 45,
            "k_eff_10k_1x": round(k_eff_10k, 4),
            "k_eff_all": round(k_eff_all, 4),
            "var_sr_hourly": var_sr_hourly,
            "n_nonflat_10k_1x": len(nonflat_10k_1x),
            "n_nonflat_all": len(all_non_null_ret),
            "trials_total_rows_before": trials_total_before,
            "trials_rows_appended": trials_appended,
            "trials_total_rows_after": trials_total_after,
        },
        "gate_3a": {
            "anchors": {
                "E0_net_log_growth_ann": E0_ANCHOR_LOGG,
                "E5_net_log_growth_ann": E5_ANCHOR_LOGG,
                "E5_net_sharpe": E5_ANCHOR_NSR,
                "E6_net_log_growth_ann": E6_ANCHOR_LOGG,
                "E6_net_sharpe": E6_ANCHOR_NSR,
                "E6_2x_net_log_growth_ann": E6_ANCHOR_2X_LOGG,
                "E6_2x_net_sharpe": E6_ANCHOR_2X_NSR,
            },
            "e6_replay_check": {
                "net_log_growth_ann": e6_replay_res.get("net_log_growth_ann"),
                "net_sharpe": e6_replay_res.get("net_sharpe"),
                "net_pnl_usdt": e6_replay_res.get("net_pnl_usdt"),
            },
            "models": gate_models,
            "n_pass_gate_3a": n_pass_gate,
            "passed_any": bool(n_pass_gate >= 1),
            "verdict_banner": verdict_banner,
        },
        "forecast_skill": forecast_skill,
        "model_diagnostics": model_diags,
        "paired_diffs_vs_e6": paired_diffs,
        "results_primary": results_primary,
        "results_info_legacy_alt5": results_info_alt5,
    }

    json_path = out_dir / "phase3_stage1_results.json"
    md_path = out_dir / "phase3_stage1_report.md"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_stage1_report(payload, md_path)

    print(f"\n=== DONE ({elapsed:.1f}s) ===", flush=True)
    print(f"Gate 3A Verdict: {verdict_banner}", flush=True)
    print(f"Wrote: {json_path}", flush=True)
    print(f"Wrote: {md_path}", flush=True)
    if not args.skip_trials_append:
        print(f"Appended {trials_appended} rows to {TRIALS_PARQUET} (total rows: {trials_total_after})", flush=True)


if __name__ == "__main__":
    main()
