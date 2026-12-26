"""Strictly-causal 16-feature daily 00:00Z builder for Phase 11 "The House" (zero OI).

Concatenates the 12 Phase 7 causal features from ``build_daily_features_12`` with 4
leverage/stop/carry-aware House features (all strictly causal & same-epoch isolated):
  12: c2_carry168_cs  168h cross-sectional funding+basis carry with squeeze veto ([-1, 1])
  13: atr24_norm      ATR_24 / close clipped to [0, 0.25] then standardized [-5, 5]
  14: squeeze_z72     r_72h / (sigma_720 * sqrt(72)) clipped [-5, 5]
  15: fund_cs_z       instantaneous 168h cross-sectional funding z-score clipped [-5, 5]
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from trade.data.splits import assert_unsealed
from trade.risk.stops import compute_atr_same_epoch
from trade.signals.carry_ortho import CrossSectionalCarrySignal
from trade.signals.factors import (
    DAILY_FEATURE_NAMES,
    FEATURE_CLIP,
    STD_FLOOR,
    _rolling_epoch_mean_std,
    build_daily_features_12,
)

HOUSE_EXTRA_FEATURES: tuple[str, ...] = (
    "c2_carry168_cs",
    "atr24_norm",
    "squeeze_z72",
    "fund_cs_z",
)
HOUSE_FEATURE_NAMES: tuple[str, ...] = DAILY_FEATURE_NAMES + HOUSE_EXTRA_FEATURES
NUM_HOUSE_FEATURES: int = 16


def build_house_features_16(
    panel: Any,
    *,
    scaler_params: dict[str, Any] | None = None,
    atr_arr: np.ndarray | None = None,
    assert_ofi_centered: bool = True,
) -> dict[str, Any]:
    """Build ``(D, N, 16)`` strictly causal daily features (zero OI, unsealed)."""
    assert_unsealed(panel.ts_ms, "build_house_features_16")
    base12 = build_daily_features_12(
        panel,
        scaler_params=None if scaler_params is None else scaler_params.get("base12"),
        assert_ofi_centered=assert_ofi_centered,
    )
    day_idxs = base12["day_idxs"]
    day_ts_ms = base12["day_ts_ms"]
    n_days = len(day_idxs)
    n_sym = len(panel.symbols)

    epoch = np.asarray(panel.contract_epoch, dtype=np.int32)
    close = np.asarray(panel.close, dtype=np.float64)
    active_nf = (
        np.asarray(panel.present, dtype=bool)
        & (~np.asarray(panel.is_frozen, dtype=bool))
        & (epoch >= 0)
        & np.isfinite(close)
        & (close > 0.0)
    )
    atr = atr_arr if atr_arr is not None else compute_atr_same_epoch(panel, window=24, min_valid=18)
    fph = np.asarray(panel.funding_per_h, dtype=np.float64)
    f_roll168, _ = _rolling_epoch_mean_std(fph, active_nf & np.isfinite(fph), epoch, 168, 56)

    c168 = CrossSectionalCarrySignal(window_h=168, name="c2_carry168_house")
    extra_raw = np.full((n_days, n_sym, 4), np.nan, dtype=np.float64)

    for d_i, t in enumerate(day_idxs):
        ti = int(t)
        u_mask = (
            np.asarray(panel.in_top30[ti], dtype=bool)
            & active_nf[ti]
            & np.isfinite(panel.p_fill[ti])
            & (panel.p_fill[ti] > 0.0)
        )
        u_idxs = np.flatnonzero(u_mask)
        if len(u_idxs) >= 2:
            so = c168.signal_at(panel, ti, u_idxs, panel.can_hold_next_top30)
            if len(so.idxs) > 0:
                extra_raw[d_i, so.idxs, 0] = so.signals
            # Cross-sectional funding z-score (carry-oriented sign: negative = crowded longs pay)
            fv = f_roll168[ti, u_idxs]
            ok_f = np.isfinite(fv)
            if int(np.sum(ok_f)) >= 2:
                f_valid = fv[ok_f]
                mu_f = float(np.mean(f_valid))
                sd_f = max(float(np.std(f_valid)), 1e-6)
                extra_raw[d_i, u_idxs[ok_f], 3] = np.clip(-(f_valid - mu_f) / sd_f, -FEATURE_CLIP, FEATURE_CLIP)

        # Coin-level ATR_24 / close and 72h squeeze z-score (strictly causal)
        ok_a = active_nf[ti] & np.isfinite(atr[ti]) & (atr[ti] >= 0.0)
        if np.any(ok_a):
            extra_raw[d_i, ok_a, 1] = np.clip(atr[ti, ok_a] / close[ti, ok_a], 0.0, 0.25)

        r72 = np.asarray(panel.r_72h[ti], dtype=np.float64)
        s7 = np.asarray(panel.sigma_720[ti], dtype=np.float64)
        ok_sq = active_nf[ti] & np.isfinite(r72) & np.isfinite(s7) & (s7 > 0.0)
        if np.any(ok_sq):
            extra_raw[d_i, ok_sq, 2] = np.clip(r72[ok_sq] / (s7[ok_sq] * math.sqrt(72.0)), -FEATURE_CLIP, FEATURE_CLIP)

    # Fit extra scaler strictly on Pre-training top30_pit valid rows
    if scaler_params is None:
        pre_mask = (day_idxs >= panel.pretrain_start_idx) & (day_idxs <= panel.pretrain_end_idx)
        fit_mask = np.zeros((n_days, n_sym), dtype=bool)
        for d_i in np.flatnonzero(pre_mask):
            ti = int(day_idxs[d_i])
            fit_mask[d_i] = np.asarray(panel.in_top30[ti], dtype=bool) & active_nf[ti]
        # Keep feature 12 (carry) in raw [-1, 1]; standardize 13 (atr24_norm), keep 14/15 clipped z
        mu_atr = float(np.nanmean(extra_raw[fit_mask, 1]))
        sd_atr = float(np.nanstd(extra_raw[fit_mask, 1]))
        if not math.isfinite(sd_atr) or sd_atr < STD_FLOOR:
            sd_atr = 1.0
        extra_scaler = {"mu_atr24_norm": mu_atr, "sd_atr24_norm": sd_atr}
        scaler_out = {"base12": base12["scaler"], "extra4": extra_scaler}
    else:
        extra_scaler = scaler_params["extra4"]
        scaler_out = scaler_params

    extra_std = np.zeros((n_days, n_sym, 4), dtype=np.float32)
    f12 = extra_raw[:, :, 0]
    extra_std[:, :, 0] = np.where(np.isfinite(f12), np.clip(f12, -1.0, 1.0), 0.0).astype(np.float32)
    f13 = (extra_raw[:, :, 1] - float(extra_scaler["mu_atr24_norm"])) / max(float(extra_scaler["sd_atr24_norm"]), STD_FLOOR)
    extra_std[:, :, 1] = np.where(np.isfinite(f13), np.clip(f13, -FEATURE_CLIP, FEATURE_CLIP), 0.0).astype(np.float32)
    f14 = extra_raw[:, :, 2]
    extra_std[:, :, 2] = np.where(np.isfinite(f14), np.clip(f14, -FEATURE_CLIP, FEATURE_CLIP), 0.0).astype(np.float32)
    f15 = extra_raw[:, :, 3]
    extra_std[:, :, 3] = np.where(np.isfinite(f15), np.clip(f15, -FEATURE_CLIP, FEATURE_CLIP), 0.0).astype(np.float32)

    x_raw_16 = np.concatenate([base12["x_raw_daily"], extra_raw], axis=-1)
    x_std_16 = np.concatenate([base12["x_std_daily"], extra_std], axis=-1).astype(np.float32)

    return {
        "day_idxs": day_idxs,
        "day_ts_ms": day_ts_ms,
        "x_raw_daily": x_raw_16,
        "x_std_daily": x_std_16,
        "scaler": scaler_out,
        "ofi_diagnostics": base12["ofi_diagnostics"],
        "atr_arr": atr,
    }
