"""Strictly-causal 12-feature daily 00:00Z builder for Phase 7 models (zero OI).

Features (exact order locked in ``research/phase7/phase7_preregistration.md`` Sec 3):
  Core 8 (bounded in [-1, +1], used by M5_lin8 and M6a-M6c):
    0: s_E6          own {72,168,336,720}h tanh TSMOM
    1: s_BTC_E6      BTCUSDT E6 signal (broadcast)
    2: s_ETH_E6      ETHUSDT E6 signal (broadcast)
    3: s_mkt_breadth equal-wt mean of active top30_pit s_E6 (|S_t| >= 5)
    4: s_ofi_z       720h-demeaned OFI across {72,168,336}h (fixes RT-P6-02!)
    5: s_prem_slope  premium-slope only (drops mark_close leg; finite f_int > 2.0, RT-P6-06!)
    6: s_crowd_damp  directional crowding brake from funding delta + premium z-score
    7: s_vol_regime  median active top30_pit sigma_168/sigma_720 regime (|R_t| >= 5)
  Context 4 (clipped [-5, +5], used by M6a-M6c only):
    8: r_24h_norm    24h own return / (sigma_720 * sqrt(24))
    9: vol_ratio     log(sigma_24 / sigma_720)
   10: funding_scaled funding_per_h * 1e4
   11: btc_r24_norm  BTCUSDT r_24h_norm (broadcast)
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from trade.data.splits import assert_unsealed

DAILY_FEATURE_NAMES: tuple[str, ...] = (
    "s_E6",
    "s_BTC_E6",
    "s_ETH_E6",
    "s_mkt_breadth",
    "s_ofi_z",
    "s_prem_slope",
    "s_crowd_damp",
    "s_vol_regime",
    "r_24h_norm",
    "vol_ratio",
    "funding_scaled",
    "btc_r24_norm",
)
CORE_FACTOR_NAMES: tuple[str, ...] = DAILY_FEATURE_NAMES[:8]
NUM_CORE_FACTORS: int = 8
NUM_DAILY_FEATURES: int = 12
FEATURE_CLIP: float = 5.0
STD_FLOOR: float = 1e-6


def _rolling_epoch_sum_count(
    arr: np.ndarray,
    mask: np.ndarray,
    epoch: np.ndarray,
    window: int,
    min_valid: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Causal same-epoch rolling sum and valid count over ``[t - window + 1 .. t]``.

    Computes ``np.cumsum`` independently inside each contiguous ``contract_epoch`` run
    so extreme values in an earlier epoch cause exact ``0.0`` float64 drift downstream.
    """
    t_len, n_sym = arr.shape
    out_sum = np.full((t_len, n_sym), np.nan, dtype=np.float64)
    out_cnt = np.zeros((t_len, n_sym), dtype=np.int32)
    clean_m = mask & np.isfinite(arr)
    for j in range(n_sym):
        ep = epoch[:, j]
        change = np.empty(t_len, dtype=bool)
        change[0] = True
        change[1:] = ep[1:] != ep[:-1]
        starts = np.flatnonzero(change)
        ends = np.append(starts[1:], t_len)
        for s, e in zip(starts, ends):
            if ep[s] < 0 or e - s < min_valid:
                continue
            seg_m = clean_m[s:e, j]
            seg_v = np.where(seg_m, arr[s:e, j], 0.0)
            seg_len = e - s
            cs_v = np.empty(seg_len + 1, dtype=np.float64)
            cs_v[0] = 0.0
            np.cumsum(seg_v, out=cs_v[1:])
            cs_m = np.empty(seg_len + 1, dtype=np.int32)
            cs_m[0] = 0
            np.cumsum(seg_m.astype(np.int32), out=cs_m[1:])
            loc = np.arange(seg_len)
            lo = np.maximum(0, loc - window + 1)
            cnt = cs_m[loc + 1] - cs_m[lo]
            val = cs_v[loc + 1] - cs_v[lo]
            ok = cnt >= min_valid
            out_cnt[s:e, j] = cnt
            out_sum[s + loc[ok], j] = val[ok]
    return out_sum, out_cnt


def _rolling_epoch_mean_std(
    arr: np.ndarray,
    mask: np.ndarray,
    epoch: np.ndarray,
    window: int,
    min_valid: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Causal same-epoch rolling mean and ddof=1 std with exact per-epoch cumsum reset."""
    t_len, n_sym = arr.shape
    out_mean = np.full((t_len, n_sym), np.nan, dtype=np.float64)
    out_std = np.full((t_len, n_sym), np.nan, dtype=np.float64)
    clean_m = mask & np.isfinite(arr)
    for j in range(n_sym):
        ep = epoch[:, j]
        change = np.empty(t_len, dtype=bool)
        change[0] = True
        change[1:] = ep[1:] != ep[:-1]
        starts = np.flatnonzero(change)
        ends = np.append(starts[1:], t_len)
        for s, e in zip(starts, ends):
            if ep[s] < 0 or e - s < min_valid:
                continue
            seg_m = clean_m[s:e, j]
            seg_v1 = np.where(seg_m, arr[s:e, j], 0.0)
            seg_v2 = seg_v1 * seg_v1
            seg_len = e - s
            cs1 = np.empty(seg_len + 1, dtype=np.float64)
            cs1[0] = 0.0
            np.cumsum(seg_v1, out=cs1[1:])
            cs2 = np.empty(seg_len + 1, dtype=np.float64)
            cs2[0] = 0.0
            np.cumsum(seg_v2, out=cs2[1:])
            csm = np.empty(seg_len + 1, dtype=np.int32)
            csm[0] = 0
            np.cumsum(seg_m.astype(np.int32), out=csm[1:])
            loc = np.arange(seg_len)
            lo = np.maximum(0, loc - window + 1)
            cnt = csm[loc + 1] - csm[lo]
            ok = cnt >= min_valid
            if not np.any(ok):
                continue
            loc_ok = loc[ok]
            lo_ok = lo[ok]
            c_f = cnt[ok].astype(np.float64)
            s1 = cs1[loc_ok + 1] - cs1[lo_ok]
            s2 = cs2[loc_ok + 1] - cs2[lo_ok]
            mean = s1 / c_f
            out_mean[s + loc_ok, j] = mean
            if np.any(c_f >= 2.0):
                num = np.maximum(s2 - c_f * mean * mean, 0.0)
                var = np.where(c_f >= 2.0, num / np.maximum(c_f - 1.0, 1.0), np.nan)
                out_std[s + loc_ok, j] = np.sqrt(var)
    return out_mean, out_std


def _epoch_active_run(active_nf: np.ndarray, epoch: np.ndarray) -> np.ndarray:
    t_len, n_sym = active_nf.shape
    run = np.zeros((t_len, n_sym), dtype=np.int32)
    run[0] = active_nf[0].astype(np.int32)
    for t in range(1, t_len):
        same = active_nf[t] & (epoch[t] == epoch[t - 1]) & (epoch[t] >= 0)
        run[t] = np.where(same, run[t - 1] + 1, active_nf[t].astype(np.int32))
    return run


def build_daily_features_12(
    panel: Any,
    *,
    scaler_params: dict[str, Any] | None = None,
    assert_ofi_centered: bool = True,
) -> dict[str, Any]:
    """Compute exact 12 strictly-causal daily 00:00Z features from ``MarketPanel``.

    Returns dict with:
      - ``day_idxs``: (D,) int64 indices into ``panel.ts_ms`` at 00:00Z
      - ``day_ts_ms``: (D,) int64 UTC epoch ms
      - ``x_raw_daily``: (D, N, 12) float64 unstandardized features (NaNs intact)
      - ``x_core_daily``: (D, N, 8) float64 bounded core factors (NaNs intact)
      - ``x_std_daily``: (D, N, 12) float32 standardized & clipped [-5, 5], NaN->0.0
      - ``missing_count_daily``: (D, N) int16 count of NaN features before imputation
      - ``scaler``: dict fitted strictly on Pre-training top30_pit valid daily rows
      - ``ofi_diagnostics``: dict verifying RT-P6-02 zero-short-bias check
    """
    assert_unsealed(panel.ts_ms, "build_daily_features_12")
    t_len, n_sym = panel.close.shape
    epoch = np.asarray(panel.contract_epoch, dtype=np.int32)
    close = np.asarray(panel.close, dtype=np.float64)
    active_nf = (
        panel.present & (~panel.is_frozen) & (epoch >= 0) & np.isfinite(close) & (close > 0.0)
    )
    run = _epoch_active_run(active_nf, epoch)
    burn_720 = run >= 720

    # --- 1. s_E6 (hourly, then sampled at 00:00Z) ---
    sig720 = np.asarray(panel.sigma_720, dtype=np.float64)
    valid_e6 = (
        active_nf & burn_720 & np.isfinite(sig720) & (sig720 > 0.0)
        & panel.valid_72h & panel.valid_168h & panel.valid_336h & panel.valid_720h
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        s_e6_h = np.where(
            valid_e6,
            0.25 * (
                np.tanh(panel.r_72h / (sig720 * math.sqrt(72.0)))
                + np.tanh(panel.r_168h / (sig720 * math.sqrt(168.0)))
                + np.tanh(panel.r_336h / (sig720 * math.sqrt(336.0)))
                + np.tanh(panel.r_720h / (sig720 * math.sqrt(720.0)))
            ),
            np.nan,
        )

    # --- 2. s_BTC_E6 & 3. s_ETH_E6 ---
    bi = int(panel.btc_idx)
    s_btc_h = np.repeat(s_e6_h[:, bi : bi + 1], n_sym, axis=1)
    eth_idx = panel.sym_to_idx.get("ETHUSDT")
    if eth_idx is not None:
        s_eth_h = np.repeat(s_e6_h[:, eth_idx : eth_idx + 1], n_sym, axis=1)
    else:
        s_eth_h = np.full((t_len, n_sym), np.nan, dtype=np.float64)

    # --- 5. s_ofi_z (720h-demeaned OFI across {72, 168, 336}h — fixes RT-P6-02!) ---
    qv = np.asarray(panel.quote_volume, dtype=np.float64)
    tbqv = np.asarray(panel.taker_buy_quote_volume, dtype=np.float64)
    flow_mask = active_nf & np.isfinite(qv) & (qv > 0.0) & np.isfinite(tbqv) & (tbqv >= 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        ofi_h = np.where(flow_mask, np.clip(2.0 * tbqv / qv - 1.0, -1.0, 1.0), np.nan)
    ofi_mean_720, ofi_std_720 = _rolling_epoch_mean_std(ofi_h, flow_mask, epoch, 720, 168)
    ofi_mean_72, _ = _rolling_epoch_mean_std(ofi_h, flow_mask, epoch, 72, int(math.ceil(0.80 * 72)))
    ofi_mean_168, _ = _rolling_epoch_mean_std(ofi_h, flow_mask, epoch, 168, int(math.ceil(0.80 * 168)))
    ofi_mean_336, _ = _rolling_epoch_mean_std(ofi_h, flow_mask, epoch, 336, int(math.ceil(0.80 * 336)))
    with np.errstate(divide="ignore", invalid="ignore"):
        t_72 = np.tanh((ofi_mean_72 - ofi_mean_720) / np.maximum(ofi_std_720 * math.sqrt(4.0 / 72.0), 0.005))
        t_168 = np.tanh((ofi_mean_168 - ofi_mean_720) / np.maximum(ofi_std_720 * math.sqrt(4.0 / 168.0), 0.005))
        t_336 = np.tanh((ofi_mean_336 - ofi_mean_720) / np.maximum(ofi_std_720 * math.sqrt(4.0 / 336.0), 0.005))
        s_ofi_z_h = np.where(
            active_nf & burn_720 & np.isfinite(t_72) & np.isfinite(t_168) & np.isfinite(t_336),
            (t_72 + t_168 + t_336) / 3.0,
            np.nan,
        )

    # --- 6. s_prem_slope (premium-slope only, finite f_int > 2.0 — fixes RT-P6-06!) ---
    pc = np.asarray(panel.premium_close, dtype=np.float64)
    fi = np.asarray(panel.funding_interval_h, dtype=np.float64)
    prem_mask = active_nf & np.isfinite(pc) & np.isfinite(fi) & (fi > 2.0)
    pc_clip = np.where(prem_mask, np.clip(pc, -0.05, 0.05), np.nan)
    p_mean_72, _ = _rolling_epoch_mean_std(pc_clip, prem_mask, epoch, 72, int(math.ceil(0.80 * 72)))
    p_mean_168, _ = _rolling_epoch_mean_std(pc_clip, prem_mask, epoch, 168, int(math.ceil(0.80 * 168)))
    p_mean_336, _ = _rolling_epoch_mean_std(pc_clip, prem_mask, epoch, 336, int(math.ceil(0.80 * 336)))
    p_mean_720, p_std_720 = _rolling_epoch_mean_std(pc_clip, prem_mask, epoch, 720, int(math.ceil(0.80 * 720)))
    with np.errstate(divide="ignore", invalid="ignore"):
        p_den = np.maximum(p_std_720, 1e-4)
        zp_72_336 = (p_mean_72 - p_mean_336) / p_den
        zp_168_720 = (p_mean_168 - p_mean_720) / p_den
        s_prem_slope_h = np.where(
            active_nf & burn_720 & np.isfinite(zp_72_336) & np.isfinite(zp_168_720),
            0.50 * np.tanh(zp_72_336) + 0.50 * np.tanh(zp_168_720),
            np.nan,
        )

    # --- 7. s_crowd_damp (signed crowding brake + crisis f_int <= 2.0 rule) ---
    fph = np.asarray(panel.funding_per_h, dtype=np.float64)
    fund_mask = active_nf & np.isfinite(fph) & np.isfinite(fi) & (fi > 2.0)
    f_mean_72, _ = _rolling_epoch_mean_std(fph, fund_mask, epoch, 72, int(math.ceil(0.80 * 72)))
    f_mean_336, _ = _rolling_epoch_mean_std(fph, fund_mask, epoch, 336, int(math.ceil(0.80 * 336)))
    _, f_std_720 = _rolling_epoch_mean_std(fph, fund_mask, epoch, 720, int(math.ceil(0.80 * 720)))
    with np.errstate(divide="ignore", invalid="ignore"):
        z_df = np.clip((f_mean_72 - f_mean_336) / np.maximum(f_std_720, 5e-6), -3.0, 3.0)
        z_p = np.clip((p_mean_72 - p_mean_720) / p_den, -3.0, 3.0)
        sgn_e6 = np.sign(s_e6_h)
        q_crowd = sgn_e6 * (0.50 * z_df + 0.50 * z_p)
        crowd_norm = -sgn_e6 * np.clip(np.maximum(0.0, q_crowd - 0.50), 0.0, 2.5) / 2.5
        s_crowd_h = np.where(
            active_nf & burn_720 & np.isfinite(s_e6_h) & np.isfinite(z_df) & np.isfinite(z_p),
            crowd_norm,
            np.nan,
        )
        crisis_now = active_nf & np.isfinite(s_e6_h) & np.isfinite(fi) & (fi <= 2.0)
        s_crowd_h = np.where(crisis_now, -sgn_e6 * 0.50, s_crowd_h)

    # --- Context vol & returns ---
    r_1h = np.asarray(panel.r_1h, dtype=np.float64)
    r_ok = active_nf & np.isfinite(r_1h)
    _, sig24 = _rolling_epoch_mean_std(r_1h, r_ok, epoch, 24, 20)
    _, sig168 = _rolling_epoch_mean_std(r_1h, r_ok, epoch, 168, 135)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_c = np.where(active_nf, np.log(close), np.nan)
    r_24h = np.full((t_len, n_sym), np.nan, dtype=np.float64)
    cs_act = np.vstack([np.zeros((1, n_sym), dtype=np.int32), np.cumsum(active_nf.astype(np.int32), axis=0)])
    cnt_24 = cs_act[25:] - cs_act[1 : t_len - 24 + 1]
    same_24 = (epoch[24:] >= 0) & (epoch[24:] == epoch[:-24]) & active_nf[24:] & active_nf[:-24] & (cnt_24 >= 20)
    r_24h[24:] = np.where(same_24, log_c[24:] - log_c[:-24], np.nan)

    with np.errstate(divide="ignore", invalid="ignore"):
        r24_norm_h = np.where(
            active_nf & np.isfinite(r_24h) & np.isfinite(sig720) & (sig720 > 0.0),
            np.clip(r_24h / (sig720 * math.sqrt(24.0)), -FEATURE_CLIP, FEATURE_CLIP),
            np.nan,
        )
        vol_ratio_h = np.where(
            active_nf & np.isfinite(sig24) & (sig24 > 0.0) & np.isfinite(sig720) & (sig720 > 0.0),
            np.clip(np.log(sig24 / sig720), -FEATURE_CLIP, FEATURE_CLIP),
            np.nan,
        )
        fund_sc_h = np.where(
            active_nf & np.isfinite(fph),
            np.clip(fph * 1e4, -FEATURE_CLIP, FEATURE_CLIP),
            np.nan,
        )
    btc_r24_h = np.repeat(r24_norm_h[:, bi : bi + 1], n_sym, axis=1)

    # --- Sample daily 00:00Z cross-section & compute breadth / vol_regime ---
    day_idxs = np.flatnonzero(panel.is_day_00)
    day_ts_ms = panel.ts_ms[day_idxs].astype(np.int64)
    d_len = len(day_idxs)

    x_raw = np.full((d_len, n_sym, NUM_DAILY_FEATURES), np.nan, dtype=np.float64)
    x_raw[:, :, 0] = s_e6_h[day_idxs]
    x_raw[:, :, 1] = s_btc_h[day_idxs]
    x_raw[:, :, 2] = s_eth_h[day_idxs]
    x_raw[:, :, 4] = s_ofi_z_h[day_idxs]
    x_raw[:, :, 5] = s_prem_slope_h[day_idxs]
    x_raw[:, :, 6] = s_crowd_h[day_idxs]
    x_raw[:, :, 8] = r24_norm_h[day_idxs]
    x_raw[:, :, 9] = vol_ratio_h[day_idxs]
    x_raw[:, :, 10] = fund_sc_h[day_idxs]
    x_raw[:, :, 11] = btc_r24_h[day_idxs]

    top30_d = panel.in_top30[day_idxs] & active_nf[day_idxs]
    sig168_d = sig168[day_idxs]
    sig720_d = sig720[day_idxs]
    se6_d = x_raw[:, :, 0]

    for di in range(d_len):
        m_b = top30_d[di] & np.isfinite(se6_d[di])
        if int(np.sum(m_b)) >= 5:
            x_raw[di, :, 3] = float(np.mean(se6_d[di, m_b]))
        m_v = top30_d[di] & np.isfinite(sig168_d[di]) & np.isfinite(sig720_d[di]) & (sig720_d[di] > 0.0)
        if int(np.sum(m_v)) >= 5:
            s168_med = float(np.median(sig168_d[di, m_v]))
            s720_med = float(np.median(sig720_d[di, m_v]))
            x_raw[di, :, 7] = math.tanh(s168_med / max(s720_med, 1e-6) - 1.0)

    # --- RT-P6-02 OFI zero-short-bias check on Pre-training top30_pit daily 00:00Z ---
    pre_s = int(panel.pretrain_start_idx)
    pre_e = int(panel.pretrain_end_idx)
    pre_day_mask = (day_idxs >= pre_s) & (day_idxs <= pre_e)
    fit_mask = pre_day_mask[:, None] & top30_d

    ofi_pre_vals = x_raw[:, :, 4][fit_mask]
    ofi_pre_vals = ofi_pre_vals[np.isfinite(ofi_pre_vals)]
    ofi_btc_pre = x_raw[:, bi, 4][pre_day_mask]
    ofi_btc_pre = ofi_btc_pre[np.isfinite(ofi_btc_pre)]
    ofi_mean = float(np.mean(ofi_pre_vals)) if ofi_pre_vals.size > 0 else float("nan")
    ofi_diag = {
        "n_pretrain_top30_valid": int(ofi_pre_vals.size),
        "pretrain_mean": ofi_mean,
        "pretrain_median": float(np.median(ofi_pre_vals)) if ofi_pre_vals.size > 0 else float("nan"),
        "pretrain_pct_neg": float(np.mean(ofi_pre_vals < 0.0) * 100.0) if ofi_pre_vals.size > 0 else float("nan"),
        "pretrain_btc_pct_pos": float(np.mean(ofi_btc_pre > 0.0) * 100.0) if ofi_btc_pre.size > 0 else float("nan"),
        "pretrain_pct_abs_gt_09": float(np.mean(np.abs(ofi_pre_vals) > 0.90) * 100.0) if ofi_pre_vals.size > 0 else float("nan"),
    }
    if assert_ofi_centered:
        if not (math.isfinite(ofi_mean) and -0.15 <= ofi_mean <= 0.15):
            raise AssertionError(
                f"RT-P6-02 regression: s_ofi_z Pre-train mean={ofi_mean:.4f} outside [-0.15, +0.15]"
            )

    missing_count = np.sum(~np.isfinite(x_raw), axis=2).astype(np.int16)

    # --- Zero-leak z-score standardization fit STRICTLY on Pre-training top30_pit daily rows ---
    if scaler_params is None:
        means = np.zeros(NUM_DAILY_FEATURES, dtype=np.float64)
        stds = np.ones(NUM_DAILY_FEATURES, dtype=np.float64)
        n_valid: list[int] = []
        for j in range(NUM_DAILY_FEATURES):
            vals = x_raw[:, :, j][fit_mask]
            vals = vals[np.isfinite(vals)]
            n_valid.append(int(vals.size))
            if vals.size >= 2:
                means[j] = float(np.mean(vals))
                stds[j] = max(float(np.std(vals, ddof=1)), STD_FLOOR)
        scaler = {
            "feature_names": list(DAILY_FEATURE_NAMES),
            "mean": [float(v) for v in means],
            "std": [float(v) for v in stds],
            "n_valid_rows": n_valid,
            "fit_slice": "pretrain_top30_pit_daily00",
            "fit_end_ms": int(day_ts_ms[pre_day_mask][-1]) if np.any(pre_day_mask) else -1,
        }
    else:
        means = np.asarray(scaler_params["mean"], dtype=np.float64)
        stds = np.maximum(np.asarray(scaler_params["std"], dtype=np.float64), STD_FLOOR)
        scaler = dict(scaler_params)

    with np.errstate(divide="ignore", invalid="ignore"):
        x_std = (x_raw - means[None, None, :]) / stds[None, None, :]
    x_std = np.clip(x_std, -FEATURE_CLIP, FEATURE_CLIP)
    x_std = np.where(np.isfinite(x_std), x_std, 0.0).astype(np.float32)

    return {
        "day_idxs": day_idxs,
        "day_ts_ms": day_ts_ms,
        "x_raw_daily": x_raw,
        "x_core_daily": x_raw[:, :, :NUM_CORE_FACTORS].copy(),
        "x_std_daily": x_std,
        "missing_count_daily": missing_count,
        "scaler": scaler,
        "ofi_diagnostics": ofi_diag,
    }
