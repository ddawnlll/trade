"""Exact 14 causal monograph features, P_bar targets, and leakage audit guards.

Follows docs/MONOGRAPH.md Sec 4 & 6.1 and locked phase1_preregistration.md:
- Zero OI features (owner decision: OI excluded from global v1 features)
- Strictly causal rolling scaling (zero future data; zero cross-epoch windows)
- Frozen bars masked to NaN (never emit fake zero returns)
- All 14 features clipped to [-5.0, 5.0]
"""

from __future__ import annotations

from typing import Any, Callable, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from research.pipeline.splits import LeakageDetectedError

FEATURE_NAMES: tuple[str, ...] = (
    "r_1h",
    "r_4h",
    "r_24h",
    "body",
    "upper_wick",
    "lower_wick",
    "vol_ratio",
    "volume_ratio",
    "funding_per_h",
    "time_to_next_funding",
    "btc_r_1h",
    "btc_r_24h",
    "tod_sin",
    "tod_cos",
)

N_FEATURES: int = len(FEATURE_NAMES)  # 14
FEATURE_CLIP: float = 5.0
SIGMA_SHORT_WINDOW: int = 24
SIGMA_LONG_WINDOW: int = 168  # 7d * 24h
VOLUME_MEAN_WINDOW: int = 168  # 7d * 24h
SIGMA_MIN_PERIODS: int = 24
SIGMA_EPS: float = 1e-8
FUNDING_BPS_SCALE: float = 1e4
FUNDING_HORIZON_NORM_H: float = 8.0


def _extract_ohlcv(
    ohlcv_panel: Union[Mapping[str, np.ndarray], np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    if isinstance(ohlcv_panel, Mapping):
        o = np.asarray(ohlcv_panel["open"], dtype=np.float64)
        h = np.asarray(ohlcv_panel["high"], dtype=np.float64)
        l = np.asarray(ohlcv_panel["low"], dtype=np.float64)
        c = np.asarray(ohlcv_panel["close"], dtype=np.float64)
        v = np.asarray(ohlcv_panel["volume"], dtype=np.float64)
        ep_raw = ohlcv_panel.get("contract_epoch", ohlcv_panel.get("epoch"))
        ep = np.asarray(ep_raw, dtype=np.int64) if ep_raw is not None else None
        tr_raw = ohlcv_panel.get("trades", ohlcv_panel.get("count"))
        tr = np.asarray(tr_raw, dtype=np.float64) if tr_raw is not None else None
        return o, h, l, c, v, ep, tr
    arr = np.asarray(ohlcv_panel, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[2] < 5:
        raise ValueError(f"Expected OHLCV array of shape (T, N, >=5), got {arr.shape}.")
    return arr[:, :, 0], arr[:, :, 1], arr[:, :, 2], arr[:, :, 3], arr[:, :, 4], None, None


def _extract_funding(
    funding_panel: Optional[Union[Mapping[str, np.ndarray], np.ndarray]],
    shape_tn: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    if funding_panel is None:
        return np.full(shape_tn, np.nan, dtype=np.float64), np.full(shape_tn, np.nan, dtype=np.float64)
    if isinstance(funding_panel, Mapping):
        fph = np.asarray(funding_panel["funding_per_h"], dtype=np.float64)
        ttnf = funding_panel.get("time_to_next_funding")
        if ttnf is None:
            ttnf_arr = np.zeros(shape_tn, dtype=np.float64)
        else:
            ttnf_arr = np.asarray(ttnf, dtype=np.float64)
        return fph, ttnf_arr
    arr = np.asarray(funding_panel, dtype=np.float64)
    if arr.ndim == 2:
        return arr, np.zeros(shape_tn, dtype=np.float64)
    if arr.ndim == 3 and arr.shape[2] >= 2:
        return arr[:, :, 0], arr[:, :, 1]
    raise ValueError(f"Unsupported funding_panel shape: {arr.shape}.")


def schedule_aware_expected_funding(
    funding_per_h: Union[np.ndarray, float],
    time_to_next_funding: Union[np.ndarray, float],
    horizons: Sequence[float] = (1.0, 4.0, 24.0),
    funding_interval_h: Union[np.ndarray, float] = 8.0,
) -> np.ndarray:
    """Total expected funding paid by a long over each horizon (Monograph Sec 5.2; RT-P1-06a).

    ``funding_per_h`` is the per-hour equivalent rate (``event_rate / interval_h``).
    Each settlement event pays ``funding_per_h * funding_interval_h``. Only events
    whose clock offset ``time_to_next_funding + k * funding_interval_h`` lies inside
    ``(0, h]`` are counted for horizon ``h`` (an offset of ``0`` is a payment at the
    current bar close, already paid). A next payment further away than the horizon
    contributes zero — e.g. next payment 6h away gives ``F = 0`` for the 1h horizon.

    Args:
        funding_per_h: Per-hour funding rate; scalar or array of shape ``S``.
        time_to_next_funding: Hours until the next settlement (``>= 0``; ``0`` means
            at the current bar close); broadcastable to ``funding_per_h``.
        horizons: Positive horizon lengths in hours.
        funding_interval_h: Settlement spacing in hours (``> 0``), scalar or
            broadcastable to ``funding_per_h``.

    Returns:
        Array of shape ``(*S, len(horizons))`` holding the total expected funding
        fraction paid over each horizon. Non-finite inputs propagate as ``NaN``.
    """
    fph = np.asarray(funding_per_h, dtype=np.float64)
    ttnf = np.asarray(time_to_next_funding, dtype=np.float64)
    iv = np.asarray(funding_interval_h, dtype=np.float64)
    try:
        fph_b, ttnf_b, iv_b = np.broadcast_arrays(fph, ttnf, iv)
    except ValueError as exc:
        raise ValueError(
            f"funding_per_h {fph.shape}, time_to_next_funding {ttnf.shape} and "
            f"funding_interval_h {iv.shape} are not broadcastable."
        ) from exc

    h_arr = np.asarray(horizons, dtype=np.float64)
    if h_arr.ndim != 1 or h_arr.size == 0:
        raise ValueError(f"horizons must be a non-empty 1D sequence, got {horizons!r}.")
    if not np.all(np.isfinite(h_arr)) or np.any(h_arr <= 0.0):
        raise ValueError(f"horizons must be finite and > 0, got {horizons!r}.")
    if np.any(np.isfinite(iv_b) & (iv_b <= 0.0)):
        raise ValueError(f"funding_interval_h must be > 0, got {funding_interval_h!r}.")

    finite = np.isfinite(fph_b) & np.isfinite(ttnf_b) & np.isfinite(iv_b) & (iv_b > 0.0)
    iv_safe = np.where(finite, iv_b, 1.0)
    ttnf_safe = np.where(finite, ttnf_b, 0.0)
    event_rate = fph_b * iv_safe

    out = np.empty(fph_b.shape + (h_arr.size,), dtype=np.float64)
    for j, hh in enumerate(h_arr):
        # ttnf <= 0: settlement at current bar close (already paid) -> next at iv, 2*iv, ...
        n_from_zero = np.floor(hh / iv_safe)
        # 0 < ttnf <= hh: events at ttnf, ttnf + iv, ... <= hh
        n_after = np.where(ttnf_safe > hh, 0.0, 1.0 + np.floor((hh - ttnf_safe) / iv_safe))
        n_events = np.where(ttnf_safe <= 0.0, n_from_zero, n_after)
        out[..., j] = np.where(finite, event_rate * n_events, np.nan)
    return out


def _causal_rolling_std_and_mean(
    values: np.ndarray,
    window: int,
    min_periods: int,
    valid_mask: np.ndarray,
    epoch: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal rolling std (ddof=1) & mean per coin without crossing epochs."""
    t_len, n_assets = values.shape
    out_std = np.full((t_len, n_assets), np.nan, dtype=np.float64)
    out_mean = np.full((t_len, n_assets), np.nan, dtype=np.float64)

    for j in range(n_assets):
        seg_start = 0
        for t in range(t_len):
            if epoch is not None and t > 0 and epoch[t, j] != epoch[t - 1, j]:
                seg_start = t
            lo = max(seg_start, t - window + 1)
            win_valid = valid_mask[lo : t + 1, j]
            if not valid_mask[t, j]:
                continue
            win_vals = values[lo : t + 1, j][win_valid]
            if win_vals.size >= min_periods:
                out_mean[t, j] = float(np.mean(win_vals))
                if win_vals.size >= 2:
                    s = float(np.std(win_vals, ddof=1))
                    out_std[t, j] = s if s > SIGMA_EPS else np.nan
    return out_std, out_mean


def _causal_log_return(
    close: np.ndarray,
    horizon: int,
    frozen: np.ndarray,
    epoch: Optional[np.ndarray],
) -> np.ndarray:
    t_len, n_assets = close.shape
    out = np.full((t_len, n_assets), np.nan, dtype=np.float64)
    if t_len <= horizon:
        return out
    with np.errstate(divide="ignore", invalid="ignore"):
        raw = np.log(close[horizon:] / close[:-horizon])

    # Any frozen bar or epoch change inside [t - horizon, t] invalidates the return
    ok = np.isfinite(raw) & (~frozen[horizon:])
    for k in range(1, horizon + 1):
        ok &= ~frozen[horizon - k : t_len - k]
    if epoch is not None:
        ok &= epoch[horizon:] == epoch[:-horizon]
        for k in range(1, horizon):
            ok &= epoch[horizon - k : t_len - k] == epoch[horizon:]
    out[horizon:] = np.where(ok, raw, np.nan)
    return out


def compute_features(
    ohlcv_panel: Union[Mapping[str, np.ndarray], np.ndarray],
    funding_panel: Optional[Union[Mapping[str, np.ndarray], np.ndarray]],
    btc_idx: int = 0,
    open_times_hours: Optional[Sequence[float] | np.ndarray] = None,
    frozen_mask: Optional[np.ndarray] = None,
    sigma_short_window: int = SIGMA_SHORT_WINDOW,
    sigma_long_window: int = SIGMA_LONG_WINDOW,
    volume_mean_window: int = VOLUME_MEAN_WINDOW,
    sigma_min_periods: int = SIGMA_MIN_PERIODS,
    clip_value: float = FEATURE_CLIP,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the exact 14 causal monograph features and causal ``sigma_1h``.

    Returns:
        ``(features, sigma_1h)`` where ``features`` has shape ``(T, N, 14)`` float64
        clipped to ``[-5.0, 5.0]`` and ``sigma_1h`` has shape ``(T, N)`` float64.
    """
    o, h, l, c, v, epoch, trades = _extract_ohlcv(ohlcv_panel)
    t_len, n_assets = c.shape
    fph, ttnf = _extract_funding(funding_panel, (t_len, n_assets))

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
    if trades is not None:
        flat_ohlc = (o == h) & (h == l) & (l == c)
        zero_trades = (~np.isfinite(trades)) | (trades <= 0.0)
        inferred_frozen = inferred_frozen | (flat_ohlc & zero_trades)
    if frozen_mask is not None:
        frozen = inferred_frozen | np.asarray(frozen_mask, dtype=bool)
    else:
        frozen = inferred_frozen

    raw_r1 = _causal_log_return(c, 1, frozen, epoch)
    raw_r4 = _causal_log_return(c, 4, frozen, epoch)
    raw_r24 = _causal_log_return(c, 24, frozen, epoch)

    valid_r1 = np.isfinite(raw_r1) & (~frozen)
    sigma_long, _ = _causal_rolling_std_and_mean(
        raw_r1,
        window=sigma_long_window,
        min_periods=sigma_min_periods,
        valid_mask=valid_r1,
        epoch=epoch,
    )
    sigma_short, _ = _causal_rolling_std_and_mean(
        raw_r1,
        window=sigma_short_window,
        min_periods=min(sigma_min_periods, sigma_short_window),
        valid_mask=valid_r1,
        epoch=epoch,
    )
    sigma_1h = sigma_long

    valid_vol = np.isfinite(v) & (v > 0.0) & (~frozen)
    _, vol_mean = _causal_rolling_std_and_mean(
        v,
        window=volume_mean_window,
        min_periods=min(sigma_min_periods, volume_mean_window),
        valid_mask=valid_vol,
        epoch=epoch,
    )

    feats = np.full((t_len, n_assets, N_FEATURES), np.nan, dtype=np.float64)

    with np.errstate(divide="ignore", invalid="ignore"):
        r_1h = raw_r1 / sigma_1h
        r_4h = raw_r4 / (sigma_1h * np.sqrt(4.0))
        r_24h = raw_r24 / (sigma_1h * np.sqrt(24.0))

        body = (c - o) / (o * sigma_1h)
        upper_wick = (h - np.maximum(o, c)) / (o * sigma_1h)
        lower_wick = (np.minimum(o, c) - l) / (o * sigma_1h)

        vol_ratio = np.log(sigma_short / sigma_long)
        volume_ratio = np.log(v / vol_mean)

        funding_scaled = fph * FUNDING_BPS_SCALE
        ttnf_scaled = ttnf / FUNDING_HORIZON_NORM_H

    # Broadcast BTC market features across all coins
    btc_r1 = np.repeat(r_1h[:, btc_idx : btc_idx + 1], n_assets, axis=1)
    btc_r24 = np.repeat(r_24h[:, btc_idx : btc_idx + 1], n_assets, axis=1)

    if open_times_hours is None:
        hod = np.arange(t_len, dtype=np.float64) % 24.0
    else:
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

    # Hard mask frozen bars across price/vol/funding features (keep tod_sin/cos or mask all — mask non-time)
    for k in range(12):
        feats[:, :, k] = np.where(frozen, np.nan, feats[:, :, k])

    sigma_1h = np.where(frozen, np.nan, sigma_1h)
    feats = np.clip(feats, -float(clip_value), float(clip_value))
    return feats, sigma_1h


def compute_pbar_targets(
    p_bar: np.ndarray,
    sigma_1h: np.ndarray,
    horizons: Sequence[int] = (1, 4, 24),
    contract_epoch: Optional[np.ndarray] = None,
) -> dict[int, np.ndarray]:
    """Compute normalized forward P_bar log-return targets:
    ``ln(p_bar[t + h] / p_bar[t]) / (sigma_1h[t] * sqrt(h))``.

    If ``contract_epoch`` is provided (same shape as ``p_bar``), any target whose
    window ``[t, t + h]`` crosses an epoch boundary is masked to ``np.nan``.
    """
    pb = np.asarray(p_bar, dtype=np.float64)
    sig = np.asarray(sigma_1h, dtype=np.float64)
    was_1d = pb.ndim == 1
    if was_1d:
        pb = pb[:, None]
        sig = sig[:, None]
    if pb.shape != sig.shape:
        raise ValueError(f"p_bar shape {pb.shape} must match sigma_1h shape {sig.shape}.")

    ep: Optional[np.ndarray] = None
    if contract_epoch is not None:
        ep = np.asarray(contract_epoch)
        if was_1d and ep.ndim == 1:
            ep = ep[:, None]
        if ep.shape != pb.shape:
            raise ValueError(
                f"contract_epoch shape {ep.shape} must match p_bar shape {pb.shape}."
            )

    t_len, n_assets = pb.shape
    targets: dict[int, np.ndarray] = {}

    for h in horizons:
        h_int = int(h)
        if h_int <= 0:
            raise ValueError(f"Horizon must be > 0, got {h_int}.")
        arr = np.full((t_len, n_assets), np.nan, dtype=np.float64)
        if t_len > h_int:
            with np.errstate(divide="ignore", invalid="ignore"):
                num = np.log(pb[h_int:] / pb[:-h_int])
                den = sig[:-h_int] * np.sqrt(float(h_int))
                val = num / den
            valid = (
                np.isfinite(pb[:-h_int])
                & np.isfinite(pb[h_int:])
                & (pb[:-h_int] > 0.0)
                & (pb[h_int:] > 0.0)
                & np.isfinite(den)
                & (den > 0.0)
            )
            if ep is not None:
                ep_start = ep[:-h_int]
                for k in range(1, h_int + 1):
                    valid &= ep_start == ep[k : t_len - h_int + k]
            arr[:-h_int] = np.where(valid, val, np.nan)
        targets[h_int] = arr[:, 0] if was_1d else arr
    return targets


# ---------------------------------------------------------------------------
# Leakage / Causality Audit Guards (used by Test 3 Deliberate-Leak Canary)
# ---------------------------------------------------------------------------

def _perturb_panel(panel: Any, perturb_bar: int) -> Any:
    if panel is None:
        return None
    if isinstance(panel, Mapping):
        out: dict[str, Any] = {}
        for k, v in panel.items():
            arr = np.array(v, copy=True)
            if k in ("open", "high", "low", "close"):
                arr[perturb_bar:] = arr[perturb_bar:] * 1.37 + 5.0
            elif k == "volume":
                arr[perturb_bar:] = arr[perturb_bar:] * 3.1 + 100.0
            elif k == "funding_per_h":
                arr[perturb_bar:] = arr[perturb_bar:] * -2.5 + 0.002
            elif k == "time_to_next_funding":
                arr[perturb_bar:] = arr[perturb_bar:] + 0.25
            out[k] = arr
        return out
    arr = np.array(panel, copy=True)
    if arr.ndim == 3 and arr.shape[2] >= 5:
        arr[perturb_bar:, :, :4] = arr[perturb_bar:, :, :4] * 1.37 + 5.0
        arr[perturb_bar:, :, 4] = arr[perturb_bar:, :, 4] * 3.1 + 100.0
    else:
        arr[perturb_bar:] = arr[perturb_bar:] * -2.5 + 0.002
    return arr


def _unwrap_features(result: Any) -> np.ndarray:
    if isinstance(result, tuple):
        return np.asarray(result[0], dtype=np.float64)
    return np.asarray(result, dtype=np.float64)


def audit_feature_causality(
    feature_fn: Callable[[Any, Any], Any],
    ohlcv_panel: Any,
    funding_panel: Any,
    perturb_bar: Optional[int] = None,
    tol: float = 1e-12,
) -> bool:
    """Perturb inputs at ``t >= perturb_bar`` and assert outputs at ``t < perturb_bar`` are unchanged.

    Raises ``LeakageDetectedError`` on any discrepancy exceeding ``tol`` or any NaN-mask change.
    """
    base = _unwrap_features(feature_fn(ohlcv_panel, funding_panel))
    t_len = base.shape[0]
    p_bar = t_len // 2 if perturb_bar is None else int(perturb_bar)
    if p_bar <= 0 or p_bar >= t_len:
        raise ValueError(f"perturb_bar={p_bar} must lie strictly inside (0, {t_len}).")

    pert_ohlcv = _perturb_panel(ohlcv_panel, p_bar)
    pert_fund = _perturb_panel(funding_panel, p_bar)
    pert = _unwrap_features(feature_fn(pert_ohlcv, pert_fund))

    b_pre = base[:p_bar]
    p_pre = pert[:p_bar]

    nan_b = np.isnan(b_pre)
    nan_p = np.isnan(p_pre)
    if not np.array_equal(nan_b, nan_p):
        n_diff = int(np.sum(nan_b != nan_p))
        raise LeakageDetectedError(
            f"Feature causality violation: NaN mask changed at {n_diff} positions before bar {p_bar}."
        )

    finite = ~nan_b
    if np.any(finite):
        max_diff = float(np.max(np.abs(b_pre[finite] - p_pre[finite])))
        if max_diff > tol:
            raise LeakageDetectedError(
                f"Feature causality violation: max |delta| = {max_diff:.3e} > tol={tol:.3e} "
                f"before perturb_bar={p_bar}."
            )
    return True


def audit_fill_proxy(
    fill_prices: np.ndarray,
    close_prices: np.ndarray,
    p_bar_prices: np.ndarray,
    tol: float = 1e-12,
) -> bool:
    """Detect if execution fills use candle-close ``P_t`` instead of delayed ``P_bar_t``.

    Raises ``LeakageDetectedError`` if fills match ``close_prices`` instead of ``p_bar_prices``.
    """
    fills = np.asarray(fill_prices, dtype=np.float64)
    closes = np.asarray(close_prices, dtype=np.float64)
    pbars = np.asarray(p_bar_prices, dtype=np.float64)

    valid = np.isfinite(fills) & np.isfinite(closes) & np.isfinite(pbars)
    distinct = valid & (np.abs(closes - pbars) > tol)
    if not np.any(distinct):
        return True

    diff_to_pbar = np.abs(fills[distinct] - pbars[distinct])
    diff_to_close = np.abs(fills[distinct] - closes[distinct])

    uses_close = diff_to_close <= tol
    deviates_pbar = diff_to_pbar > tol

    if np.any(uses_close):
        n_close = int(np.sum(uses_close))
        raise LeakageDetectedError(
            f"Execution-fill leak detected: {n_close} fill(s) match candle-close P_t "
            f"instead of delayed P_bar_t."
        )
    if np.any(deviates_pbar):
        max_dev = float(np.max(diff_to_pbar))
        raise LeakageDetectedError(
            f"Execution-fill proxy mismatch: max |fill - P_bar| = {max_dev:.3e} > tol={tol:.3e}."
        )
    return True


def audit_scaler_causality(
    raw_values: np.ndarray,
    scaled_values: np.ndarray,
    split_idx: int,
    tol: float = 1e-12,
    scaler_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
) -> bool:
    """Verify scaling parameters applied on ``[:split_idx]`` do not depend on ``[split_idx:]``.

    If ``scaler_fn`` is provided, shifts/scales ``raw_values[split_idx:]`` by ``10x`` and
    asserts ``scaler_fn(raw)[:split_idx]`` is identical within ``tol``.
    Otherwise, checks whether ``scaled_values[:split_idx]`` matches full-sample z-scaling
    rather than train-only z-scaling.
    """
    raw = np.asarray(raw_values, dtype=np.float64)
    scaled = np.asarray(scaled_values, dtype=np.float64)
    idx = int(split_idx)
    if idx <= 1 or idx >= raw.shape[0]:
        raise ValueError(f"split_idx={idx} must lie inside (1, {raw.shape[0]}).")

    if scaler_fn is not None:
        base_out = np.asarray(scaler_fn(raw), dtype=np.float64)
        pert_raw = raw.copy()
        pert_raw[idx:] = pert_raw[idx:] * 10.0 + 10.0
        pert_out = np.asarray(scaler_fn(pert_raw), dtype=np.float64)

        b_pre = base_out[:idx]
        p_pre = pert_out[:idx]
        nan_b, nan_p = np.isnan(b_pre), np.isnan(p_pre)
        if not np.array_equal(nan_b, nan_p):
            raise LeakageDetectedError("Scaler causality violation: train NaN mask shifted under 10x OOS scaling.")
        finite = ~nan_b
        if np.any(finite):
            max_diff = float(np.max(np.abs(b_pre[finite] - p_pre[finite])))
            if max_diff > tol:
                raise LeakageDetectedError(
                    f"Scaler causality violation: train scaled values changed by {max_diff:.3e} "
                    f"under 10x OOS perturbation."
                )
        return True

    # Stateless check: detect train-slice standardized using full-sample mean/std
    raw_tr = raw[:idx]
    sc_tr = scaled[:idx]
    fin_tr = np.isfinite(raw_tr) & np.isfinite(sc_tr)
    fin_all = np.isfinite(raw)
    if int(np.sum(fin_tr)) < 3 or int(np.sum(fin_all)) <= int(np.sum(fin_tr)):
        return True

    mean_tr = float(np.mean(raw_tr[fin_tr]))
    std_tr = float(np.std(raw_tr[fin_tr], ddof=0))
    mean_all = float(np.mean(raw[fin_all]))
    std_all = float(np.std(raw[fin_all], ddof=0))

    if std_tr <= SIGMA_EPS or std_all <= SIGMA_EPS:
        return True

    z_tr = (raw_tr[fin_tr] - mean_tr) / std_tr
    z_all = (raw_tr[fin_tr] - mean_all) / std_all

    err_tr = float(np.max(np.abs(sc_tr[fin_tr] - z_tr)))
    err_all = float(np.max(np.abs(sc_tr[fin_tr] - z_all)))

    # Also catch pure std-only full-sample scaling (raw / std_all vs raw / std_tr)
    s_tr = raw_tr[fin_tr] / std_tr
    s_all = raw_tr[fin_tr] / std_all
    serr_tr = float(np.max(np.abs(sc_tr[fin_tr] - s_tr)))
    serr_all = float(np.max(np.abs(sc_tr[fin_tr] - s_all)))

    stats_differ = abs(std_all - std_tr) > 1e-6 or abs(mean_all - mean_tr) > 1e-6
    if stats_differ and ((err_all <= 1e-6 and err_tr > 1e-5) or (serr_all <= 1e-6 and serr_tr > 1e-5)):
        raise LeakageDetectedError(
            f"Scaler causality violation: train slice scaled with full-sample stats "
            f"(std_tr={std_tr:.6g}, std_all={std_all:.6g})."
        )
    return True
