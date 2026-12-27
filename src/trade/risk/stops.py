"""Asymmetric stop-loss, Chandelier runner, CPPI cushion & net-beta cap (Phase 11 "The House").

Safety & causality invariants:
  - Strictly causal same-epoch ATR_24 with independent per-epoch ``np.cumsum`` reset
    (exact ``0.0`` bleed across ``contract_epoch`` boundaries even under extreme shocks).
  - Pessimistic intrabar stop execution:
      * Same-bar SL + TP tie-break: SL ALWAYS wins.
      * Gap-through SL fill: ``min(open_u, stop_u)`` for long, ``max(open_u, stop_u)`` for short.
      * Conservative TP cap: exact ``tp_u`` (no favorable gap improvement).
      * ``peak_fav_px`` updated ONLY AFTER checking the prior bar's stop (zero intrabar look-ahead).
      * ``stressed_stop=True`` (2x base/vol slippage) charged on all SL/trail exits.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from trade.risk.costs import compute_exit_cost_components


@dataclass(frozen=True)
class StopConfig:
    """Locked House Execution Layer parameters."""

    atr_window: int = 24
    atr_min_valid: int = 18
    sl_atr_mult: float = 2.0
    breakeven_r: float = 1.0
    breakeven_offset_r: float = 0.15
    trail_atr_mult: float = 2.5
    tp_r_mult: float | None = None
    cooldown_h: int = 24
    cppi_dd_limit: float = 0.22
    cppi_floor: float = 0.20
    cppi_dd_start: float = 0.0
    net_cap: float | None = None
    abstention_thresh: float = 0.0

    def __post_init__(self) -> None:
        if self.atr_window < 2 or self.atr_min_valid < 1 or self.atr_min_valid > self.atr_window:
            raise ValueError("Invalid ATR window parameters")
        if self.sl_atr_mult <= 0.0 or self.trail_atr_mult <= 0.0:
            raise ValueError("ATR multipliers must be > 0")
        if self.tp_r_mult is not None and self.tp_r_mult <= 0.0:
            raise ValueError("tp_r_mult must be > 0 when set")
        if self.cooldown_h < 0:
            raise ValueError("cooldown_h must be >= 0")
        if not (0.0 < self.cppi_dd_limit < 1.0):
            raise ValueError("cppi_dd_limit must be in (0, 1)")
        if not (0.0 <= self.cppi_dd_start < self.cppi_dd_limit):
            raise ValueError("cppi_dd_start must be in [0, cppi_dd_limit)")
        if not (0.0 < self.cppi_floor <= 1.0):
            raise ValueError("cppi_floor must be in (0, 1]")
        if self.net_cap is not None and self.net_cap < 0.0:
            raise ValueError("net_cap must be >= 0")
        if self.abstention_thresh < 0.0:
            raise ValueError("abstention_thresh must be >= 0")


def compute_atr_same_epoch(
    panel: Any,
    window: int = 24,
    min_valid: int = 18,
) -> np.ndarray:
    """Strictly causal same-epoch rolling mean of True Range (ATR)."""
    high = np.asarray(panel.high, dtype=np.float64)
    low = np.asarray(panel.low, dtype=np.float64)
    close = np.asarray(panel.close, dtype=np.float64)
    epoch = np.asarray(panel.contract_epoch, dtype=np.int32)
    present = np.asarray(panel.present, dtype=bool)
    frozen = np.asarray(panel.is_frozen, dtype=bool)
    active = present & (~frozen) & (epoch >= 0) & np.isfinite(high) & np.isfinite(low) & np.isfinite(close) & (close > 0.0)

    t_len, n_sym = close.shape
    tr = np.full((t_len, n_sym), np.nan, dtype=np.float64)
    # Bar 0 or epoch start uses H - L only
    hl = np.maximum(high - low, 0.0)
    tr[0] = np.where(active[0], hl[0], np.nan)
    if t_len > 1:
        same_ep = active[1:] & active[:-1] & (epoch[1:] == epoch[:-1])
        prev_c = close[:-1]
        tr_full = np.maximum(hl[1:], np.maximum(np.abs(high[1:] - prev_c), np.abs(low[1:] - prev_c)))
        tr[1:] = np.where(same_ep, tr_full, np.where(active[1:], hl[1:], np.nan))

    from trade.signals.factors import _rolling_epoch_mean_std

    atr, _ = _rolling_epoch_mean_std(tr, active & np.isfinite(tr), epoch, window, min_valid)
    return atr


def scaled_cppi_params(
    leverage: float,
    *,
    base_start: float = 0.08,
    base_limit: float = 0.35,
    floor: float = 0.35,
    limit_cap: float = 0.95,
) -> dict[str, float]:
    """Volatility-scaled CPPI thresholds for a leverage tier (Phase 15 Step 2).

    ``dd_start``/``dd_limit`` scale linearly with leverage relative to the 1x base
    (sigma_target 0.12), with ``dd_limit`` capped below 1.0. At 2.5x+ the scaled
    start is rarely reached (brake effectively off), which Step 2's screen showed
    fails the P30 gate — hence the v2 operating cap at 2x in the Phase 15 report.
    """
    lev = float(leverage)
    if lev <= 0:
        raise ValueError(f"leverage must be > 0, got {leverage}")
    dd_start = base_start * lev
    dd_limit = min(base_limit * lev, float(limit_cap))
    if dd_start >= dd_limit:
        raise ValueError(f"scaled dd_start {dd_start} must be < dd_limit {dd_limit} at lev={lev}")
    return {"cppi_dd_start": float(dd_start), "cppi_dd_limit": float(dd_limit), "cppi_floor": float(floor)}


def compute_cppi_mult(
    equity: float,
    peak_eq: float,
    dd_limit: float = 0.22,
    floor: float = 0.20,
    dd_start: float = 0.0,
) -> float:
    """Strictly causal deadband CPPI drawdown cushion multiplier in ``[floor, 1.0]``."""
    if not (math.isfinite(equity) and math.isfinite(peak_eq) and peak_eq > 0.0):
        return float(floor)
    dd = max(0.0, 1.0 - equity / peak_eq)
    if dd <= dd_start:
        return 1.0
    raw = (dd_limit - dd) / max(dd_limit - dd_start, 1e-12)
    return float(min(1.0, max(floor, raw)))


def enforce_net_beta_cap(
    w: np.ndarray,
    net_cap: float,
    g_max: float | None = None,
) -> np.ndarray:
    """Project weights so ``|sum(w)| <= net_cap`` (scaling dominant side) and ``sum(|w|) <= g_max``."""
    out = np.asarray(w, dtype=np.float64).copy()
    if out.size == 0:
        return out
    out = np.where(np.isfinite(out), out, 0.0)
    cap = max(float(net_cap), 0.0)
    net = float(np.sum(out))
    if abs(net) > cap + 1e-12:
        if net > 0.0:
            pos_mask = out > 0.0
            pos_sum = float(np.sum(out[pos_mask]))
            neg_abs = float(np.sum(-out[out < 0.0]))
            target_pos = max(neg_abs + cap, 0.0)
            if pos_sum > 1e-12:
                out[pos_mask] *= min(1.0, target_pos / pos_sum)
        else:
            neg_mask = out < 0.0
            neg_abs = float(np.sum(-out[neg_mask]))
            pos_sum = float(np.sum(out[out > 0.0]))
            target_neg = max(pos_sum + cap, 0.0)
            if neg_abs > 1e-12:
                out[neg_mask] *= min(1.0, target_neg / neg_abs)
    if g_max is not None:
        gross = float(np.sum(np.abs(out)))
        if gross > float(g_max) and gross > 1e-12:
            out *= float(g_max) / gross
    return out


def compute_asymmetric_barrier_labels(
    panel: Any,
    stop_cfg: StopConfig,
    *,
    day_indices: np.ndarray | None = None,
    max_hold_h: int = 168,
    max_bar_idx: int | None = None,
    cost_mult: float = 1.0,
    taker_fee: float = 0.0005,
    k_vol_slip: float = 0.05,
    atr_arr: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Pessimistically simulate LONG and SHORT asymmetric-stop outcomes from each day ``t``.

    Args:
        day_indices: 1D array of bar indices ``t`` (typically daily 00:00Z rows).
        max_hold_h: Maximum hold horizon in hours (default ``168h = 7d``).
        max_bar_idx: Hard exclusive/inclusive ceiling bar index (inclusive! e.g.
            ``panel.pretrain_end_idx``) so NO label reads past the internal split boundary.

    Returns dict of arrays shaped ``(D, N)``:
        ``r_mult_long``, ``r_mult_short``: net R-multiple over ``<= max_hold_h`` (after entry,
            funding, and stressed SL/trail or normal exit costs).
        ``ret_24h_long_stopped``, ``ret_24h_short_stopped``: net 24h return with exact
            intrabar stop-out (and stressed exit cost if stopped within 24h).
        ``stopped_long_24h``, ``stopped_short_24h``: bool indicating stop triggered inside 24h.
        ``win_long``, ``win_short``: bool ``r_mult > 0``.
        ``valid_long``, ``valid_short``: bool valid full horizon available within ``max_bar_idx``.
        ``label_end_ts_ms``: int64 max timestamp read for each day row ``d`` (for purge audit).
    """
    t_len, n_sym = panel.close.shape
    if day_indices is None:
        day_indices = np.flatnonzero(panel.is_day_00)
    day_idxs = np.asarray(day_indices, dtype=np.int64)
    n_days = len(day_idxs)
    end_cap = (t_len - 1) if max_bar_idx is None else min(t_len - 1, int(max_bar_idx))

    atr = atr_arr if atr_arr is not None else compute_atr_same_epoch(panel, stop_cfg.atr_window, stop_cfg.atr_min_valid)
    p_fill = np.asarray(panel.p_fill, dtype=np.float64)
    open_ = np.asarray(panel.open_, dtype=np.float64)
    high = np.asarray(panel.high, dtype=np.float64)
    low = np.asarray(panel.low, dtype=np.float64)
    mark_c = np.asarray(panel.mark_close, dtype=np.float64)
    f_set = np.asarray(panel.funding_settles, dtype=bool)
    f_rate = np.asarray(panel.funding_event_rate, dtype=np.float64)
    cont_arr = np.asarray(panel.next_bar_contiguous_same_epoch, dtype=bool)
    hs_arr = np.asarray(panel.tier_half_spread_bps, dtype=np.float64)
    bs_arr = np.asarray(panel.tier_base_slip_bps, dtype=np.float64)
    s7_arr = np.asarray(panel.sigma_720, dtype=np.float64)
    ts_ms = np.asarray(panel.ts_ms, dtype=np.int64)

    r_long = np.full((n_days, n_sym), np.nan, dtype=np.float64)
    r_short = np.full((n_days, n_sym), np.nan, dtype=np.float64)
    ret24_long = np.full((n_days, n_sym), np.nan, dtype=np.float64)
    ret24_short = np.full((n_days, n_sym), np.nan, dtype=np.float64)
    stp24_long = np.zeros((n_days, n_sym), dtype=bool)
    stp24_short = np.zeros((n_days, n_sym), dtype=bool)
    win_long = np.zeros((n_days, n_sym), dtype=bool)
    win_short = np.zeros((n_days, n_sym), dtype=bool)
    valid_long = np.zeros((n_days, n_sym), dtype=bool)
    valid_short = np.zeros((n_days, n_sym), dtype=bool)
    label_end_ts = np.full(n_days, -1, dtype=np.int64)

    for d_i, t0 in enumerate(day_idxs):
        t0_i = int(t0)
        horizon_end = t0_i + max_hold_h
        if horizon_end > end_cap:
            continue
        label_end_ts[d_i] = int(ts_ms[horizon_end])
        h24 = min(t0_i + 24, horizon_end)

        for g in range(n_sym):
            entry_px = float(p_fill[t0_i, g])
            atr0 = float(atr[t0_i, g])
            if not (math.isfinite(entry_px) and entry_px > 0.0 and math.isfinite(atr0) and atr0 > 0.0):
                continue
            r_dist = stop_cfg.sl_atr_mult * atr0
            if r_dist <= 0.0:
                continue

            hs0 = float(hs_arr[t0_i, g])
            bs0 = float(bs_arr[t0_i, g])
            s70 = float(s7_arr[t0_i, g])
            c_entry, _, _, _ = compute_exit_cost_components(
                hs0, bs0, s70, cost_mult, stressed_stop=False, taker_fee=taker_fee, k_vol_slip=k_vol_slip
            )

            for side in (1, -1):
                stop_px = entry_px - r_dist if side == 1 else entry_px + r_dist
                tp_px = (
                    (entry_px + stop_cfg.tp_r_mult * r_dist if side == 1 else entry_px - stop_cfg.tp_r_mult * r_dist)
                    if stop_cfg.tp_r_mult is not None
                    else None
                )
                peak_fav = entry_px
                fund_cum_frac = 0.0  # drag signed for `side` (positive = cost)
                exited = False
                exit_px = entry_px
                exit_u = horizon_end
                exit_stressed = False
                ok_path = True

                r24_done = False
                r24_val = math.nan
                r24_stopped = False

                for u in range(t0_i + 1, horizon_end + 1):
                    if not cont_arr[u - 1, g]:
                        # Structural break: exit conservatively at last available price if past u-1
                        prev_px = float(p_fill[u - 1, g])
                        if math.isfinite(prev_px) and prev_px > 0.0:
                            exit_px = prev_px
                            exit_u = u - 1
                            exited = True
                        else:
                            ok_path = False
                        break

                    op = float(open_[u, g])
                    hi = float(high[u, g])
                    lo = float(low[u, g])
                    pf = float(p_fill[u, g])
                    if not (math.isfinite(op) and math.isfinite(hi) and math.isfinite(lo) and math.isfinite(pf) and pf > 0.0):
                        ok_path = False
                        break

                    # Conservative funding accrual before checking bar stop
                    if f_set[u, g]:
                        fr = float(f_rate[u, g])
                        mc = float(mark_c[u, g])
                        ref = mc if (math.isfinite(mc) and mc > 0.0) else pf
                        if math.isfinite(fr) and ref > 0.0:
                            fund_cum_frac += side * (ref / entry_px) * fr

                    # 1. Check stop hit FIRST (SL always wins same-bar ties vs TP)
                    hit_sl = (lo <= stop_px) if side == 1 else (hi >= stop_px)
                    if hit_sl:
                        exit_px = min(op, stop_px) if side == 1 else max(op, stop_px)
                        exit_u = u
                        exit_stressed = True
                        exited = True
                        break

                    # 2. Check TP cap (conservative exact level, no favorable gap)
                    if tp_px is not None:
                        hit_tp = (hi >= tp_px) if side == 1 else (lo <= tp_px)
                        if hit_tp:
                            exit_px = tp_px
                            exit_u = u
                            exit_stressed = False
                            exited = True
                            break

                    # 3. Record 24h snapshot if not yet exited
                    if u == h24 and not r24_done:
                        c_u_n, _, _, _ = compute_exit_cost_components(
                            float(hs_arr[u, g]) if math.isfinite(hs_arr[u, g]) else hs0,
                            float(bs_arr[u, g]) if math.isfinite(bs_arr[u, g]) else bs0,
                            float(s7_arr[u, g]) if math.isfinite(s7_arr[u, g]) else s70,
                            cost_mult, stressed_stop=False, taker_fee=taker_fee, k_vol_slip=k_vol_slip,
                        )
                        gross_24 = side * (pf - entry_px) / entry_px
                        r24_val = gross_24 - fund_cum_frac - c_entry - c_u_n * (pf / entry_px)
                        r24_done = True

                    # 4. Update peak_fav & tighten stop monotonically AFTER checking bar stop
                    if side == 1:
                        if hi > peak_fav:
                            peak_fav = hi
                        if (peak_fav - entry_px) >= stop_cfg.breakeven_r * r_dist:
                            atr_u = float(atr[u, g]) if math.isfinite(atr[u, g]) and atr[u, g] > 0.0 else atr0
                            be_px = entry_px + stop_cfg.breakeven_offset_r * r_dist
                            tr_px = peak_fav - stop_cfg.trail_atr_mult * atr_u
                            stop_px = max(stop_px, be_px, tr_px)
                    else:
                        if lo < peak_fav:
                            peak_fav = lo
                        if (entry_px - peak_fav) >= stop_cfg.breakeven_r * r_dist:
                            atr_u = float(atr[u, g]) if math.isfinite(atr[u, g]) and atr[u, g] > 0.0 else atr0
                            be_px = entry_px - stop_cfg.breakeven_offset_r * r_dist
                            tr_px = peak_fav + stop_cfg.trail_atr_mult * atr_u
                            stop_px = min(stop_px, be_px, tr_px)

                if not ok_path:
                    continue

                if not exited:
                    exit_px = float(p_fill[horizon_end, g])
                    exit_u = horizon_end
                    exit_stressed = False

                c_ex, _, _, _ = compute_exit_cost_components(
                    float(hs_arr[exit_u, g]) if math.isfinite(hs_arr[exit_u, g]) else hs0,
                    float(bs_arr[exit_u, g]) if math.isfinite(bs_arr[exit_u, g]) else bs0,
                    float(s7_arr[exit_u, g]) if math.isfinite(s7_arr[exit_u, g]) else s70,
                    cost_mult, stressed_stop=exit_stressed, taker_fee=taker_fee, k_vol_slip=k_vol_slip,
                )
                gross_frac = side * (exit_px - entry_px) / entry_px
                net_frac = gross_frac - fund_cum_frac - c_entry - c_ex * (exit_px / entry_px)
                r_mult_val = net_frac * (entry_px / r_dist)

                # If exited within 24h, exact 24h return IS the stopped/TP exit return (no further holding!)
                if not r24_done:
                    r24_val = net_frac
                    r24_stopped = exit_stressed

                if side == 1:
                    r_long[d_i, g] = r_mult_val
                    ret24_long[d_i, g] = r24_val
                    stp24_long[d_i, g] = r24_stopped
                    win_long[d_i, g] = r_mult_val > 0.0
                    valid_long[d_i, g] = True
                else:
                    r_short[d_i, g] = r_mult_val
                    ret24_short[d_i, g] = r24_val
                    stp24_short[d_i, g] = r24_stopped
                    win_short[d_i, g] = r_mult_val > 0.0
                    valid_short[d_i, g] = True

    return {
        "r_mult_long": r_long,
        "r_mult_short": r_short,
        "ret_24h_long_stopped": ret24_long,
        "ret_24h_short_stopped": ret24_short,
        "stopped_long_24h": stp24_long,
        "stopped_short_24h": stp24_short,
        "win_long": win_long,
        "win_short": win_short,
        "valid_long": valid_long,
        "valid_short": valid_short,
        "label_end_ts_ms": label_end_ts,
    }
