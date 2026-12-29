"""Phase 18 tournament arm (issue #16): narrow-stop breakout after compression.

Separate strategy, NOT a stop added to K1. 8 preregistered variants (see
research/phase18/TOURNAMENT.md, committed before any run): liquidity set
(TOP10/TOP30) x initial stop (0.5x/1.0x ATR24) x exit (trail-only / 3R target).

Pure functions here take plain numpy arrays so the whole loop is unit-testable
without the panel. The driver (research/phase18/measure_tournament.py) builds
the daily/hourly arrays from panel_v3 and replays trades on the real 1-minute
bars (stop checked minute by minute; same minute stop+target -> stop first).

Costs reuse trade.risk.costs.compute_exit_cost_components exactly (panel tiers,
stressed slippage on stop/trail exits). Funding accrual mirrors
trade.risk.stops.compute_asymmetric_barrier_labels: side * (mark/entry) * rate.

Research code only: no orders, no keys, nothing dated >= 2025-01-01.
LIVE_ORDERS_DISABLED stays True.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

SEALED_CUTOFF_MS: int = 1_735_689_600_000  # 2025-01-01T00:00:00Z
SQUEEZE_RATIO: float = 0.70
MIN_TRADES_FOR_PASS: int = 20
MAX_HOLD_MIN: int = 14 * 24 * 60  # 14 days
DAY_MS: int = 86_400_000
MIN_MS: int = 60_000


@dataclass(frozen=True)
class Variant:
    """One preregistered tournament variant."""

    vid: str
    top_n: int  # liquidity set: rank_top30 in [1, top_n]
    stop_mult: float  # initial stop distance = stop_mult * ATR0
    tp_r: float | None  # fixed target in R units; None = trail-only


VARIANTS: tuple[Variant, ...] = (
    Variant("T16-TOP10-S05-TRAIL", 10, 0.5, None),
    Variant("T16-TOP10-S05-TP3", 10, 0.5, 3.0),
    Variant("T16-TOP10-S10-TRAIL", 10, 1.0, None),
    Variant("T16-TOP10-S10-TP3", 10, 1.0, 3.0),
    Variant("T16-TOP30-S05-TRAIL", 30, 0.5, None),
    Variant("T16-TOP30-S05-TP3", 30, 0.5, 3.0),
    Variant("T16-TOP30-S10-TRAIL", 30, 1.0, None),
    Variant("T16-TOP30-S10-TP3", 30, 1.0, 3.0),
)


def assert_before_seal(ts_ms: np.ndarray, context: str = "phase18.tournament") -> None:
    arr = np.asarray(ts_ms, dtype=np.int64)
    if arr.size and int(arr.max()) >= SEALED_CUTOFF_MS:
        raise RuntimeError(f"Sealed data reached in {context}: max ts >= 2025-01-01.")


# --------------------------------------------------------------------------
# Daily compression + breakout signals (causal; decision uses days < d only)
# --------------------------------------------------------------------------

def daily_ohlc(
    ts_ms: np.ndarray,
    open_: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    present: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Aggregate hourly rows to UTC daily bars. Returns (day_starts, H, L, C, valid, day_idx).

    hour rows are indexed by row; a day is valid when >= 18 of its hourly rows are
    present with finite positive OHLC. Days with < 18 valid hours are invalid and
    never used for signals (their H/L/C are NaN).
    """
    ts = np.asarray(ts_ms, dtype=np.int64)
    day_id = ts // DAY_MS
    uniq, inv = np.unique(day_id, return_inverse=True)
    n_days = len(uniq)
    n_sym = close.shape[1]
    ok = present & np.isfinite(open_) & np.isfinite(high) & np.isfinite(low) & np.isfinite(close) & (close > 0)
    H = np.full((n_days, n_sym), np.nan)
    L = np.full((n_days, n_sym), np.nan)
    C = np.full((n_days, n_sym), np.nan)
    hours = np.zeros((n_days, n_sym), dtype=np.int64)
    day_start_ms = uniq * DAY_MS
    # hours per day along axis 0
    for block in range(0, n_days):
        pass  # replaced by vectorised path below
    # Vectorised: sort by (day, sym) is already time-major; use group max/min via loops over days (days ~1800, cheap)
    for d in range(n_days):
        rows = inv == d
        if not rows.any():
            continue
        sub_ok = ok[rows]
        hours[d] = sub_ok.sum(axis=0)
        h = np.where(sub_ok, high[rows], np.nan)
        l = np.where(sub_ok, low[rows], np.nan)
        with np.errstate(all="ignore"):
            H[d] = np.nanmax(h, axis=0) if h.shape[0] else np.nan
            L[d] = np.nanmin(l, axis=0) if l.shape[0] else np.nan
        # close = last valid close of the day (rows are chronological)
        cl = np.where(sub_ok, close[rows], np.nan)
        # last non-nan per column
        idx = np.where(~np.isnan(cl), np.arange(cl.shape[0])[:, None], -1)
        last = idx.max(axis=0)
        C[d] = np.where(last >= 0, cl[np.maximum(last, 0), np.arange(n_sym)], np.nan)
    valid = hours >= 18
    H = np.where(valid, H, np.nan); L = np.where(valid, L, np.nan); C = np.where(valid, C, np.nan)
    H = np.where(np.isfinite(H) & (H > 0), H, np.nan)
    L = np.where(np.isfinite(L) & (L > 0), L, np.nan)
    C = np.where(np.isfinite(C) & (C > 0), C, np.nan)
    valid = valid & np.isfinite(H) & np.isfinite(L) & np.isfinite(C) & (H >= L)
    return day_start_ms, H, L, C, valid, inv


def compression_range(H: np.ndarray, L: np.ndarray, valid: np.ndarray, window: int = 20) -> np.ndarray:
    """R_w(d) = log(max H over [d-w, d-1] / min L over [d-w, d-1]); all w days must be valid."""
    n_days, n_sym = H.shape
    R = np.full((n_days, n_sym), np.nan)
    for d in range(window, n_days):
        seg_v = valid[d - window:d]
        if seg_v.all(axis=0).any():
            hi = np.nanmax(np.where(seg_v, H[d - window:d], np.nan), axis=0)
            lo = np.nanmin(np.where(seg_v, L[d - window:d], np.nan), axis=0)
            ok = seg_v.all(axis=0) & np.isfinite(hi) & np.isfinite(lo) & (hi > 0) & (lo > 0) & (hi >= lo)
            R[d] = np.where(ok, np.log(hi / lo), np.nan)
    return R


def squeeze_mask(R: np.ndarray, lookback: int = 120, ratio: float = SQUEEZE_RATIO, need: int = 60) -> np.ndarray:
    """squeeze(d) = R(d) finite and R(d) <= ratio * median(R[d-lookback:d]) (causal)."""
    n_days, n_sym = R.shape
    out = np.zeros((n_days, n_sym), dtype=bool)
    for d in range(n_days):
        lo = max(0, d - lookback)
        seg = R[lo:d]
        if seg.shape[0] < need:
            continue
        cnt = np.isfinite(seg).sum(axis=0)
        with np.errstate(all="ignore"):
            med = np.nanmedian(seg, axis=0)
        out[d] = np.isfinite(R[d]) & (cnt >= need) & np.isfinite(med) & (med > 0) & (R[d] <= ratio * med)
    return out


def breakout_signals(
    H: np.ndarray, L: np.ndarray, C: np.ndarray, valid: np.ndarray, squeeze: np.ndarray, window: int = 20
) -> tuple[np.ndarray, np.ndarray]:
    """Return (long_mask, short_mask) at decision day d, using only days <= d-1.

    Prior range = the `window` days BEFORE the breakout day, i.e. rows
    [d-1-window, d-1). Long: squeezed at d-1, C[d-1] > max H over that prior
    range, and C[d-1] > C[d-1-window]. Short mirrored. All window+1 days
    (prior range + breakout day) must be valid. (Including the breakout day's
    own high would make C > max H impossible, since C <= H by definition.)
    """
    n_days, n_sym = H.shape
    longs = np.zeros((n_days, n_sym), dtype=bool)
    shorts = np.zeros((n_days, n_sym), dtype=bool)
    for d in range(window + 1, n_days):
        seg_v = valid[d - 1 - window:d - 1]
        allv = seg_v.all(axis=0) & valid[d - 1]
        with np.errstate(all="ignore"):
            hi = np.nanmax(np.where(seg_v, H[d - 1 - window:d - 1], np.nan), axis=0)
            lo = np.nanmin(np.where(seg_v, L[d - 1 - window:d - 1], np.nan), axis=0)
        prev_c = C[d - 1 - window]
        base = (
            allv & squeeze[d - 1] & np.isfinite(prev_c)
            & np.isfinite(hi) & np.isfinite(lo)
        )
        c1 = C[d - 1]
        longs[d] = base & np.isfinite(c1) & (c1 > hi) & (c1 > prev_c)
        shorts[d] = base & np.isfinite(c1) & (c1 < lo) & (c1 < prev_c)
    # Both cannot trigger (hi>=lo, c1 beyond both ends impossible), but be explicit:
    both = longs & shorts
    longs = longs & ~both
    shorts = shorts & ~both
    return longs, shorts


# --------------------------------------------------------------------------
# 1-minute trade replay (stop first in the same minute; gap-aware fills)
# --------------------------------------------------------------------------

def replay_trade_1m(
    *,
    side: int,
    entry_px: float,
    entry_ms: int,
    atr0: float,
    stop_mult: float,
    tp_r: float | None,
    minute_ts: np.ndarray,
    minute_open: np.ndarray,
    minute_high: np.ndarray,
    minute_low: np.ndarray,
    minute_close: np.ndarray,
    funding_events: list[tuple[int, float, float]],  # (ts_ms, mark_close, rate) settled in (entry, exit]
    entry_cost_frac: float,
    normal_exit_cost_frac_at: object,  # callable(exit_px, ts_ms) -> frac, normal costs
    stressed_exit_cost_frac_at: object,  # callable(exit_px, ts_ms) -> frac, stressed costs
    max_hold_min: int = MAX_HOLD_MIN,
) -> dict:
    """Replay one trade on 1-minute bars. Returns exit info; net recomputed by caller.

    Order per minute (mirrors stops.py): funding accrual, stop check, target check,
    peak update (trailing/breakeven tighten AFTER the bar's stop check).
    """
    r_dist = stop_mult * atr0
    if not (math.isfinite(entry_px) and entry_px > 0 and math.isfinite(r_dist) and r_dist > 0):
        raise ValueError("bad entry/ATR for replay")
    stop_px = entry_px - r_dist if side == 1 else entry_px + r_dist
    tp_px = None if tp_r is None else (entry_px + tp_r * r_dist if side == 1 else entry_px - tp_r * r_dist)
    peak_fav = entry_px
    be_armed = False
    ts = np.asarray(minute_ts, dtype=np.int64)
    op = np.asarray(minute_open, dtype=np.float64)
    hi = np.asarray(minute_high, dtype=np.float64)
    lo = np.asarray(minute_low, dtype=np.float64)
    cl = np.asarray(minute_close, dtype=np.float64)
    end_ms = entry_ms + max_hold_min * MIN_MS
    # minutes strictly after entry minute, up to hold cap and seal
    idx = np.flatnonzero((ts > entry_ms) & (ts < end_ms) & (ts < SEALED_CUTOFF_MS))
    fund = sorted(funding_events)
    fund_i = 0
    fund_frac = 0.0

    def accrue(upto_exclusive_ms: int) -> None:
        nonlocal fund_i, fund_frac
        while fund_i < len(fund) and fund[fund_i][0] < upto_exclusive_ms:
            _, mk, rate = fund[fund_i]
            ref = mk if (math.isfinite(mk) and mk > 0) else entry_px
            fund_frac += side * (ref / entry_px) * rate
            fund_i += 1

    exit_px = None
    exit_ms = None
    reason = None
    stressed = False
    last_close = entry_px
    last_ms = entry_ms
    for i in idx:
        t = int(ts[i])
        o, h, l, c = float(op[i]), float(hi[i]), float(lo[i]), float(cl[i])
        if not (math.isfinite(o) and math.isfinite(h) and math.isfinite(l) and math.isfinite(c)):
            break  # corrupt minute: stop replay here, exit at last known close (counted as seal_end-like)
        last_close = c
        last_ms = t
        accrue(t + MIN_MS)  # funding settled at/before this minute's close
        # 1) stop first (same-minute tie -> stop wins)
        hit_sl = (l <= stop_px) if side == 1 else (h >= stop_px)
        if hit_sl:
            exit_px = min(o, stop_px) if side == 1 else max(o, stop_px)
            exit_ms = t
            reason = "stop"
            stressed = True
            break
        # 2) fixed target (exact level, no favourable gap)
        if tp_px is not None:
            hit_tp = (h >= tp_px) if side == 1 else (l <= tp_px)
            if hit_tp:
                exit_px = tp_px
                exit_ms = t
                reason = "target"
                stressed = False
                break
        # 3) peak update + breakeven/trail tighten AFTER stop check
        if side == 1:
            if h > peak_fav:
                peak_fav = h
            if not be_armed and (peak_fav - entry_px) >= 1.0 * r_dist:
                be_armed = True
            if be_armed:
                be_px = entry_px + 0.15 * r_dist
                tr_px = peak_fav - 2.5 * atr0
                stop_px = max(stop_px, be_px, tr_px)
        else:
            if l < peak_fav:
                peak_fav = l
            if not be_armed and (entry_px - peak_fav) >= 1.0 * r_dist:
                be_armed = True
            if be_armed:
                be_px = entry_px - 0.15 * r_dist
                tr_px = peak_fav + 2.5 * atr0
                stop_px = min(stop_px, be_px, tr_px)
    if exit_px is None:
        # hold cap reached, minutes ran out, or corrupt minute: exit at last close
        exit_px = last_close
        exit_ms = last_ms
        reason = "timeout" if len(idx) and int(ts[idx[-1]]) >= end_ms - MIN_MS else "data_end"
        stressed = False
        accrue(int(exit_ms) + MIN_MS)
    else:
        accrue(int(exit_ms) + MIN_MS)
    cost_fn = stressed_exit_cost_frac_at if stressed else normal_exit_cost_frac_at
    exit_cost = float(cost_fn(exit_px, int(exit_ms))) * (exit_px / entry_px)
    gross = side * (exit_px - entry_px) / entry_px
    net = gross - fund_frac - entry_cost_frac - exit_cost
    return {
        "exit_px": float(exit_px),
        "exit_ms": int(exit_ms),
        "reason": reason,
        "stressed": bool(stressed),
        "gross_frac": float(gross),
        "funding_frac": float(fund_frac),
        "entry_cost_frac": float(entry_cost_frac),
        "exit_cost_frac": float(exit_cost),
        "net_frac": float(net),
        "r_mult": float(net * (entry_px / r_dist)),
        "hold_min": float((int(exit_ms) - int(entry_ms)) / MIN_MS),
        "r_dist": float(r_dist),
        "stop_px_at_exit": float(stop_px),
    }


# --------------------------------------------------------------------------
# Aggregation / verdict
# --------------------------------------------------------------------------

def summarize_trades(net_fracs: np.ndarray, *, cost2_fracs: np.ndarray | None = None) -> dict:
    """Expectancy stats. cost2_fracs defaults to net_fracs (caller passes 2x series)."""
    r = np.asarray(net_fracs, dtype=np.float64)
    r2 = r if cost2_fracs is None else np.asarray(cost2_fracs, dtype=np.float64)
    if r.size == 0:
        return {
            "n": 0, "win_rate": float("nan"), "mean_bps": float("nan"), "median_bps": float("nan"),
            "total_pct": float("nan"), "mean_cost2_bps": float("nan"), "total_cost2_pct": float("nan"),
            "ex_top5_cost2_total_pct": float("nan"), "payoff_ratio": float("nan"),
            "best_bps": float("nan"), "worst_bps": float("nan"),
        }
    wins = r[r > 0]; losses = r[r < 0]
    payoff = float(wins.mean() / abs(losses.mean())) if wins.size and losses.size and losses.mean() < 0 else float("nan")
    srt2 = np.sort(r2)
    ex5 = float(srt2[:-5].sum() * 100.0) if r2.size > 5 else float("nan")
    return {
        "n": int(r.size),
        "win_rate": float((r > 0).mean()),
        "mean_bps": float(r.mean() * 1e4),
        "median_bps": float(np.median(r) * 1e4),
        "total_pct": float(r.sum() * 100.0),
        "mean_cost2_bps": float(r2.mean() * 1e4),
        "total_cost2_pct": float(r2.sum() * 100.0),
        "ex_top5_cost2_total_pct": ex5,
        "payoff_ratio": payoff,
        "best_bps": float(r.max() * 1e4),
        "worst_bps": float(r.min() * 1e4),
        "mean_cost2_frac": float(r2.mean()),
    }


def pass_verdict(summary: dict) -> tuple[bool, str]:
    """PASS iff n>=20 AND 2x-cost mean>0 AND 2x-cost total ex-top5>0. INSUFFICIENT if n<20."""
    n = int(summary.get("n", 0))
    if n < MIN_TRADES_FOR_PASS:
        return False, "INSUFFICIENT"
    m2 = summary.get("mean_cost2_frac", float("nan"))
    ex5 = summary.get("ex_top5_cost2_total_pct", float("nan"))
    ok = math.isfinite(m2) and m2 > 0 and math.isfinite(ex5) and ex5 > 0
    return bool(ok), ("PASS" if ok else "FAIL")


def any_pass(results: list[dict]) -> bool:
    return any(bool(r.get("passed")) for r in results)
