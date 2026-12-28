"""Read-only shadow/paper-trading engine (NEVER places live orders)."""

from __future__ import annotations

import inspect
import json
import math
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from trade.config import (
    DEFAULT_PAPER_DIR,
    LIVE_ORDERS_DISABLED,
    AccountConfig,
    CostConfig,
    RiskConfig,
    StrategyConfig,
)
from trade.data.binance_public import BinanceGeoBlockedError, BinancePublicClient
from trade.portfolio.covariance import HOURS_PER_YEAR, SIGMA_ANN_FLOOR_DEFAULT, estimate_shrunk_covariance_ann
from trade.portfolio.rounding import SymbolSpec, round_portfolio_gmax
from trade.portfolio.sizing import apply_exec_slice, compute_no_trade_buffer, vol_norm_weights
from trade.risk.breaker import DailyLossBreaker
from trade.risk.costs import compute_exit_cost_components
from trade.risk.margin import check_cross_margin_liquidation, symbol_mmr
from trade.risk.stops import compute_cppi_mult, enforce_net_beta_cap
from trade.signals.e6_tsmom import compute_e6_scalar

HOUR_MS: int = 3_600_000
MINUTE_MS: int = 60_000
DAY_MS: int = 86_400_000
MAX_STALE_BAR_MS: int = 2 * HOUR_MS  # latest closed 1h bar must be within 2h of ref_ms
LATE_RUN_GRACE_MS: int = 15 * MINUTE_MS  # > 01:15 UTC triggers historical 01:05 UTC 1m open pricing
LATE_PRICE_OFFSET_MS: int = 5 * MINUTE_MS  # 01:05 UTC 1m kline open matches P_bar delay

# Sealed Final slice ends 2026-11-30 23:59:59 UTC. All live paper queries are strictly >= 2026-12-01 00:00 UTC.
LIVE_MIN_START_MS: int = int(datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
# Binance returns the OLDEST `limit` rows from startTime, so funding is read in
# 1000-row pages (the endpoint maximum) across the whole accrual window.
FUNDING_FETCH_LIMIT: int = 1000
# Carry-signal lookback. Accrual reaches further back to last_step_ms after an
# outage, so settlements older than this window are never dropped (#20).
FUNDING_CARRY_WINDOW_MS: int = 240 * HOUR_MS
# First permitted live paper step: 2027-01-04 01:05 UTC (evaluates closed 2027-01-04 00:00 UTC bar at ref_ms=01:00 UTC).
FIRST_LIVE_STEP_MS: int = int(datetime(2027, 1, 4, 1, 5, tzinfo=timezone.utc).timestamp() * 1000)

# Only families with true live scalar implementations in this engine (Phase 15/16 allowlist).
PAPER_SUPPORTED_FAMILIES: frozenset[str] = frozenset(
    {"e6", "n4_btcspill", "s1_e6_btc", "k1_c3_house_static", "k1v2_adaptive_carry"}
)


def pin_ref_ms_to_daily_0100_utc(now_ms: int) -> int:
    """Pin wall-clock timestamp to the 01:00:00 UTC close of that UTC day's 00:00 UTC bar."""
    day_start = (int(now_ms) // DAY_MS) * DAY_MS
    ref_0100 = day_start + HOUR_MS
    if int(now_ms) < ref_0100:
        raise ValueError(
            f"Daily 00:00 UTC bar has not closed yet at {datetime.fromtimestamp(now_ms / 1000.0, tz=timezone.utc).isoformat()}; "
            "expected execution at or after 01:00 UTC (scheduled 01:05 UTC)."
        )
    return ref_0100


def _tier_spread_and_slip_for_rank(symbol: str, rank_1based: int | None) -> tuple[float, float]:
    """Match MarketPanel's rank-based (half_spread_bps, base_slip_bps) tiers."""
    sym = symbol.upper()
    if sym in ("BTCUSDT", "ETHUSDT"):
        return 0.25, 1.00
    if rank_1based is not None and 3 <= int(rank_1based) <= 15:
        return 1.00, 2.00
    return 2.00, 2.00


def _select_live_universe(
    tickers_df: pd.DataFrame,
    specs: dict[str, SymbolSpec],
    account: AccountConfig,
) -> tuple[list[str], dict[str, int]]:
    """Select causal live universe purely by trailing 24h quoteVolume; return (symbols, 1-based rank map)."""
    elig_rows: list[tuple[str, int]] = []
    has_rank = "rank_top30" in tickers_df.columns
    for idx, row in tickers_df.iterrows():
        s = str(row["symbol"])
        if s not in specs:
            continue
        rk = int(row["rank_top30"]) if (has_rank and pd.notna(row["rank_top30"]) and int(row["rank_top30"]) > 0) else (len(elig_rows) + 1)
        elig_rows.append((s, rk))
    if account.universe == "alt5_pit_nosurv":
        filtered = [(s, rk) for s, rk in elig_rows if s not in ("BTCUSDT", "ETHUSDT")][:5]
        return [s for s, _ in filtered], {s: rk for s, rk in filtered}
    top30 = elig_rows[:30]
    return [s for s, _ in top30], {s: rk for s, rk in top30}


def _compute_coin_stats(df_klines: pd.DataFrame, *, ref_ms: int) -> dict[str, Any] | None:
    """Compute strictly causal, staleness-checked closed-bar stats matching MarketPanel exactly."""
    if df_klines is None or len(df_klines) == 0:
        return None
    df = df_klines.sort_values("open_time").drop_duplicates(subset=["open_time"], keep="last")
    df = df[df["close_time"] < int(ref_ms)]
    if len(df) == 0:
        return None

    last_open_ms = int(df["open_time"].iloc[-1])
    last_close_ms = int(df["close_time"].iloc[-1])
    if (int(ref_ms) - last_close_ms) > MAX_STALE_BAR_MS:
        return None

    # Build exact 721-hour grid ending at last_open_ms so gap/active rules match MarketPanel
    grid_open = np.arange(last_open_ms - 720 * HOUR_MS, last_open_ms + HOUR_MS, HOUR_MS, dtype=np.int64)
    grid_len = len(grid_open)  # 721

    sub = df[df["open_time"] >= grid_open[0]]
    open_t = sub["open_time"].to_numpy(dtype=np.int64)
    pos = (open_t - grid_open[0]) // HOUR_MS
    in_bounds = (pos >= 0) & (pos < grid_len) & ((open_t - grid_open[0]) % HOUR_MS == 0)
    pos = pos[in_bounds]
    sub_arr = sub.iloc[np.flatnonzero(in_bounds)]

    present = np.zeros(grid_len, dtype=bool)
    op = np.full(grid_len, np.nan, dtype=np.float64)
    hi = np.full(grid_len, np.nan, dtype=np.float64)
    lo = np.full(grid_len, np.nan, dtype=np.float64)
    cl = np.full(grid_len, np.nan, dtype=np.float64)
    vol = np.full(grid_len, np.nan, dtype=np.float64)
    is_frozen = np.zeros(grid_len, dtype=bool)

    present[pos] = True
    op[pos] = sub_arr["open"].to_numpy(dtype=np.float64)
    hi[pos] = sub_arr["high"].to_numpy(dtype=np.float64)
    lo[pos] = sub_arr["low"].to_numpy(dtype=np.float64)
    cl[pos] = sub_arr["close"].to_numpy(dtype=np.float64)
    vol[pos] = sub_arr["volume"].to_numpy(dtype=np.float64)
    if "is_frozen" in sub_arr.columns:
        is_frozen[pos] = sub_arr["is_frozen"].to_numpy(dtype=bool)
    else:
        is_frozen[pos] = ~(np.isfinite(vol[pos]) & (vol[pos] > 0.0))

    active_nf = present & (~is_frozen) & np.isfinite(cl) & (cl > 0.0)
    if not active_nf[-1]:
        return None

    with np.errstate(divide="ignore", invalid="ignore"):
        log_c = np.where(active_nf, np.log(cl), np.nan)

    r_1h = np.full(grid_len - 1, np.nan, dtype=np.float64)
    valid_1h = active_nf[1:] & active_nf[:-1]
    r_1h[valid_1h] = log_c[1:][valid_1h] - log_c[:-1][valid_1h]

    fin_r = r_1h[np.isfinite(r_1h)]
    if len(fin_r) < 168:
        return None
    sig720 = float(np.std(fin_r, ddof=1))
    if not (math.isfinite(sig720) and sig720 > 0.0):
        return None
    sig_ann = max(sig720 * math.sqrt(HOURS_PER_YEAR), SIGMA_ANN_FLOOR_DEFAULT)

    def _lag_ret(lag: int) -> float | None:
        if not (active_nf[-1] and active_nf[-1 - lag]):
            return None
        act_cnt = int(np.sum(active_nf[grid_len - lag : grid_len]))
        if act_cnt < int(math.ceil(0.80 * lag)):
            return None
        val = float(log_c[-1] - log_c[-1 - lag])
        return val if math.isfinite(val) else None

    r_72 = _lag_ret(72)
    r_168 = _lag_ret(168)
    r_336 = _lag_ret(336)
    r_720 = _lag_ret(720)
    if r_72 is None or r_168 is None or r_336 is None or r_720 is None:
        return None

    s_e6 = compute_e6_scalar(r_72, r_168, r_336, r_720, sig720)
    if not math.isfinite(s_e6):
        return None

    # Same-epoch ATR_24 (window=24, min_valid=18) matching trade.risk.stops.compute_atr_same_epoch
    act_ohlc = active_nf & np.isfinite(hi) & np.isfinite(lo)
    hl = np.maximum(hi - lo, 0.0)
    tr = np.full(grid_len, np.nan, dtype=np.float64)
    if act_ohlc[0]:
        tr[0] = hl[0]
    same_prev = act_ohlc[1:] & act_ohlc[:-1]
    tr_full = np.maximum(hl[1:], np.maximum(np.abs(hi[1:] - cl[:-1]), np.abs(lo[1:] - cl[:-1])))
    tr[1:] = np.where(same_prev, tr_full, np.where(act_ohlc[1:], hl[1:], np.nan))
    tr_24 = tr[-24:]
    tr_ok = act_ohlc[-24:] & np.isfinite(tr_24)
    atr24 = float(np.mean(tr_24[tr_ok])) if int(np.sum(tr_ok)) >= 18 else float("nan")

    return {
        "close": float(cl[-1]),
        "sigma_720": sig720,
        "sigma_ann": sig_ann,
        "r_72": r_72,
        "r_168": r_168,
        "r_336": r_336,
        "r_720": r_720,
        "r_series": pd.Series(r_1h, index=grid_open[1:]),
        "open_times_168": grid_open[-168:],
        "active_168": active_nf[-168:],
        "s_e6": s_e6,
        "atr24": atr24,
        "last_open_ms": last_open_ms,
        "last_close_ms": last_close_ms,
    }


def _n4_trend_signal(st: dict[str, Any], btc_st: dict[str, Any]) -> float | None:
    """Live N4 spillover signal for one coin (exact formula of signals/n4_btcspill.py)."""
    aligned = pd.concat([btc_st["r_series"], st["r_series"]], axis=1, join="inner").dropna()
    if len(aligned) < 168:
        return None
    x = aligned.iloc[:, 0].to_numpy(dtype=np.float64)
    y = aligned.iloc[:, 1].to_numpy(dtype=np.float64)
    xm = x - float(np.mean(x))
    ym = y - float(np.mean(y))
    denom = max(float(np.var(x, ddof=1)), 1e-8)
    cov_xy = float(np.sum(xm * ym) / max(len(x) - 1, 1))
    beta = float(np.clip(cov_xy / denom, 0.0, 2.5))
    rho_p = float(np.clip(beta * btc_st["sigma_720"] / max(st["sigma_720"], 1e-8), 0.0, 1.0))
    g72 = math.tanh((beta * btc_st["r_72"] - st["r_72"]) / (st["sigma_720"] * math.sqrt(72.0)))
    s_raw = 0.55 * float(st["s_e6"]) + 0.30 * rho_p * float(btc_st["s_e6"]) + 0.15 * g72
    k_corr = 1.0 - 0.50 * (rho_p - 0.75) / 0.25 if (s_raw > 0.0 and btc_st["s_e6"] < 0.0 and rho_p > 0.75) else 1.0
    return float(np.clip(k_corr * s_raw, -1.0, 1.0))


def _hourly_funding_per_h(
    fdf: pd.DataFrame | None,
    open_times_168: np.ndarray,
    ref_ms: int,
) -> np.ndarray:
    """Reconstruct exact hourly forward-filled funding_per_h on the 168h bar grid."""
    out = np.full(len(open_times_168), np.nan, dtype=np.float64)
    if fdf is None or len(fdf) == 0 or "fundingTime" not in fdf.columns:
        return out
    d = fdf.sort_values("fundingTime").drop_duplicates(subset=["fundingTime"], keep="last")
    d = d[d["fundingTime"] <= int(ref_ms)]
    if len(d) == 0:
        return out
    times = d["fundingTime"].to_numpy(dtype=np.int64)
    rates = d["fundingRate"].to_numpy(dtype=np.float64)
    if "fundingIntervalHours" in d.columns:
        intervals = d["fundingIntervalHours"].to_numpy(dtype=np.float64)
    else:
        diffs_h = np.diff(times) / float(HOUR_MS) if len(times) > 1 else np.array([], dtype=np.float64)
        # Round near-integer settlement intervals (1h, 2h, 4h, 8h) to avoid ms jitter
        diffs_h = np.where((diffs_h > 0.0) & np.isfinite(diffs_h), np.maximum(np.round(diffs_h), 1.0), 8.0)
        first_iv = float(diffs_h[0]) if len(diffs_h) > 0 else 8.0
        intervals = np.concatenate([[first_iv], diffs_h])
    per_h = np.where((intervals > 0.0) & np.isfinite(intervals) & np.isfinite(rates), rates / intervals, np.nan)

    bar_close = open_times_168 + HOUR_MS
    pos = np.searchsorted(times, bar_close, side="right") - 1
    valid = pos >= 0
    if np.any(valid):
        p_v = pos[valid]
        age_h = (bar_close[valid] - times[p_v]) / float(HOUR_MS)
        # Match panel builder's staleness cutoff: expire forward-filled rate once age > 1.5 * interval_h
        fresh = age_h <= (1.5 * intervals[p_v])
        vals = np.where(fresh, per_h[p_v], np.nan)
        out[valid] = vals
    return out


def _fund_roll168(
    fdf: pd.DataFrame | None,
    ref_ms: int,
    *,
    open_times_168: np.ndarray | None = None,
    active_168: np.ndarray | None = None,
) -> float:
    """Causal 168h rolling mean of hourly funding_per_h matching CrossSectionalCarrySignal."""
    if open_times_168 is None:
        last_open = ((int(ref_ms) - HOUR_MS) // HOUR_MS) * HOUR_MS
        open_times_168 = np.arange(last_open - 167 * HOUR_MS, last_open + HOUR_MS, HOUR_MS, dtype=np.int64)
    fph = _hourly_funding_per_h(fdf, open_times_168, ref_ms)
    mask = np.isfinite(fph)
    if active_168 is not None:
        mask = mask & active_168
    if int(np.sum(mask)) < 56:  # ceil(168 / 3)
        return float("nan")
    v = float(np.mean(fph[mask]))
    return v if math.isfinite(v) else float("nan")


def _prem_roll168(
    pdf: pd.DataFrame | None,
    ref_ms: int,
    *,
    open_times_168: np.ndarray | None = None,
    active_168: np.ndarray | None = None,
) -> float:
    """Causal 168h rolling mean of clipped premium_close matching CrossSectionalCarrySignal."""
    if pdf is None or len(pdf) == 0 or "premium_close" not in pdf.columns:
        return float("nan")
    d = pdf.sort_values("open_time").drop_duplicates(subset=["open_time"], keep="last")
    d = d[d["open_time"] + HOUR_MS <= int(ref_ms)]
    if len(d) == 0:
        return float("nan")
    if open_times_168 is None:
        last_open = ((int(ref_ms) - HOUR_MS) // HOUR_MS) * HOUR_MS
        open_times_168 = np.arange(last_open - 167 * HOUR_MS, last_open + HOUR_MS, HOUR_MS, dtype=np.int64)
    grid_vals = np.full(len(open_times_168), np.nan, dtype=np.float64)
    ot = d["open_time"].to_numpy(dtype=np.int64)
    pc = d["premium_close"].to_numpy(dtype=np.float64)
    pos = (ot - open_times_168[0]) // HOUR_MS
    ok = (pos >= 0) & (pos < len(open_times_168)) & ((ot - open_times_168[0]) % HOUR_MS == 0)
    grid_vals[pos[ok]] = np.clip(pc[ok], -0.05, 0.05)
    mask = np.isfinite(grid_vals)
    if active_168 is not None:
        mask = mask & active_168
    if int(np.sum(mask)) < 56:  # ceil(168 / 3)
        return float("nan")
    v = float(np.mean(grid_vals[mask]))
    return v if math.isfinite(v) else float("nan")


def _k1v2_blended_signals(
    stats: dict[str, dict[str, Any]],
    elig_syms: list[str],
    *,
    force_w_carry: float | None = None,
    universe_fph_map: dict[str, np.ndarray] | None = None,
) -> tuple[dict[str, float], float]:
    """Live K1 / K1v2 blend matching OrthogonalTrendCarrySignal / AdaptiveCarryTrendSignal."""
    btc_st = stats.get("BTCUSDT")
    if btc_st is None:
        return {}, (0.50 if force_w_carry is None else float(force_w_carry))
    trend_map: dict[str, float] = {}
    for sym in elig_syms:
        if sym == "BTCUSDT":
            trend_map[sym] = float(btc_st["s_e6"])
        else:
            tval = _n4_trend_signal(stats[sym], btc_st)
            if tval is not None:
                trend_map[sym] = tval
    carry_syms = [
        s
        for s in elig_syms
        if math.isfinite(float(stats[s].get("fund_roll168", float("nan"))))
        and math.isfinite(float(stats[s].get("prem_roll168", float("nan"))))
    ]
    carry_map: dict[str, float] = {}
    if len(carry_syms) >= 2:
        fv = np.array([float(stats[s]["fund_roll168"]) for s in carry_syms], dtype=np.float64)
        pv = np.array([float(stats[s]["prem_roll168"]) for s in carry_syms], dtype=np.float64)
        zf = -(fv - float(np.mean(fv))) / max(float(np.std(fv)), 1e-6)
        zp = -(pv - float(np.mean(pv))) / max(float(np.std(pv)), 1e-5)
        sig = np.tanh(0.80 * (0.65 * zf + 0.35 * zp))
        for i, s in enumerate(carry_syms):
            z72 = float(stats[s]["r_72"]) / (float(stats[s]["sigma_720"]) * math.sqrt(72.0))
            v = float(sig[i])
            if v < 0.0 and z72 > 1.50:
                v *= 0.25
            carry_map[s] = float(np.clip(v, -1.0, 1.0))

    if force_w_carry is not None:
        w_carry = float(force_w_carry)
    else:
        # Exact match to AdaptiveCarryTrendSignal._carry_weight over full universe_fph_map
        w_carry = 0.50
        fph_cols: list[np.ndarray] = []
        if universe_fph_map is not None:
            for arr in universe_fph_map.values():
                if arr is not None and len(arr) > 0:
                    fph_cols.append(arr)
        else:
            for s in elig_syms:
                arr = stats[s].get("fph_168")
                if arr is not None and len(arr) > 0:
                    fph_cols.append(arr)
        if fph_cols:
            seg = np.column_stack(fph_cols)
            if int(np.isfinite(seg).sum()) >= 24:
                valid_cols = np.isfinite(seg).sum(axis=0) > 0
                if valid_cols.any():
                    with np.errstate(all="ignore"):
                        roll = np.nanmean(seg[:, valid_cols], axis=0)
                        mag = float(np.nanmean(np.abs(roll)) * 24.0)
                    if math.isfinite(mag) and mag >= 0.000957:
                        w_carry = 0.75

    blended = {
        s: float(np.clip((1.0 - w_carry) * tv + w_carry * carry_map.get(s, 0.0), -1.0, 1.0))
        for s, tv in trend_map.items()
    }
    return blended, w_carry


def _stop_fill_price(side: float, stop_px: float, bar_open: float, bar_low: float, bar_high: float) -> float | None:
    """Intrabar stop fill price for one bar, or None if the stop is not touched."""
    if side > 0 and bar_low <= stop_px:
        return float(min(bar_open, stop_px))
    if side < 0 and bar_high >= stop_px:
        return float(max(bar_open, stop_px))
    return None


def _resolve_mark_price(
    sym: str,
    books: dict[str, tuple[float, float, float]],
    stats: dict[str, dict[str, Any]],
    last_marks: dict[str, float],
) -> float | None:
    """Resolve finite positive mark price: book mid -> last closed bar -> last_marks."""
    if sym in books:
        mid = float(books[sym][2])
        if math.isfinite(mid) and mid > 0.0:
            return mid
    if sym in stats:
        c = float(stats[sym]["close"])
        if math.isfinite(c) and c > 0.0:
            return c
    if sym in last_marks:
        lm = float(last_marks[sym])
        if math.isfinite(lm) and lm > 0.0:
            return lm
    return None


def _call_client_fetch(
    fn: Any,
    *args: Any,
    start_time_ms: int | None = None,
    end_time_ms: int | None = None,
    **kwargs: Any,
) -> Any:
    """Call client fetch method, passing start_time_ms / end_time_ms if supported by its signature."""
    if start_time_ms is not None or end_time_ms is not None:
        try:
            sig = inspect.signature(fn)
            if start_time_ms is not None and "start_time_ms" in sig.parameters:
                kwargs["start_time_ms"] = int(start_time_ms)
            if end_time_ms is not None and "end_time_ms" in sig.parameters:
                kwargs["end_time_ms"] = int(end_time_ms)
        except (TypeError, ValueError):
            pass
    return fn(*args, **kwargs)


def _fetch_funding_paged(
    client: Any,
    sym: str,
    *,
    start_time_ms: int | None,
    end_time_ms: int | None,
) -> pd.DataFrame | None:
    """Fetch every funding settlement in [start, end] via 1000-row pages.

    Binance returns the OLDEST ``limit`` rows of a window, so a single capped
    request silently drops the most recent (or, with a short window, the
    oldest) settlements. Page by advancing ``startTime`` past the last row of
    each full page until a short page arrives. Clients without start/end
    support (legacy fakes) get exactly one call, as before.
    """
    if start_time_ms is None and end_time_ms is None:
        return _call_client_fetch(client.fetch_funding_rates, sym, limit=FUNDING_FETCH_LIMIT)
    frames: list[pd.DataFrame] = []
    cursor = int(start_time_ms) if start_time_ms is not None else None
    end_ms = int(end_time_ms) if end_time_ms is not None else None
    for _ in range(10_000):  # hard bound: a stuck page can never loop forever
        page = _call_client_fetch(
            client.fetch_funding_rates,
            sym,
            limit=FUNDING_FETCH_LIMIT,
            start_time_ms=cursor,
            end_time_ms=end_time_ms,
        )
        if page is None or len(page) == 0 or "fundingTime" not in page.columns:
            break
        frames.append(page)
        if len(page) < FUNDING_FETCH_LIMIT:
            break
        last_ms = int(page["fundingTime"].max())
        if end_ms is not None and last_ms >= end_ms:
            break
        cursor = last_ms + 1  # settlements are >=1h apart; +1ms cannot skip one
    if not frames:
        return pd.DataFrame(columns=["fundingTime", "fundingRate"])
    out = pd.concat(frames, ignore_index=True)
    return out.sort_values("fundingTime").drop_duplicates(subset=["fundingTime"], keep="last").reset_index(drop=True)


def _fetch_0105_1m_open(
    client: Any,
    sym: str,
    ref_ms: int,
    *,
    min_start_ms: int | None = None,
    fetch_errors: dict[str, str] | None = None,
) -> float | None:
    """Fetch open price of the exact 01:05 UTC 1m candle for late runs.

    A fetch failure is recorded in ``fetch_errors`` (issue #19: never swallowed);
    a genuinely absent candle is not an error.
    """
    target_open_ms = int(ref_ms) + LATE_PRICE_OFFSET_MS
    if min_start_ms is not None and target_open_ms < int(min_start_ms):
        return None
    try:
        df = _call_client_fetch(
            client.fetch_klines,
            sym,
            interval="1m",
            limit=2,
            drop_unclosed=True,
            now_ms=target_open_ms + MINUTE_MS,
            start_time_ms=target_open_ms,
            end_time_ms=target_open_ms + MINUTE_MS - 1,
        )
    except Exception as exc:
        if fetch_errors is not None:
            fetch_errors[f"late_0105:{sym}"] = type(exc).__name__
        return None
    if df is None or len(df) == 0 or "open_time" not in df.columns or "open" not in df.columns:
        return None
    exact = df[df["open_time"] == target_open_ms]
    if exact.empty:
        return None
    px = float(exact["open"].iloc[0])
    return px if (math.isfinite(px) and px > 0.0) else None


def _build_tickers_asof_0100_utc(
    client: Any,
    specs: dict[str, SymbolSpec],
    ref_ms: int,
    *,
    min_start_ms: int | None = None,
    fetch_errors: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Build causal 24h quoteVolume table strictly ending at 01:00 UTC (ref_ms) from 1h klines.

    A per-symbol fetch failure is recorded in ``fetch_errors`` when given
    (issue #19: never swallowed) and that symbol is skipped, as before.
    """
    win_start = int(ref_ms) - 24 * HOUR_MS
    if min_start_ms is not None:
        win_start = max(win_start, int(min_start_ms))
    win_end = int(ref_ms) - 1
    rows: list[dict[str, Any]] = []
    for sym in sorted(specs.keys()):
        try:
            df = _call_client_fetch(
                client.fetch_klines,
                sym,
                interval="1h",
                limit=24,
                drop_unclosed=True,
                now_ms=int(ref_ms),
                start_time_ms=win_start,
                end_time_ms=win_end,
            )
        except Exception as exc:
            if fetch_errors is not None:
                fetch_errors[f"late_tickers:{sym}"] = type(exc).__name__
            continue
        if df is None or len(df) == 0 or "quote_volume" not in df.columns:
            continue
        sub = df[(df["open_time"] >= win_start) & (df["close_time"] < int(ref_ms))]
        if sub.empty:
            continue
        qv = float(np.nansum(pd.to_numeric(sub["quote_volume"], errors="coerce").to_numpy(dtype=np.float64)))
        if math.isfinite(qv) and qv >= 0.0:
            rows.append({"symbol": sym, "quoteVolume": qv})
    if not rows:
        return pd.DataFrame(columns=["symbol", "quoteVolume"])
    return pd.DataFrame(rows).sort_values(["quoteVolume", "symbol"], ascending=[False, True]).reset_index(drop=True)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _compute_missed_days(last_step_ms: int | None, ref_ms: int) -> list[str]:
    """Return UTC date strings (YYYY-MM-DD) for any missed daily steps strictly between last_step_ms and ref_ms."""
    if last_step_ms is None:
        return []
    prev_day = datetime.fromtimestamp(int(last_step_ms) / 1000.0, tz=timezone.utc).date()
    cur_day = datetime.fromtimestamp(int(ref_ms) / 1000.0, tz=timezone.utc).date()
    gap = (cur_day - prev_day).days
    if gap <= 1:
        return []
    return [(prev_day + timedelta(days=k)).isoformat() for k in range(1, gap)]


class PaperTradingEngine:
    """Shadow/paper-trading engine consuming only public read-only Binance endpoints."""

    def __init__(
        self,
        strategy: StrategyConfig,
        account: AccountConfig,
        risk: RiskConfig = RiskConfig(),
        cost: CostConfig = CostConfig(),
        client: BinancePublicClient | None = None,
        state_dir: Path = DEFAULT_PAPER_DIR,
    ) -> None:
        if LIVE_ORDERS_DISABLED is not True:
            raise RuntimeError("Safety violation: LIVE_ORDERS_DISABLED must remain True.")
        if strategy.signal_family not in PAPER_SUPPORTED_FAMILIES:
            raise NotImplementedError(
                "Live paper-step supports only " + ", ".join(sorted(PAPER_SUPPORTED_FAMILIES))
                + " (and their 2x/5x counterparts); "
                f"use backtest or verify-parity for {strategy.name}."
            )
        self.strategy = strategy
        self.account = account
        self.risk = risk
        self.cost = cost
        self.client = client if client is not None else BinancePublicClient()
        self.state_dir = Path(state_dir)
        self.profile = f"{strategy.name}_{account.universe}_{int(round(account.account_size_usdt))}"
        self.state_path = self.state_dir / f"{self.profile}_state.json"
        self.ledger_path = self.state_dir / f"{self.profile}_ledger.jsonl"

    def _load_state(self) -> dict[str, Any]:
        if self.state_path.exists():
            return json.loads(self.state_path.read_text(encoding="utf-8"))
        return {
            "profile": self.profile,
            "equity_usdt": float(self.account.account_size_usdt),
            "positions": {},
            "last_marks": {},
            "last_tier_bps": {},
            "last_sig720": {},
            "breaker": DailyLossBreaker(
                limit_frac=self.risk.daily_loss_breaker_frac,
                manual_reset_required=self.risk.manual_reset_required,
            ).to_dict(),
            "last_step_ms": None,
            "last_bar_close_ms": None,
            "stops": {},
            "cooldowns": {},
            "peak_equity_usdt": float(self.account.account_size_usdt),
            "missed_days_history": [],
        }

    def step(
        self,
        *,
        dry_run: bool = False,
        now_ms: int | None = None,
        allow_historical: bool = False,
        pin_daily_0100_utc: bool = True,
    ) -> dict[str, Any]:
        """Run one strictly read-only paper rebalance evaluation on closed, aligned 1h bars."""
        wall_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
        wall_ts_utc = datetime.fromtimestamp(wall_ms / 1000.0, tz=timezone.utc).isoformat()
        if allow_historical:
            if isinstance(self.client, BinancePublicClient):
                raise PermissionError("allow_historical=True is forbidden with live BinancePublicClient.")
            ref_ms = wall_ms
            min_start_ms: int | None = None
            late_run = False
        else:
            if wall_ms < FIRST_LIVE_STEP_MS:
                raise ValueError(
                    f"Early live paper step rejected: {wall_ts_utc} "
                    "< 2027-01-04T01:05:00+00:00 (Final slice seal gate)."
                )
            ref_ms = pin_ref_ms_to_daily_0100_utc(wall_ms) if pin_daily_0100_utc else wall_ms
            min_start_ms = LIVE_MIN_START_MS
            late_run = bool(pin_daily_0100_utc and (wall_ms > ref_ms + LATE_RUN_GRACE_MS))

        state = self._load_state()
        last_step_ms = state.get("last_step_ms")
        last_bar_close_ms = state.get("last_bar_close_ms")
        equity = float(state["equity_usdt"])
        positions: dict[str, float] = {
            k: float(v) for k, v in state.get("positions", {}).items() if abs(float(v)) > 1e-12
        }
        last_marks: dict[str, float] = {k: float(v) for k, v in state.get("last_marks", {}).items()}
        last_tier_bps: dict[str, list[float]] = {
            k: [float(v[0]), float(v[1])] for k, v in (state.get("last_tier_bps", {}) or {}).items()
        }
        last_sig720: dict[str, float] = {k: float(v) for k, v in (state.get("last_sig720", {}) or {}).items()}
        breaker = DailyLossBreaker.from_dict(state.get("breaker", {}))
        stops_state: dict[str, dict[str, Any]] = dict(state.get("stops", {}) or {})
        cooldowns_state: dict[str, int] = {str(k): int(v) for k, v in (state.get("cooldowns", {}) or {}).items()}
        peak_eq_state = float(state.get("peak_equity_usdt", equity) or equity)
        missed_days = _compute_missed_days(last_step_ms, ref_ms)

        # Idempotency guard (RT-SRC-09): prevent duplicate mutations/rebalances on an already-processed timestamp
        if last_step_ms is not None and ref_ms <= int(last_step_ms):
            return {
                "ts_utc": datetime.fromtimestamp(ref_ms / 1000.0, tz=timezone.utc).isoformat(),
                "wall_ts_utc": wall_ts_utc,
                "late_run": late_run,
                "mode": "PAPER_DRY_RUN" if dry_run else "PAPER_LIVE",
                "idempotent_skip": True,
                "reason": "ref_ms <= last_step_ms",
                "live_orders_disabled": LIVE_ORDERS_DISABLED,
                "profile": self.profile,
                "strategy": self.strategy.name,
                "universe": self.account.universe,
                "universe_symbols": [],
                "equity_before_usdt": round(equity, 4),
                "equity_after_usdt": round(equity, 4),
                "drawdown_frac": round(max(0.0, 1.0 - equity / max(peak_eq_state, 1e-12)), 6),
                "funding_income_usdt": 0.0,
                "gross_after_ratio": 0.0,
                "est_cost_usdt": 0.0,
                "modeled_fee_usdt": 0.0,
                "modeled_spread_usdt": 0.0,
                "modeled_slippage_usdt": 0.0,
                "orderbook_spread_bps_median": None,
                "orderbook_spread_bps_mean": None,
                "missed_days": [],
                "liquidated": False,
                "breaker_halted": bool(breaker.halted_today),
                "margin_eq_over_mm": None,
                "fetch_errors": {},
                "positions": positions,
                "orders": [],
            }

        fetch_fatal: dict[str, str] | None = None
        carried_fetch_errors: dict[str, str] = {}
        try:
            specs = self.client.fetch_exchange_info()
        except BinanceGeoBlockedError:
            specs = {}
            fetch_fatal = {"exchange_info": "BinanceGeoBlockedError"}
        except Exception as exc:
            specs = {}
            fetch_fatal = {"exchange_info": type(exc).__name__}
        if fetch_fatal is None and late_run:
            # Late run (> 01:15 UTC): select universe strictly from 24h quoteVolume ending at 01:00 UTC,
            # and fetch 01:05 UTC 1m open prices instead of wall-clock bookTicker / 24hr tickers.
            _late_errors: dict[str, str] = {}
            tickers = _build_tickers_asof_0100_utc(
                self.client, specs, ref_ms, min_start_ms=min_start_ms, fetch_errors=_late_errors
            )
            universe, rank_map = _select_live_universe(tickers, specs, self.account)
            fetch_syms = list(universe)
            if self.strategy.signal_family in ("n4_btcspill", "s1_e6_btc", "k1_c3_house_static", "k1v2_adaptive_carry") and "BTCUSDT" not in fetch_syms:
                fetch_syms.append("BTCUSDT")
            for held_sym in positions:
                if held_sym not in fetch_syms:
                    fetch_syms.append(held_sym)

            books = {}
            missing_late_syms: list[str] = []
            for sym in fetch_syms:
                px_0105 = _fetch_0105_1m_open(
                    self.client, sym, ref_ms, min_start_ms=min_start_ms, fetch_errors=_late_errors
                )
                if px_0105 is not None:
                    books[sym] = (px_0105, px_0105, px_0105)
                else:
                    missing_late_syms.append(sym)

            need_btc = self.strategy.signal_family in ("n4_btcspill", "s1_e6_btc", "k1_c3_house_static", "k1v2_adaptive_carry")
            late_price_fatal = (
                len(universe) == 0
                or not books
                or any(s not in books for s in positions)
                or (need_btc and "BTCUSDT" not in books)
                or all(s not in books for s in universe)
            )
            if late_price_fatal:
                today_str = datetime.fromtimestamp(ref_ms / 1000.0, tz=timezone.utc).date().isoformat()
                skip_event = {
                    "ts_utc": datetime.fromtimestamp(ref_ms / 1000.0, tz=timezone.utc).isoformat(),
                    "wall_ts_utc": wall_ts_utc,
                    "late_run": True,
                    "skipped_missing_late_price": True,
                    "mode": "PAPER_DRY_RUN" if dry_run else "PAPER_LIVE",
                    "idempotent_skip": False,
                    "reason": "01:05 UTC 1m open price unavailable on late run",
                    "missing_late_syms": missing_late_syms,
                    "live_orders_disabled": LIVE_ORDERS_DISABLED,
                    "profile": self.profile,
                    "strategy": self.strategy.name,
                    "universe": self.account.universe,
                    "universe_symbols": [],
                    "equity_before_usdt": round(equity, 4),
                    "equity_after_usdt": round(equity, 4),
                    "drawdown_frac": round(max(0.0, 1.0 - equity / max(peak_eq_state, 1e-12)), 6),
                    "funding_income_usdt": 0.0,
                    "gross_after_ratio": 0.0,
                    "est_cost_usdt": 0.0,
                    "modeled_fee_usdt": 0.0,
                    "modeled_spread_usdt": 0.0,
                    "modeled_slippage_usdt": 0.0,
                    "orderbook_spread_bps_median": None,
                    "orderbook_spread_bps_mean": None,
                    "missed_days": [today_str],
                    "liquidated": False,
                    "breaker_halted": bool(breaker.halted_today),
                    "margin_eq_over_mm": None,
                    "fetch_errors": {**_late_errors, "late_0105_missing": ",".join(missing_late_syms[:20])} if _late_errors else {"late_0105_missing": ",".join(missing_late_syms[:20])},
                    "positions": positions,
                    "orders": [],
                }
                if not dry_run:
                    self.state_dir.mkdir(parents=True, exist_ok=True)
                    missed_hist = list(state.get("missed_days_history", []) or [])
                    if today_str not in missed_hist:
                        missed_hist.append(today_str)
                    state_upd = dict(state)
                    state_upd["missed_days_history"] = missed_hist
                    _atomic_write_text(self.state_path, json.dumps(state_upd, indent=2))
                    with self.ledger_path.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(skip_event) + "\n")
                return skip_event
            # Late errors must also reach every event built below on the
            # success path (issue #19: never swallowed).
            carried_fetch_errors.update(_late_errors)
        elif fetch_fatal is None:
            try:
                tickers = self.client.fetch_24h_tickers()
            except BinanceGeoBlockedError:
                fetch_fatal = {"tickers_24h": "BinanceGeoBlockedError"}
                tickers = None
            except Exception as exc:
                fetch_fatal = {"tickers_24h": type(exc).__name__}
                tickers = None
            if fetch_fatal is None:
                try:
                    books = self.client.fetch_book_tickers()
                except BinanceGeoBlockedError:
                    fetch_fatal = {"book_tickers": "BinanceGeoBlockedError"}
                    books = {}
                except Exception as exc:
                    fetch_fatal = {"book_tickers": type(exc).__name__}
                    books = {}
            else:
                books = {}
            if fetch_fatal is None:
                universe, rank_map = _select_live_universe(tickers, specs, self.account)
                fetch_syms = list(universe)
                if self.strategy.signal_family in ("n4_btcspill", "s1_e6_btc", "k1_c3_house_static", "k1v2_adaptive_carry") and "BTCUSDT" not in fetch_syms:
                    fetch_syms.append("BTCUSDT")
                for held_sym in positions:
                    if held_sym not in fetch_syms:
                        fetch_syms.append(held_sym)

        if fetch_fatal is not None:
            # Top-level fetch failed (e.g. HTTP 451 geo-block): never run a
            # half-blind step and never swallow the error (issue #19).
            today_str = datetime.fromtimestamp(ref_ms / 1000.0, tz=timezone.utc).date().isoformat()
            skip_event = {
                "ts_utc": datetime.fromtimestamp(ref_ms / 1000.0, tz=timezone.utc).isoformat(),
                "wall_ts_utc": wall_ts_utc,
                "late_run": bool(late_run),
                "skipped_fetch_fatal": True,
                "mode": "PAPER_DRY_RUN" if dry_run else "PAPER_LIVE",
                "idempotent_skip": False,
                "reason": "top-level market-data fetch failed",
                "live_orders_disabled": LIVE_ORDERS_DISABLED,
                "profile": self.profile,
                "strategy": self.strategy.name,
                "universe": self.account.universe,
                "universe_symbols": [],
                "equity_before_usdt": round(equity, 4),
                "equity_after_usdt": round(equity, 4),
                "drawdown_frac": round(max(0.0, 1.0 - equity / max(peak_eq_state, 1e-12)), 6),
                "funding_income_usdt": 0.0,
                "gross_after_ratio": 0.0,
                "est_cost_usdt": 0.0,
                "modeled_fee_usdt": 0.0,
                "modeled_spread_usdt": 0.0,
                "modeled_slippage_usdt": 0.0,
                "orderbook_spread_bps_median": None,
                "orderbook_spread_bps_mean": None,
                "missed_days": [today_str],
                "liquidated": False,
                "breaker_halted": bool(breaker.halted_today),
                "margin_eq_over_mm": None,
                "fetch_errors": fetch_fatal,
                "positions": positions,
                "orders": [],
            }
            if not dry_run:
                self.state_dir.mkdir(parents=True, exist_ok=True)
                missed_hist = list(state.get("missed_days_history", []) or [])
                if today_str not in missed_hist:
                    missed_hist.append(today_str)
                state_upd = dict(state)
                state_upd["missed_days_history"] = missed_hist
                _atomic_write_text(self.state_path, json.dumps(state_upd, indent=2))
                with self.ledger_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(skip_event) + "\n")
            return skip_event

        kline_start = max(min_start_ms, ref_ms - 800 * HOUR_MS) if min_start_ms is not None else None
        prem_start = max(min_start_ms, ref_ms - 200 * HOUR_MS) if min_start_ms is not None else None
        # Funding window (#20): carry lookback is 240h, but accrual must reach
        # back to the last processed step so an outage longer than 240h does
        # not drop settlements between last_step_ms and ref_ms - 240h.
        fund_start_carry = max(min_start_ms, ref_ms - FUNDING_CARRY_WINDOW_MS) if min_start_ms is not None else None
        if last_step_ms is not None:
            fund_start_accrual = int(last_step_ms) + 1
            if min_start_ms is not None:
                fund_start_accrual = max(fund_start_accrual, int(min_start_ms))
            fund_start = min(fund_start_carry, fund_start_accrual) if fund_start_carry is not None else fund_start_accrual
        else:
            fund_start = fund_start_carry

        stats: dict[str, dict[str, Any]] = {}
        klines_map: dict[str, pd.DataFrame] = {}
        funding_map: dict[str, pd.DataFrame] = {}
        universe_fph_map: dict[str, np.ndarray] = {}
        fetch_errors: dict[str, str] = dict(carried_fetch_errors)

        default_last_open = ((ref_ms - HOUR_MS) // HOUR_MS) * HOUR_MS
        default_grid_168 = np.arange(default_last_open - 167 * HOUR_MS, default_last_open + HOUR_MS, HOUR_MS, dtype=np.int64)

        need_carry = self.strategy.signal_family in ("k1v2_adaptive_carry", "k1_c3_house_static")
        for sym in fetch_syms:
            try:
                df_k = _call_client_fetch(
                    self.client.fetch_klines,
                    sym,
                    interval="1h",
                    limit=800,
                    drop_unclosed=True,
                    now_ms=ref_ms,
                    start_time_ms=kline_start,
                    end_time_ms=ref_ms - 1,
                )
                if min_start_ms is not None and df_k is not None and len(df_k) > 0:
                    df_k = df_k[df_k["open_time"] >= min_start_ms].reset_index(drop=True)
                klines_map[sym] = df_k
                st = _compute_coin_stats(df_k, ref_ms=ref_ms)
                if need_carry:
                    try:
                        fdf = _fetch_funding_paged(
                            self.client,
                            sym,
                            start_time_ms=fund_start,
                            end_time_ms=ref_ms,
                        )
                        if min_start_ms is not None and fdf is not None and len(fdf) > 0:
                            fdf = fdf[fdf["fundingTime"] >= min_start_ms].reset_index(drop=True)
                        funding_map[sym] = fdf
                    except Exception as exc:
                        fetch_errors[f"funding_roll:{sym}"] = type(exc).__name__
                        fdf = None
                    grid_168 = st["open_times_168"] if st is not None else default_grid_168
                    fph_168 = _hourly_funding_per_h(fdf, grid_168, ref_ms)
                    if sym in universe:
                        universe_fph_map[sym] = fph_168
                if st is not None:
                    if need_carry:
                        st["fph_168"] = fph_168
                        mask_f = np.isfinite(fph_168) & st["active_168"]
                        st["fund_roll168"] = float(np.mean(fph_168[mask_f])) if int(np.sum(mask_f)) >= 56 else float("nan")
                        try:
                            pdf = _call_client_fetch(
                                self.client.fetch_premium_klines,
                                sym,
                                interval="1h",
                                limit=200,
                                now_ms=ref_ms,
                                start_time_ms=prem_start,
                                end_time_ms=ref_ms - 1,
                            )
                            if min_start_ms is not None and pdf is not None and len(pdf) > 0:
                                pdf = pdf[pdf["open_time"] >= min_start_ms].reset_index(drop=True)
                            st["prem_roll168"] = _prem_roll168(
                                pdf, ref_ms, open_times_168=st["open_times_168"], active_168=st["active_168"]
                            )
                        except Exception as exc:
                            fetch_errors[f"premium_roll:{sym}"] = type(exc).__name__
                            st["prem_roll168"] = float("nan")
                    stats[sym] = st
            except Exception as exc:
                # Delisted/halted symbols must not crash risk management / forced exit (RT-SRC-02)
                fetch_errors[sym] = type(exc).__name__

        # Helper to fetch funding DataFrame for held positions (reusing cached fetch if available)
        def _get_funding_df(sym: str) -> pd.DataFrame | None:
            if sym in funding_map:
                return funding_map[sym]
            if not hasattr(self.client, "fetch_funding_rates"):
                return None
            try:
                fdf_h = _fetch_funding_paged(
                    self.client,
                    sym,
                    start_time_ms=fund_start,
                    end_time_ms=ref_ms,
                )
                if min_start_ms is not None and fdf_h is not None and len(fdf_h) > 0:
                    fdf_h = fdf_h[fdf_h["fundingTime"] >= min_start_ms].reset_index(drop=True)
                funding_map[sym] = fdf_h
                return fdf_h
            except Exception as exc:
                fetch_errors[f"funding:{sym}"] = type(exc).__name__
                return None

        def _get_tier_bps(sym: str) -> tuple[float, float]:
            if sym in rank_map:
                return _tier_spread_and_slip_for_rank(sym, rank_map[sym])
            if sym in last_tier_bps:
                return float(last_tier_bps[sym][0]), float(last_tier_bps[sym][1])
            return _tier_spread_and_slip_for_rank(sym, None)

        def _get_sig720(sym: str) -> float:
            if sym in stats and math.isfinite(float(stats[sym]["sigma_720"])):
                return float(stats[sym]["sigma_720"])
            return float(last_sig720.get(sym, 0.0))

        # Check idempotent bar-close skip BEFORE mutating equity/stops
        latest_bar_close_ms = max((int(st["last_close_ms"]) for st in stats.values()), default=None)
        if (
            not dry_run
            and last_bar_close_ms is not None
            and latest_bar_close_ms is not None
            and latest_bar_close_ms <= int(last_bar_close_ms)
        ):
            return {
                "ts_utc": datetime.fromtimestamp(ref_ms / 1000.0, tz=timezone.utc).isoformat(),
                "mode": "PAPER_LIVE",
                "idempotent_skip": True,
                "reason": "latest_bar_close_ms <= last_bar_close_ms",
                "live_orders_disabled": LIVE_ORDERS_DISABLED,
                "profile": self.profile,
                "strategy": self.strategy.name,
                "universe": self.account.universe,
                "universe_symbols": sorted(stats.keys()),
                "equity_before_usdt": round(float(state["equity_usdt"]), 4),
                "equity_after_usdt": round(float(state["equity_usdt"]), 4),
                "drawdown_frac": round(max(0.0, 1.0 - float(state["equity_usdt"]) / max(peak_eq_state, 1e-12)), 6),
                "funding_income_usdt": 0.0,
                "gross_after_ratio": 0.0,
                "est_cost_usdt": 0.0,
                "modeled_fee_usdt": 0.0,
                "modeled_spread_usdt": 0.0,
                "modeled_slippage_usdt": 0.0,
                "orderbook_spread_bps_median": None,
                "orderbook_spread_bps_mean": None,
                "missed_days": [],
                "liquidated": False,
                "breaker_halted": bool(breaker.halted_today),
                "margin_eq_over_mm": None,
                "fetch_errors": fetch_errors,
                "positions": positions,
                "orders": [],
            }

        # Step A: Evaluate intrabar stop exits FIRST on newly closed bars (matching BacktestEngine order)
        stop_cfg = self.strategy.stop_config
        stop_orders: list[dict[str, Any]] = []
        stop_fee = 0.0
        stop_spr = 0.0
        stop_slp = 0.0
        funding_income = 0.0
        stopped_syms: set[str] = set()

        if stop_cfg is not None and positions and last_step_ms is not None:
            since_ms = int(last_step_ms)
            for sym in list(positions.keys()):
                stt = stops_state.get(sym)
                dfk = klines_map.get(sym)
                if not stt or dfk is None or len(dfk) == 0:
                    continue
                _side = float(stt["side"])
                _stop_px = float(stt["stop_px"])
                _opened_at_ms = int(stt.get("opened_at_ms", since_ms))
                _min_open_ms = max(since_ms - HOUR_MS + 1, _opened_at_ms)
                bars = dfk[(dfk["open_time"] >= _min_open_ms) & (dfk["close_time"] < ref_ms)]
                for _, brow in bars.iterrows():
                    fill_px = _stop_fill_price(_side, _stop_px, float(brow["open"]), float(brow["low"]), float(brow["high"]))
                    if fill_px is None:
                        continue
                    q_old_s = float(positions[sym])
                    ref_old = float(last_marks.get(sym, fill_px))
                    if math.isfinite(ref_old) and ref_old > 0.0:
                        equity += q_old_s * (fill_px - ref_old)
                    # Accrue funding only up to the stop bar's close
                    bar_end_ms = int(brow["open_time"]) + HOUR_MS
                    fdf_s = _get_funding_df(sym)
                    if fdf_s is not None and len(fdf_s) > 0:
                        ev_s = fdf_s[(fdf_s["fundingTime"] > since_ms) & (fdf_s["fundingTime"] <= bar_end_ms)]
                        for fr_val in ev_s["fundingRate"].to_numpy(dtype=np.float64):
                            if math.isfinite(fr_val):
                                funding_income -= q_old_s * fill_px * float(fr_val)
                    notional_stop = abs(q_old_s) * fill_px
                    hs_s, bs_s = _get_tier_bps(sym)
                    c_tot_s, ff_s, sf_s, slf_s = compute_exit_cost_components(
                        hs_s, bs_s, _get_sig720(sym), self.cost.cost_mult,
                        stressed_stop=True, taker_fee=self.cost.taker_fee, k_vol_slip=self.cost.k_vol_slip,
                        notional_usdt=notional_stop, size_coef=float(self.cost.size_slip_coef),
                        size_ref_usdt=float(self.cost.size_slip_ref_usdt),
                    )
                    equity -= notional_stop * c_tot_s
                    stop_fee += notional_stop * ff_s
                    stop_spr += notional_stop * sf_s
                    stop_slp += notional_stop * slf_s
                    stop_orders.append({
                        "symbol": sym,
                        "action": "STOP_EXIT",
                        "old_qty": q_old_s,
                        "new_qty": 0.0,
                        "price": float(fill_px),
                    })
                    positions.pop(sym, None)
                    stops_state.pop(sym, None)
                    cooldowns_state[sym] = bar_end_ms + int(stop_cfg.cooldown_h) * HOUR_MS
                    stopped_syms.add(sym)
                    break

        # Step B: Mark remaining open positions & accrue funding since last_step_ms
        cur_marks: dict[str, float] = {}
        missing_mark_syms: list[str] = []
        unreal = 0.0
        for sym, qty in positions.items():
            px = _resolve_mark_price(sym, books, stats, last_marks)
            if px is None:
                missing_mark_syms.append(sym)
                continue
            ref = last_marks.get(sym, px)
            cur_marks[sym] = px
            if math.isfinite(ref) and ref > 0.0:
                unreal += qty * (px - ref)
        equity += unreal

        if positions and last_step_ms is not None:
            since_ms = int(last_step_ms)
            for sym, qty in positions.items():
                if sym in missing_mark_syms:
                    continue
                fdf = _get_funding_df(sym)
                if fdf is None or len(fdf) == 0:
                    continue
                ev_df = fdf[(fdf["fundingTime"] > since_ms) & (fdf["fundingTime"] <= ref_ms)]
                if ev_df.empty:
                    continue
                ref_px = cur_marks[sym]
                for fr_val in ev_df["fundingRate"].to_numpy(dtype=np.float64):
                    if math.isfinite(fr_val):
                        funding_income -= qty * ref_px * float(fr_val)
        equity += funding_income

        if missing_mark_syms:
            raise RuntimeError(
                f"Cannot safely evaluate margin/risk: missing valid mark price for held symbols {missing_mark_syms}"
            )

        # Cross-margin Tier 1 MMR check & external daily-loss breaker
        held_syms = list(positions.keys())
        if held_syms:
            q_arr = np.array([positions[s] for s in held_syms], dtype=np.float64)
            m_arr = np.array([cur_marks[s] for s in held_syms], dtype=np.float64)
            mmr_arr = np.array([symbol_mmr(s, self.risk.mmr_btc_eth, self.risk.mmr_alt) for s in held_syms], dtype=np.float64)
            is_liq, eq_m, mm_m, _ = check_cross_margin_liquidation(q_arr, m_arr, m_arr, equity, mmr_arr)
        else:
            is_liq, eq_m, mm_m = False, equity, 0.0
        halted = breaker.update(ref_ms, equity)

        # Measure live top-of-book spreads for daily ledger reporting (omitted on late runs)
        ob_spreads_bps: list[float] = []
        if not late_run:
            for sym in universe:
                if sym in books:
                    bid_v, ask_v, mid_v = books[sym]
                    if math.isfinite(bid_v) and math.isfinite(ask_v) and math.isfinite(mid_v) and mid_v > 0.0 and ask_v >= bid_v:
                        ob_spreads_bps.append((ask_v - bid_v) / mid_v * 1e4)

        # Compute aligned causal signals on active universe (RT-SRC-03)
        elig_syms = [s for s in universe if s in stats and s in books and s in specs]
        btc_st = stats.get("BTCUSDT")
        k1v2_map: dict[str, float] = {}
        w_carry_live: float | None = None
        if need_carry:
            _force_w = 0.50 if self.strategy.signal_family == "k1_c3_house_static" else None
            k1v2_map, w_carry_live = _k1v2_blended_signals(
                stats, elig_syms, force_w_carry=_force_w, universe_fph_map=universe_fph_map
            )
        valid_syms: list[str] = []
        s_vec: list[float] = []
        sig_ann_vec: list[float] = []
        r_series_map: dict[str, pd.Series] = {}

        for sym in elig_syms:
            st = stats[sym]
            s_val = st["s_e6"]
            if need_carry:
                if sym not in k1v2_map:
                    continue
                s_val = float(k1v2_map[sym])
            elif self.strategy.signal_family == "s1_e6_btc" and sym != "BTCUSDT" and btc_st is not None:
                s_val = 0.65 * s_val + 0.35 * btc_st["s_e6"]
            elif self.strategy.signal_family == "n4_btcspill" and sym != "BTCUSDT":
                if btc_st is None:
                    continue
                _t = _n4_trend_signal(st, btc_st)
                if _t is None:
                    continue
                s_val = _t

            if stop_cfg is not None:
                if ref_ms < int(cooldowns_state.get(sym, 0)):
                    s_val = 0.0
                elif abs(float(s_val)) < float(stop_cfg.abstention_thresh):
                    s_val = 0.0

            valid_syms.append(sym)
            s_vec.append(float(s_val))
            sig_ann_vec.append(float(st["sigma_ann"]))
            r_series_map[sym] = st["r_series"]

        orders_out: list[dict[str, Any]] = list(stop_orders)
        new_positions = dict(positions)
        tot_fee = stop_fee
        tot_spr = stop_spr
        tot_slp = stop_slp
        tot_cost = 0.0
        cppi_m = 1.0
        target_weights_out: dict[str, float] = {}
        signals_out: dict[str, float] = {sym: float(s_vec[i]) for i, sym in enumerate(valid_syms)}

        def _close_symbol(sym: str, action: str, stressed: bool) -> None:
            nonlocal tot_cost, tot_fee, tot_spr, tot_slp
            px = cur_marks[sym]
            q_old = positions[sym]
            notional = abs(q_old) * px
            hs, bs = _get_tier_bps(sym)
            c_tot, ff, sf, slf = compute_exit_cost_components(
                hs, bs, _get_sig720(sym),
                self.cost.cost_mult, stressed_stop=stressed,
                taker_fee=self.cost.taker_fee, k_vol_slip=self.cost.k_vol_slip,
                notional_usdt=notional, size_coef=float(self.cost.size_slip_coef),
                size_ref_usdt=float(self.cost.size_slip_ref_usdt),
            )
            tot_cost += notional * c_tot
            tot_fee += notional * ff
            tot_spr += notional * sf
            tot_slp += notional * slf
            if action == "LIQUIDATE":
                liq_c = notional * float(self.risk.liq_clearance_fee)
                tot_cost += liq_c
                tot_slp += liq_c
            orders_out.append({"symbol": sym, "action": action, "old_qty": q_old, "new_qty": 0.0, "price": px})
            new_positions[sym] = 0.0
            stops_state.pop(sym, None)

        if is_liq or halted:
            act = "LIQUIDATE" if is_liq else "CLOSE_RISK"
            for sym in held_syms:
                _close_symbol(sym, act, stressed=True)
        else:
            # Forced exit for any held coin that left the active valid universe (RT-SRC-02)
            valid_set = set(valid_syms)
            for sym in held_syms:
                if sym not in valid_set:
                    _close_symbol(sym, "FORCED_EXIT", stressed=False)

            if valid_syms:
                r_df = pd.DataFrame({s: r_series_map[s] for s in valid_syms}).sort_index()
                r_mat = r_df.to_numpy(dtype=np.float64)
                cov_ann = estimate_shrunk_covariance_ann(
                    r_mat, lambda_cov=self.strategy.lambda_cov, sigma_ann_floor=self.strategy.sigma_ann_floor
                )
                if stop_cfg is not None:
                    cppi_m = compute_cppi_mult(
                        float(equity), float(peak_eq_state), stop_cfg.cppi_dd_limit,
                        stop_cfg.cppi_floor, dd_start=stop_cfg.cppi_dd_start,
                    )
                sigma_tgt_eff = float(self.strategy.sigma_target) * float(cppi_m)
                w_tgt = vol_norm_weights(
                    np.array(s_vec, dtype=np.float64),
                    np.array(sig_ann_vec, dtype=np.float64),
                    cov_ann,
                    sigma_tgt_eff,
                    self.strategy.g_max,
                )
                if stop_cfg is not None and stop_cfg.net_cap is not None:
                    w_tgt = enforce_net_beta_cap(w_tgt, float(stop_cfg.net_cap) * float(cppi_m), float(self.strategy.g_max))
                c_rt = np.array(
                    [
                        2.0
                        * compute_exit_cost_components(
                            *_get_tier_bps(sym),
                            stats[sym]["sigma_720"],
                            cost_mult=1.0,
                            taker_fee=self.cost.taker_fee,
                            k_vol_slip=self.cost.k_vol_slip,
                            notional_usdt=float(abs(w_tgt[loc_i]) * equity),
                            size_coef=float(self.cost.size_slip_coef),
                            size_ref_usdt=float(self.cost.size_slip_ref_usdt),
                        )[0]
                        for loc_i, sym in enumerate(valid_syms)
                    ],
                    dtype=np.float64,
                )
                delta = compute_no_trade_buffer(w_tgt, c_rt, sigma_tgt_eff, kappa_b=self.strategy.kappa_b)

                w_prev_arr = np.array(
                    [(positions.get(sym, 0.0) * float(books[sym][2])) / max(equity, 1e-12) for sym in valid_syms],
                    dtype=np.float64,
                )
                exec_mask = (
                    (np.abs(w_tgt - w_prev_arr) > delta)
                    | (w_tgt == 0.0)
                    | ((w_tgt * w_prev_arr < 0.0) & (np.abs(w_tgt) > delta))
                )
                w_eff = w_tgt.copy()
                if float(self.strategy.exec_slice_frac) < 1.0:
                    forced_mask = (w_tgt == 0.0) | (w_tgt * w_prev_arr < 0.0)
                    w_eff = apply_exec_slice(
                        w_prev_arr, w_tgt, float(self.strategy.exec_slice_frac), exec_mask & (~forced_mask)
                    )

                for i, sym in enumerate(valid_syms):
                    target_weights_out[sym] = float(w_eff[i])

                do_trade: list[int] = [i for i in range(len(valid_syms)) if bool(exec_mask[i])]
                round_cands: list[int] = []
                for i in do_trade:
                    sym = valid_syms[i]
                    if w_eff[i] == 0.0:
                        new_positions[sym] = 0.0
                    else:
                        round_cands.append(i)

                do_trade_syms = {valid_syms[i] for i in do_trade}
                kept_gross = sum(
                    abs(new_positions[s]) * float(books[s][2])
                    for s in new_positions
                    if abs(new_positions[s]) > 1e-12 and s not in do_trade_syms and s in books
                )
                avail_eq = max(self.strategy.g_max * equity - kept_gross, 0.0)

                rej_map: dict[int, bool] = {}
                if round_cands:
                    cand_syms = [valid_syms[i] for i in round_cands]
                    cand_prices = [float(books[s][2]) for s in cand_syms]
                    cand_nots = np.array([w_eff[i] * equity for i in round_cands], dtype=np.float64)
                    if avail_eq <= 0.0:
                        for i in round_cands:
                            new_positions[valid_syms[i]] = 0.0
                            rej_map[i] = True
                    else:
                        q_res = round_portfolio_gmax(
                            cand_nots, avail_eq, 1.0, cand_prices, [specs[s] for s in cand_syms]
                        )
                        for k, i in enumerate(round_cands):
                            new_positions[valid_syms[i]] = float(q_res["qtys"][k])
                            rej_map[i] = bool(q_res["orders"][k]["rejected"])

                for i in do_trade:
                    sym = valid_syms[i]
                    px = float(books[sym][2])
                    q_old = positions.get(sym, 0.0)
                    q_new = float(new_positions.get(sym, 0.0))
                    if abs(q_new - q_old) > 1e-12:
                        trd_not = abs(q_new - q_old) * px
                        hs, bs = _get_tier_bps(sym)
                        c_tot, ff, sf, slf = compute_exit_cost_components(
                            hs, bs, stats[sym]["sigma_720"], self.cost.cost_mult,
                            taker_fee=self.cost.taker_fee, k_vol_slip=self.cost.k_vol_slip,
                            notional_usdt=trd_not, size_coef=float(self.cost.size_slip_coef),
                            size_ref_usdt=float(self.cost.size_slip_ref_usdt),
                        )
                        tot_cost += trd_not * c_tot
                        tot_fee += trd_not * ff
                        tot_spr += trd_not * sf
                        tot_slp += trd_not * slf
                        orders_out.append({
                            "symbol": sym,
                            "action": "PAPER_FILL",
                            "old_qty": q_old,
                            "new_qty": q_new,
                            "target_weight": round(float(w_eff[i]), 6),
                            "signal": round(float(s_vec[i]), 6),
                            "price": px,
                            "rejected_min_notional": bool(rej_map.get(i, False)),
                        })
                        cur_marks[sym] = px
                        if stop_cfg is not None:
                            _os = int(np.sign(q_old))
                            _ns = int(np.sign(q_new))
                            if _ns == 0:
                                stops_state.pop(sym, None)
                            elif _os != _ns:
                                _atr = float(stats.get(sym, {}).get("atr24", float("nan")))
                                _rd = float(stop_cfg.sl_atr_mult) * _atr if (math.isfinite(_atr) and _atr > 0.0) else 0.05 * px
                                stops_state[sym] = {
                                    "side": float(_ns),
                                    "entry_px": float(px),
                                    "stop_px": float(px - _ns * _rd),
                                    "atr24": float(_atr) if math.isfinite(_atr) else None,
                                    "opened_at_ms": int(ref_ms),
                                }

        equity_after = max(equity - tot_cost, 0.0)
        new_positions = {s: q for s, q in new_positions.items() if abs(q) > 1e-12}
        for s in new_positions:
            if s in books:
                cur_marks[s] = float(books[s][2])
            last_tier_bps[s] = list(_get_tier_bps(s))
            if s in stats and math.isfinite(float(stats[s]["sigma_720"])):
                last_sig720[s] = float(stats[s]["sigma_720"])

        new_peak_eq = float(max(float(peak_eq_state), float(equity_after)))
        dd_frac = max(0.0, 1.0 - equity_after / max(new_peak_eq, 1e-12))
        gross_after = sum(abs(q) * cur_marks.get(s, last_marks.get(s, 0.0)) for s, q in new_positions.items())
        event = {
            "ts_utc": datetime.fromtimestamp(ref_ms / 1000.0, tz=timezone.utc).isoformat(),
            "wall_ts_utc": wall_ts_utc,
            "late_run": late_run,
            "mode": "PAPER_DRY_RUN" if dry_run else "PAPER_LIVE",
            "idempotent_skip": False,
            "live_orders_disabled": LIVE_ORDERS_DISABLED,
            "profile": self.profile,
            "strategy": self.strategy.name,
            "universe": self.account.universe,
            "universe_symbols": valid_syms,
            "equity_before_usdt": round(float(state["equity_usdt"]), 4),
            "equity_after_usdt": round(equity_after, 4),
            "drawdown_frac": round(dd_frac, 6),
            "funding_income_usdt": round(funding_income, 6),
            "gross_after_ratio": round(gross_after / equity_after, 4) if equity_after > 0.0 else 0.0,
            "est_cost_usdt": round(tot_fee + tot_spr + tot_slp, 6),
            "modeled_fee_usdt": round(tot_fee, 6),
            "modeled_spread_usdt": round(tot_spr, 6),
            "modeled_slippage_usdt": round(tot_slp, 6),
            "orderbook_spread_bps_median": (None if late_run or not ob_spreads_bps else round(float(np.median(ob_spreads_bps)), 4)),
            "orderbook_spread_bps_mean": (None if late_run or not ob_spreads_bps else round(float(np.mean(ob_spreads_bps)), 4)),
            "carry_weight": w_carry_live,
            "cppi_mult": round(float(cppi_m), 6),
            "missed_days": missed_days,
            "liquidated": bool(is_liq),
            "breaker_halted": bool(halted),
            "margin_eq_over_mm": (round(eq_m / mm_m, 2) if mm_m > 0.0 else None),
            "fetch_errors": fetch_errors,
            "positions": new_positions,
            "target_weights": target_weights_out,
            "signals": signals_out,
            "orders": orders_out,
        }

        if not dry_run:
            self.state_dir.mkdir(parents=True, exist_ok=True)
            missed_hist = list(state.get("missed_days_history", []) or [])
            if missed_days:
                missed_hist.extend(missed_days)
            new_state = {
                "profile": self.profile,
                "equity_usdt": equity_after,
                "positions": new_positions,
                "last_marks": cur_marks,
                "last_tier_bps": {s: last_tier_bps[s] for s in new_positions if s in last_tier_bps},
                "last_sig720": {s: last_sig720[s] for s in new_positions if s in last_sig720},
                "breaker": breaker.to_dict(),
                "last_step_ms": ref_ms,
                "last_bar_close_ms": latest_bar_close_ms,
                "stops": stops_state,
                "cooldowns": {k: int(v) for k, v in cooldowns_state.items() if int(v) > ref_ms},
                "peak_equity_usdt": new_peak_eq,
                "missed_days_history": missed_hist,
            }
            _atomic_write_text(self.state_path, json.dumps(new_state, indent=2))
            with self.ledger_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(event) + "\n")

        return event
