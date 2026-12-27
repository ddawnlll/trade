"""Unsealed hourly market panel loader with strict PIT & zero-OI hygiene."""

from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from trade.config import DEFAULT_PANEL_DIR, REPO_ROOT
from trade.data.splits import (
    HOUR_MS,
    PRETRAIN_LAST_H24_MS,
    PRETRAIN_START_MS,
    SEALED_CUTOFF_MS,
    SEL_LAST_H24_MS,
    SEL_START_MS,
    V3_DEV_END_MS,
    V3_DEV_START_MS,
    V3_EXAM_2024_END_MS,
    V3_EXAM_2024_START_MS,
    V3_SEALED_CUTOFF_MS,
    assert_unsealed,
)
from trade.portfolio.rounding import SymbolSpec

HOURS_PER_YEAR: float = 8_760.0
SIGMA_ANN_FLOOR: float = 0.10
DEFAULT_FEASIBILITY_PARQUET: Path = REPO_ROOT / "research" / "phase0" / "symbol_feasibility.parquet"
DELISTED_PROXY_SPEC = SymbolSpec(
    symbol="DELISTED_PROXY",
    min_notional=5.0,
    lot_step=0.001,
    mkt_lot_step=0.001,
    lot_min_qty=0.001,
    mkt_lot_min_qty=0.001,
)


def _rolling_epoch_log_ret(
    log_c: np.ndarray,
    active_nf: np.ndarray,
    epoch: np.ndarray,
    lag: int,
    min_active_frac: float = 0.80,
) -> tuple[np.ndarray, np.ndarray]:
    """Causal L-hour log return requiring same epoch at t and t-L and >= 80% active bars."""
    t_len, n_sym = log_c.shape
    ret = np.full((t_len, n_sym), np.nan, dtype=np.float64)
    ok = np.zeros((t_len, n_sym), dtype=bool)
    if lag >= t_len:
        return ret, ok
    same_ep = (epoch[lag:] >= 0) & (epoch[lag:] == epoch[:-lag])
    csum = np.vstack([np.zeros((1, n_sym), dtype=np.int32), np.cumsum(active_nf.astype(np.int32), axis=0)])
    act_cnt = csum[lag + 1 :] - csum[1 : t_len - lag + 1]
    min_cnt = int(math.ceil(min_active_frac * lag))
    fin = np.isfinite(log_c[lag:]) & np.isfinite(log_c[:-lag]) & active_nf[lag:] & active_nf[:-lag]
    valid = same_ep & (act_cnt >= min_cnt) & fin
    ret[lag:] = np.where(valid, log_c[lag:] - log_c[:-lag], np.nan)
    ok[lag:] = valid
    return ret, ok


def load_symbol_specs(
    symbols: list[str],
    feasibility_path: Path = DEFAULT_FEASIBILITY_PARQUET,
) -> list[SymbolSpec]:
    """Load exact Binance symbol specs from Phase 0 feasibility table (proxy for delisted)."""
    by_sym: dict[str, SymbolSpec] = {}
    if feasibility_path.exists():
        f_df = pd.read_parquet(feasibility_path)
        for row in f_df.itertuples(index=False):
            sym = str(row.symbol)
            by_sym[sym] = SymbolSpec(
                symbol=sym,
                min_notional=float(Decimal(str(row.min_notional_usdt))),
                lot_step=float(Decimal(str(row.lot_step_size))),
                mkt_lot_step=float(Decimal(str(row.mkt_lot_step_size))),
                lot_min_qty=float(Decimal(str(row.lot_min_qty))),
                mkt_lot_min_qty=float(Decimal(str(row.mkt_lot_min_qty))),
            )
    return [by_sym.get(sym, DELISTED_PROXY_SPEC) for sym in symbols]


@dataclass
class MarketPanel:
    """Dense (T, N) unsealed Binance USDT-M market panel (zero OI, strictly < sealed cutoff)."""

    ts_ms: np.ndarray
    months: np.ndarray
    day_ids: np.ndarray
    is_day_00: np.ndarray
    symbols: list[str]
    sym_to_idx: dict[str, int]
    btc_idx: int
    specs: list[SymbolSpec]

    open_: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    ohlc4: np.ndarray
    volume: np.ndarray
    quote_volume: np.ndarray
    taker_buy_volume: np.ndarray
    taker_buy_quote_volume: np.ndarray
    trades: np.ndarray
    mark_close: np.ndarray
    premium_close: np.ndarray
    p_fill: np.ndarray
    fill_is_ohlc4: np.ndarray
    pbar_fallback_5m: np.ndarray

    funding_per_h: np.ndarray
    funding_event_rate: np.ndarray
    funding_interval_h: np.ndarray
    funding_settles: np.ndarray
    time_to_next_funding: np.ndarray

    contract_epoch: np.ndarray
    is_frozen: np.ndarray
    present: np.ndarray
    tradable: np.ndarray
    in_top30: np.ndarray
    in_alt5: np.ndarray
    can_hold_next_top30: np.ndarray
    can_hold_next_alt5: np.ndarray
    next_bar_contiguous_same_epoch: np.ndarray
    tier_half_spread_bps: np.ndarray
    tier_base_slip_bps: np.ndarray

    r_1h: np.ndarray
    r_72h: np.ndarray
    r_168h: np.ndarray
    r_336h: np.ndarray
    r_720h: np.ndarray
    valid_72h: np.ndarray
    valid_168h: np.ndarray
    valid_336h: np.ndarray
    valid_720h: np.ndarray
    sigma_720: np.ndarray
    sigma_ann: np.ndarray

    pretrain_start_idx: int
    pretrain_end_idx: int
    sel_start_idx: int
    sel_end_idx: int


def load_unsealed_panel(
    panel_dir: Path = DEFAULT_PANEL_DIR,
    *,
    split_version: str = "v1",
) -> MarketPanel:
    """Load strictly unsealed hourly panel + warmup into dense numpy matrices.

    - ``split_version="v1"`` (default): legacy panel (<= 2023-12-17 23:00Z, warmup_2020_12.parquet).
    - ``split_version="v3"`` (Phase 17): extended dev panel (2020-07-01..2024-12-31, warmup_2020_h1.parquet)
      with double-locked seal verification (requires Phase 17 preregistration SHA-256; blocks >= 2025-01-01).
    """
    sv = str(split_version).strip().lower()
    if sv not in ("v1", "v3"):
        raise ValueError(f"Unsupported split_version: {split_version!r}. Expected 'v1' or 'v3'.")
    panel_dir = Path(panel_dir)
    hp_path = panel_dir / "hourly_panel.parquet"
    wp_path = panel_dir / ("warmup_2020_h1.parquet" if sv == "v3" else "warmup_2020_12.parquet")
    mu_path = panel_dir / "monthly_universe.parquet"

    cols = [
        "open_time_ms", "symbol",
        "open", "high", "low", "close", "volume", "quote_volume",
        "trades", "taker_buy_volume", "taker_buy_quote_volume",
        "mark_close", "premium_close", "open_next_1h", "p_bar_5m", "pbar_fallback",
        "funding_per_h", "funding_event_rate", "funding_interval_h",
        "funding_settles_at_close", "time_to_next_funding",
        "month", "contract_epoch", "is_frozen", "in_top30_pit", "in_alt5_pit_nosurv", "tradable",
    ]
    hp = pd.read_parquet(hp_path, columns=cols)
    wp = pd.read_parquet(wp_path, columns=[c for c in cols if c != "in_alt5_pit_nosurv"])
    wp["in_alt5_pit_nosurv"] = False
    mu = pd.read_parquet(mu_path, columns=["month", "symbol", "rank_top30"])

    # Hard runtime seal check (v1: >= 2023-12-18; v3: >= 2025-01-01 + prereg lock for >= 2023-12-18)
    assert_unsealed(hp["open_time_ms"], "load_unsealed_panel.hourly", split_version=sv)
    assert_unsealed(wp["open_time_ms"], "load_unsealed_panel.warmup", split_version=sv)
    if sv == "v1":
        if int(hp["open_time_ms"].max()) >= SEALED_CUTOFF_MS:
            raise RuntimeError("Sealed cutoff violation in hourly_panel.parquet (v1)")
        if int(wp["open_time_ms"].max()) >= PRETRAIN_START_MS:
            raise RuntimeError("Warmup must lie strictly before 2021-01-01 (v1)")
    else:
        if int(hp["open_time_ms"].max()) >= V3_SEALED_CUTOFF_MS:
            raise RuntimeError("Sealed cutoff violation in hourly_panel.parquet (v3)")
        if int(wp["open_time_ms"].max()) >= V3_DEV_START_MS:
            raise RuntimeError("Warmup must lie strictly before 2020-07-01 (v3)")

    hp = hp.merge(mu, on=["month", "symbol"], how="left")
    hp["rank_top30"] = hp["rank_top30"].fillna(-1).astype(np.int16)
    wp["rank_top30"] = np.int16(-1)

    df = pd.concat([wp, hp], ignore_index=True).sort_values(["open_time_ms", "symbol"])
    del hp, wp
    if df.duplicated(subset=["open_time_ms", "symbol"]).any():
        n_dups = int(df.duplicated(subset=["open_time_ms", "symbol"]).sum())
        raise ValueError(f"Duplicate (open_time_ms, symbol) rows detected in panel: {n_dups}")

    ts_min = int(df["open_time_ms"].min())
    ts_max = int(df["open_time_ms"].max())
    ts_ms = np.arange(ts_min, ts_max + HOUR_MS, HOUR_MS, dtype=np.int64)
    assert_unsealed(ts_ms, "load_unsealed_panel.grid", split_version=sv)
    t_len = len(ts_ms)

    symbols = sorted(df["symbol"].unique().tolist())
    n_sym = len(symbols)
    sym_to_idx = {s: i for i, s in enumerate(symbols)}
    btc_idx = sym_to_idx["BTCUSDT"]
    specs = load_symbol_specs(symbols)

    t_idx = ((df["open_time_ms"].to_numpy(dtype=np.int64) - ts_min) // HOUR_MS).astype(np.int64)
    s_idx = df["symbol"].map(sym_to_idx).to_numpy(dtype=np.int64)

    def _mat(col: str, fill: Any, dtype: Any) -> np.ndarray:
        arr = np.full((t_len, n_sym), fill, dtype=dtype)
        arr[t_idx, s_idx] = df[col].to_numpy(dtype=dtype, na_value=fill)
        return arr

    open_ = _mat("open", np.nan, np.float64)
    high = _mat("high", np.nan, np.float64)
    low = _mat("low", np.nan, np.float64)
    close = _mat("close", np.nan, np.float64)
    ohlc4 = 0.25 * (open_ + high + low + close)
    volume = _mat("volume", np.nan, np.float64)
    quote_volume = _mat("quote_volume", np.nan, np.float64)
    taker_buy_volume = _mat("taker_buy_volume", np.nan, np.float64)
    taker_buy_quote_volume = _mat("taker_buy_quote_volume", np.nan, np.float64)
    trades = _mat("trades", np.nan, np.float64)
    mark_close = _mat("mark_close", np.nan, np.float64)
    premium_close = _mat("premium_close", np.nan, np.float64)
    open_next_1h = _mat("open_next_1h", np.nan, np.float64)
    p_bar_5m = _mat("p_bar_5m", np.nan, np.float64)
    pbar_fallback_5m = _mat("pbar_fallback", False, bool)
    funding_per_h = _mat("funding_per_h", np.nan, np.float64)
    funding_event_rate = _mat("funding_event_rate", np.nan, np.float64)
    funding_interval_h = _mat("funding_interval_h", np.nan, np.float64)
    funding_settles = _mat("funding_settles_at_close", False, bool)
    time_to_next_funding = _mat("time_to_next_funding", np.nan, np.float64)
    contract_epoch = _mat("contract_epoch", -1, np.int32)
    is_frozen = _mat("is_frozen", False, bool)
    in_top30 = _mat("in_top30_pit", False, bool)
    in_alt5 = _mat("in_alt5_pit_nosurv", False, bool)
    tradable = _mat("tradable", False, bool)
    rank_top30 = _mat("rank_top30", -1, np.int16)

    present = np.zeros((t_len, n_sym), dtype=bool)
    present[t_idx, s_idx] = True

    # Physical-range guard on p_bar_5m outside next-1h [low, high]
    next_adj = np.zeros((t_len, n_sym), dtype=bool)
    next_adj[:-1] = (
        np.isfinite(p_bar_5m[:-1]) & (p_bar_5m[:-1] > 0.0)
        & np.isfinite(low[1:]) & np.isfinite(high[1:]) & (low[1:] > 0.0) & (high[1:] > 0.0)
    )
    outside = np.zeros((t_len, n_sym), dtype=bool)
    outside[:-1] = next_adj[:-1] & ((p_bar_5m[:-1] < low[1:] * 0.999) | (p_bar_5m[:-1] > high[1:] * 1.001))
    corrupt = outside & (in_top30 | in_alt5)
    if np.any(corrupt):
        repl = np.where(np.isfinite(open_next_1h) & (open_next_1h > 0.0), open_next_1h, ohlc4)
        p_bar_5m = np.where(corrupt, repl, p_bar_5m)

    has_pbar = np.isfinite(p_bar_5m) & (p_bar_5m > 0.0)
    fill_is_ohlc4 = (~has_pbar) & present & np.isfinite(ohlc4) & (ohlc4 > 0.0)
    p_fill = np.where(has_pbar, p_bar_5m, np.where(fill_is_ohlc4, ohlc4, np.nan))

    dt_idx = pd.to_datetime(ts_ms, unit="ms", utc=True)
    months = dt_idx.strftime("%Y-%m").to_numpy()
    day_ids = (ts_ms // 86_400_000).astype(np.int64)
    is_day_00 = np.asarray(dt_idx.hour == 0, dtype=bool)

    tier_hs = np.full((t_len, n_sym), 2.00, dtype=np.float64)
    tier_bs = np.full((t_len, n_sym), 2.00, dtype=np.float64)
    is_liq_alt = (rank_top30 >= 3) & (rank_top30 <= 15)
    tier_hs[is_liq_alt] = 1.00
    for maj in ("BTCUSDT", "ETHUSDT"):
        if maj in sym_to_idx:
            mi = sym_to_idx[maj]
            tier_hs[:, mi] = 0.25
            tier_bs[:, mi] = 1.00

    active_nf = present & (~is_frozen) & np.isfinite(close) & (close > 0.0) & (contract_epoch >= 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_c = np.where(active_nf, np.log(close), np.nan)

    r_1h = np.full((t_len, n_sym), np.nan, dtype=np.float64)
    valid_1h = active_nf[1:] & active_nf[:-1] & (contract_epoch[1:] == contract_epoch[:-1])
    r_1h[1:] = np.where(valid_1h, log_c[1:] - log_c[:-1], np.nan)

    r_df = pd.DataFrame(r_1h)
    sigma_720 = r_df.rolling(720, min_periods=168).std(ddof=1).to_numpy(dtype=np.float64)
    sigma_ann = np.where(
        np.isfinite(sigma_720),
        np.maximum(sigma_720 * math.sqrt(HOURS_PER_YEAR), SIGMA_ANN_FLOOR),
        np.nan,
    )

    r_72h, valid_72h = _rolling_epoch_log_ret(log_c, active_nf, contract_epoch, 72, 0.80)
    r_168h, valid_168h = _rolling_epoch_log_ret(log_c, active_nf, contract_epoch, 168, 0.80)
    r_336h, valid_336h = _rolling_epoch_log_ret(log_c, active_nf, contract_epoch, 336, 0.80)
    r_720h, valid_720h = _rolling_epoch_log_ret(log_c, active_nf, contract_epoch, 720, 0.80)

    is_me = np.zeros(t_len, dtype=bool)
    is_me[:-1] = months[:-1] != months[1:]
    c_ok = present & (~is_frozen) & (contract_epoch >= 0) & np.isfinite(p_fill) & (p_fill > 0.0) & tradable
    ch_top30 = c_ok & in_top30
    ch_top30[:-1] &= (~is_me[:-1, None]) | in_top30[1:]
    ch_alt5 = c_ok & in_alt5
    ch_alt5[:-1] &= (~is_me[:-1, None]) | in_alt5[1:]

    next_bar_cont = np.zeros((t_len, n_sym), dtype=bool)
    next_bar_cont[:-1] = (
        present[:-1] & present[1:] & (~is_frozen[:-1]) & (~is_frozen[1:])
        & (contract_epoch[:-1] >= 0) & (contract_epoch[1:] == contract_epoch[:-1])
        & np.isfinite(p_fill[:-1]) & np.isfinite(p_fill[1:]) & (p_fill[:-1] > 0.0) & (p_fill[1:] > 0.0)
    )

    if sv == "v1":
        pre_start_idx = int((PRETRAIN_START_MS - ts_min) // HOUR_MS)
        pre_end_idx = int((PRETRAIN_LAST_H24_MS - ts_min) // HOUR_MS)
        sel_start_idx = int((SEL_START_MS - ts_min) // HOUR_MS)
        sel_end_idx = int((SEL_LAST_H24_MS - ts_min) // HOUR_MS)
    else:
        pre_start_idx = int((V3_DEV_START_MS - ts_min) // HOUR_MS)
        pre_end_idx = int((V3_DEV_END_MS - ts_min) // HOUR_MS)
        sel_start_idx = int((V3_EXAM_2024_START_MS - ts_min) // HOUR_MS)
        sel_end_idx = int((V3_EXAM_2024_END_MS - ts_min) // HOUR_MS)

    return MarketPanel(
        ts_ms=ts_ms,
        months=months,
        day_ids=day_ids,
        is_day_00=is_day_00,
        symbols=symbols,
        sym_to_idx=sym_to_idx,
        btc_idx=btc_idx,
        specs=specs,
        open_=open_,
        high=high,
        low=low,
        close=close,
        ohlc4=ohlc4,
        volume=volume,
        quote_volume=quote_volume,
        taker_buy_volume=taker_buy_volume,
        taker_buy_quote_volume=taker_buy_quote_volume,
        trades=trades,
        mark_close=mark_close,
        premium_close=premium_close,
        p_fill=p_fill,
        fill_is_ohlc4=fill_is_ohlc4,
        pbar_fallback_5m=pbar_fallback_5m,
        funding_per_h=funding_per_h,
        funding_event_rate=funding_event_rate,
        funding_interval_h=funding_interval_h,
        funding_settles=funding_settles,
        time_to_next_funding=time_to_next_funding,
        contract_epoch=contract_epoch,
        is_frozen=is_frozen,
        present=present,
        tradable=tradable,
        in_top30=in_top30,
        in_alt5=in_alt5,
        can_hold_next_top30=ch_top30,
        can_hold_next_alt5=ch_alt5,
        next_bar_contiguous_same_epoch=next_bar_cont,
        tier_half_spread_bps=tier_hs,
        tier_base_slip_bps=tier_bs,
        r_1h=r_1h,
        r_72h=r_72h,
        r_168h=r_168h,
        r_336h=r_336h,
        r_720h=r_720h,
        valid_72h=valid_72h,
        valid_168h=valid_168h,
        valid_336h=valid_336h,
        valid_720h=valid_720h,
        sigma_720=sigma_720,
        sigma_ann=sigma_ann,
        pretrain_start_idx=pre_start_idx,
        pretrain_end_idx=pre_end_idx,
        sel_start_idx=sel_start_idx,
        sel_end_idx=sel_end_idx,
    )
