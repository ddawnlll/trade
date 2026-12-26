"""Phase 2 Round 1 — Real-data edge discovery backtest & statistical evaluation.

Strictly implements locked ``research/phase2/phase2_preregistration.md``:
  - Hard runtime seal check via ``assert_unsealed()`` (cutoff: 2023-12-18 00:00:00Z).
  - Zero-tuned Round 1 baselines: E0_no_trade, E1a_tsmom, E1b_tsmom_longflat,
    E2_csmom, E3_funding_carry, E4_post_liq_reversal, E5_mom_plus_funding.
  - Warmup history from ``warmup_2020_12.parquet`` for causal rolling indicators only.
  - Post-close 5m VWAP execution price ``p_bar_5m`` with flagged OHLC4 fallback.
  - Zero cross-epoch / frozen-bar PnL; forced taker close on halt/epoch/delist/exit.
  - Exact snapped funding cashflow (positive rate => LONG pays, SHORT receives).
  - Cost regimes from ``costs.py``: taker_1x (primary), taker_2x (stress), maker_70 (sens).
  - Account tracks (independent): acct_10k_top30, acct_1k_top30, acct_100_alt5.
  - Exact Decimal ROUND_FLOOR quantization via ``round_portfolio_no_leverage`` (<= 1.0x).
  - External ``DailyLossBreaker(limit_frac=0.25)`` outside every strategy.
  - 168h circular block bootstrap (B=1,000, SEED_P2_BOOT=20260201).
  - 10,000-path 168h block-bootstrap MC DD (8,760h, SEED_P2_MC_DD=20260202) w/ 25% daily breaker.
  - Running Deflated Sharpe Ratio (Bailey & Lopez de Prado 2014) + empirical K_eff.
  - Fixed infra cost reporting: $0, $2, $5, $10, $20/mo in USDT and %.

Research code only — no live orders, no exchange keys, no real money.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import kurtosis as scipy_kurtosis
from scipy.stats import norm
from scipy.stats import skew as scipy_skew

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.pipeline.artifacts import append_trials_rows, count_trials_rows
from research.pipeline.costs import (
    CONSERVATION_TOL_USDT,
    VIP0_MAKER_FEE,
    VIP0_TAKER_FEE,
    compute_be_sr_log,
    compute_maker_effective_cost,
    compute_one_way_cost,
    summarize_net_pnl,
)
from research.pipeline.execution import DailyLossBreaker, round_portfolio_no_leverage
from research.pipeline.splits import (
    HOUR_MS,
    PRETRAIN_LAST_H24_MS,
    PRETRAIN_START_MS,
    SEALED_CUTOFF_MS,
    SEL_LAST_H24_MS,
    SEL_START_MS,
    assert_unsealed,
)

# Locked immutable constants (phase2_preregistration.md)
SEED_P2_BOOT: int = 20260201
SEED_P2_MC_DD: int = 20260202

BLOCK_LEN_H: int = 168
N_BOOT: int = 1_000
N_MC_PATHS: int = 10_000
MC_HORIZON_H: int = 8_760
DAILY_BREAKER_FRAC: float = 0.25
SIGMA_TARGET_ANN: float = 0.12
SIGMA_ANN_FLOOR: float = 0.10
COV_SHRINK: float = 0.50
K_VOL_SLIP: float = 0.05
MAKER_FILL_PROB: float = 0.70
MAKER_ADV_SEL_BPS: float = 2.0
EULER_GAMMA: float = 0.5772156649015329
HOURS_PER_YEAR: float = 8_760.0
HOURS_PER_MONTH: float = 730.0  # 8760 / 12

FIXED_COSTS_MONTHLY: tuple[float, ...] = (0.0, 2.0, 5.0, 10.0, 20.0)
COST_REGIMES: tuple[str, ...] = ("taker_1x", "taker_2x", "maker_70")
ACCOUNT_TRACKS: tuple[dict[str, Any], ...] = (
    {"track_id": "acct_10k_top30", "equity": 10_000.0, "universe": "top30_pit"},
    {"track_id": "acct_1k_top30", "equity": 1_000.0, "universe": "top30_pit"},
    {"track_id": "acct_100_alt5", "equity": 100.0, "universe": "alt5_pit"},
)
EDGES: tuple[str, ...] = (
    "E0_no_trade",
    "E1a_tsmom",
    "E1b_tsmom_longflat",
    "E2_csmom",
    "E3_funding_carry",
    "E4_post_liq_reversal",
    "E5_mom_plus_funding",
)

PANEL_DIR = ROOT / "data" / "unsealed_panel"
FEASIBILITY_PARQUET = ROOT / "research" / "phase0" / "symbol_feasibility.parquet"
TRIALS_PARQUET = ROOT / "research" / "trials.parquet"
DEFAULT_OUT_DIR = ROOT / "research" / "phase2"

# Standard Binance $5 alt proxy for delisted symbols absent from live exchange_info.json
# Documented explicitly in phase2_round1_report.md (spec_source = "delisted_proxy_5usdt")
DELISTED_PROXY_SPEC: dict[str, Decimal] = {
    "min_notional": Decimal("5"),
    "lot_step": Decimal("0.001"),
    "mkt_lot_step": Decimal("0.001"),
    "lot_min_qty": Decimal("0.001"),
    "mkt_lot_min_qty": Decimal("0.001"),
}

TRIALS_HEADER = [
    "trial_id",
    "phase",
    "date_utc",
    "author",
    "variant_name",
    "universe",
    "account_size_usdt",
    "slice",
    "metric_name",
    "metric_value",
    "ci_low",
    "ci_high",
    "status",
    "notes",
    "code_ref",
]


@dataclass
class PanelData:
    """Dense (T, N) aligned matrices built strictly from unsealed data + warmup."""

    ts_ms: np.ndarray  # (T,) int64 UTC open_time_ms
    symbols: list[str]  # len N
    sym_to_idx: dict[str, int]
    btc_idx: int
    specs: list[dict[str, Any]]  # len N Decimal specs
    spec_sources: list[str]  # len N
    months: np.ndarray  # (T,) str 'YYYY-MM'
    day_ids: np.ndarray  # (T,) int64 UTC day id
    is_day_00: np.ndarray  # (T,) bool (00:00 UTC)
    is_mon_00: np.ndarray  # (T,) bool (Mon 00:00 UTC)

    # Raw & fill matrices (T, N)
    open_: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    ohlc4: np.ndarray
    volume: np.ndarray
    mark_close: np.ndarray
    premium_close: np.ndarray
    p_bar_5m: np.ndarray
    pbar_fallback_5m: np.ndarray  # True if build_unsealed_dataset fell back inside 5m bar
    p_fill: np.ndarray  # p_bar_5m filled with ohlc4 when NaN on non-final bar
    fill_is_ohlc4: np.ndarray  # True if p_bar_5m was NaN and ohlc4 substituted
    funding_per_h: np.ndarray
    funding_event_rate: np.ndarray
    funding_interval_h: np.ndarray
    funding_settles: np.ndarray
    contract_epoch: np.ndarray  # int32 (-1 where absent)
    present: np.ndarray  # bool
    is_frozen: np.ndarray  # bool
    burn_in_ok: np.ndarray  # bool
    force_close_flag: np.ndarray  # bool
    last_active_before_halt: np.ndarray  # bool
    in_top30: np.ndarray  # bool
    in_alt5: np.ndarray  # bool
    tradable: np.ndarray  # bool
    rank_top30: np.ndarray  # int16 (-1 if not in top30)
    tier_half_spread_bps: np.ndarray  # (T, N) float64
    tier_base_slip_bps: np.ndarray  # (T, N) float64

    # Causal rolling features (T, N) — all strictly using data <= bar t close
    r_1h: np.ndarray  # NaN on cross-epoch, frozen, or missing
    sigma_720: np.ndarray
    sigma_ann: np.ndarray
    sigma_168: np.ndarray
    r_4h: np.ndarray
    r_24h: np.ndarray
    r_72h: np.ndarray
    r_168h: np.ndarray
    r_336h: np.ndarray
    valid_4h: np.ndarray
    valid_24h: np.ndarray
    valid_72h: np.ndarray
    valid_168h: np.ndarray
    valid_336h: np.ndarray
    vol_mean_168_prev: np.ndarray  # strictly [t-168 .. t-1] non-frozen same-epoch
    beta_720: np.ndarray
    e2_score: np.ndarray  # causal residual momentum score (168/336 skip-24h)
    e2_score_valid: np.ndarray
    f_bar_168: np.ndarray  # annualized trailing 7d funding rate (NaN if any missing in 168h)
    f_bar_168_valid: np.ndarray  # True iff complete 168h funding, interval > 2h, >=168h active epoch
    p_ann_168: np.ndarray  # 1095 * mean_168(premium_close)
    p_ann_168_valid: np.ndarray  # True iff >=80% valid premium_close in 168h
    s_carry: np.ndarray
    epoch_active_run: np.ndarray  # consecutive active non-frozen bars in current contract_epoch

    # Precomputed step safety flags (T, N): True if holding from bar t close into bar t+1 close is valid
    can_hold_next_top30: np.ndarray
    can_hold_next_alt5: np.ndarray
    next_bar_contiguous_same_epoch: np.ndarray

    # Slice indices
    pretrain_start_idx: int
    pretrain_end_idx: int  # inclusive
    sel_start_idx: int
    sel_end_idx: int  # inclusive


def load_symbol_specs(symbols: list[str]) -> tuple[list[dict[str, Any]], list[str]]:
    """Load live Binance filter specs from symbol_feasibility.parquet with explicit $5 alt proxy."""
    sf = pd.read_parquet(FEASIBILITY_PARQUET)
    by_sym: dict[str, dict[str, Decimal]] = {}
    for row in sf.itertuples(index=False):
        by_sym[str(row.symbol)] = {
            "min_notional": Decimal(str(row.min_notional_usdt)),
            "lot_step": Decimal(str(row.lot_step_size)),
            "mkt_lot_step": Decimal(str(row.mkt_lot_step_size)),
            "lot_min_qty": Decimal(str(row.lot_min_qty)),
            "mkt_lot_min_qty": Decimal(str(row.mkt_lot_min_qty)),
        }
    specs: list[dict[str, Any]] = []
    sources: list[str] = []
    for sym in symbols:
        if sym in by_sym:
            specs.append(by_sym[sym])
            sources.append("live_2026-12-24")
        else:
            specs.append(dict(DELISTED_PROXY_SPEC))
            sources.append("delisted_proxy_5usdt")
    return specs, sources


def _rolling_epoch_log_ret(
    log_c: np.ndarray,
    active_non_frozen: np.ndarray,
    epoch: np.ndarray,
    lag: int,
    min_active_frac: float = 0.80,
) -> tuple[np.ndarray, np.ndarray]:
    """Causal L-hour log return requiring same epoch at t and t-L and >=80% active bars in (t-L, t]."""
    t_len, n_sym = log_c.shape
    ret = np.full((t_len, n_sym), np.nan, dtype=np.float64)
    ok = np.zeros((t_len, n_sym), dtype=bool)
    if lag >= t_len:
        return ret, ok

    same_ep = (epoch[lag:] >= 0) & (epoch[lag:] == epoch[:-lag])
    # Prefix sum of active_non_frozen for fast window count over (t-lag, t]
    csum = np.vstack([np.zeros((1, n_sym), dtype=np.int32), np.cumsum(active_non_frozen.astype(np.int32), axis=0)])
    act_cnt = csum[lag + 1 :] - csum[1 : t_len - lag + 1]
    min_cnt = int(math.ceil(min_active_frac * lag))
    fin = np.isfinite(log_c[lag:]) & np.isfinite(log_c[:-lag]) & active_non_frozen[lag:] & active_non_frozen[:-lag]
    valid = same_ep & (act_cnt >= min_cnt) & fin
    ret[lag:] = np.where(valid, log_c[lag:] - log_c[:-lag], np.nan)
    ok[lag:] = valid
    return ret, ok


def _compute_cost_components(
    half_spread_bps: float,
    base_slip_bps: float,
    vol_1h: float,
    regime: str,
) -> tuple[float, float, float, float]:
    """Return (c_one_way, fee_frac, spread_frac, slip_frac) exact decomposition matching costs.py."""
    v = float(vol_1h) if (math.isfinite(vol_1h) and vol_1h >= 0.0) else 0.0
    if regime == "taker_1x":
        c = compute_one_way_cost(
            half_spread_bps=half_spread_bps,
            base_slip_bps=base_slip_bps,
            regime_mult=1.0,
            vol_1h=v,
            k_vol=K_VOL_SLIP,
            taker_fee=VIP0_TAKER_FEE,
        )
        fee = VIP0_TAKER_FEE
        spr = half_spread_bps * 1e-4
        slp = base_slip_bps * 1e-4 + K_VOL_SLIP * v
    elif regime == "taker_2x":
        c1 = compute_one_way_cost(
            half_spread_bps=half_spread_bps,
            base_slip_bps=base_slip_bps,
            regime_mult=1.0,
            vol_1h=v,
            k_vol=K_VOL_SLIP,
            taker_fee=VIP0_TAKER_FEE,
        )
        c = 2.0 * c1
        fee = 2.0 * VIP0_TAKER_FEE
        spr = 2.0 * half_spread_bps * 1e-4
        slp = 2.0 * (base_slip_bps * 1e-4 + K_VOL_SLIP * v)
    elif regime == "maker_70":
        c = compute_maker_effective_cost(
            half_spread_bps=half_spread_bps,
            maker_fee=VIP0_MAKER_FEE,
            fill_prob=MAKER_FILL_PROB,
            adverse_sel_bps=MAKER_ADV_SEL_BPS,
            taker_fee=VIP0_TAKER_FEE,
        )
        fee = MAKER_FILL_PROB * VIP0_MAKER_FEE + (1.0 - MAKER_FILL_PROB) * VIP0_TAKER_FEE
        spr = (1.0 - MAKER_FILL_PROB) * half_spread_bps * 1e-4
        slp = MAKER_ADV_SEL_BPS * 1e-4
    else:
        raise ValueError(f"Unknown cost regime: {regime!r}")

    assert abs((fee + spr + slp) - c) <= 1e-12, f"Cost decomposition mismatch: {fee+spr+slp} vs {c}"
    return c, fee, spr, slp


def _compute_cost_arrays_1x(panel: PanelData, t: int, idxs: np.ndarray) -> np.ndarray:
    """Vectorized one-way taker_1x cost fractions for selected coin indices at bar t."""
    hs = panel.tier_half_spread_bps[t, idxs]
    bs = panel.tier_base_slip_bps[t, idxs]
    v = np.where(np.isfinite(panel.sigma_720[t, idxs]) & (panel.sigma_720[t, idxs] >= 0.0), panel.sigma_720[t, idxs], 0.0)
    return VIP0_TAKER_FEE + (hs + bs) * 1e-4 + K_VOL_SLIP * v


def load_panel_data() -> tuple[PanelData, dict[str, Any]]:
    """Load unsealed panel + 2020-12 warmup, verify seal, build dense causal feature matrices."""
    t0 = time.time()
    hp_path = PANEL_DIR / "hourly_panel.parquet"
    wp_path = PANEL_DIR / "warmup_2020_12.parquet"
    mu_path = PANEL_DIR / "monthly_universe.parquet"

    cols = [
        "open_time_ms",
        "symbol",
        "month",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "mark_close",
        "premium_close",
        "open_next_1h",
        "p_bar_5m",
        "pbar_fallback",
        "funding_per_h",
        "funding_event_rate",
        "funding_interval_h",
        "funding_settles_at_close",
        "contract_epoch",
        "burn_in_ok",
        "is_frozen",
        "force_close_flag",
        "last_active_before_halt",
        "in_top30_pit",
        "in_alt5_pit",
        "tradable",
    ]
    hp = pd.read_parquet(hp_path, columns=cols)
    wp = pd.read_parquet(wp_path, columns=cols)
    mu = pd.read_parquet(mu_path, columns=["month", "symbol", "rank_top30", "in_top30_pit", "in_alt5_pit", "spec_source"])

    # HARD RUNTIME SEAL CHECK (phase2_preregistration.md Sec 1)
    assert_unsealed(hp["open_time_ms"])
    assert_unsealed(wp["open_time_ms"])
    max_hp_ms = int(hp["open_time_ms"].max())
    assert max_hp_ms < SEALED_CUTOFF_MS, f"SEAL VIOLATION: max_hp_ms={max_hp_ms} >= {SEALED_CUTOFF_MS}"
    assert int(wp["open_time_ms"].max()) < PRETRAIN_START_MS, "Warmup must lie strictly before 2021-01-01!"

    # Merge causal monthly rank_top30 for cost tiers (strictly pre-month)
    hp = hp.merge(mu[["month", "symbol", "rank_top30"]], on=["month", "symbol"], how="left")
    hp["rank_top30"] = hp["rank_top30"].fillna(-1).astype(np.int16)
    wp["rank_top30"] = np.int16(-1)

    df = pd.concat([wp, hp], ignore_index=True)
    del hp, wp
    df = df.sort_values(["open_time_ms", "symbol"])

    # Full continuous hourly grid from warmup start through unsealed end
    ts_min = int(df["open_time_ms"].min())
    ts_max = int(df["open_time_ms"].max())
    ts_ms = np.arange(ts_min, ts_max + HOUR_MS, HOUR_MS, dtype=np.int64)
    assert_unsealed(ts_ms)
    t_len = len(ts_ms)

    symbols = sorted(df["symbol"].unique().tolist())
    n_sym = len(symbols)
    sym_to_idx = {s: i for i, s in enumerate(symbols)}
    btc_idx = sym_to_idx["BTCUSDT"]

    specs, spec_sources = load_symbol_specs(symbols)

    # Map rows directly into dense (T, N) arrays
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
    mark_close = _mat("mark_close", np.nan, np.float64)
    premium_close = _mat("premium_close", np.nan, np.float64)
    open_next_1h = _mat("open_next_1h", np.nan, np.float64)
    p_bar_5m = _mat("p_bar_5m", np.nan, np.float64)
    pbar_fallback_5m = _mat("pbar_fallback", False, bool)
    funding_per_h = _mat("funding_per_h", np.nan, np.float64)
    funding_event_rate = _mat("funding_event_rate", np.nan, np.float64)
    funding_interval_h = _mat("funding_interval_h", np.nan, np.float64)
    funding_settles = _mat("funding_settles_at_close", False, bool)
    contract_epoch = _mat("contract_epoch", -1, np.int32)
    is_frozen = _mat("is_frozen", False, bool)
    burn_in_ok = _mat("burn_in_ok", False, bool)
    force_close_flag = _mat("force_close_flag", False, bool)
    last_active_before_halt = _mat("last_active_before_halt", False, bool)
    in_top30 = _mat("in_top30_pit", False, bool)
    in_alt5 = _mat("in_alt5_pit", False, bool)
    tradable = _mat("tradable", False, bool)
    rank_top30 = _mat("rank_top30", -1, np.int16)

    present = np.zeros((t_len, n_sym), dtype=bool)
    present[t_idx, s_idx] = True

    # Physical-range integrity guard on p_bar_5m (catches corrupt Binance 5m CSV rows outside next 1h [low, high])
    corrupt_pbar_mask = np.zeros((t_len, n_sym), dtype=bool)
    corrupt_pbar_events: list[dict[str, Any]] = []
    next_adj = np.zeros((t_len, n_sym), dtype=bool)
    next_adj[:-1] = (
        np.isfinite(p_bar_5m[:-1])
        & (p_bar_5m[:-1] > 0.0)
        & np.isfinite(low[1:])
        & np.isfinite(high[1:])
        & (low[1:] > 0.0)
        & (high[1:] > 0.0)
    )
    outside_rng = np.zeros((t_len, n_sym), dtype=bool)
    outside_rng[:-1] = next_adj[:-1] & (
        (p_bar_5m[:-1] < low[1:] * 0.999) | (p_bar_5m[:-1] > high[1:] * 1.001)
    )
    corrupt_pbar_mask = outside_rng & (in_top30 | in_alt5)
    if np.any(corrupt_pbar_mask):
        ct, cs = np.nonzero(corrupt_pbar_mask)
        for ti, si in zip(ct, cs):
            old_v = float(p_bar_5m[ti, si])
            repl_v = float(open_next_1h[ti, si]) if (math.isfinite(open_next_1h[ti, si]) and open_next_1h[ti, si] > 0.0) else float(ohlc4[ti, si])
            corrupt_pbar_events.append({
                "ts_utc": datetime.fromtimestamp(int(ts_ms[ti]) / 1000.0, tz=timezone.utc).isoformat(),
                "symbol": symbols[int(si)],
                "p_bar_5m_raw": round(old_v, 6),
                "low_next_1h": round(float(low[ti + 1, si]), 6),
                "high_next_1h": round(float(high[ti + 1, si]), 6),
                "replaced_with": round(repl_v, 6),
            })
            p_bar_5m[ti, si] = repl_v

    # Execution fill price: p_bar_5m with flagged OHLC4 fallback when NaN on non-final bar
    has_pbar = np.isfinite(p_bar_5m) & (p_bar_5m > 0.0)
    fill_is_ohlc4 = (~has_pbar) & present & np.isfinite(ohlc4) & (ohlc4 > 0.0)
    p_fill = np.where(has_pbar, p_bar_5m, np.where(fill_is_ohlc4, ohlc4, np.nan))

    # Time calendar helpers
    dt_idx = pd.to_datetime(ts_ms, unit="ms", utc=True)
    months = dt_idx.strftime("%Y-%m").to_numpy()
    day_ids = (ts_ms // 86_400_000).astype(np.int64)
    is_day_00 = np.asarray(dt_idx.hour == 0, dtype=bool)
    is_mon_00 = np.asarray((dt_idx.day_of_week == 0) & (dt_idx.hour == 0), dtype=bool)

    # Tier cost parameters (phase2_preregistration.md Sec 3.2)
    # Default mid-tier alt: half_spread=2.0 bps, base_slip=2.0 bps
    tier_hs = np.full((t_len, n_sym), 2.00, dtype=np.float64)
    tier_bs = np.full((t_len, n_sym), 2.00, dtype=np.float64)
    is_liq_alt = (rank_top30 >= 3) & (rank_top30 <= 15)
    tier_hs[is_liq_alt] = 1.00
    tier_bs[is_liq_alt] = 2.00
    is_major = np.zeros(n_sym, dtype=bool)
    for maj in ("BTCUSDT", "ETHUSDT"):
        if maj in sym_to_idx:
            is_major[sym_to_idx[maj]] = True
    tier_hs[:, is_major] = 0.25
    tier_bs[:, is_major] = 1.00

    # Active non-frozen bars & epoch continuity
    active_nf = present & (~is_frozen) & np.isfinite(close) & (close > 0.0) & (contract_epoch >= 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_c = np.where(active_nf, np.log(close), np.nan)

    # Consecutive active non-frozen bars in current contract_epoch
    epoch_active_run = np.zeros((t_len, n_sym), dtype=np.int32)
    epoch_active_run[0] = active_nf[0].astype(np.int32)
    for t in range(1, t_len):
        same = active_nf[t] & (contract_epoch[t] == contract_epoch[t - 1])
        epoch_active_run[t] = np.where(same, epoch_active_run[t - 1] + 1, active_nf[t].astype(np.int32))

    # 1h log return masked across frozen / epoch / missing boundaries
    r_1h = np.full((t_len, n_sym), np.nan, dtype=np.float64)
    valid_1h = active_nf[1:] & active_nf[:-1] & (contract_epoch[1:] == contract_epoch[:-1])
    r_1h[1:] = np.where(valid_1h, log_c[1:] - log_c[:-1], np.nan)

    # Rolling vol (causal, ddof=1)
    r_df = pd.DataFrame(r_1h)
    sigma_720 = r_df.rolling(720, min_periods=168).std(ddof=1).to_numpy(dtype=np.float64)
    sigma_ann = np.where(np.isfinite(sigma_720), np.maximum(sigma_720 * math.sqrt(HOURS_PER_YEAR), SIGMA_ANN_FLOOR), np.nan)
    sigma_168 = r_df.rolling(168, min_periods=72).std(ddof=1).to_numpy(dtype=np.float64)

    # Multi-horizon causal log returns
    r_4h, valid_4h = _rolling_epoch_log_ret(log_c, active_nf, contract_epoch, 4, min_active_frac=1.0)
    r_24h, valid_24h = _rolling_epoch_log_ret(log_c, active_nf, contract_epoch, 24, min_active_frac=0.80)
    r_72h, valid_72h = _rolling_epoch_log_ret(log_c, active_nf, contract_epoch, 72, min_active_frac=0.80)
    r_168h, valid_168h = _rolling_epoch_log_ret(log_c, active_nf, contract_epoch, 168, min_active_frac=0.80)
    r_336h, valid_336h = _rolling_epoch_log_ret(log_c, active_nf, contract_epoch, 336, min_active_frac=0.80)

    # Strictly past 168h average volume [t-168 .. t-1], non-frozen same-epoch
    vol_clean = np.where(active_nf & np.isfinite(volume) & (volume >= 0.0), volume, np.nan)
    vol_mean_168_prev = (
        pd.DataFrame(vol_clean).shift(1).rolling(168, min_periods=72).mean().to_numpy(dtype=np.float64)
    )
    # Require >= 168h in same epoch for clean E4 surge baseline (or >=72 non-frozen in current epoch)
    vol_mean_168_prev = np.where(epoch_active_run >= 73, vol_mean_168_prev, np.nan)

    # Causal BTC beta (720h, min_periods=168), clipped [0.0, 3.0]
    r_btc = r_df[btc_idx]
    var_btc = r_btc.rolling(720, min_periods=168).var(ddof=1).to_numpy(dtype=np.float64)
    cov_btc = r_df.rolling(720, min_periods=168).cov(r_btc, ddof=1).to_numpy(dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        beta_raw = cov_btc / var_btc[:, None]
    beta_720 = np.where(np.isfinite(beta_raw), np.clip(beta_raw, 0.0, 3.0), np.nan)
    beta_720[:, btc_idx] = 1.0

    # E2 causal residual momentum score (computed strictly at Monday 00:00Z bars for exact speed!)
    # M_{i,t} = 0.5 * sum_{L in {168, 336}} [ sum_{u=t-L+1}^{t-24} (r_i[u] - beta_t * r_BTC[u]) / (sigma_res_720 * sqrt(L-24)) ]
    e2_score = np.full((t_len, n_sym), np.nan, dtype=np.float64)
    e2_score_valid = np.zeros((t_len, n_sym), dtype=bool)
    r_btc_np = r_1h[:, btc_idx]
    mon_indices = np.flatnonzero(is_mon_00)
    for t in mon_indices:
        if t < 336:
            continue
        w_start = max(0, t - 719)
        ri_win = r_1h[w_start : t + 1]  # (W, N)
        rb_win = r_btc_np[w_start : t + 1, None]  # (W, 1)
        b_vec = beta_720[t]  # (N,)
        res_win = ri_win - rb_win * b_vec[None, :]
        # Need >= 168 valid residual points in 720h window
        cnt_720 = np.sum(np.isfinite(res_win), axis=0)
        with np.errstate(all="ignore"):
            sig_res = np.nanstd(res_win, axis=0, ddof=1)
        # Lag windows: u in [t-L+1 .. t-24] => L-24 bars
        # Relative to end of res_win (index -1 = t): index -(24+1) = -25 is t-24 inclusive
        res_144 = res_win[-168:-24]  # t-167 .. t-24 (144 bars)
        res_312 = res_win[-336:-24]  # t-335 .. t-24 (312 bars)
        ok_144 = np.sum(np.isfinite(res_144), axis=0) >= int(math.ceil(0.80 * 144))
        ok_312 = np.sum(np.isfinite(res_312), axis=0) >= int(math.ceil(0.80 * 312))
        same_ep_168 = (contract_epoch[t] >= 0) & (contract_epoch[t] == contract_epoch[t - 168])
        same_ep_336 = (contract_epoch[t] >= 0) & (contract_epoch[t] == contract_epoch[t - 336])
        valid = (
            (cnt_720 >= 168)
            & np.isfinite(sig_res)
            & (sig_res > 0.0)
            & ok_144
            & ok_312
            & same_ep_168
            & same_ep_336
            & np.isfinite(b_vec)
        )
        valid[btc_idx] = False
        if np.any(valid):
            with np.errstate(all="ignore"):
                s1 = np.nansum(res_144[:, valid], axis=0) / (sig_res[valid] * math.sqrt(144.0))
                s2 = np.nansum(res_312[:, valid], axis=0) / (sig_res[valid] * math.sqrt(312.0))
            sc = 0.5 * (s1 + s2)
            e2_score[t, valid] = sc
            e2_score_valid[t, valid] = np.isfinite(sc)

    # E3 / E5 trailing 168h funding & premium index
    # Require ZERO NaN funding in trailing 168h, interval_h > 2h, and >=168h active run in current epoch
    f_df = pd.DataFrame(funding_per_h)
    f_cnt_168 = f_df.rolling(168, min_periods=1).count().to_numpy(dtype=np.float64)
    f_sum_168 = f_df.rolling(168, min_periods=168).sum().to_numpy(dtype=np.float64)
    f_bar_168 = (HOURS_PER_YEAR / 168.0) * f_sum_168
    crisis_int = np.isfinite(funding_interval_h) & (funding_interval_h <= 2.0)
    f_bar_168_valid = (
        (f_cnt_168 == 168.0)
        & np.isfinite(f_bar_168)
        & (~crisis_int)
        & (epoch_active_run >= 168)
    )

    p_df = pd.DataFrame(np.where(active_nf, premium_close, np.nan))
    p_cnt_168 = p_df.rolling(168, min_periods=1).count().to_numpy(dtype=np.float64)
    p_mean_168 = p_df.rolling(168, min_periods=135).mean().to_numpy(dtype=np.float64)
    p_ann_168 = 1095.0 * p_mean_168
    p_ann_168_valid = (p_cnt_168 >= 135.0) & np.isfinite(p_ann_168)  # 0.80 * 168 = 134.4 -> 135

    s_carry = np.where(
        f_bar_168_valid,
        np.where(p_ann_168_valid, 0.75 * f_bar_168 + 0.25 * p_ann_168, f_bar_168),
        np.nan,
    )

    # REALIZATION ONLY (never read at bar t close for trade/rebalance/eligibility decisions!):
    # Physical continuity check for settling a previously held position from t-1 -> t.
    next_bar_ok = np.zeros((t_len, n_sym), dtype=bool)
    next_bar_ok[:-1] = (
        present[:-1]
        & present[1:]
        & (~is_frozen[:-1])
        & (~is_frozen[1:])
        & (contract_epoch[:-1] >= 0)
        & (contract_epoch[1:] == contract_epoch[:-1])
        & np.isfinite(p_fill[:-1])
        & np.isfinite(p_fill[1:])
        & (p_fill[:-1] > 0.0)
        & (p_fill[1:] > 0.0)
    )
    # RT-P2-02 FIX: Strictly causal bar-t holding/eligibility masks (ZERO t+1 data reads!).
    # Never reads present[t+1], is_frozen[t+1], contract_epoch[t+1], p_fill[t+1], tradable[t+1],
    # force_close_flag[t], or last_active_before_halt[t].
    # Only the deterministic pre-computed monthly PIT universe exit at month-end 23:00Z is known causally
    # (monthly_universe.parquet for month M+1 uses strictly data < month_start_ms).
    is_month_end = np.zeros(t_len, dtype=bool)
    is_month_end[:-1] = months[:-1] != months[1:]
    causal_ok_t = (
        present
        & (~is_frozen)
        & (contract_epoch >= 0)
        & np.isfinite(p_fill)
        & (p_fill > 0.0)
        & tradable
    )
    can_hold_next_top30 = causal_ok_t & in_top30
    can_hold_next_alt5 = causal_ok_t & in_alt5
    can_hold_next_top30[:-1] &= (~is_month_end[:-1, None]) | in_top30[1:]
    can_hold_next_alt5[:-1] &= (~is_month_end[:-1, None]) | in_alt5[1:]

    # Exact slice indices
    pretrain_start_idx = int(np.searchsorted(ts_ms, PRETRAIN_START_MS))
    pretrain_end_idx = int(np.searchsorted(ts_ms, PRETRAIN_LAST_H24_MS))
    sel_start_idx = int(np.searchsorted(ts_ms, SEL_START_MS))
    sel_end_idx = int(np.searchsorted(ts_ms, SEL_LAST_H24_MS))

    assert ts_ms[pretrain_start_idx] == PRETRAIN_START_MS
    assert ts_ms[pretrain_end_idx] == PRETRAIN_LAST_H24_MS
    assert ts_ms[sel_start_idx] == SEL_START_MS
    assert ts_ms[sel_end_idx] == SEL_LAST_H24_MS

    # Metadata summary
    n_delisted = sum(1 for s in spec_sources if s == "delisted_proxy_5usdt")
    meta = {
        "load_elapsed_s": round(time.time() - t0, 2),
        "n_timestamps_with_warmup": t_len,
        "n_symbols": n_sym,
        "n_live_spec_symbols": n_sym - n_delisted,
        "n_delisted_proxy_symbols": n_delisted,
        "delisted_proxy_symbols": [s for s, src in zip(symbols, spec_sources) if src == "delisted_proxy_5usdt"],
        "max_open_time_ms": int(ts_ms[-1]),
        "max_open_time_utc": datetime.fromtimestamp(int(ts_ms[-1]) / 1000.0, tz=timezone.utc).isoformat(),
        "sealed_cutoff_ms": SEALED_CUTOFF_MS,
        "pretrain_bars_h24": pretrain_end_idx - pretrain_start_idx + 1,
        "selection_bars_h24": sel_end_idx - sel_start_idx + 1,
        "member_ohlc4_fallback_total": int((fill_is_ohlc4[pretrain_start_idx:, :] & (in_top30[pretrain_start_idx:, :] | in_alt5[pretrain_start_idx:, :])).sum()),
        "member_5m_vol0_fallback_total": int((pbar_fallback_5m[pretrain_start_idx:, :] & (in_top30[pretrain_start_idx:, :] | in_alt5[pretrain_start_idx:, :])).sum()),
        "corrupt_pbar_replaced_count": len(corrupt_pbar_events),
        "corrupt_pbar_events": corrupt_pbar_events,
    }

    panel = PanelData(
        ts_ms=ts_ms,
        symbols=symbols,
        sym_to_idx=sym_to_idx,
        btc_idx=btc_idx,
        specs=specs,
        spec_sources=spec_sources,
        months=months,
        day_ids=day_ids,
        is_day_00=is_day_00,
        is_mon_00=is_mon_00,
        open_=open_,
        high=high,
        low=low,
        close=close,
        ohlc4=ohlc4,
        volume=volume,
        mark_close=mark_close,
        premium_close=premium_close,
        p_bar_5m=p_bar_5m,
        pbar_fallback_5m=pbar_fallback_5m,
        p_fill=p_fill,
        fill_is_ohlc4=fill_is_ohlc4,
        funding_per_h=funding_per_h,
        funding_event_rate=funding_event_rate,
        funding_interval_h=funding_interval_h,
        funding_settles=funding_settles,
        contract_epoch=contract_epoch,
        present=present,
        is_frozen=is_frozen,
        burn_in_ok=burn_in_ok,
        force_close_flag=force_close_flag,
        last_active_before_halt=last_active_before_halt,
        in_top30=in_top30,
        in_alt5=in_alt5,
        tradable=tradable,
        rank_top30=rank_top30,
        tier_half_spread_bps=tier_hs,
        tier_base_slip_bps=tier_bs,
        r_1h=r_1h,
        sigma_720=sigma_720,
        sigma_ann=sigma_ann,
        sigma_168=sigma_168,
        r_4h=r_4h,
        r_24h=r_24h,
        r_72h=r_72h,
        r_168h=r_168h,
        r_336h=r_336h,
        valid_4h=valid_4h,
        valid_24h=valid_24h,
        valid_72h=valid_72h,
        valid_168h=valid_168h,
        valid_336h=valid_336h,
        vol_mean_168_prev=vol_mean_168_prev,
        beta_720=beta_720,
        e2_score=e2_score,
        e2_score_valid=e2_score_valid,
        f_bar_168=f_bar_168,
        f_bar_168_valid=f_bar_168_valid,
        p_ann_168=p_ann_168,
        p_ann_168_valid=p_ann_168_valid,
        s_carry=s_carry,
        epoch_active_run=epoch_active_run,
        can_hold_next_top30=can_hold_next_top30,
        can_hold_next_alt5=can_hold_next_alt5,
        next_bar_contiguous_same_epoch=next_bar_ok,
        pretrain_start_idx=pretrain_start_idx,
        pretrain_end_idx=pretrain_end_idx,
        sel_start_idx=sel_start_idx,
        sel_end_idx=sel_end_idx,
    )
    return panel, meta


def _apply_vol_and_gross_cap(
    w: np.ndarray,
    panel: PanelData,
    t: int,
    idxs: np.ndarray,
    sigma_target: float = SIGMA_TARGET_ANN,
    cov_cache: dict[tuple[int, tuple[int, ...]], np.ndarray] | None = None,
) -> np.ndarray:
    """Apply causal 720h diagonal-shrinkage covariance vol cap (<= 0.12) and gross cap (<= 1.0)."""
    out = w.copy()
    nz = np.abs(out) > 1e-12
    if not np.any(nz):
        return np.zeros_like(out)

    active_local = np.flatnonzero(nz)
    active_global = idxs[active_local]
    key = (t, tuple(int(x) for x in active_global))
    if cov_cache is not None and key in cov_cache:
        cov_ann = cov_cache[key]
    else:
        w0 = max(0, t - 719)
        r_sub = panel.r_1h[w0 : t + 1, active_global]  # (W, m)
        m = r_sub.shape[1]
        if m == 1:
            col = r_sub[:, 0]
            fin = col[np.isfinite(col)]
            var_1h = float(np.var(fin, ddof=1)) if len(fin) >= 2 else 0.0
            cov_ann = np.array([[max(var_1h * HOURS_PER_YEAR, 1e-10)]], dtype=np.float64)
        else:
            # Pairwise-safe covariance matrix on non-NaN observations, then 0.50 diagonal shrinkage
            df_sub = pd.DataFrame(r_sub)
            sample_cov = df_sub.cov(min_periods=24).to_numpy(dtype=np.float64)
            # Replace any remaining NaN off-diagonals with 0, NaN diagonals with median var
            diag = np.diag(sample_cov).copy()
            fin_d = diag[np.isfinite(diag) & (diag > 0.0)]
            fb_var = float(np.median(fin_d)) if len(fin_d) > 0 else (SIGMA_ANN_FLOOR**2 / HOURS_PER_YEAR)
            diag = np.where(np.isfinite(diag) & (diag > 0.0), diag, fb_var)
            sample_cov = np.where(np.isfinite(sample_cov), sample_cov, 0.0)
            np.fill_diagonal(sample_cov, diag)
            cov_1h = (1.0 - COV_SHRINK) * sample_cov + COV_SHRINK * np.diag(diag)
            cov_1h = 0.5 * (cov_1h + cov_1h.T)
            min_eig = float(np.linalg.eigvalsh(cov_1h)[0])
            if min_eig < 1e-12:
                cov_1h = cov_1h + (1e-12 - min_eig) * np.eye(m, dtype=np.float64)
            cov_ann = cov_1h * HOURS_PER_YEAR
        if cov_cache is not None:
            cov_cache[key] = cov_ann

    wa = out[active_local]
    port_var = float(wa @ cov_ann @ wa)
    port_vol = math.sqrt(max(port_var, 0.0))
    if port_vol > sigma_target:
        out *= sigma_target / port_vol

    gross = float(np.sum(np.abs(out)))
    if gross > 1.0:
        out /= gross
    return out


def _apply_one_step_beta_hedge(
    w_long_short: np.ndarray,
    beta_vec: np.ndarray,
) -> tuple[np.ndarray, float, float]:
    """Apply locked 1-step BTC-beta neutralization (alpha_short clipped [0.50, 2.00])."""
    w = w_long_short.copy()
    l_mask = w > 0.0
    s_mask = w < 0.0
    if np.any(l_mask) and np.any(s_mask):
        b_safe = np.where(np.isfinite(beta_vec), beta_vec, 1.0)
        l_beta = float(np.sum(w[l_mask] * b_safe[l_mask]))
        s_beta = float(np.sum(np.abs(w[s_mask]) * b_safe[s_mask]))
        alpha_short = float(np.clip(l_beta / max(s_beta, 1e-6), 0.50, 2.00))
        w[s_mask] *= alpha_short
    gross = float(np.sum(np.abs(w)))
    if gross > 1.0:
        w /= gross
    b_safe = np.where(np.isfinite(beta_vec), beta_vec, 1.0)
    realized_beta = float(np.sum(w * b_safe))
    realized_net = float(np.sum(w))
    return w, realized_beta, realized_net


def _inv_vol_leg_weights(sig_ann: np.ndarray, mask: np.ndarray, leg_sum: float) -> np.ndarray:
    """Inverse-vol weights inside one leg summing to leg_sum (e.g. +0.50 or -0.50)."""
    out = np.zeros_like(sig_ann, dtype=np.float64)
    if not np.any(mask):
        return out
    iv = 1.0 / np.maximum(sig_ann[mask], SIGMA_ANN_FLOOR)
    denom = float(np.sum(iv))
    if denom > 0.0:
        out[mask] = leg_sum * (iv / denom)
    return out


def _circular_block_boot_sharpe(
    r: np.ndarray,
    block_len: int = BLOCK_LEN_H,
    n_boot: int = N_BOOT,
    seed: int = SEED_P2_BOOT,
) -> dict[str, float]:
    """168h circular block bootstrap for annualized hourly Sharpe (2-sided 95% CI, 1-sided L95)."""
    t_len = len(r)
    if t_len == 0 or np.all(r == 0.0) or float(np.std(r, ddof=1)) < 1e-15:
        return {"boot_ci_low": 0.0, "boot_ci_high": 0.0, "boot_l95": 0.0, "boot_mean": 0.0}

    rng = np.random.default_rng(np.random.SeedSequence(seed))
    n_blocks = int(math.ceil(t_len / block_len))
    # Tile r circularly for fast vectorized slice indexing
    r_circ = np.concatenate([r, r[: block_len - 1]])
    offsets = np.arange(block_len, dtype=np.int64)[None, :]
    srs = np.empty(n_boot, dtype=np.float64)
    sqrt_ann = math.sqrt(HOURS_PER_YEAR)
    for b in range(n_boot):
        starts = rng.integers(0, t_len, size=n_blocks)
        idx = (starts[:, None] + offsets).ravel()[:t_len]
        samp = r_circ[idx]
        sd = float(np.std(samp, ddof=1))
        srs[b] = sqrt_ann * float(np.mean(samp)) / sd if sd > 1e-15 else 0.0

    return {
        "boot_ci_low": float(np.percentile(srs, 2.5)),
        "boot_ci_high": float(np.percentile(srs, 97.5)),
        "boot_l95": float(np.percentile(srs, 5.0)),
        "boot_mean": float(np.mean(srs)),
    }


def _circular_block_boot_paired_diff_log_growth(
    r_a: np.ndarray,
    r_b: np.ndarray,
    block_len: int = BLOCK_LEN_H,
    n_boot: int = N_BOOT,
    seed: int = SEED_P2_BOOT + 100,
) -> dict[str, float]:
    """Paired 168h circular block bootstrap for annualized net log-growth difference (A - B)."""
    t_len = len(r_a)
    if t_len == 0 or (np.allclose(r_a, r_b)):
        return {"diff_ann": 0.0, "ci_low": 0.0, "ci_high": 0.0, "p_gt_0": 0.0}
    lg_a = np.log(np.maximum(1.0 + r_a, 1e-12))
    lg_b = np.log(np.maximum(1.0 + r_b, 1e-12))
    d = lg_a - lg_b
    diff_ann = float(np.mean(d) * HOURS_PER_YEAR)
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    n_blocks = int(math.ceil(t_len / block_len))
    d_circ = np.concatenate([d, d[: block_len - 1]])
    offsets = np.arange(block_len, dtype=np.int64)[None, :]
    vals = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        starts = rng.integers(0, t_len, size=n_blocks)
        idx = (starts[:, None] + offsets).ravel()[:t_len]
        vals[b] = float(np.mean(d_circ[idx]) * HOURS_PER_YEAR)
    return {
        "diff_ann": diff_ann,
        "ci_low": float(np.percentile(vals, 2.5)),
        "ci_high": float(np.percentile(vals, 97.5)),
        "p_gt_0": float(np.mean(vals > 0.0)),
    }


def _mc_p_dd30_12m(
    r: np.ndarray,
    block_len: int = BLOCK_LEN_H,
    horizon_h: int = MC_HORIZON_H,
    n_paths: int = N_MC_PATHS,
    breaker_frac: float = DAILY_BREAKER_FRAC,
    seed: int = SEED_P2_MC_DD,
) -> float:
    """10,000-path 168h circular block-bootstrap MC DD probability (>=30% in 12m) w/ 25% daily breaker."""
    t_len = len(r)
    if t_len == 0 or np.all(r == 0.0):
        return 0.0

    # Ensure integer number of days for fast daily breaker chunking (8760 = 365 * 24)
    assert horizon_h % 24 == 0
    n_days = horizon_h // 24
    n_blocks = int(math.ceil(horizon_h / block_len))
    r_circ = np.concatenate([r, r[: block_len - 1]])
    offsets = np.arange(block_len, dtype=np.int64)[None, :]
    rng = np.random.default_rng(np.random.SeedSequence(seed))

    hits = 0
    chunk = 500
    n_done = 0
    while n_done < n_paths:
        m = min(chunk, n_paths - n_done)
        starts = rng.integers(0, t_len, size=(m, n_blocks))
        # Build (m, horizon_h)
        idx = (starts[:, :, None] + offsets[None, :, :]).reshape(m, -1)[:, :horizon_h]
        paths_r = r_circ[idx].reshape(m, n_days, 24)

        # Vectorized exact external 25% UTC daily-loss breaker inside every simulated day
        step_mult = np.maximum(1.0 + paths_r, 0.0)  # (m, n_days, 24)
        day_cum = np.cumprod(step_mult, axis=2)  # intraday relative equity starting at 1.0
        thresh_mult = 1.0 - breaker_frac
        tripped_days = np.any(day_cum <= thresh_mult, axis=2)  # (m, n_days)
        if np.any(tripped_days):
            p_ids, d_ids = np.nonzero(tripped_days)
            for p_i, d_i in zip(p_ids, d_ids):
                dc = day_cum[p_i, d_i]
                first_h = int(np.argmax(dc <= thresh_mult))
                if first_h < 23:
                    day_cum[p_i, d_i, first_h + 1 :] = dc[first_h]

        day_end = day_cum[:, :, -1]  # (m, n_days)
        prev_eq = np.ones((m, n_days), dtype=np.float64)
        if n_days > 1:
            prev_eq[:, 1:] = np.cumprod(day_end[:, :-1], axis=1)
        eq = (prev_eq[:, :, None] * day_cum).reshape(m, horizon_h)
        peak = np.maximum.accumulate(eq, axis=1)
        max_dd = np.max(np.where(peak > 0.0, (peak - eq) / peak, 1.0), axis=1)
        hits += int(np.sum(max_dd >= 0.30))
        n_done += m
    return float(hits / n_paths)


def _compute_dsr(
    r: np.ndarray,
    k_trials: int,
    var_sr_hourly: float,
) -> dict[str, float]:
    """Deflated Sharpe Ratio (Bailey & Lopez de Prado 2014), hourly units matched consistently."""
    t_len = len(r)
    if t_len < 10 or float(np.std(r, ddof=1)) < 1e-15:
        return {"dsr": 0.0, "sr_0_ann": 0.0, "skew": 0.0, "excess_kurt": 0.0}
    sr_hat = float(np.mean(r) / np.std(r, ddof=1))
    g3 = float(scipy_skew(r, bias=False))
    g4_excess = float(scipy_kurtosis(r, fisher=True, bias=False))
    kappa4 = g4_excess + 3.0  # Pearson kurtosis (Normal = 3)

    if k_trials <= 1:
        sr_0 = 0.0
    else:
        std_sr = math.sqrt(max(var_sr_hourly, 1e-18))
        z1 = float(norm.ppf(1.0 - 1.0 / k_trials))
        z2 = float(norm.ppf(1.0 - 1.0 / (k_trials * math.e)))
        sr_0 = std_sr * ((1.0 - EULER_GAMMA) * z1 + EULER_GAMMA * z2)

    denom_sq = 1.0 - g3 * sr_hat + ((kappa4 - 1.0) / 4.0) * (sr_hat**2)
    denom = math.sqrt(max(denom_sq, 1e-12))
    z_stat = (sr_hat - sr_0) * math.sqrt(t_len - 1.0) / denom
    dsr_val = float(norm.cdf(z_stat))
    return {
        "dsr": dsr_val,
        "sr_0_ann": float(sr_0 * math.sqrt(HOURS_PER_YEAR)),
        "skew": g3,
        "excess_kurt": g4_excess,
    }


def _compute_k_eff(returns_list: list[np.ndarray]) -> float:
    """Empirical K_eff = (sum lambda)^2 / sum(lambda^2) of strategy hourly return correlation matrix."""
    valid = [r for r in returns_list if len(r) > 10 and float(np.std(r, ddof=1)) > 1e-15]
    if len(valid) <= 1:
        return float(len(valid))
    mat = np.vstack(valid)
    corr = np.corrcoef(mat)
    corr = np.where(np.isfinite(corr), corr, 0.0)
    np.fill_diagonal(corr, 1.0)
    eigs = np.maximum(np.linalg.eigvalsh(corr), 0.0)
    s1 = float(np.sum(eigs))
    s2 = float(np.sum(eigs**2))
    return float((s1**2) / s2) if s2 > 0.0 else 1.0


def simulate_edge(
    panel: PanelData,
    edge_id: str,
    track: dict[str, Any],
    cost_regime: str,
    slice_name: str,
    cov_cache: dict[tuple[int, tuple[int, ...]], np.ndarray],
) -> tuple[dict[str, Any], np.ndarray]:
    """Run exact causal hour-by-hour simulation for one (edge, track, cost_regime, slice)."""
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

    t_steps = e_idx - s_idx + 1  # number of hourly return transitions
    years = t_steps / HOURS_PER_YEAR
    n_sym = len(panel.symbols)

    # State arrays indexed over ALL symbols (sparse active manipulation for speed)
    qty_exec = np.zeros(n_sym, dtype=np.float64)
    w_ideal_exec = np.zeros(n_sym, dtype=np.float64)  # shadow unrounded weights for rounding drag
    last_fill_px = np.zeros(n_sym, dtype=np.float64)
    last_hs_bps = np.zeros(n_sym, dtype=np.float64)
    last_bs_bps = np.zeros(n_sym, dtype=np.float64)
    last_sig720 = np.zeros(n_sym, dtype=np.float64)
    equity = equity_start
    breaker = DailyLossBreaker(limit_frac=DAILY_BREAKER_FRAC, manual_reset_required=False)

    # Strategy-specific state
    e2_held_long: set[int] = set()
    e2_held_short: set[int] = set()
    e3_active_long: list[int] = []
    e3_active_short: list[int] = []
    e3_basket_on: bool = False
    # E4 per-symbol state
    e4_dir = np.zeros(n_sym, dtype=np.int8)
    e4_entry_px = np.zeros(n_sym, dtype=np.float64)
    e4_entry_sig1h = np.zeros(n_sym, dtype=np.float64)
    e4_entry_t = np.full(n_sym, -1, dtype=np.int64)
    e4_last_exit_t = np.full(n_sym, -10**9, dtype=np.int64)
    e4_last_exit_epoch = np.full(n_sym, -1, dtype=np.int32)

    # Ledgers
    hourly_net_r = np.zeros(t_steps, dtype=np.float64)
    hourly_gross_r = np.zeros(t_steps, dtype=np.float64)
    eq_curve = np.empty(t_steps + 1, dtype=np.float64)
    eq_curve[0] = equity_start

    tot_price_pnl_actual = 0.0
    tot_price_pnl_ideal = 0.0
    tot_funding_drag = 0.0  # positive = paid drag, negative = received income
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
    beta_logs: list[float] = []
    net_w_logs: list[float] = []
    funding_entry_spreads: list[float] = []
    n_e4_entries = 0
    n_e4_stops = 0
    n_e4_maxhold = 0

    for step_i in range(t_steps):
        t = s_idx + step_i
        ts_now = int(panel.ts_ms[t])
        eq_before = equity

        if eq_before <= 0.0 or edge_id == "E0_no_trade":
            eq_curve[step_i + 1] = equity
            continue

        # ------------------------------------------------------------------
        # STEP A (RT-P2-02 FIX): Realize t-1 -> t holding PnL, funding, and
        # any unexpected halt/freeze/epoch-change liquidation AT bar t (zero look-ahead!).
        # ------------------------------------------------------------------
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
                # Unexpected halt / freeze / epoch change occurred AT bar t: liquidate at t-1 last_fill_px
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
                    if edge_id == "E4_post_liq_reversal":
                        e4_dir[g] = 0
                        e4_last_exit_t[g] = t
                        e4_last_exit_epoch[g] = int(panel.contract_epoch[t, g])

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

        eq_after_hold = max(eq_before + bar_price_pnl_actual - bar_funding_drag - (halt_liq_fee + halt_liq_spr + halt_liq_slp), 0.0)
        equity = eq_after_hold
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

        # Update external daily-loss breaker at bar t close using realized equity (strictly outside strategy)
        halted_now = breaker.update(ts_now, equity)

        # Active universe members at bar t (for order generation & rounding)
        u_mask = univ_mask_all[t] & panel.present[t] & np.isfinite(panel.p_fill[t]) & (panel.p_fill[t] > 0.0)
        u_idxs = np.flatnonzero(u_mask)
        held_idxs = np.flatnonzero(qty_exec != 0.0)

        # Union of universe members + any currently held symbol needing forced close
        all_force_close = False
        forced_close_set: set[int] = set()
        for idx in held_idxs:
            if not can_hold_all[t, idx]:
                forced_close_set.add(int(idx))

        # Compute trade target weights ONLY on strategy decision bars (or forced close / breaker)
        new_qty = qty_exec.copy()
        new_ideal_w = w_ideal_exec.copy()
        do_trade_idxs: set[int] = set(forced_close_set)
        target_w_full = np.zeros(n_sym, dtype=np.float64)
        # Keep existing weights by default (only updated on rebalance/exit)
        p_t = panel.p_fill[t]
        if eq_before > 0.0:
            cur_w_full = np.where(np.isfinite(p_t) & (p_t > 0.0), (qty_exec * p_t) / eq_before, 0.0)
        else:
            cur_w_full = np.zeros(n_sym, dtype=np.float64)

        rebal_mode = False
        e4_traded_this_bar = False

        if halted_now:
            if len(held_idxs) > 0:
                all_force_close = True
                for idx in held_idxs:
                    do_trade_idxs.add(int(idx))
                    target_w_full[idx] = 0.0
                    new_ideal_w[idx] = 0.0
        elif edge_id in ("E1a_tsmom", "E1b_tsmom_longflat") and panel.is_day_00[t]:
            rebal_mode = True
            # Eligible coins: tradable, in universe, valid sigma_ann & all 4 horizons valid
            elig_local = (
                panel.tradable[t, u_idxs]
                & (~panel.is_frozen[t, u_idxs])
                & np.isfinite(panel.sigma_ann[t, u_idxs])
                & np.isfinite(panel.sigma_720[t, u_idxs])
                & (panel.sigma_720[t, u_idxs] > 0.0)
                & panel.valid_24h[t, u_idxs]
                & panel.valid_72h[t, u_idxs]
                & panel.valid_168h[t, u_idxs]
                & panel.valid_336h[t, u_idxs]
                & can_hold_all[t, u_idxs]
            )
            e_idxs = u_idxs[elig_local]
            n_act = len(e_idxs)
            if n_act >= 1:
                sig720 = panel.sigma_720[t, e_idxs]
                sig_ann = panel.sigma_ann[t, e_idxs]
                s_sum = (
                    np.tanh(panel.r_24h[t, e_idxs] / (sig720 * math.sqrt(24.0)))
                    + np.tanh(panel.r_72h[t, e_idxs] / (sig720 * math.sqrt(72.0)))
                    + np.tanh(panel.r_168h[t, e_idxs] / (sig720 * math.sqrt(168.0)))
                    + np.tanh(panel.r_336h[t, e_idxs] / (sig720 * math.sqrt(336.0)))
                )
                s = 0.25 * s_sum
                a = s if edge_id == "E1a_tsmom" else np.maximum(0.0, s)
                w_raw = (SIGMA_TARGET_ANN / sig_ann) * (a / float(n_act))
                w_tgt = _apply_vol_and_gross_cap(w_raw, panel, t, e_idxs, SIGMA_TARGET_ANN, cov_cache)

                # Slot-relative no-trade buffer (1204.6488-motivated)
                c_rt = 2.0 * _compute_cost_arrays_1x(panel, t, e_idxs)
                slot_frac = np.clip(1.5 * np.power(c_rt, 1.0 / 3.0) * (SIGMA_TARGET_ANN ** (2.0 / 3.0)), 0.05, 0.35)
                delta = slot_frac / float(n_act)

                w_prev = cur_w_full[e_idxs]
                cond_diff = np.abs(w_tgt - w_prev) > delta
                cond_zero = w_tgt == 0.0
                cond_flip = (w_tgt * w_prev < 0.0) & (np.abs(w_tgt) > delta)
                exec_mask = cond_diff | cond_zero | cond_flip

                for loc_i, g_i in enumerate(e_idxs):
                    target_w_full[g_i] = w_tgt[loc_i]
                    if exec_mask[loc_i]:
                        do_trade_idxs.add(int(g_i))
                        new_ideal_w[g_i] = w_tgt[loc_i]
            # Exit any previously held coins not eligible today
            e_set = set(int(x) for x in e_idxs)
            for idx in held_idxs:
                if int(idx) not in e_set:
                    target_w_full[idx] = 0.0
                    do_trade_idxs.add(int(idx))
                    new_ideal_w[idx] = 0.0

        elif edge_id == "E2_csmom" and panel.is_mon_00[t]:
            rebal_mode = True
            elig_local = (
                panel.tradable[t, u_idxs]
                & (~panel.is_frozen[t, u_idxs])
                & panel.e2_score_valid[t, u_idxs]
                & np.isfinite(panel.sigma_ann[t, u_idxs])
                & np.isfinite(panel.beta_720[t, u_idxs])
                & can_hold_all[t, u_idxs]
            )
            e_idxs = u_idxs[elig_local]
            n_act = len(e_idxs)
            new_long: list[int] = []
            new_short: list[int] = []
            if n_act >= 2:
                scores = panel.e2_score[t, e_idxs]
                # Deterministic tie-break by ascending symbol name
                order_desc = sorted(range(n_act), key=lambda k: (-scores[k], panel.symbols[int(e_idxs[k])]))
                order_asc = list(reversed(order_desc))
                k_leg = max(1, n_act // 3)
                k_keep = int(math.ceil(0.45 * n_act))

                top_k = [int(e_idxs[k]) for k in order_desc[:k_leg]]
                top_keep = set(int(e_idxs[k]) for k in order_desc[:k_keep])
                bot_k = [int(e_idxs[k]) for k in order_asc[:k_leg]]
                bot_keep = set(int(e_idxs[k]) for k in order_asc[:k_keep])

                rank_desc_map = {int(e_idxs[k]): r for r, k in enumerate(order_desc)}
                rank_asc_map = {int(e_idxs[k]): r for r, k in enumerate(order_asc)}

                long_set = set(top_k) | (e2_held_long & top_keep)
                short_set = set(bot_k) | (e2_held_short & bot_keep)
                # Prevent overlap
                overlap = long_set & short_set
                long_set -= overlap
                short_set -= overlap

                # Sort kept sets best-first and trim to equal count min(|L|, |S|)
                l_sorted = sorted(long_set, key=lambda g: (rank_desc_map[g], panel.symbols[g]))
                s_sorted = sorted(short_set, key=lambda g: (rank_asc_map[g], panel.symbols[g]))
                m_cnt = min(len(l_sorted), len(s_sorted))
                new_long = l_sorted[:m_cnt]
                new_short = s_sorted[:m_cnt]

            e2_held_long = set(new_long)
            e2_held_short = set(new_short)
            active_pair = np.array(sorted(e2_held_long | e2_held_short), dtype=np.int64)
            if len(active_pair) > 0:
                l_mask = np.array([int(g) in e2_held_long for g in active_pair], dtype=bool)
                s_mask = ~l_mask
                sig_p = panel.sigma_ann[t, active_pair]
                beta_p = panel.beta_720[t, active_pair]
                w_ls = _inv_vol_leg_weights(sig_p, l_mask, 0.50) + _inv_vol_leg_weights(sig_p, s_mask, -0.50)
                w_hedged, r_beta, r_net = _apply_one_step_beta_hedge(w_ls, beta_p)
                w_tgt = _apply_vol_and_gross_cap(w_hedged, panel, t, active_pair, SIGMA_TARGET_ANN, cov_cache)
                # Recompute realized beta/net after vol cap scaling
                scale_factor = float(np.sum(np.abs(w_tgt)) / max(np.sum(np.abs(w_hedged)), 1e-12))
                beta_logs.append(r_beta * scale_factor)
                net_w_logs.append(r_net * scale_factor)
                for loc_i, g_i in enumerate(active_pair):
                    target_w_full[g_i] = w_tgt[loc_i]
                    do_trade_idxs.add(int(g_i))
                    new_ideal_w[g_i] = w_tgt[loc_i]
            pair_set = set(int(x) for x in active_pair)
            for idx in held_idxs:
                if int(idx) not in pair_set:
                    target_w_full[idx] = 0.0
                    do_trade_idxs.add(int(idx))
                    new_ideal_w[idx] = 0.0

        elif edge_id == "E3_funding_carry" and panel.is_day_00[t]:
            rebal_mode = True
            elig_local = (
                panel.tradable[t, u_idxs]
                & (~panel.is_frozen[t, u_idxs])
                & panel.f_bar_168_valid[t, u_idxs]
                & np.isfinite(panel.s_carry[t, u_idxs])
                & np.isfinite(panel.sigma_ann[t, u_idxs])
                & can_hold_all[t, u_idxs]
            )
            e_idxs = u_idxs[elig_local]
            e_set = set(int(x) for x in e_idxs)
            n_act = len(e_idxs)

            # Check existing basket spread if active
            cur_l = [g for g in e3_active_long if g in e_set]
            cur_s = [g for g in e3_active_short if g in e_set]
            cur_spread = -np.inf
            if e3_basket_on and len(cur_l) > 0 and len(cur_s) > 0:
                cur_spread = float(np.mean(panel.f_bar_168[t, cur_s]) - np.mean(panel.f_bar_168[t, cur_l]))

            # Compute candidate fresh basket
            cand_l: list[int] = []
            cand_s: list[int] = []
            cand_spread = -np.inf
            if n_act >= 2:
                sc = panel.s_carry[t, e_idxs]
                k_leg = max(1, n_act // 5)
                order_desc = sorted(range(n_act), key=lambda k: (-sc[k], panel.symbols[int(e_idxs[k])]))
                cand_s = [int(e_idxs[k]) for k in order_desc[:k_leg]]
                cand_l = [int(e_idxs[k]) for k in order_desc[-k_leg:]]
                cand_spread = float(np.mean(panel.f_bar_168[t, cand_s]) - np.mean(panel.f_bar_168[t, cand_l]))

            if cand_spread >= 0.10:
                # Open / replace basket
                e3_active_long = cand_l
                e3_active_short = cand_s
                e3_basket_on = True
                funding_entry_spreads.append(cand_spread)
            elif e3_basket_on and cur_spread >= 0.05:
                # Hold hysteresis: keep surviving eligible names from active basket
                e3_active_long = cur_l
                e3_active_short = cur_s
            else:
                # Below 5%/yr exit hysteresis => go flat
                e3_active_long = []
                e3_active_short = []
                e3_basket_on = False

            active_pair = np.array(sorted(set(e3_active_long) | set(e3_active_short)), dtype=np.int64)
            if e3_basket_on and len(active_pair) > 0:
                l_set = set(e3_active_long)
                l_mask = np.array([int(g) in l_set for g in active_pair], dtype=bool)
                s_mask = ~l_mask
                sig_p = panel.sigma_ann[t, active_pair]
                beta_p = np.where(np.isfinite(panel.beta_720[t, active_pair]), panel.beta_720[t, active_pair], 1.0)
                w_ls = _inv_vol_leg_weights(sig_p, l_mask, 0.50) + _inv_vol_leg_weights(sig_p, s_mask, -0.50)
                w_hedged, r_beta, r_net = _apply_one_step_beta_hedge(w_ls, beta_p)
                w_tgt = _apply_vol_and_gross_cap(w_hedged, panel, t, active_pair, SIGMA_TARGET_ANN, cov_cache)
                scale_factor = float(np.sum(np.abs(w_tgt)) / max(np.sum(np.abs(w_hedged)), 1e-12))
                beta_logs.append(r_beta * scale_factor)
                net_w_logs.append(r_net * scale_factor)
                for loc_i, g_i in enumerate(active_pair):
                    target_w_full[g_i] = w_tgt[loc_i]
                    do_trade_idxs.add(int(g_i))
                    new_ideal_w[g_i] = w_tgt[loc_i]
            pair_set = set(int(x) for x in active_pair)
            for idx in held_idxs:
                if int(idx) not in pair_set:
                    target_w_full[idx] = 0.0
                    do_trade_idxs.add(int(idx))
                    new_ideal_w[idx] = 0.0

        elif edge_id == "E4_post_liq_reversal":
            # 1. Check exits on active positions (max 24h hold, causal stop -2*sigma_4h = -4*sigma_1h_entry, forced close)
            for idx in held_idxs:
                g = int(idx)
                if g in forced_close_set:
                    e4_dir[g] = 0
                    e4_last_exit_t[g] = t
                    e4_last_exit_epoch[g] = int(panel.contract_epoch[t, g])
                    target_w_full[g] = 0.0
                    new_ideal_w[g] = 0.0
                    e4_traded_this_bar = True
                    continue
                hold_h = t - int(e4_entry_t[g])
                d = int(e4_dir[g])
                c_now = float(panel.close[t, g])
                stop_hit = (
                    d != 0
                    and e4_entry_px[g] > 0.0
                    and math.isfinite(c_now)
                    and c_now > 0.0
                    and (d * math.log(c_now / e4_entry_px[g]) <= -4.0 * e4_entry_sig1h[g])
                )
                if hold_h >= 24 or stop_hit:
                    if stop_hit:
                        n_e4_stops += 1
                    else:
                        n_e4_maxhold += 1
                    e4_dir[g] = 0
                    e4_last_exit_t[g] = t
                    e4_last_exit_epoch[g] = int(panel.contract_epoch[t, g])
                    do_trade_idxs.add(g)
                    target_w_full[g] = 0.0
                    new_ideal_w[g] = 0.0
                    e4_traded_this_bar = True

            # 2. Check new entries (max 5 concurrent positions, 0.20 * dir each)
            active_after_exit = int(np.sum(e4_dir != 0))
            slots_free = 5 - active_after_exit
            if slots_free > 0:
                cands: list[tuple[float, str, int, int, float]] = []
                for g_np in u_idxs:
                    g = int(g_np)
                    if e4_dir[g] != 0 or g in do_trade_idxs:
                        continue
                    if not (panel.tradable[t, g] and not panel.is_frozen[t, g] and can_hold_all[t, g]):
                        continue
                    ep = int(panel.contract_epoch[t, g])
                    if ep == int(e4_last_exit_epoch[g]) and (t - int(e4_last_exit_t[g])) < 24:
                        continue
                    sig = float(panel.sigma_168[t, g])
                    v_now = float(panel.volume[t, g])
                    v_avg = float(panel.vol_mean_168_prev[t, g])
                    if not (math.isfinite(sig) and sig > 0.0 and math.isfinite(v_now) and math.isfinite(v_avg) and v_avg > 0.0):
                        continue
                    if v_now <= 3.0 * v_avg:
                        continue
                    r1 = float(panel.r_1h[t, g])
                    r4 = float(panel.r_4h[t, g]) if panel.valid_4h[t, g] else np.nan
                    z1 = abs(r1) / sig if math.isfinite(r1) else 0.0
                    z4 = abs(r4) / (2.0 * sig) if math.isfinite(r4) else 0.0
                    if z1 > 3.0 or z4 > 2.5:
                        d = (-1 if r1 > 0.0 else 1) if z1 > 3.0 else (-1 if r4 > 0.0 else 1)
                        strength = max(z1, z4)
                        cands.append((strength, panel.symbols[g], g, d, sig))
                if cands:
                    cands.sort(key=lambda x: (-x[0], x[1]))
                    for _, _, g, d, sig in cands[:slots_free]:
                        e4_dir[g] = d
                        e4_entry_px[g] = float(panel.p_fill[t, g])
                        e4_entry_sig1h[g] = sig
                        e4_entry_t[g] = t
                        target_w_full[g] = 0.20 * float(d)
                        new_ideal_w[g] = 0.20 * float(d)
                        do_trade_idxs.add(g)
                        n_e4_entries += 1
                        e4_traded_this_bar = True
            # Keep existing non-exiting E4 weights untouched (no re-rounding drift)
            rebal_mode = e4_traded_this_bar

        elif edge_id == "E5_mom_plus_funding" and panel.is_day_00[t]:
            rebal_mode = True
            elig_local = (
                panel.tradable[t, u_idxs]
                & (~panel.is_frozen[t, u_idxs])
                & np.isfinite(panel.sigma_ann[t, u_idxs])
                & np.isfinite(panel.sigma_720[t, u_idxs])
                & (panel.sigma_720[t, u_idxs] > 0.0)
                & panel.valid_168h[t, u_idxs]
                & can_hold_all[t, u_idxs]
            )
            e_idxs = u_idxs[elig_local]
            n_act = len(e_idxs)
            if n_act >= 1:
                sig720 = panel.sigma_720[t, e_idxs]
                sig_ann = panel.sigma_ann[t, e_idxs]
                s_mom = np.tanh(panel.r_168h[t, e_idxs] / (sig720 * math.sqrt(168.0)))
                w_mom_raw = (SIGMA_TARGET_ANN / sig_ann) * (s_mom / float(n_act))
                w_mom = _apply_vol_and_gross_cap(w_mom_raw, panel, t, e_idxs, SIGMA_TARGET_ANN, cov_cache)

                f_ok = panel.f_bar_168_valid[t, e_idxs]
                f_val = np.where(f_ok, panel.f_bar_168[t, e_idxs], 0.0)
                s_fund = np.where(f_ok & (np.abs(f_val) >= 0.05), -np.sign(f_val), 0.0)
                w_fund_raw = (SIGMA_TARGET_ANN / sig_ann) * (s_fund / float(n_act))
                w_fund = _apply_vol_and_gross_cap(w_fund_raw, panel, t, e_idxs, SIGMA_TARGET_ANN, cov_cache)

                w_comb = 0.50 * w_mom + 0.50 * w_fund
                w_tgt = _apply_vol_and_gross_cap(w_comb, panel, t, e_idxs, SIGMA_TARGET_ANN, cov_cache)

                buf = 0.05 / float(n_act)
                w_prev = cur_w_full[e_idxs]
                exec_mask = (np.abs(w_tgt - w_prev) > buf) | (w_tgt == 0.0)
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

        # Execute trades (forced closes, breaker, or scheduled rebalance)
        bar_cost_fee = 0.0
        bar_cost_spr = 0.0
        bar_cost_slp = 0.0

        if do_trade_idxs:
            # First process hard forced closes / breaker exits unconditionally to 0
            # Note: any position kept unchanged retains its exact Decimal-quantized qty_exec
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
                # 1. Forced-close / target==0 exits (always exact 0)
                trade_list = sorted(do_trade_idxs)
                round_cands: list[int] = []
                for g in trade_list:
                    if g in forced_close_set or target_w_full[g] == 0.0:
                        new_qty[g] = 0.0
                        if g in forced_close_set:
                            n_forced_closes += 1
                            e4_dir[g] = 0
                            new_ideal_w[g] = 0.0
                    else:
                        round_cands.append(g)

                # 2. Exact Decimal ROUND_FLOOR quantization for active target orders using round_portfolio_no_leverage
                if round_cands and equity > 0.0:
                    # Keep untouched positions at exact prior Decimal qty (zero phantom 1-step churn).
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
                            if edge_id == "E4_post_liq_reversal":
                                e4_dir[g] = 0
                                new_ideal_w[g] = 0.0
                        gross_ratio = kept_gross / equity
                        max_gross_ratio = max(max_gross_ratio, gross_ratio)
                    else:
                        n_rc = len(round_cands)
                        rc_p = [float(panel.p_fill[t, g]) for g in round_cands]
                        rc_sp = [panel.specs[g] for g in round_cands]
                        # Target notionals are target_w_full[g] * equity; pass equity_usdt = avail_eq so
                        # round_portfolio_no_leverage strictly enforces sum(|rc_notional|) <= avail_eq => total <= equity!
                        rc_a = np.array([(target_w_full[g] * equity / avail_eq) * float(n_rc) for g in round_cands], dtype=np.float64)
                        q_res = round_portfolio_no_leverage(rc_a, avail_eq, rc_p, rc_sp)
                        total_gross_ratio = (kept_gross + q_res["gross_notional_usdt"]) / equity
                        assert total_gross_ratio <= 1.0 + 1e-12, f"Leverage cap violated: {total_gross_ratio}"
                        max_gross_ratio = max(max_gross_ratio, float(total_gross_ratio))

                        for k, g in enumerate(round_cands):
                            new_qty[g] = float(q_res["qtys"][k])
                            if q_res["orders"][k]["rejected"]:
                                n_rejected_orders += 1
                                if edge_id == "E4_post_liq_reversal":
                                    e4_dir[g] = 0
                                    new_ideal_w[g] = 0.0

                # 3. Charge exact transaction costs on every delta qty != 0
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

        # Apply trade cost immediately at execution bar t close
        bar_total_tx_cost = halt_liq_fee + halt_liq_spr + halt_liq_slp + bar_cost_fee + bar_cost_spr + bar_cost_slp
        tot_fees += halt_liq_fee + bar_cost_fee
        tot_spread += halt_liq_spr + bar_cost_spr
        tot_slip += halt_liq_slp + bar_cost_slp

        qty_exec = new_qty
        w_ideal_exec = new_ideal_w

        # Cache last valid fill price & cost attributes for bar t (used if bar t+1 halts unexpectedly)
        held_now = np.flatnonzero(qty_exec != 0.0)
        if len(held_now) > 0:
            p_now_h = panel.p_fill[t, held_now]
            fin_h = np.isfinite(p_now_h) & (p_now_h > 0.0)
            last_fill_px[held_now[fin_h]] = p_now_h[fin_h]
            last_hs_bps[held_now] = panel.tier_half_spread_bps[t, held_now]
            last_bs_bps[held_now] = panel.tier_base_slip_bps[t, held_now]
            last_sig720[held_now] = np.where(np.isfinite(panel.sigma_720[t, held_now]), panel.sigma_720[t, held_now], 0.0)

        tot_price_pnl_actual += bar_price_pnl_actual
        tot_price_pnl_ideal += bar_price_pnl_ideal
        tot_funding_drag += bar_funding_drag

        net_step_pnl = bar_price_pnl_actual - bar_total_tx_cost - bar_funding_drag
        equity = eq_before + net_step_pnl
        if equity < 0.0:
            equity = 0.0
        eq_curve[step_i + 1] = equity
        hourly_net_r[step_i] = net_step_pnl / eq_before if eq_before > 0.0 else 0.0
        hourly_gross_r[step_i] = (bar_price_pnl_actual - bar_funding_drag) / eq_before if eq_before > 0.0 else 0.0

    # Rounding drag = ideal unrounded price PnL - actual quantized price PnL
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
    # Cross-check exact equity conservation
    eq_pnl = equity - equity_start
    if equity > 0.0:
        assert abs(eq_pnl - pnl_summary["net_pnl_usdt"]) <= 1e-6, (
            f"Equity drift mismatch on {edge_id}/{track['track_id']}/{cost_regime}/{slice_name}: "
            f"{eq_pnl} vs {pnl_summary['net_pnl_usdt']}"
        )

    # Core statistics
    if pnl_summary["ruin"]:
        net_log_growth_ann = -1e9
    else:
        net_log_growth_ann = float((HOURS_PER_YEAR / t_steps) * math.log(max(equity, 1e-12) / equity_start))

    g_std = float(np.std(hourly_gross_r, ddof=1)) if t_steps > 1 else 0.0
    n_std = float(np.std(hourly_net_r, ddof=1)) if t_steps > 1 else 0.0
    gross_sharpe = float(math.sqrt(HOURS_PER_YEAR) * np.mean(hourly_gross_r) / g_std) if g_std > 1e-15 else 0.0
    net_sharpe = float(math.sqrt(HOURS_PER_YEAR) * np.mean(hourly_net_r) / n_std) if n_std > 1e-15 else 0.0
    sigma_ann_realized = float(n_std * math.sqrt(HOURS_PER_YEAR))

    # Max drawdown on hourly equity curve
    peaks = np.maximum.accumulate(eq_curve)
    dds = np.where(peaks > 0.0, (peaks - eq_curve) / peaks, 1.0)
    max_dd_pct = float(np.max(dds) * 100.0)

    turnover_rt_per_yr = float((HOURS_PER_YEAR / t_steps) * 0.5 * tot_abs_dw)
    total_tx_usdt = tot_fees + tot_spread + tot_slip
    avg_cost_bps_rt = float((total_tx_usdt / (0.5 * tot_traded_notional)) * 1e4) if tot_traded_notional > 0.0 else 0.0

    # Break-even SR_log (RT-P0-08)
    ann_scale = 1.0 / (equity_start * years)
    be_sr_log = (
        compute_be_sr_log(
            fixed_drag_yr=0.0,
            turnover_drag_yr=total_tx_usdt * ann_scale,
            rounding_drag_yr=rounding_drag_usdt * ann_scale,
            funding_drag_yr=tot_funding_drag * ann_scale,
            sigma_ann=max(sigma_ann_realized, 1e-6),
        )
        if sigma_ann_realized > 1e-8
        else 0.0
    )

    # Fixed infra cost scenarios ($0, $2, $5, $10, $20/mo)
    months_len = t_steps / HOURS_PER_MONTH
    fixed_scenarios: dict[str, dict[str, Any]] = {}
    for fc_mo in FIXED_COSTS_MONTHLY:
        fc_tot = fc_mo * months_len
        net_after_fc = pnl_summary["net_pnl_usdt"] - fc_tot
        eq_fc_end = equity_start + net_after_fc
        fixed_scenarios[f"${int(fc_mo)}/mo"] = {
            "fixed_cost_usdt": round(fc_tot, 4),
            "net_pnl_usdt": round(net_after_fc, 4),
            "net_return_pct": round((net_after_fc / equity_start) * 100.0, 4),
            "ruin": bool(eq_fc_end <= 0.0),
        }

    # Bootstrap & Monte Carlo DD (deterministic per edge/track/cost/slice via SeedSequence sub-key)
    sub_seed_id = hash_id_to_int(f"{edge_id}|{track['track_id']}|{cost_regime}|{slice_name}")
    boot = _circular_block_boot_sharpe(
        hourly_net_r,
        block_len=BLOCK_LEN_H,
        n_boot=N_BOOT,
        seed=int(np.random.SeedSequence([SEED_P2_BOOT, sub_seed_id]).generate_state(1)[0]),
    )
    p_dd30 = _mc_p_dd30_12m(
        hourly_net_r,
        block_len=BLOCK_LEN_H,
        horizon_h=MC_HORIZON_H,
        n_paths=N_MC_PATHS,
        breaker_frac=DAILY_BREAKER_FRAC,
        seed=int(np.random.SeedSequence([SEED_P2_MC_DD, sub_seed_id]).generate_state(1)[0]),
    )

    fill_fb_pct = float(100.0 * n_fills_ohlc4 / n_trades) if n_trades > 0 else 0.0
    result = {
        "edge_id": edge_id,
        "track_id": track["track_id"],
        "universe": univ_name,
        "account_size_usdt": equity_start,
        "cost_regime": cost_regime,
        "slice": slice_name,
        "t_valid_hours": t_steps,
        "years": round(years, 4),
        "n_indep_168h_blocks": round(t_steps / BLOCK_LEN_H, 2),
        "equity_start_usdt": equity_start,
        "equity_end_usdt": round(pnl_summary["equity_end_usdt"], 6),
        "net_pnl_usdt": round(pnl_summary["net_pnl_usdt"], 6),
        "net_return_pct": round(pnl_summary["net_return_pct"], 4),
        "net_log_growth_ann": round(net_log_growth_ann, 6),
        "price_pnl_actual_usdt": round(tot_price_pnl_actual, 6),
        "price_pnl_ideal_usdt": round(tot_price_pnl_ideal, 6),
        "rounding_drag_usdt": round(rounding_drag_usdt, 6),
        "funding_usdt_drag": round(tot_funding_drag, 6),  # + = paid drag, - = received income
        "funding_income_usdt": round(-tot_funding_drag, 6),  # + = received income
        "fees_usdt": round(tot_fees, 6),
        "spread_usdt": round(tot_spread, 6),
        "slippage_usdt": round(tot_slip, 6),
        "total_tx_cost_usdt": round(total_tx_usdt, 6),
        "conservation_error_usdt": pnl_summary["conservation_error_usdt"],
        "gross_sharpe": round(gross_sharpe, 4),
        "net_sharpe": round(net_sharpe, 4),
        "net_sharpe_ci_low": round(boot["boot_ci_low"], 4),
        "net_sharpe_ci_high": round(boot["boot_ci_high"], 4),
        "net_sharpe_l95": round(boot["boot_l95"], 4),
        "sigma_ann_realized": round(sigma_ann_realized, 4),
        "max_drawdown_pct": round(max_dd_pct, 4),
        "p_dd30_12m": round(p_dd30, 5),
        "turnover_rt_per_yr": round(turnover_rt_per_yr, 4),
        "avg_cost_bps_rt": round(avg_cost_bps_rt, 4),
        "be_sr_log": round(be_sr_log, 4),
        "n_trades": n_trades,
        "n_forced_closes": n_forced_closes,
        "n_breaker_trips": n_breaker_trips,
        "n_rejected_orders": n_rejected_orders,
        "fill_fallback_ohlc4_count": n_fills_ohlc4,
        "fill_fallback_5m_vol0_count": n_fills_5m_fb,
        "fill_fallback_pct": round(fill_fb_pct, 4),
        "max_gross_exposure_ratio": round(max_gross_ratio, 6),
        "mean_realized_beta": round(float(np.mean(beta_logs)), 4) if beta_logs else None,
        "mean_realized_net_w": round(float(np.mean(net_w_logs)), 4) if net_w_logs else None,
        "e3_n_entries": len(funding_entry_spreads) if edge_id == "E3_funding_carry" else None,
        "e3_mean_entry_spread_ann": round(float(np.mean(funding_entry_spreads)), 4) if funding_entry_spreads else None,
        "e4_entries": n_e4_entries if edge_id == "E4_post_liq_reversal" else None,
        "e4_stops": n_e4_stops if edge_id == "E4_post_liq_reversal" else None,
        "e4_maxhold_exits": n_e4_maxhold if edge_id == "E4_post_liq_reversal" else None,
        "fixed_cost_scenarios": fixed_scenarios,
        "ruin": bool(pnl_summary["ruin"]),
    }
    return result, hourly_net_r


def hash_id_to_int(text: str) -> int:
    """Deterministic platform-independent integer hash (never uses Python randomized hash())."""
    import hashlib

    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:4], "big")


def classify_survival(res_10k_taker1x: dict[str, Any]) -> str:
    """Exact survival gate from locked phase2_preregistration.md Sec 5.2."""
    if res_10k_taker1x["edge_id"] == "E0_no_trade":
        return "BENCHMARK_NULL"
    lg = res_10k_taker1x["net_log_growth_ann"]
    nsr = res_10k_taker1x["net_sharpe"]
    gsr = res_10k_taker1x["gross_sharpe"]
    pdd = res_10k_taker1x["p_dd30_12m"]
    if lg > 0.0 and nsr > 0.0:
        if pdd < 0.05:
            return "PASS"
        if gsr > 0.50:
            return "PASS_NEEDS_VOL_CAL"
        return "KILLED_DD_RISK"
    return "KILLED"


def append_trials_csv(sel_results: list[dict[str, Any]], trials_path: Path) -> int:
    """Append all Selection Round 1 rows to research/trials.parquet without dropping any failed run."""
    existing_rows = count_trials_rows(trials_path)

    date_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    rows_to_write: list[list[Any]] = []
    idx = existing_rows + 1
    k_nominal = len(sel_results)
    metrics_to_log = (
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
    for r in sel_results:
        variant = f"{r['edge_id']}|{r['cost_regime']}"
        status = r.get("survival_verdict", "EVALUATED")
        notes = (
            f"round=1;cost_regime={r['cost_regime']};K_nominal={k_nominal};"
            f"K_eff={r.get('k_eff_selection', '')};fill_fb_pct={r['fill_fallback_pct']}"
        )
        for m_name, lo_k, hi_k in metrics_to_log:
            rows_to_write.append(
                [
                    f"P2R1S-{idx:04d}",
                    "phase2_round1_sanitized",
                    date_utc,
                    "portfolio_execution_engineer",
                    variant,
                    r["universe"],
                    int(r["account_size_usdt"]),
                    r["slice"],
                    m_name,
                    r[m_name],
                    "" if lo_k is None else r[lo_k],
                    "" if hi_k is None else r[hi_k],
                    status,
                    notes + ";fix=pbar_range_guard_ARBUSDT_2023-09-19_15Z",
                    "research/phase2/run_phase2_edges.py",
                ]
            )
            idx += 1

    return append_trials_rows(rows_to_write, trials_path)


def fmt_pct(x: float) -> str:
    return f"{x:+.2f}%"


def fmt_usdt(x: float) -> str:
    return f"{x:+,.2f}"


def generate_markdown_report(
    meta: dict[str, Any],
    all_results: list[dict[str, Any]],
    verdicts: dict[str, str],
    k_eff_primary: float,
    k_eff_all: float,
    k_prior: int,
    trials_appended: int,
    out_path: Path,
) -> None:
    """Write crisp, quantitative Phase 2 Round 1 report."""
    by_key = {(r["slice"], r["track_id"], r["cost_regime"], r["edge_id"]): r for r in all_results}
    lines: list[str] = []
    lines.append("# Phase 2 Round 1 Report — Real-Data Edge Discovery (Zero-Tuned Baselines)")
    lines.append("")
    lines.append(f"- **Generated (UTC):** `{datetime.now(timezone.utc).isoformat()}` (`measured`)")
    lines.append(f"- **Locked Pre-Registration:** [phase2_preregistration.md](file:///c:/Users/lgtm/Documents/trade/research/phase2/phase2_preregistration.md) (SHA-256 external lock verified before execution)")
    lines.append(f"- **Script:** [run_phase2_edges.py](file:///c:/Users/lgtm/Documents/trade/research/phase2/run_phase2_edges.py)")
    lines.append(f"- **Raw Results JSON:** [phase2_round1_results.json](file:///c:/Users/lgtm/Documents/trade/research/phase2/phase2_round1_results.json)")
    lines.append(f"- **Seal Check (`assert_unsealed`):** **`PASS`** — `max(open_time_ms) = {meta['max_open_time_ms']}` (`{meta['max_open_time_utc']}`) **<** `SEALED_CUTOFF_MS = {meta['sealed_cutoff_ms']}` (`2023-12-18 00:00:00Z`) (`measured`)")
    lines.append(f"- **Seeds:** `SEED_P2_BOOT = {SEED_P2_BOOT}`, `SEED_P2_MC_DD = {SEED_P2_MC_DD}` (`assumed` locked)")
    lines.append(f"- **Filter Specs:** `{meta['n_live_spec_symbols']}` live `2026-12-24` symbols + `{meta['n_delisted_proxy_symbols']}` delisted symbols using `$5` `minNotional` / `0.001` `lot_step` proxy (`assumed` `delisted_proxy_5usdt` fallback; full list in manifest/JSON)")
    lines.append(f"- **Execution Fallbacks:** `fill_fallback_ohlc4` across member rows = `{meta['member_ohlc4_fallback_total']}` missing `p_bar_5m` bars; `pbar_fallback_5m` (`vol==0` inside 5m bar) = `{meta['member_5m_vol0_fallback_total']}` bars (`measured`)")
    lines.append(f"- **Data-Integrity Guard (`p_bar_5m` vs next 1h `[low, high]`):** Replaced **`{meta['corrupt_pbar_replaced_count']}`** physically impossible `p_bar_5m` row(s) with uncorrupted `open_next_1h` (details in Sec 7; prior raw unguarded `567` rows preserved in `trials.parquet` as `phase2_round1` audit trail, sanitized rerun appended as `phase2_round1_sanitized`).")
    lines.append(f"- **Multiple Testing Accounting (`research/trials.parquet`):** `K_prior = {k_prior}`, Round 1 Selection configs = `{sum(1 for r in all_results if r['slice']=='selection')}` (`7 edges × 3 tracks × 3 cost regimes`), non-null strategies = `6`; empirical `K_eff` (`acct_10k_top30 taker_1x` = **`{k_eff_primary:.2f}`**, all non-flat Selection = **`{k_eff_all:.2f}`**); rows appended = `{trials_appended}` (`measured`)")
    lines.append(f"- **Independent Sample Size:** Pre-training `T = {meta['pretrain_bars_h24']:,}h` (`~{meta['pretrain_bars_h24']/168:.1f}` `168h` blocks, `1.772 yr`); Selection `T = {meta['selection_bars_h24']:,}h` (`~{meta['selection_bars_h24']/168:.1f}` `168h` blocks, `1.181 yr`) (`measured`)")
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 1. Selection OOS Primary Gating Table — `acct_10k_top30`, `taker_1x` (`$0/mo` Infra, `measured`)")
    lines.append("")
    lines.append("| Edge | Net PnL (USDT) | Net Ret | Ann Log Growth | Gross SR | Net SR | 95% Boot CI | L95 | Max DD | P(DD≥30%, 12m) | Turn/yr | Cost bps RT | Funding Income ($) | Round Drag ($) | DSR (K=63) | Verdict |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
    for e in EDGES:
        r = by_key[("selection", "acct_10k_top30", "taker_1x", e)]
        lines.append(
            f"| `{e}` | {fmt_usdt(r['net_pnl_usdt'])} | {fmt_pct(r['net_return_pct'])} | {r['net_log_growth_ann']:+.4f} | "
            f"{r['gross_sharpe']:+.2f} | {r['net_sharpe']:+.2f} | [{r['net_sharpe_ci_low']:+.2f}, {r['net_sharpe_ci_high']:+.2f}] | "
            f"{r['net_sharpe_l95']:+.2f} | {r['max_drawdown_pct']:.2f}% | {r['p_dd30_12m']*100:.2f}% | "
            f"{r['turnover_rt_per_yr']:.1f} | {r['avg_cost_bps_rt']:.2f} | {fmt_usdt(r['funding_income_usdt'])} | "
            f"{r['rounding_drag_usdt']:+.2f} | {r['dsr_running']:.3f} | **{verdicts[e]}** |"
        )
    lines.append("")
    lines.append("*(Note: `Funding Income ($) = -funding_usdt_drag`; positive = net received, negative = net paid. Paired vs `E5_mom_plus_funding` reported below.)*")
    lines.append("")

    # Paired diffs vs E5
    lines.append("### Paired `168h` Block-Bootstrap Difference vs `E5_mom_plus_funding` (`acct_10k_top30`, `taker_1x`, Selection)")
    lines.append("")
    lines.append("| Edge | Δ Ann Log Growth (`E - E5`) | 95% CI | `P(Δ > 0)` |")
    lines.append("| --- | ---: | :---: | ---: |")
    for e in EDGES:
        r = by_key[("selection", "acct_10k_top30", "taker_1x", e)]
        pd5 = r.get("paired_vs_e5", {})
        if pd5:
            lines.append(f"| `{e}` | {pd5['diff_ann']:+.4f} | [{pd5['ci_low']:+.4f}, {pd5['ci_high']:+.4f}] | {pd5['p_gt_0']:.3f} |")
    lines.append("")

    # Decomposition table for Selection 10k taker_1x
    lines.append("### PnL Decomposition — `acct_10k_top30`, `taker_1x` (Selection, `measured`)")
    lines.append("")
    lines.append("| Edge | Price Actual ($) | Price Ideal ($) | Round Drag ($) | Fees ($) | Spread ($) | Slip ($) | Funding Drag ($) | Net PnL ($) | BE SR_log | Trades | Forced | Rejected | OHLC4 FB% | Mean β |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for e in EDGES:
        r = by_key[("selection", "acct_10k_top30", "taker_1x", e)]
        mb = "—" if r["mean_realized_beta"] is None else f"{r['mean_realized_beta']:+.3f}"
        lines.append(
            f"| `{e}` | {fmt_usdt(r['price_pnl_actual_usdt'])} | {fmt_usdt(r['price_pnl_ideal_usdt'])} | "
            f"{r['rounding_drag_usdt']:+.2f} | {r['fees_usdt']:.2f} | {r['spread_usdt']:.2f} | {r['slippage_usdt']:.2f} | "
            f"{r['funding_usdt_drag']:+.2f} | {fmt_usdt(r['net_pnl_usdt'])} | {r['be_sr_log']:+.2f} | "
            f"{r['n_trades']} | {r['n_forced_closes']} | {r['n_rejected_orders']} | {r['fill_fallback_pct']:.2f}% | {mb} |"
        )
    lines.append("")

    # Cross-cost stress & sensitivity (Selection 10k)
    lines.append("## 2. Selection Cost-Regime Comparison — `acct_10k_top30` (`taker_1x` vs `taker_2x` vs `maker_70`, `measured`)")
    lines.append("")
    lines.append("| Edge | `taker_1x` Net ($) / SR | `taker_2x` Net ($) / SR | `taker_2x` LogG | `maker_70` Net ($) / SR *(info only)* | `maker_70` LogG |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
    for e in EDGES:
        r1 = by_key[("selection", "acct_10k_top30", "taker_1x", e)]
        r2 = by_key[("selection", "acct_10k_top30", "taker_2x", e)]
        rm = by_key[("selection", "acct_10k_top30", "maker_70", e)]
        lines.append(
            f"| `{e}` | {fmt_usdt(r1['net_pnl_usdt'])} / {r1['net_sharpe']:+.2f} | "
            f"{fmt_usdt(r2['net_pnl_usdt'])} / {r2['net_sharpe']:+.2f} | {r2['net_log_growth_ann']:+.4f} | "
            f"{fmt_usdt(rm['net_pnl_usdt'])} / {rm['net_sharpe']:+.2f} | {rm['net_log_growth_ann']:+.4f} |"
        )
    lines.append("")

    # 1k and 100 alt5 Selection tables
    for trk_id, title in (
        ("acct_1k_top30", "## 3. Selection Account Track — `acct_1k_top30` (`1,000 USDT`, `taker_1x`, `measured`)"),
        ("acct_100_alt5", "## 4. Selection Account Track — `acct_100_alt5` (`100 USDT`, `alt5_pit` separately, `taker_1x`, `measured`)"),
    ):
        lines.append(title)
        lines.append("")
        lines.append("| Edge | Net PnL ($) | Net Ret | Ann LogG | Gross SR | Net SR | Max DD | P(DD≥30%) | Turn/yr | Cost bps RT | Funding ($) | Round Drag ($) | Rejected | Trades | Verdict |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
        for e in EDGES:
            r = by_key[("selection", trk_id, "taker_1x", e)]
            v_trk = "VIABLE_0_VPS" if r["net_log_growth_ann"] > 0.0 and e != "E0_no_trade" else ("BENCHMARK_NULL" if e == "E0_no_trade" else "NEG_NET")
            lines.append(
                f"| `{e}` | {fmt_usdt(r['net_pnl_usdt'])} | {fmt_pct(r['net_return_pct'])} | {r['net_log_growth_ann']:+.4f} | "
                f"{r['gross_sharpe']:+.2f} | {r['net_sharpe']:+.2f} | {r['max_drawdown_pct']:.2f}% | {r['p_dd30_12m']*100:.2f}% | "
                f"{r['turnover_rt_per_yr']:.1f} | {r['avg_cost_bps_rt']:.2f} | {fmt_usdt(r['funding_income_usdt'])} | "
                f"{r['rounding_drag_usdt']:+.2f} | {r['n_rejected_orders']} | {r['n_trades']} | {v_trk} |"
            )
        lines.append("")

    # Fixed infra cost impact (Selection, taker_1x)
    lines.append("## 5. Fixed Infrastructure Cost Scenarios — Selection `taker_1x` (`$0/$2/$5/$10/$20/mo`, `assumed` infra, `measured` net)")
    lines.append("")
    lines.append("| Track | Edge | `$0/mo` | `$2/mo` | `$5/mo` | `$10/mo` | `$20/mo` |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: |")
    for trk_id in ("acct_10k_top30", "acct_1k_top30", "acct_100_alt5"):
        for e in EDGES:
            r = by_key[("selection", trk_id, "taker_1x", e)]
            fc = r["fixed_cost_scenarios"]
            cols = [f"{fc[k]['net_pnl_usdt']:+,.2f} ({fc[k]['net_return_pct']:+.1f}%)" for k in ("$0/mo", "$2/mo", "$5/mo", "$10/mo", "$20/mo")]
            lines.append(f"| `{trk_id}` | `{e}` | " + " | ".join(cols) + " |")
    lines.append("")

    # Pre-training diagnostics
    lines.append("## 6. Pre-Training Diagnostics (`2021-01-01` → `2022-10-09 22:00Z`, `taker_1x`, `measured` — NOT Gating)")
    lines.append("")
    lines.append("| Track | Edge | Net PnL ($) | Net Ret | Ann LogG | Gross SR | Net SR | Max DD | P(DD≥30%) | Turn/yr | Funding ($) | Round Drag ($) | Trades |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for trk_id in ("acct_10k_top30", "acct_1k_top30", "acct_100_alt5"):
        for e in EDGES:
            r = by_key[("pretrain", trk_id, "taker_1x", e)]
            lines.append(
                f"| `{trk_id}` | `{e}` | {fmt_usdt(r['net_pnl_usdt'])} | {fmt_pct(r['net_return_pct'])} | {r['net_log_growth_ann']:+.4f} | "
                f"{r['gross_sharpe']:+.2f} | {r['net_sharpe']:+.2f} | {r['max_drawdown_pct']:.2f}% | {r['p_dd30_12m']*100:.2f}% | "
                f"{r['turnover_rt_per_yr']:.1f} | {fmt_usdt(r['funding_income_usdt'])} | {r['rounding_drag_usdt']:+.2f} | {r['n_trades']} |"
            )
    lines.append("")

    # Also summarize E3/E4 specific diagnostics on Selection 10k taker_1x
    r_e3_sel = by_key[("selection", "acct_10k_top30", "taker_1x", "E3_funding_carry")]
    r_e3_pre = by_key[("pretrain", "acct_10k_top30", "taker_1x", "E3_funding_carry")]
    r_e4_sel = by_key[("selection", "acct_10k_top30", "taker_1x", "E4_post_liq_reversal")]
    r_e4_pre = by_key[("pretrain", "acct_10k_top30", "taker_1x", "E4_post_liq_reversal")]
    lines.append("## 7. Edge-Specific Diagnostics & Round 2 Hypotheses")
    lines.append("")
    lines.append(f"- **`E3_funding_carry` activity:** Pre-training entries = `{r_e3_pre['e3_n_entries']}` (mean entry spread `{r_e3_pre['e3_mean_entry_spread_ann']}` ann); Selection entries = `{r_e3_sel['e3_n_entries']}` (mean entry spread `{r_e3_sel['e3_mean_entry_spread_ann']}` ann). Price-leg vs Funding-leg (Selection 10k `taker_1x`): Price actual = `{fmt_usdt(r_e3_sel['price_pnl_actual_usdt'])}`, Funding income = `{fmt_usdt(r_e3_sel['funding_income_usdt'])}`.")
    lines.append(f"- **`E4_post_liq_reversal` activity:** Pre-training entries = `{r_e4_pre['e4_entries']}` (stops `{r_e4_pre['e4_stops']}`, max-hold `{r_e4_pre['e4_maxhold_exits']}`); Selection entries = `{r_e4_sel['e4_entries']}` (stops `{r_e4_sel['e4_stops']}`, max-hold `{r_e4_sel['e4_maxhold_exits']}`).")
    if meta.get("corrupt_pbar_events"):
        lines.append("")
        lines.append("### Corrupt `p_bar_5m` Rows Caught & Replaced by Physical-Range Guard (`measured`)")
        lines.append("")
        lines.append("| Timestamp (UTC) | Symbol | Raw `p_bar_5m` | Next 1h `[low, high]` | Replaced With (`open_next_1h`) |")
        lines.append("| --- | --- | ---: | :---: | ---: |")
        for ev in meta["corrupt_pbar_events"]:
            lines.append(f"| `{ev['ts_utc']}` | `{ev['symbol']}` | `{ev['p_bar_5m_raw']}` | `[{ev['low_next_1h']}, {ev['high_next_1h']}]` | `{ev['replaced_with']}` |")
        lines.append("")
        lines.append("*(Audit note: Prior to this guard, `ARBUSDT 2023-09-19 15:00Z` had a corrupted Binance 5m CSV `qv/vol = 4.421188` vs next-1h range `[0.8388, 0.8459]`, producing a fake `-34.92%` hourly drop that tripped `E3`'s 25% daily breaker and gave `E2` `-21.89% / +28.21%` whipsaw and `-$1,575` phantom rounding drag. Flagged to Data Engineer to patch `build_unsealed_dataset.py` upstream.)*")
    lines.append("")
    lines.append("### Honest Verdict Per Edge (Zero Post-Hoc Tuning)")
    lines.append("")
    for e in EDGES:
        r = by_key[("selection", "acct_10k_top30", "taker_1x", e)]
        r_pre = by_key[("pretrain", "acct_10k_top30", "taker_1x", e)]
        r_2x = by_key[("selection", "acct_10k_top30", "taker_2x", e)]
        r_100 = by_key[("selection", "acct_100_alt5", "taker_1x", e)]
        lines.append(
            f"- **`{e}` — `{verdicts[e]}`:** Pretrain `SR={r_pre['net_sharpe']:+.2f}` (`{fmt_pct(r_pre['net_return_pct'])}`) → "
            f"Selection `SR={r['net_sharpe']:+.2f}`, `LogG={r['net_log_growth_ann']:+.4f}`, `GrossSR={r['gross_sharpe']:+.2f}`, "
            f"`Cost=${r['total_tx_cost_usdt']:.2f}`, `Funding={fmt_usdt(r['funding_income_usdt'])}`, `taker_2x LogG={r_2x['net_log_growth_ann']:+.4f}`, "
            f"`$100 alt5={fmt_usdt(r_100['net_pnl_usdt'])}` (`{fmt_pct(r_100['net_return_pct'])}`, rejected orders `{r_100['n_rejected_orders']}`)."
        )
    lines.append("")
    lines.append("### Pre-Registered Next Hypotheses for Round 2 (Separate `phase2_round2_prereg.md` + SHA-256 Lock Required)")
    lines.append("")
    lines.append("1. **`E6_skew_asym_tsmom`** (reserved in prereg Sec 4.7): asymmetric downside-semivolatility (`sigma^-`) & short-horizon BTC trend-shock stress-gated trend (`arXiv:2611.04533`, `arXiv:2605.09123`).")
    lines.append("2. **`E7_basis_mean_rev_filter`** (reserved in prereg Sec 4.7): multi-day `premiumIndex` dislocation mean reversion aligned with funding carry (`arXiv:2212.06888`, `arXiv:2310.11771`).")
    lines.append("3. Follow-up diagnostic ideas (ONLY if justified by arXiv Round 2 review & strictly newly pre-registered): lower-turnover / longer-horizon (`720h+`) trend confirmation, funding-drag-aware positioning (avoid paying crowded positive funding on long trend legs), and tighter `3.5σ` wick/premium dislocation filter if testing reversal further.")
    lines.append("")

    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2 Round 1 edge backtests")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR, help="Directory for JSON/MD outputs")
    parser.add_argument("--skip-trials-append", action="store_true", help="Do not append to research/trials.parquet")
    args = parser.parse_args()

    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    print("[1/4] Loading unsealed panel + 2020-12 warmup & asserting seal...", flush=True)
    panel, meta = load_panel_data()
    print(
        f"      Loaded {meta['n_timestamps_with_warmup']} hrs x {meta['n_symbols']} syms in {meta['load_elapsed_s']}s "
        f"| max_ts={meta['max_open_time_utc']} < SEALED_CUTOFF",
        flush=True,
    )

    cov_cache: dict[tuple[int, tuple[int, ...]], np.ndarray] = {}
    all_results: list[dict[str, Any]] = []
    sel_returns_by_key: dict[tuple[str, str, str], np.ndarray] = {}

    print("[2/4] Running 2 slices x 3 tracks x 3 cost regimes x 7 edges = 126 simulations...", flush=True)
    for sl in ("pretrain", "selection"):
        for trk in ACCOUNT_TRACKS:
            for cr in COST_REGIMES:
                for edge_id in EDGES:
                    res, r_net = simulate_edge(panel, edge_id, trk, cr, sl, cov_cache)
                    all_results.append(res)
                    if sl == "selection":
                        sel_returns_by_key[(trk["track_id"], cr, edge_id)] = r_net
            print(f"      Finished {sl} / {trk['track_id']} ({time.time()-t_start:.1f}s elapsed)", flush=True)

    # Multiple-testing accounting (DSR + K_eff) across Selection rows
    print("[3/4] Computing DSR, K_eff, paired diffs vs E5, and survival verdicts...", flush=True)
    k_prior = count_trials_rows(TRIALS_PARQUET)

    sel_results = [r for r in all_results if r["slice"] == "selection"]
    k_nominal = len(sel_results)  # 63 Selection rows
    primary_non_null_r = [sel_returns_by_key[("acct_10k_top30", "taker_1x", e)] for e in EDGES if e != "E0_no_trade"]
    all_non_null_r = [
        sel_returns_by_key[(trk["track_id"], cr, e)]
        for trk in ACCOUNT_TRACKS
        for cr in COST_REGIMES
        for e in EDGES
        if e != "E0_no_trade"
    ]
    k_eff_primary = _compute_k_eff(primary_non_null_r)
    k_eff_all = _compute_k_eff(all_non_null_r)

    # Cross-sectional variance of hourly Sharpes across all Selection configs
    sr_hourly_all = []
    for r_arr in sel_returns_by_key.values():
        sd = float(np.std(r_arr, ddof=1))
        sr_hourly_all.append(float(np.mean(r_arr) / sd) if sd > 1e-15 else 0.0)
    var_sr_hourly = float(np.var(sr_hourly_all, ddof=1)) if len(sr_hourly_all) > 1 else 0.0

    # Verdicts strictly from Selection acct_10k_top30 taker_1x
    verdicts: dict[str, str] = {}
    by_sel_10k_1x = {r["edge_id"]: r for r in sel_results if r["track_id"] == "acct_10k_top30" and r["cost_regime"] == "taker_1x"}
    e5_sel_r = sel_returns_by_key[("acct_10k_top30", "taker_1x", "E5_mom_plus_funding")]
    for e in EDGES:
        verdicts[e] = classify_survival(by_sel_10k_1x[e])
        by_sel_10k_1x[e]["paired_vs_e5"] = _circular_block_boot_paired_diff_log_growth(
            sel_returns_by_key[("acct_10k_top30", "taker_1x", e)],
            e5_sel_r,
            block_len=BLOCK_LEN_H,
            n_boot=N_BOOT,
            seed=int(np.random.SeedSequence([SEED_P2_BOOT, hash_id_to_int(f"pair_e5|{e}")]).generate_state(1)[0]),
        )

    for r in sel_results:
        r_arr = sel_returns_by_key[(r["track_id"], r["cost_regime"], r["edge_id"])]
        dsr_info = _compute_dsr(r_arr, k_trials=k_nominal, var_sr_hourly=var_sr_hourly)
        r["dsr_running"] = round(dsr_info["dsr"], 4)
        r["dsr_sr0_ann"] = round(dsr_info["sr_0_ann"], 4)
        r["ret_skew"] = round(dsr_info["skew"], 4)
        r["ret_excess_kurt"] = round(dsr_info["excess_kurt"], 4)
        r["k_nominal_selection"] = k_nominal
        r["k_eff_selection"] = round(k_eff_all, 2)
        r["k_eff_primary_6"] = round(k_eff_primary, 2)
        r["survival_verdict"] = verdicts[r["edge_id"]] if (r["track_id"] == "acct_10k_top30" and r["cost_regime"] == "taker_1x") else f"{verdicts[r['edge_id']]}_ALT_TRACK"

    # Append trials.parquet unless suppressed
    trials_appended = 0
    if not args.skip_trials_append:
        trials_appended = append_trials_csv(sel_results, TRIALS_PARQUET)

    # Save JSON + Markdown
    json_path = out_dir / "phase2_round1_results.json"
    md_path = out_dir / "phase2_round1_report.md"
    payload = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "seeds": {"SEED_P2_BOOT": SEED_P2_BOOT, "SEED_P2_MC_DD": SEED_P2_MC_DD},
        "meta": meta,
        "multiple_testing": {
            "k_prior_rows": k_prior,
            "k_nominal_selection_configs": k_nominal,
            "k_eff_primary_10k_taker1x_6_edges": round(k_eff_primary, 4),
            "k_eff_all_non_null_selection": round(k_eff_all, 4),
            "var_sr_hourly_selection": var_sr_hourly,
            "trials_rows_appended": trials_appended,
        },
        "verdicts_10k_taker1x": verdicts,
        "results": all_results,
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    generate_markdown_report(
        meta=meta,
        all_results=all_results,
        verdicts=verdicts,
        k_eff_primary=k_eff_primary,
        k_eff_all=k_eff_all,
        k_prior=k_prior,
        trials_appended=trials_appended,
        out_path=md_path,
    )

    print(f"[4/4] Done in {time.time()-t_start:.1f}s! Wrote {json_path} & {md_path} (trials appended: {trials_appended})")
    print("\n=== SELECTION SUMMARY (acct_10k_top30, taker_1x, $0/mo) ===")
    for e in EDGES:
        r = by_sel_10k_1x[e]
        print(
            f"  {e:22s} | Net=${r['net_pnl_usdt']:+9.2f} ({r['net_return_pct']:+6.2f}%) | "
            f"LogG={r['net_log_growth_ann']:+.4f} | GSR={r['gross_sharpe']:+.2f} | NSR={r['net_sharpe']:+.2f} "
            f"[{r['net_sharpe_ci_low']:+.2f},{r['net_sharpe_ci_high']:+.2f}] | "
            f"DD={r['max_drawdown_pct']:5.2f}% | Pdd30={r['p_dd30_12m']*100:5.2f}% | "
            f"Turn={r['turnover_rt_per_yr']:5.1f} | DSR={r['dsr_running']:.3f} | {verdicts[e]}"
        )


if __name__ == "__main__":
    main()
