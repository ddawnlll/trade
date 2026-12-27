"""Phase 17 K1 v3 12-arm engine, walk-forward selector, bootstrap CI & DSR helpers."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from trade.config import AccountConfig, BacktestConfig, CostConfig, StrategyConfig
from trade.data.panel import MarketPanel
from trade.data.splits import HOUR_MS, to_utc_ms
from trade.engine.backtest import BacktestEngine, BacktestResult
from trade.engine.metrics import compute_performance_summary
from trade.risk.stops import StopConfig
from trade.signals.base import SignalOutput
from trade.signals.carry_ortho import AdaptiveCarryTrendSignal, CrossSectionalCarrySignal, OrthogonalTrendCarrySignal
from trade.signals.n4_btcspill import N4BTCSpilloverSignal

V2_FUND_THR_DAILY: float = 0.000957

CARRY_MODES: tuple[str, ...] = ("F", "V2", "S")
EXEC_MODES: tuple[str, ...] = ("E1", "E2")
VOL_MODES: tuple[str, ...] = ("off", "on")

ALL_12_ARMS: tuple[tuple[str, str, str], ...] = tuple(
    (c, e, v) for c in CARRY_MODES for e in EXEC_MODES for v in VOL_MODES
)


def arm_name(carry_mode: str, exec_mode: str, vol_mode: str) -> str:
    return f"{carry_mode}_{exec_mode}_{vol_mode}"


def compute_daily_fund_mag_series(panel: MarketPanel, s_idx: int, e_idx: int) -> np.ndarray:
    """Compute v2's exact daily fund_mag series on all 00:00 UTC bars inside [s_idx, e_idx]."""
    mags: list[float] = []
    for t in range(int(s_idx), int(e_idx) + 1):
        if not panel.is_day_00[t]:
            continue
        u_idxs = np.flatnonzero(panel.in_top30[t] & panel.present[t] & np.isfinite(panel.p_fill[t]) & (panel.p_fill[t] > 0.0))
        if len(u_idxs) == 0:
            continue
        lo = max(0, t - 168 + 1)
        seg = np.asarray(panel.funding_per_h[lo : t + 1][:, u_idxs], dtype=np.float64)
        if seg.size == 0 or int(np.isfinite(seg).sum()) < 24:
            continue
        valid_cols = np.isfinite(seg).sum(axis=0) > 0
        if not valid_cols.any():
            continue
        with np.errstate(all="ignore"):
            roll = np.nanmean(seg[:, valid_cols], axis=0)
            mag = float(np.nanmean(np.abs(roll)) * 24.0)
        if math.isfinite(mag):
            mags.append(mag)
    return np.asarray(mags, dtype=np.float64)


class ThreeLevelCarryTrendSignal:
    """S mode: carry weight 0.25 if fund_mag <= q25, 0.50 if middle, 0.75 if fund_mag >= q75."""

    def __init__(
        self,
        q25_daily: float,
        q75_daily: float,
        *,
        window_h: int = 168,
        name: str = "k1v3_s_carry",
    ) -> None:
        self.trend_model = N4BTCSpilloverSignal()
        self.carry_model = CrossSectionalCarrySignal(window_h=window_h)
        self.q25_daily = float(q25_daily)
        self.q75_daily = float(q75_daily)
        self.window_h = int(window_h)
        self.name = name

    def _carry_weight(self, panel: Any, t: int, u_idxs: np.ndarray) -> float:
        lo = max(0, int(t) - self.window_h + 1)
        seg = np.asarray(panel.funding_per_h[lo : int(t) + 1][:, u_idxs], dtype=np.float64)
        if seg.size == 0 or int(np.isfinite(seg).sum()) < 24:
            return 0.50
        valid_cols = np.isfinite(seg).sum(axis=0) > 0
        if not valid_cols.any():
            return 0.50
        with np.errstate(all="ignore"):
            roll = np.nanmean(seg[:, valid_cols], axis=0)
            mag = float(np.nanmean(np.abs(roll)) * 24.0)
        if not math.isfinite(mag):
            return 0.50
        if mag <= self.q25_daily:
            return 0.25
        if mag >= self.q75_daily:
            return 0.75
        return 0.50

    def signal_at(self, panel: Any, t: int, u_idxs: np.ndarray, can_hold_all: np.ndarray) -> SignalOutput:
        st = self.trend_model.signal_at(panel, t, u_idxs, can_hold_all)
        if len(st.idxs) == 0:
            return st
        sc = self.carry_model.signal_at(panel, t, u_idxs, can_hold_all)
        c_map = {int(g): float(v) for g, v in zip(sc.idxs, sc.signals)}
        w_carry = self._carry_weight(panel, int(t), u_idxs)
        out = np.empty(len(st.idxs), dtype=np.float64)
        for k, g in enumerate(st.idxs):
            vt = float(st.signals[k])
            vc = c_map.get(int(g), 0.0)
            out[k] = float(np.clip((1.0 - w_carry) * vt + w_carry * vc, -1.0, 1.0))
        rm_raw = float(getattr(st, "risk_mult", 1.0))
        rm = rm_raw if math.isfinite(rm_raw) else 1.0
        return SignalOutput(st.idxs, out, st.sigma_ann, risk_mult=rm)


def build_v3_strategy_and_signal(
    carry_mode: str,
    exec_mode: str,
    vol_mode: str,
    *,
    s_q25: float | None = None,
    s_q75: float | None = None,
) -> tuple[StrategyConfig, Any]:
    aname = arm_name(carry_mode, exec_mode, vol_mode)
    if exec_mode == "E1":
        kappa_b = 4.0
        slice_frac = 1.0
        stop_cfg = StopConfig(
            sl_atr_mult=10.0, breakeven_r=99.0, trail_atr_mult=99.0, cooldown_h=24,
            cppi_dd_start=0.08, cppi_dd_limit=0.35, cppi_floor=0.35, net_cap=1.5,
        )
    elif exec_mode == "E2":
        kappa_b = 12.0
        slice_frac = 0.5
        stop_cfg = StopConfig(
            sl_atr_mult=10.0, breakeven_r=99.0, trail_atr_mult=99.0, cooldown_h=24,
            cppi_dd_start=0.0, cppi_dd_limit=0.99, cppi_floor=1.0, net_cap=1.5,
        )
    else:
        raise ValueError(f"Unknown exec_mode: {exec_mode!r}")

    if carry_mode == "F":
        sig_fam = "k1_c3_house_static"
        sig_model = OrthogonalTrendCarrySignal(N4BTCSpilloverSignal(), CrossSectionalCarrySignal(window_h=168), name=aname)
    elif carry_mode == "V2":
        sig_fam = "k1v2_adaptive_carry"
        sig_model = AdaptiveCarryTrendSignal(
            N4BTCSpilloverSignal(), CrossSectionalCarrySignal(window_h=168),
            fund_threshold_daily=V2_FUND_THR_DAILY, base_w_carry=0.50, boosted_w_carry=0.75, name=aname,
        )
    elif carry_mode == "S":
        if s_q25 is None or s_q75 is None:
            raise ValueError("s_q25 and s_q75 are required for carry_mode='S'")
        sig_fam = "k1v2_adaptive_carry"
        sig_model = ThreeLevelCarryTrendSignal(q25_daily=s_q25, q75_daily=s_q75, name=aname)
    else:
        raise ValueError(f"Unknown carry_mode: {carry_mode!r}")

    strat = StrategyConfig(
        name=aname,
        signal_family=sig_fam,  # type: ignore[arg-type]
        sigma_target=0.24,
        g_max=2.0,
        lambda_cov=0.10,
        kappa_b=kappa_b,
        exec_slice_frac=slice_frac,
        sigma_ann_floor=0.10,
        stop_config=stop_cfg,
        description=f"Phase 17 v3 arm: carry={carry_mode}, exec={exec_mode}, vol={vol_mode}",
    )
    return strat, sig_model


def idx_for_utc(panel: MarketPanel, ts_str: str) -> int:
    ms = to_utc_ms(ts_str)
    ts_min = int(panel.ts_ms[0])
    idx = (ms - ts_min) // HOUR_MS
    return int(np.clip(idx, 0, len(panel.ts_ms) - 1))


def run_arm_window(
    panel: MarketPanel,
    carry_mode: str,
    exec_mode: str,
    vol_mode: str,
    start_utc: str,
    end_utc: str,
    *,
    cost_mult: float = 1.0,
    s_q25: float | None = None,
    s_q75: float | None = None,
    skip_mc: bool = False,
    exclude_symbols: tuple[str, ...] | None = None,
    record_sym_pnl: bool = False,
    atr_arr: np.ndarray | None = None,
) -> BacktestResult:
    strat, sig_model = build_v3_strategy_and_signal(carry_mode, exec_mode, vol_mode, s_q25=s_q25, s_q75=s_q75)
    s_idx = idx_for_utc(panel, start_utc)
    e_idx = idx_for_utc(panel, end_utc)
    cfg = BacktestConfig(
        strategy=strat,
        account=AccountConfig(10_000.0, "top30_pit"),
        slice_name="selection",
        cost=CostConfig(cost_mult=cost_mult),
        skip_mc=skip_mc,
        mc_seed=20260603,
        n_mc_paths=10_000,
    )
    return BacktestEngine(panel=panel).run(
        cfg,
        signal_model=sig_model,
        atr_arr=atr_arr,
        start_idx_override=s_idx,
        end_idx_override=e_idx,
        vol_scale_30d=(vol_mode == "on"),
        vol_scale_target=0.24,
        vol_scale_floor=0.50,
        vol_scale_cap=1.00,
        exclude_symbols=exclude_symbols,
        record_sym_pnl=record_sym_pnl,
    )


def select_best_arm_from_train(arm_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Preregistered rule: P30 < 5% AND 2x ann_log_growth > 0 -> max Sharpe (tie < 0.10 -> lowest turnover).
    Fallback if none eligible: F_E1_off (K1 2x).
    """
    elig = [
        r for r in arm_rows
        if math.isfinite(float(r["p_dd30_12m"]))
        and float(r["p_dd30_12m"]) < 0.05
        and float(r["ann_log_growth_2x"]) > 0.0
    ]
    if not elig:
        for r in arm_rows:
            if r["arm"] == "F_E1_off":
                return {**r, "selection_note": "fallback_K1_no_eligible_arm"}
        return arm_rows[0]
    best_sr = max(float(r["net_sharpe_1x"]) for r in elig)
    near_best = [r for r in elig if (best_sr - float(r["net_sharpe_1x"])) < 0.10]
    chosen = min(near_best, key=lambda r: float(r["turnover_rt_per_yr_1x"]))
    note = "max_sharpe" if len(near_best) == 1 else f"tie_within_0p10_lowest_turnover_of_{len(near_best)}"
    return {**chosen, "selection_note": note}


def block_bootstrap_sharpe_ci_1d(
    hourly_r: np.ndarray,
    *,
    block_len_h: int = 14 * 24,
    n_boot: int = 2000,
    seed: int = 20261227,
) -> dict[str, float]:
    """14-day block bootstrap 90% CI for annualized Sharpe from hourly returns."""
    r = np.asarray(hourly_r, dtype=np.float64)
    r = np.where(np.isfinite(r), r, 0.0)
    n = len(r)
    rng = np.random.default_rng(seed)
    n_blocks = int(math.ceil(n / block_len_h))
    max_st = max(1, n - block_len_h + 1)

    def _sr(x: np.ndarray) -> float:
        s = float(np.std(x, ddof=1))
        return float(np.mean(x) / s * math.sqrt(8760.0)) if s > 1e-12 else 0.0

    obs = _sr(r)
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        starts = rng.integers(0, max_st, size=n_blocks)
        idx = np.concatenate([np.arange(st, st + block_len_h) for st in starts])[:n]
        boots[b] = _sr(r[idx])
    lo, hi = np.percentile(boots, [5.0, 95.0])
    return {"obs_sharpe": obs, "ci90_lo": float(lo), "ci90_hi": float(hi)}


def paired_block_bootstrap_sharpe_diff(
    hourly_a: np.ndarray,
    hourly_b: np.ndarray,
    *,
    block_len_h: int = 14 * 24,
    n_boot: int = 2000,
    seed: int = 20261227,
) -> dict[str, float]:
    """14-day block paired bootstrap 90% CI for Sharpe(a) - Sharpe(b) from hourly returns."""
    a = np.asarray(hourly_a, dtype=np.float64)
    b = np.asarray(hourly_b, dtype=np.float64)
    n = min(len(a), len(b))
    a, b = np.where(np.isfinite(a[:n]), a[:n], 0.0), np.where(np.isfinite(b[:n]), b[:n], 0.0)
    rng = np.random.default_rng(seed)
    n_blocks = int(math.ceil(n / block_len_h))
    max_st = max(1, n - block_len_h + 1)

    def _sr(x: np.ndarray) -> float:
        s = float(np.std(x, ddof=1))
        return float(np.mean(x) / s * math.sqrt(8760.0)) if s > 1e-12 else 0.0

    obs = _sr(a) - _sr(b)
    diffs = np.empty(n_boot, dtype=np.float64)
    for k in range(n_boot):
        starts = rng.integers(0, max_st, size=n_blocks)
        idx = np.concatenate([np.arange(st, st + block_len_h) for st in starts])[:n]
        diffs[k] = _sr(a[idx]) - _sr(b[idx])
    lo, hi = np.percentile(diffs, [5.0, 95.0])
    return {"obs_diff": obs, "ci90_lo": float(lo), "ci90_hi": float(hi), "contains_zero": bool(lo <= 0.0 <= hi)}


def deflated_sharpe_ratio(hourly_r: np.ndarray, n_trials: int) -> float:
    """Compute Deflated Sharpe Ratio (Bailey & Lopez de Prado 2014) using scipy/erf."""
    from math import erf, log, sqrt

    r = np.asarray(hourly_r, dtype=np.float64)
    r = r[np.isfinite(r)]
    t_len = len(r)
    if t_len < 10 or n_trials < 2:
        return float("nan")
    mu = float(np.mean(r))
    sd = float(np.std(r, ddof=1))
    if sd <= 1e-12:
        return 0.0
    sr_h = mu / sd
    z = (r - mu) / sd
    skew = float(np.mean(z**3))
    kurt = float(np.mean(z**4))

    def _norm_cdf(x: float) -> float:
        return 0.5 * (1.0 + erf(x / sqrt(2.0)))

    def _norm_ppf(p: float) -> float:
        # Beasley-Springer-Moro / scipy-free approximation via binary search
        lo, hi = -8.0, 8.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if _norm_cdf(mid) < p:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    euler = 0.5772156649015329
    sr_var_trial = 1.0 / max(t_len - 1, 1)  # conservative cross-trial variance under null
    sr0 = sqrt(sr_var_trial) * (
        (1.0 - euler) * _norm_ppf(1.0 - 1.0 / n_trials)
        + euler * _norm_ppf(1.0 - 1.0 / (n_trials * math.e))
    )
    denom = sqrt(max(1.0 - skew * sr_h + 0.25 * (kurt - 1.0) * (sr_h**2), 1e-12))
    z_stat = (sr_h - sr0) * sqrt(t_len - 1) / denom
    return float(_norm_cdf(z_stat))


def summarize_hourly_series(hourly_r: np.ndarray, *, skip_mc: bool = False) -> dict[str, Any]:
    """Compute standardized metrics from stitched hourly net return series."""
    r = np.asarray(hourly_r, dtype=np.float64)
    r = np.where(np.isfinite(r), r, 0.0)
    eq = np.concatenate([[10_000.0], 10_000.0 * np.cumprod(1.0 + r)])
    return compute_performance_summary(
        eq_curve=eq,
        hourly_net_r=r,
        hourly_gross_r=r,
        equity_start=10_000.0,
        fees_usdt=0.0,
        spread_usdt=0.0,
        slippage_usdt=0.0,
        funding_income_usdt=0.0,
        price_pnl_usdt=float(eq[-1] - 10_000.0),
        tot_traded_notional=0.0,
        tot_abs_dw=0.0,
        n_trades=0,
        n_rejected_orders=0,
        liquidations=0,
        breaker_trips=0,
        ruin=bool(eq[-1] <= 0.0),
        max_gross_trade=0.0,
        max_gross_hourly=0.0,
        avg_gross_hourly=0.0,
        min_eq_over_mm=float("inf"),
        skip_mc=skip_mc,
        mc_seed=20260603,
        n_mc_paths=10_000,
    )
