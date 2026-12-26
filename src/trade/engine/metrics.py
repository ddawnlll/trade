"""Performance, drawdown, Monte Carlo P30, and fixed-cost summary metrics."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from trade.risk.costs import HOURS_PER_MONTH, deduct_fixed_monthly_cost

HOURS_PER_YEAR: float = 8_760.0
BLOCK_LEN_H: int = 168


def mc_dd30_12m(
    hourly_net_r: np.ndarray,
    *,
    n_paths: int = 10_000,
    horizon_h: int = 8_760,
    block_len: int = BLOCK_LEN_H,
    seed: int = 20260603,
    tail_mask: np.ndarray | None = None,
) -> dict[str, float]:
    """Circular block-bootstrap Monte Carlo probability of >= 30% drawdown in 12 months."""
    r = np.asarray(hourly_net_r, dtype=np.float64)
    n = len(r)
    if n < block_len + 1 or not np.any(np.isfinite(r)):
        return {"p_dd30_12m": float("nan"), "mc_median_dd_pct": float("nan"), "mc_p95_dd_pct": float("nan")}

    r_clean = np.where(np.isfinite(r), np.clip(r, -0.999, 10.0), 0.0)
    log_r = np.log1p(r_clean)
    n_blocks = int(math.ceil(horizon_h / block_len))
    rng = np.random.default_rng(seed)

    starts_pool = np.arange(n, dtype=np.int64)
    if tail_mask is not None:
        tm = np.asarray(tail_mask, dtype=bool)
        if tm.shape != (n,):
            raise ValueError(f"tail_mask shape {tm.shape} does not match return length ({n},).")
        tail_starts = np.flatnonzero(tm)
        if len(tail_starts) > 0:
            starts_pool = tail_starts

    idx_offsets = np.arange(block_len, dtype=np.int64)
    chunk_size = 500
    max_dds = np.empty(n_paths, dtype=np.float64)
    done = 0
    while done < n_paths:
        m = min(chunk_size, n_paths - done)
        starts = rng.choice(starts_pool, size=(m, n_blocks), replace=True)
        # (m, n_blocks, block_len)
        lin_idx = (starts[:, :, None] + idx_offsets[None, None, :]) % n
        sim_log_r = log_r[lin_idx].reshape(m, n_blocks * block_len)[:, :horizon_h]
        cum = np.cumsum(sim_log_r, axis=1)
        cum = np.concatenate([np.zeros((m, 1), dtype=np.float64), cum], axis=1)
        peak = np.maximum.accumulate(cum, axis=1)
        dd = 1.0 - np.exp(cum - peak)
        max_dds[done : done + m] = np.max(dd, axis=1)
        done += m

    return {
        "p_dd30_12m": float(np.mean(max_dds >= 0.30)),
        "mc_median_dd_pct": float(np.median(max_dds) * 100.0),
        "mc_p95_dd_pct": float(np.percentile(max_dds, 95) * 100.0),
    }


def compute_performance_summary(
    eq_curve: np.ndarray,
    hourly_net_r: np.ndarray,
    hourly_gross_r: np.ndarray,
    equity_start: float,
    *,
    fees_usdt: float,
    spread_usdt: float,
    slippage_usdt: float,
    funding_income_usdt: float,
    price_pnl_usdt: float,
    tot_traded_notional: float,
    tot_abs_dw: float,
    n_trades: int,
    n_rejected_orders: int,
    liquidations: int,
    breaker_trips: int,
    ruin: bool,
    max_gross_trade: float,
    max_gross_hourly: float,
    avg_gross_hourly: float,
    min_eq_over_mm: float,
    bankruptcy_shortfall_usdt: float = 0.0,
    fixed_tiers: tuple[float, ...] = (0.0, 2.0, 5.0, 10.0, 20.0),
    skip_mc: bool = False,
    mc_seed: int = 20260603,
    n_mc_paths: int = 10_000,
) -> dict[str, Any]:
    """Compute standardized backtest metrics and verify exact PnL conservation."""
    t_steps = len(hourly_net_r)
    years = max(t_steps / HOURS_PER_YEAR, 1e-12)
    months = max(t_steps / HOURS_PER_MONTH, 1e-12)
    equity_end = float(eq_curve[-1])
    net_pnl = equity_end - float(equity_start)
    net_ret_pct = (net_pnl / float(equity_start)) * 100.0 if equity_start > 0.0 else 0.0

    ratio = max(equity_end / float(equity_start), 1e-12)
    ann_log_growth = math.log(ratio) / years
    monthly_comp_pct = ((ratio ** (1.0 / months)) - 1.0) * 100.0
    ann_comp_pct = ((ratio ** (1.0 / years)) - 1.0) * 100.0

    net_std = float(np.std(hourly_net_r, ddof=1)) if t_steps > 1 else 0.0
    gross_std = float(np.std(hourly_gross_r, ddof=1)) if t_steps > 1 else 0.0
    net_sr = float(np.mean(hourly_net_r) / net_std * math.sqrt(HOURS_PER_YEAR)) if net_std > 0.0 else 0.0
    gross_sr = float(np.mean(hourly_gross_r) / gross_std * math.sqrt(HOURS_PER_YEAR)) if gross_std > 0.0 else 0.0

    peak = np.maximum.accumulate(np.maximum(eq_curve, 0.0))
    dd_arr = np.where(peak > 0.0, 1.0 - eq_curve / peak, 0.0)
    max_dd_pct = float(np.max(dd_arr) * 100.0)

    turnover_rt_per_yr = 0.5 * float(tot_abs_dw) / years
    total_cost = float(fees_usdt + spread_usdt + slippage_usdt)
    avg_cost_bps_rt = (2.0 * total_cost / tot_traded_notional * 1e4) if tot_traded_notional > 0.0 else 0.0

    reconciled_pnl = float(price_pnl_usdt + funding_income_usdt - total_cost + bankruptcy_shortfall_usdt)
    conservation_err = abs(net_pnl - reconciled_pnl)

    if skip_mc or ruin:
        mc_info = {
            "p_dd30_12m": 1.0 if ruin else float("nan"),
            "mc_median_dd_pct": 100.0 if ruin else float("nan"),
            "mc_p95_dd_pct": 100.0 if ruin else float("nan"),
        }
    else:
        mc_info = mc_dd30_12m(hourly_net_r, n_paths=n_mc_paths, seed=mc_seed)

    fixed_scenarios = {
        f"${int(fc)}/mo": deduct_fixed_monthly_cost(net_pnl, equity_start, months, fc)
        for fc in fixed_tiers
    }

    return {
        "equity_start_usdt": float(equity_start),
        "equity_end_usdt": equity_end,
        "net_pnl_usdt": net_pnl,
        "net_return_pct": net_ret_pct,
        "ann_log_growth": ann_log_growth,
        "monthly_comp_return_pct": monthly_comp_pct,
        "ann_comp_return_pct": ann_comp_pct,
        "net_sharpe": net_sr,
        "gross_sharpe": gross_sr,
        "max_drawdown_pct": max_dd_pct,
        "turnover_rt_per_yr": turnover_rt_per_yr,
        "avg_cost_bps_rt": avg_cost_bps_rt,
        "fees_usdt": float(fees_usdt),
        "spread_usdt": float(spread_usdt),
        "slippage_usdt": float(slippage_usdt),
        "funding_income_usdt": float(funding_income_usdt),
        "price_pnl_usdt": float(price_pnl_usdt),
        "bankruptcy_shortfall_usdt": float(bankruptcy_shortfall_usdt),
        "conservation_err_usdt": conservation_err,
        "n_trades": int(n_trades),
        "n_rejected_orders": int(n_rejected_orders),
        "liquidations": int(liquidations),
        "breaker_trips": int(breaker_trips),
        "ruin": bool(ruin),
        "max_gross_trade_time": float(max_gross_trade),
        "max_gross_hourly": float(max_gross_hourly),
        "avg_gross_exposure": float(avg_gross_hourly),
        "min_margin_ratio_eq_over_mm": float(min_eq_over_mm) if math.isfinite(min_eq_over_mm) else None,
        "t_hours": int(t_steps),
        "months": float(months),
        "years": float(years),
        **mc_info,
        "fixed_cost_scenarios": fixed_scenarios,
    }
