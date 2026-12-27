"""Binance USDS-M VIP 0 cost model (no BNB discount; sourced fee schedule)."""

from __future__ import annotations

import math

VIP0_TAKER_FEE: float = 0.0005  # 5.0 bps/side
VIP0_MAKER_FEE: float = 0.0002  # 2.0 bps/side
K_VOL_SLIP_DEFAULT: float = 0.05
HOURS_PER_MONTH: float = 8_760.0 / 12.0


def tier_spread_and_slip_bps(symbol: str) -> tuple[float, float]:
    """Return conservative (half_spread_bps, base_slip_bps) per liquidity tier."""
    sym = symbol.upper()
    if sym in ("BTCUSDT", "ETHUSDT"):
        return 0.5, 1.0  # Tier 1 majors: 1.0 bp full spread, 1.0 bp base slip
    return 1.5, 2.0      # Altcoins: 3.0 bps full spread, 2.0 bps base slip


def compute_exit_cost_components(
    half_spread_bps: float,
    base_slip_bps: float,
    sigma_720_1h: float,
    cost_mult: float = 1.0,
    *,
    stressed_stop: bool = False,
    taker_fee: float = VIP0_TAKER_FEE,
    k_vol_slip: float = K_VOL_SLIP_DEFAULT,
    notional_usdt: float | None = None,
    size_coef: float = 0.0,
    size_ref_usdt: float = 100_000.0,
) -> tuple[float, float, float, float]:
    """Return (total_frac, fee_frac, half_spread_frac, slip_frac) one-way taker cost.

    Stressed exits (stop-loss, liquidation, daily-loss breaker) apply 2x base and vol slippage.
    """
    hs = max(0.0, float(half_spread_bps)) if math.isfinite(half_spread_bps) else 1.5
    bs = max(0.0, float(base_slip_bps)) if math.isfinite(base_slip_bps) else 2.0
    sig = max(0.0, float(sigma_720_1h)) if math.isfinite(sigma_720_1h) else 0.0

    # Order-size-dependent slippage (Phase 15 Step 3; coef=0 preserves the legacy cost model exactly):
    # base slip bps scale by (1 + size_coef * sqrt(notional / ref)).
    bs_eff = bs
    if size_coef > 0.0 and notional_usdt is not None and math.isfinite(float(notional_usdt)) and float(notional_usdt) > 0.0 and size_ref_usdt > 0:
        bs_eff = bs * (1.0 + float(size_coef) * math.sqrt(float(notional_usdt) / float(size_ref_usdt)))
    slip_factor = 2.0 if stressed_stop else 1.0
    fee_frac = float(taker_fee) * float(cost_mult)
    spr_frac = (hs * 1e-4) * float(cost_mult)
    slp_frac = (bs_eff * 1e-4 + float(k_vol_slip) * sig) * slip_factor * float(cost_mult)
    return fee_frac + spr_frac + slp_frac, fee_frac, spr_frac, slp_frac


def deduct_fixed_monthly_cost(
    net_pnl_usdt: float,
    equity_start_usdt: float,
    months: float,
    fixed_monthly_usdt: float,
) -> dict[str, float]:
    """Subtract fixed infra cost (e.g. electricity/VPS) over ``months``."""
    drag = float(fixed_monthly_usdt) * float(months)
    adj_pnl = float(net_pnl_usdt) - drag
    adj_pct = (adj_pnl / float(equity_start_usdt)) * 100.0 if equity_start_usdt > 0.0 else 0.0
    return {
        "fixed_monthly_usdt": float(fixed_monthly_usdt),
        "fixed_drag_usdt": drag,
        "net_pnl_after_fixed_usdt": adj_pnl,
        "net_return_after_fixed_pct": adj_pct,
    }
