"""Tests for VIP 0 cost model, external 25% daily-loss breaker, and Tier 1 MMR liquidation."""

from __future__ import annotations

import numpy as np

from trade.risk.breaker import DailyLossBreaker
from trade.risk.costs import VIP0_TAKER_FEE, compute_exit_cost_components, deduct_fixed_monthly_cost
from trade.risk.margin import check_cross_margin_liquidation, symbol_mmr


def test_vip0_costs_and_stressed_exit() -> None:
    tot1, fee1, spr1, slp1 = compute_exit_cost_components(1.0, 2.0, 0.01, cost_mult=1.0, stressed_stop=False)
    tot2, fee2, spr2, slp2 = compute_exit_cost_components(1.0, 2.0, 0.01, cost_mult=1.0, stressed_stop=True)
    assert fee1 == VIP0_TAKER_FEE
    assert fee2 == fee1 and spr2 == spr1
    assert np.isclose(slp2, 2.0 * slp1)
    assert tot2 > tot1


def test_fixed_monthly_cost_deduction() -> None:
    out = deduct_fixed_monthly_cost(86.06, 100.0, 12.0, 5.0)
    assert np.isclose(out["fixed_drag_usdt"], 60.0)
    assert np.isclose(out["net_pnl_after_fixed_usdt"], 26.06)


def test_daily_loss_breaker_trips_and_persists_serialization() -> None:
    br = DailyLossBreaker(limit_frac=0.25, manual_reset_required=False)
    day0 = (1_700_000_000_000 // 86_400_000) * 86_400_000  # exact 00:00:00 UTC
    assert br.update(day0, 100.0) is False
    assert br.update(day0 + 3_600_000, 74.9) is True
    assert len(br.trip_events) == 1
    out = br.apply(day0 + 7_200_000, 80.0, np.array([1.0, -0.5]))
    assert np.all(out == 0.0)

    # JSON round-trip preserves halt inside same UTC day
    br2 = DailyLossBreaker.from_dict(br.to_dict())
    assert br2.update(day0 + 10_800_000, 85.0) is True
    # Resets next UTC day when manual_reset_required=False and equity recovered
    assert br2.update(day0 + 86_400_000 * 2, 85.0) is False


def test_daily_loss_breaker_catches_00z_rollover_crash_rt_p7_01() -> None:
    """A -40% crash crossing 23:00Z -> 00:00Z MUST trip the breaker on the new UTC day."""
    br = DailyLossBreaker(limit_frac=0.25, manual_reset_required=False)
    day0 = (1_700_000_000_000 // 86_400_000) * 86_400_000
    assert br.update(day0 + 23 * 3_600_000, 100.0) is False
    # Exact 00:00Z rollover with post-shock equity 60.0 (-40% vs prior anchor 100.0)
    assert br.update(day0 + 86_400_000, 60.0) is True
    assert len(br.trip_events) == 1
    # Must remain halted at 01:00Z of the new day
    assert br.update(day0 + 86_400_000 + 3_600_000, 58.0) is True


def test_cross_margin_mmr_liquidation() -> None:
    assert symbol_mmr("BTCUSDT") == 0.005
    assert symbol_mmr("ETHUSDT") == 0.005
    assert symbol_mmr("SOLUSDT") == 0.010

    mmr = np.array([0.010])
    # Long 5 qty at 100 (500 notional, eq=100, 5x). Price drops to 80.5 -> eq=2.5, mm=4.025 -> liquidated!
    liq, eq_m, mm_m, _ = check_cross_margin_liquidation(np.array([5.0]), np.array([100.0]), np.array([80.5]), 100.0, mmr)
    assert liq is True
    assert eq_m < mm_m

    liq_safe, _, _, _ = check_cross_margin_liquidation(np.array([5.0]), np.array([100.0]), np.array([95.0]), 100.0, mmr)
    assert liq_safe is False
