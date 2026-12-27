"""Phase 15 Step 3 unit tests: size-dependent slippage + sliced rebalance (src-first)."""

from __future__ import annotations

import numpy as np
import pytest

from trade.config import CostConfig, StrategyConfig, get_strategy_preset
from trade.portfolio.sizing import apply_exec_slice
from trade.risk.costs import compute_exit_cost_components


def test_size_slip_coef_zero_is_legacy_cost() -> None:
    base = compute_exit_cost_components(1.5, 2.0, 0.8, cost_mult=1.0)
    with_size = compute_exit_cost_components(
        1.5, 2.0, 0.8, cost_mult=1.0, notional_usdt=500_000.0, size_coef=0.0, size_ref_usdt=100_000.0
    )
    assert base == with_size


def test_size_slip_increases_with_notional() -> None:
    small = compute_exit_cost_components(1.5, 2.0, 0.8, notional_usdt=1_000.0, size_coef=1.0, size_ref_usdt=100_000.0)
    large = compute_exit_cost_components(1.5, 2.0, 0.8, notional_usdt=400_000.0, size_coef=1.0, size_ref_usdt=100_000.0)
    assert large[0] > small[0]
    assert large[3] > small[3]  # slip component grows
    assert large[1] == small[1]  # fee component unchanged
    # exact factor check: bs_eff = 2.0 * (1 + sqrt(4)) = 6.0 bps at notional=4*ref
    expected_slp = (6.0 * 1e-4 + 0.05 * 0.8)
    assert large[3] == pytest.approx(expected_slp)


def test_apply_exec_slice_behavior() -> None:
    w_prev = np.array([0.10, -0.05, 0.0, 0.20])
    w_tgt = np.array([0.30, -0.25, 0.15, 0.0])
    active = np.array([True, True, True, False])
    out = apply_exec_slice(w_prev, w_tgt, 0.5, active)
    assert out[0] == pytest.approx(0.20)
    assert out[1] == pytest.approx(-0.15)
    assert out[2] == pytest.approx(0.075)
    assert out[3] == 0.0  # inactive untouched
    assert np.array_equal(apply_exec_slice(w_prev, w_tgt, 1.0, active), w_tgt)


def test_config_validation_new_fields() -> None:
    base = get_strategy_preset("k1_c3_house_static")
    assert base.exec_slice_frac == 1.0
    assert CostConfig().size_slip_coef == 0.0
    with pytest.raises(ValueError):
        StrategyConfig(
            name="bad", signal_family="e6", sigma_target=0.12, g_max=1.0, exec_slice_frac=0.0
        )
    with pytest.raises(ValueError):
        CostConfig(size_slip_coef=-1.0)
    with pytest.raises(ValueError):
        CostConfig(size_slip_ref_usdt=0.0)
