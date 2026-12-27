"""Integration tests for the independent NautilusTrader 1.231.0 comparison bridge."""

from __future__ import annotations

import importlib.util

import pytest

if importlib.util.find_spec("nautilus_trader") is None:
    pytest.skip("nautilus_trader not installed in this environment (see Phase 15 DATA_VERSION.md)", allow_module_level=True)

from trade.config import AccountConfig, BacktestConfig, get_strategy_preset
from trade.data.panel import load_unsealed_panel
from trade.engine.nautilus_bridge import run_nautilus_comparison


@pytest.mark.slow
def test_nautilus_bridge_p1_e6_100_alt5_parity() -> None:
    panel = load_unsealed_panel()
    cfg = BacktestConfig(
        strategy=get_strategy_preset("p1_e6"),
        account=AccountConfig(account_size_usdt=100.0, universe="alt5_pit_nosurv"),
        slice_name="selection",
        skip_mc=True,
    )
    res = run_nautilus_comparison(cfg, panel=panel, fill_mode="p_fill")
    assert res["n_fills_nautilus"] > 0
    assert res["n_orders_submitted"] > 0
    assert res["parity_ok_5pct"] is True, f"Nautilus parity mismatch: {res}"
    # Exact fee alignment between custom engine and NautilusTrader MakerTakerFeeModel
    assert abs(res["fee_diff_usdt"]) <= 0.05, f"Fee mismatch: {res}"
