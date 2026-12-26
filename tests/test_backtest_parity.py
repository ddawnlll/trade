"""Exact PnL parity tests matching locked Phase 4 / 4B / 6 benchmark outputs."""

from __future__ import annotations

import pytest

from trade.config import AccountConfig, BacktestConfig, get_strategy_preset
from trade.data.panel import load_unsealed_panel
from trade.engine.backtest import BacktestEngine


@pytest.fixture(scope="module")
def shared_engine() -> BacktestEngine:
    return BacktestEngine(panel=load_unsealed_panel())


@pytest.mark.parametrize(
    ("preset", "target_pnl", "tol"),
    [
        ("p1_e6", 1_971.55, 0.10),
        ("l3_e6_5x", 11_887.13, 0.50),
        ("n4_btcspill", 2_691.26, 0.50),
        ("n4_btcspill_5x", 18_800.10, 0.50),
        ("t4_xf_res", 2_174.42, 0.50),
    ],
)
def test_selection_10k_parity(shared_engine: BacktestEngine, preset: str, target_pnl: float, tol: float) -> None:
    cfg = BacktestConfig(
        strategy=get_strategy_preset(preset),
        account=AccountConfig(account_size_usdt=10_000.0, universe="top30_pit"),
        slice_name="selection",
        skip_mc=True,
    )
    res = shared_engine.run(cfg)
    assert res.metrics["conservation_err_usdt"] < 1e-6
    assert abs(res.metrics["net_pnl_usdt"] - target_pnl) <= tol, (
        f"{preset}: got {res.metrics['net_pnl_usdt']:.2f}, expected {target_pnl:.2f}"
    )
    if preset in ("p1_e6", "n4_btcspill", "t4_xf_res"):
        assert res.metrics["max_gross_trade_time"] <= 1.0 + 1e-9
    else:
        assert res.metrics["max_gross_trade_time"] <= 5.0 + 1e-9
