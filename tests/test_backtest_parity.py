"""Exact PnL parity tests matching locked Phase 4 / 4B / 6 benchmark outputs."""

from __future__ import annotations

import pytest

from trade.config import AccountConfig, BacktestConfig, get_strategy_preset
from trade.data.panel import load_unsealed_panel
from trade.engine.backtest import BacktestEngine


@pytest.fixture(scope="module")
def shared_engine() -> BacktestEngine:
    return BacktestEngine(panel=load_unsealed_panel())


# Expected PnL values updated for the rebuilt panel pinned in
# research/phase15/data_version_manifest.sha256 (2026-12-26 rebuild; drift cause documented
# in research/phase15/DATA_VERSION.md). Original Phase 4/6 panel values were:
# p1 1971.55 (+1.29% drift), l3 11887.13 (+3.72%), n4 2691.26 (+2.62%), n4_5x 18800.10 (+1.20%).
@pytest.mark.parametrize(
    ("preset", "target_pnl", "tol"),
    [
        ("p1_e6", 1_997.0453660650637, 0.10),
        ("l3_e6_5x", 12_329.285343950385, 0.50),
        ("n4_btcspill", 2_761.889945535915, 0.50),
        ("n4_btcspill_5x", 19_026.414923298245, 0.50),
        ("t4_xf_res", 2_174.42, 0.50),
    ],
)
def test_selection_10k_parity(shared_engine: BacktestEngine, preset: str, target_pnl: float, tol: float) -> None:
    if preset == "t4_xf_res":
        from trade.config import DEFAULT_T4_CHECKPOINT

        if not DEFAULT_T4_CHECKPOINT.exists():
            pytest.skip("Phase 6 T4 checkpoint artifact absent (gitignored); retrain via research/phase6/run_phase6b_transformer.py")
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
