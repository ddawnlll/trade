"""Backtest disaster paths on tiny synthetic panels: liquidation, breaker, ruin, margin exhaustion, stops."""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
import pytest

from trade.config import AccountConfig, BacktestConfig, CostConfig, StrategyConfig
from trade.data.panel import MarketPanel
from trade.engine.backtest import BacktestEngine, BacktestResult, build_signal_model
from trade.portfolio.rounding import SymbolSpec
from trade.risk.stops import StopConfig
from trade.signals.base import SignalOutput

HOUR_MS = 3_600_000
START_MS = 1_672_531_200_000  # 2023-01-01 00:00 UTC (unsealed)
START_EQ = 10_000.0


def _panel(t: int, syms: tuple[str, ...] = ("BTCUSDT", "SOLUSDT")) -> MarketPanel:
    """Flat 100.0 market, zero spread/slippage/volatility, every coin always tradable."""
    n = len(syms)
    special: dict[str, Any] = {
        "ts_ms": START_MS + np.arange(t, dtype=np.int64) * HOUR_MS,
        "months": np.full(t, "2023-01"),
        "day_ids": np.arange(t) // 24,
        "is_day_00": np.arange(t) % 24 == 0,
        "symbols": list(syms),
        "sym_to_idx": {s: i for i, s in enumerate(syms)},
        "btc_idx": 0,
        "specs": [SymbolSpec(s) for s in syms],
        "contract_epoch": np.zeros((t, n), dtype=np.int32),
        "pretrain_start_idx": 0, "pretrain_end_idx": t - 1, "sel_start_idx": 0, "sel_end_idx": t - 1,
    }
    prices = {"open_", "high", "low", "close", "ohlc4", "mark_close", "p_fill"}
    true_masks = {
        "present", "tradable", "in_top30", "in_alt5", "can_hold_next_top30", "can_hold_next_alt5",
        "next_bar_contiguous_same_epoch", "valid_72h", "valid_168h", "valid_336h", "valid_720h",
    }
    false_masks = {"is_frozen", "funding_settles", "fill_is_ohlc4", "pbar_fallback_5m"}
    for f in dataclasses.fields(MarketPanel):
        if f.name in special:
            continue
        if f.name in true_masks or f.name in false_masks:
            special[f.name] = np.full((t, n), f.name in true_masks)
        else:
            special[f.name] = np.full((t, n), 100.0 if f.name in prices else 0.0)
    return MarketPanel(**special)


class _Signal:
    """Fixed target signals; ``by_day`` overrides them for a given bar index."""

    name = "fixed"

    def __init__(self, *signals: float, by_day: dict[int, tuple[float, ...]] | None = None) -> None:
        self.signals, self.by_day = signals, by_day or {}

    def signal_at(self, panel: Any, t: int, u_idxs: np.ndarray, can_hold_all: np.ndarray) -> SignalOutput:
        s = np.array(self.by_day.get(t, self.signals), dtype=np.float64)
        idx = np.flatnonzero(can_hold_all[t])
        return SignalOutput(idx, s[idx], np.ones(len(idx)))


def _run(panel: MarketPanel, sig: _Signal, *, g_max: float, cost: CostConfig | None = None,
         stop: StopConfig | None = None, **kw: Any) -> BacktestResult:
    # sigma_target=2.0 on a riskless market makes g_max the binding constraint, so gross == g_max
    strat = StrategyConfig(name="synthetic", signal_family="e6", sigma_target=2.0, g_max=g_max, stop_config=stop)
    cfg = BacktestConfig(strat, AccountConfig(START_EQ, "top30_pit"), skip_mc=True, cost=cost or CostConfig(taker_fee=0.0))
    res = BacktestEngine(panel).run(cfg, sig, record_fills=True, **kw)  # type: ignore[arg-type]
    assert res.metrics["conservation_err_usdt"] < 1e-6
    assert np.all(np.isfinite(res.equity_curve)) and np.all(res.equity_curve >= 0.0)
    return res


@pytest.mark.parametrize(("side", "field", "px"), [(1.0, "low", 75.0), (-1.0, "high", 125.0)])
def test_intrabar_wick_liquidates_even_if_close_recovers(side: float, field: str, px: float) -> None:
    p = _panel(6)
    getattr(p, field)[3, 1] = px
    m = (res := _run(p, _Signal(0.0, side), g_max=5.0)).metrics
    assert m["liquidations"] == 1 and m["ruin"] is True
    # 5x on a 25% move loses 125%: equity stops at zero, the rest is reported as shortfall
    assert m["equity_end_usdt"] == 0.0
    assert m["bankruptcy_shortfall_usdt"] > 0.0
    assert res.equity_curve[3] == pytest.approx(START_EQ)
    assert np.all(res.equity_curve[4:] == 0.0)


def test_close_price_liquidation_leaves_residual_equity() -> None:
    p = _panel(6)
    p.low[3, 1] = np.nan  # no intrabar print, only the bar fill is known
    p.p_fill[3:, 1] = 80.6
    m = _run(p, _Signal(0.0, 1.0), g_max=5.0).metrics
    # Equity 300 < 1% maintenance on 40,300; then the 0.5% clearance fee
    assert m["liquidations"] == 1
    assert m["equity_end_usdt"] == pytest.approx(300.0 - 0.005 * 40_300.0)
    assert m["bankruptcy_shortfall_usdt"] == 0.0


def test_daily_breaker_flattens_and_stays_flat_until_next_day() -> None:
    p = _panel(26)
    p.p_fill[3:, 1] = 85.0
    p.low[3:, 1] = 85.0
    p.p_fill[10:, 1] = 200.0  # a rebound the halted account must not capture
    p.high[10:, 1] = 200.0
    p.low[10:, 1] = 200.0
    res = _run(p, _Signal(0.0, 1.0), g_max=2.0)
    assert res.metrics["breaker_trips"] == 1 and res.metrics["liquidations"] == 0
    assert res.equity_curve[4:25] == pytest.approx(np.full(21, 7_000.0))
    assert [f[3] for f in res.fill_events or []][:2] == [pytest.approx(200.0), 0.0]
    assert len(res.fill_events or []) == 3  # entry, breaker exit, next-day re-entry


def test_costs_alone_can_ruin_the_account() -> None:
    m = _run(_panel(4), _Signal(0.0, 1.0), g_max=5.0, cost=CostConfig(taker_fee=0.5)).metrics
    assert m["ruin"] is True and m["liquidations"] == 0
    assert m["equity_end_usdt"] == 0.0
    assert m["bankruptcy_shortfall_usdt"] == pytest.approx(1.5 * START_EQ)


def test_new_entry_rejected_when_kept_position_uses_all_margin() -> None:
    p = _panel(26, ("BTCUSDT", "SOLUSDT", "ETHUSDT"))
    p.tier_half_spread_bps[:, 1] = 5.0  # costly SOL gets a wide no-trade band, free ETH a narrow one
    res = _run(p, _Signal(0.0, 0.9, 0.1, by_day={0: (0.0, 1.0, 0.0)}), g_max=1.0)
    assert res.metrics["n_rejected_orders"] == 1
    assert {f[1] for f in res.fill_events or []} == {1}


def test_delisted_coin_without_fill_price_exits_at_bar_average() -> None:
    p = _panel(6)
    p.p_fill[3:, 1] = np.nan
    p.ohlc4[3:, 1] = 98.0
    p.can_hold_next_top30[3:, 1] = False
    res = _run(p, _Signal(0.0, 1.0), g_max=1.0)
    assert (res.fill_events or [])[-1][1:4] == (1, 98.0, 0.0)
    assert res.metrics["equity_end_usdt"] == pytest.approx(9_800.0)


def test_last_known_price_used_when_bar_is_empty() -> None:
    p = _panel(6)
    for f in ("p_fill", "ohlc4", "low", "high", "tier_half_spread_bps", "tier_base_slip_bps", "sigma_720"):
        getattr(p, f)[3:, 1] = np.nan
    p.can_hold_next_top30[3:, 1] = False
    res = _run(p, _Signal(0.0, 1.0), g_max=1.0)
    assert (res.fill_events or [])[-1][2:4] == (100.0, 0.0)
    assert res.metrics["equity_end_usdt"] == pytest.approx(START_EQ)


def test_funding_direction() -> None:
    p = _panel(6)
    p.funding_settles[2, 1] = True
    p.funding_event_rate[2, 1] = 0.001
    assert _run(p, _Signal(0.0, 1.0), g_max=1.0).metrics["funding_income_usdt"] == pytest.approx(-10.0)
    assert _run(p, _Signal(0.0, -1.0), g_max=1.0).metrics["funding_income_usdt"] == pytest.approx(10.0)


_STOP = {"breakeven_r": 99.0, "trail_atr_mult": 99.0, "cppi_dd_limit": 0.99, "cppi_floor": 1.0}


@pytest.mark.parametrize("side", [1.0, -1.0])
def test_stop_gap_fills_at_open_and_cooldown_blocks_reentry(side: float) -> None:
    p = _panel(26)
    gap = 100.0 - side * 5.0  # opens beyond the 2-point stop
    for f in ("open_", "high", "low", "p_fill"):
        getattr(p, f)[3:, 1] = gap
    stop = StopConfig(sl_atr_mult=2.0, cooldown_h=24, **_STOP)
    res = _run(p, _Signal(0.0, side), g_max=1.0, stop=stop, atr_arr=np.ones((26, 2)))
    assert res.metrics["stop_exits"] == 1
    assert (res.fill_events or [])[1][2:4] == (gap, 0.0)
    assert res.metrics["equity_end_usdt"] == pytest.approx(9_500.0)
    assert len(res.fill_events or []) == 2 and res.metrics["n_abstained_coin_days"] == 1


@pytest.mark.parametrize("side", [1.0, -1.0])
def test_take_profit_fills_at_target_not_at_extreme(side: float) -> None:
    p = _panel(6)
    (p.high if side > 0 else p.low)[3, 1] = 100.0 + side * 9.0
    stop = StopConfig(sl_atr_mult=2.0, tp_r_mult=2.0, **_STOP)
    res = _run(p, _Signal(0.0, side), g_max=1.0, stop=stop, atr_arr=np.ones((6, 2)))
    assert res.metrics["stop_exits"] == 0
    assert (res.fill_events or [])[1][2:4] == (100.0 + side * 4.0, 0.0)
    assert res.metrics["equity_end_usdt"] == pytest.approx(10_400.0)


@pytest.mark.parametrize("side", [1.0, -1.0])
def test_trailing_stop_tightens_only_after_the_bar(side: float) -> None:
    p = _panel(6)
    # Bar 2 runs 10 points in favour and also touches entry; the tightened stop must apply from bar 3 on
    (p.high if side > 0 else p.low)[2, 1] = 100.0 + side * 10.0
    for f in ("open_", "high", "low", "p_fill"):
        getattr(p, f)[3:, 1] = 100.0 + side * 8.0
    stop = StopConfig(sl_atr_mult=2.0, breakeven_r=1.0, trail_atr_mult=1.0, cppi_dd_limit=0.99, cppi_floor=1.0)
    res = _run(p, _Signal(0.0, side), g_max=1.0, stop=stop, atr_arr=np.ones((6, 2)))
    exit_fill = (res.fill_events or [])[1]
    assert exit_fill[0] == int(p.ts_ms[3]) * 1_000_000
    assert exit_fill[2] == pytest.approx(100.0 + side * 8.0)  # gapped through 109/91 to the open


@pytest.mark.parametrize("fam", ["c1_carry72", "c2_carry168", "c3_ortho_n4_carry", "h1_house_rule", "s1_e6_btc", "k1v2_adaptive_carry"])
def test_rule_based_signal_families_build(fam: str) -> None:
    assert hasattr(build_signal_model(StrategyConfig(name=fam, signal_family=fam)), "signal_at")  # type: ignore[arg-type]


def test_unknown_family_and_slice_rejected() -> None:
    with pytest.raises(ValueError, match="Unsupported signal_family"):
        build_signal_model(StrategyConfig(name="x", signal_family="magic"))  # type: ignore[arg-type]
    cfg = BacktestConfig(StrategyConfig(name="x", signal_family="e6"), AccountConfig(), slice_name="final")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Unsupported slice_name"):
        BacktestEngine(_panel(2)).run(cfg, _Signal(0.0, 0.0))  # type: ignore[arg-type]
