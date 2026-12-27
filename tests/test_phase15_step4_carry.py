"""Phase 15 Step 4 unit tests: AdaptiveCarryTrendSignal funding-magnitude rule."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from trade.signals.base import SignalOutput
from trade.signals.carry_ortho import AdaptiveCarryTrendSignal


class _FakeModel:
    def __init__(self, sig: float) -> None:
        self.sig = sig
        self.name = "fake"

    def signal_at(self, panel, t, u_idxs, can_hold_all):
        idxs = np.asarray(u_idxs, dtype=np.int64)
        return SignalOutput(idxs, np.full(len(idxs), self.sig), np.full(len(idxs), 0.5))


def _panel(funding_per_h: float):
    # T=200 hourly bars, 2 coins; funding rate constant per hour
    return SimpleNamespace(funding_per_h=np.full((200, 2), funding_per_h, dtype=np.float64))


def test_weight_base_below_threshold() -> None:
    # daily magnitude = |funding_per_h| * 24 = 0.00024 < thr 0.000406 -> base weight 0.5
    m = AdaptiveCarryTrendSignal(_FakeModel(1.0), _FakeModel(-1.0), fund_threshold_daily=0.000406)  # type: ignore[arg-type]
    out = m.signal_at(_panel(0.00001), 199, np.array([0, 1]), np.ones((200, 2), dtype=bool))
    assert np.allclose(out.signals, [0.0, 0.0])  # 0.5*1 + 0.5*(-1) = 0


def test_weight_boosted_above_threshold() -> None:
    # daily magnitude = 0.0012 >= thr -> boosted weight 0.75: 0.25*1 + 0.75*(-1) = -0.5
    m = AdaptiveCarryTrendSignal(_FakeModel(1.0), _FakeModel(-1.0), fund_threshold_daily=0.000406)  # type: ignore[arg-type]
    out = m.signal_at(_panel(0.00005), 199, np.array([0, 1]), np.ones((200, 2), dtype=bool))
    assert np.allclose(out.signals, [-0.5, -0.5])


def test_k1v2_adaptive_preset_wiring() -> None:
    from trade.config import get_strategy_preset
    from trade.engine.backtest import build_signal_model

    cfg = get_strategy_preset("k1v2_adaptive_carry_2x")
    assert cfg.signal_family == "k1v2_adaptive_carry"
    assert cfg.kappa_b == 12.0 and cfg.exec_slice_frac == 0.5
    sig = build_signal_model(cfg)
    assert isinstance(sig, AdaptiveCarryTrendSignal)
    assert sig.fund_threshold_daily == 0.000957
    assert sig.boosted_w_carry == 0.75 and sig.base_w_carry == 0.50


def test_weight_insufficient_history_falls_back_to_base() -> None:
    m = AdaptiveCarryTrendSignal(_FakeModel(1.0), _FakeModel(-1.0), fund_threshold_daily=0.000406)  # type: ignore[arg-type]
    panel = SimpleNamespace(funding_per_h=np.full((10, 2), np.nan))
    out = m.signal_at(panel, 9, np.array([0, 1]), np.ones((10, 2), dtype=bool))
    assert np.allclose(out.signals, [0.0, 0.0])
