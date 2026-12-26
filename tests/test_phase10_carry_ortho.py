"""Unit, causality, epoch-isolation, squeeze-veto & Top-K tests for Phase 10 carry_ortho."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from trade.signals.base import SignalOutput
from trade.signals.carry_ortho import CrossSectionalCarrySignal, OrthogonalTrendCarrySignal


def _make_fake_panel(t_len: int = 1000, n_sym: int = 6, epoch_split: int | None = None) -> SimpleNamespace:
    rng = np.random.default_rng(20261000)
    ts_ms = 1_609_459_200_000 + np.arange(t_len, dtype=np.int64) * 3_600_000
    r = rng.normal(0.0, 0.01, size=(t_len, n_sym))
    close = 100.0 * np.exp(np.cumsum(r, axis=0))
    epoch = np.zeros((t_len, n_sym), dtype=np.int32)
    if epoch_split is not None:
        epoch[epoch_split:, 0] = 1
    present = np.ones((t_len, n_sym), dtype=bool)
    is_frozen = np.zeros((t_len, n_sym), dtype=bool)
    tradable = np.ones((t_len, n_sym), dtype=bool)
    sig720 = np.full((t_len, n_sym), 0.01, dtype=np.float64)
    sig_ann = sig720 * math.sqrt(8_760.0)
    fph = np.linspace(-0.0001, 0.0004, n_sym)[None, :] + rng.normal(0.0, 1e-5, size=(t_len, n_sym))
    prem = np.linspace(-0.0005, 0.0020, n_sym)[None, :] + rng.normal(0.0, 1e-4, size=(t_len, n_sym))
    z_ret = np.zeros((t_len, n_sym), dtype=np.float64)
    v_ok = np.ones((t_len, n_sym), dtype=bool)
    return SimpleNamespace(
        ts_ms=ts_ms, close=close, contract_epoch=epoch, present=present,
        is_frozen=is_frozen, tradable=tradable, sigma_720=sig720, sigma_ann=sig_ann,
        funding_per_h=fph, premium_close=prem,
        r_72h=z_ret.copy(), r_168h=z_ret.copy(), r_336h=z_ret.copy(), r_720h=z_ret.copy(),
        valid_72h=v_ok.copy(), valid_168h=v_ok.copy(), valid_336h=v_ok.copy(), valid_720h=v_ok.copy(),
    )


def test_carry_strict_future_perturbation_causality() -> None:
    p1 = _make_fake_panel(t_len=900, n_sym=6)
    p2 = _make_fake_panel(t_len=900, n_sym=6)
    t_cut = 800
    p2.close[t_cut + 1 :] *= 5.0
    p2.funding_per_h[t_cut + 1 :] = -0.05
    p2.premium_close[t_cut + 1 :] = 0.04
    p2.r_72h[t_cut + 1 :] = 9.0

    u = np.arange(6, dtype=np.int64)
    ch = np.ones((900, 6), dtype=bool)
    for wh in (72, 168):
        s1 = CrossSectionalCarrySignal(window_h=wh).signal_at(p1, t_cut, u, ch)
        s2 = CrossSectionalCarrySignal(window_h=wh).signal_at(p2, t_cut, u, ch)
        assert np.array_equal(s1.idxs, s2.idxs)
        diff = float(np.max(np.abs(s1.signals - s2.signals)))
        assert diff == 0.0, f"Future perturbation leaked in carry{wh}: {diff}"


def test_carry_same_epoch_isolation() -> None:
    # Coin 0 switches from epoch 0 -> 1 at t=800 with massive prior funding spike
    p = _make_fake_panel(t_len=900, n_sym=5, epoch_split=800)
    p.funding_per_h[:800, 0] = 0.05
    p.funding_per_h[800:, 0] = 0.0001
    sig_m = CrossSectionalCarrySignal(window_h=72)
    f_roll, _ = sig_m._ensure_rolling(p)
    # At t=805 (only 6 bars into epoch 1 < min_valid=24), coin 0 must be NaN (zero bleed from epoch 0!)
    assert np.isnan(f_roll[805, 0]), f"Epoch 0 bled into epoch 1: {f_roll[805, 0]}"


def test_carry_short_squeeze_veto() -> None:
    p = _make_fake_panel(t_len=900, n_sym=6)
    p.r_72h[:] = 0.0
    u = np.arange(6, dtype=np.int64)
    ch = np.ones((900, 6), dtype=bool)
    m_base = CrossSectionalCarrySignal(window_h=72).signal_at(p, 850, u, ch)
    # Highest funding coin (index 5) should be negative (short carry)
    assert m_base.signals[-1] < -0.2

    # Trigger massive upward squeeze on coin 5 (r_72h / (0.01 * sqrt(72)) = 3.0 > 1.5)
    p2 = _make_fake_panel(t_len=900, n_sym=6)
    p2.r_72h[850, 5] = 3.0 * 0.01 * math.sqrt(72.0)
    m_sqz = CrossSectionalCarrySignal(window_h=72).signal_at(p2, 850, u, ch)
    ratio = float(m_sqz.signals[-1] / m_base.signals[-1])
    assert abs(ratio - 0.25) < 1e-9, f"Expected 0.25x squeeze veto, got {ratio}"


def test_ortho_topk_small_account_only() -> None:
    class _StubTrend:
        name = "stub"
        def signal_at(self, pnl, t, u_idxs, can_hold_all):
            vals = np.linspace(-0.8, 0.9, len(u_idxs))
            return SignalOutput(u_idxs, vals, np.full(len(u_idxs), 0.5), risk_mult=1.15)

    p = _make_fake_panel(t_len=900, n_sym=8)
    combo = OrthogonalTrendCarrySignal(_StubTrend(), CrossSectionalCarrySignal(window_h=72), top_k_small=3, small_univ_threshold=5)
    ch = np.ones((900, 8), dtype=bool)

    # Small universe (len=5 <= 5): at most 3 non-zero signals & preserves risk_mult=1.15
    out_small = combo.signal_at(p, 850, np.arange(5, dtype=np.int64), ch)
    assert int(np.sum(np.abs(out_small.signals) > 0.0)) == 3
    assert out_small.risk_mult == 1.15

    # Large universe (len=8 > 5): preserves ALL 8 active coins
    out_big = combo.signal_at(p, 850, np.arange(8, dtype=np.int64), ch)
    assert int(np.sum(np.abs(out_big.signals) > 0.0)) == 8
