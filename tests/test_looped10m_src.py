"""Source-level tests for Phase 14 Looped Transformer and Phase 13 meta gate (src-first)."""

from __future__ import annotations

import numpy as np
import torch

from trade.signals.looped_transformer import (
    EXPECTED_LOOPED_MH_PARAMS,
    EXPECTED_LOOPED_RL_PARAMS,
    LoopedCrossAssetTradingTransformer,
    count_parameters,
)
from trade.signals.meta_gate import MetaGatedSignal


def _tiny(head_type: str) -> LoopedCrossAssetTradingTransformer:
    return LoopedCrossAssetTradingTransformer(
        in_dim=16, seq_len=8, d_model=32, n_heads=4, d_ff=64,
        n_temporal_unique=1, n_cross_unique=1, temporal_loops=2, cross_loops=2,
        dropout=0.0, head_type=head_type,
    )


def test_looped_locked_sizes_param_counts():
    mh = LoopedCrossAssetTradingTransformer(head_type="multi_horizon")
    rl = LoopedCrossAssetTradingTransformer(head_type="rl_actor_critic")
    assert count_parameters(mh) == EXPECTED_LOOPED_MH_PARAMS
    assert count_parameters(rl) == EXPECTED_LOOPED_RL_PARAMS
    assert 9_000_000 <= count_parameters(mh) <= 11_000_000
    mh.assert_expected_params()
    rl.assert_expected_params()


def test_looped_mh_forward_shapes_and_mask():
    m = _tiny("multi_horizon").eval()
    x = torch.randn(2, 3, 8, 16)
    mask = torch.tensor([[True, True, False], [True, True, True]])
    lev = torch.tensor([[0.2, 0.2, 0.5], [1.0, 1.0, 0.75]])
    with torch.no_grad():
        mh, aux = m.forward_mh(x, mask, lev, loop_drop_p=0.0)
    assert mh.shape == (2, 3, 4)
    assert aux.shape == (2, 3, 2)
    assert float(mh[0, 2].abs().sum()) == 0.0  # inactive coin masked out


def test_looped_rl_zero_init_step0_parity():
    m = _tiny("rl_actor_critic")
    m.init_zero_rl_heads()
    m.eval()
    x = torch.randn(1, 2, 8, 16)
    mask = torch.ones(1, 2, dtype=torch.bool)
    lev = torch.tensor([[0.2, 0.2, 0.5]])
    state = torch.randn(1, 2, 4)
    base = torch.tensor([[0.3, -0.2]])
    with torch.no_grad():
        out = m.forward_rl(x, mask, lev, state, base)
    assert torch.allclose(out["mu"], base)
    assert torch.allclose(out["risk_mult"], torch.ones(1))


class _FakeBase:
    name = "fake"

    def signal_at(self, panel, t, u_idxs, can_hold_all):
        from trade.signals.base import SignalOutput

        idxs = np.asarray(u_idxs, dtype=np.int64)
        return SignalOutput(idxs, np.full(len(idxs), 0.8), np.full(len(idxs), 0.5))


class _FakePanel:
    ts_ms = np.array([1_700_000_000_000], dtype=np.int64)
    symbols = ["AAAUSDT", "BBBUSDT"]


def test_meta_gate_zeroes_below_threshold(tmp_path):
    path = tmp_path / "gate.npz"
    np.savez(path, prob=np.array([[0.9, 0.1]]), day_ts_ms=np.array([1_700_000_000_000]),
             symbols=np.array(["AAAUSDT", "BBBUSDT"]), thr=np.array([0.5]))
    gated = MetaGatedSignal(_FakeBase(), npz_path=path, name="t")
    out = gated.signal_at(_FakePanel(), 0, np.array([0, 1]), np.ones((1, 2), dtype=bool))
    assert list(out.signals) == [0.8, 0.0]
