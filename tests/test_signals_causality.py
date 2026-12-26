"""Causality / future-perturbation invariance tests for E6, N4, S1, and PyTorch T4."""

from __future__ import annotations

import copy

import numpy as np
import pytest
import torch

from trade.config import DEFAULT_T4_CHECKPOINT, DEFAULT_T4_SCALER
from trade.data.panel import load_unsealed_panel
from trade.signals.e6_tsmom import E6TSMOMSignal
from trade.signals.n4_btcspill import N4BTCSpilloverSignal, S1E6BTCBlendSignal
from trade.signals.transformer import CausalTradingTransformer, T4ResidualSignal


def test_transformer_causal_mask_zero_future_leak() -> None:
    torch.manual_seed(20260601)
    model = CausalTradingTransformer(out_dim=1)
    model.eval()
    x1 = torch.randn(4, 64, 22)
    x2 = x1.clone()
    x2[:, 33:, :] = 999.0  # corrupt future after index 32
    with torch.no_grad():
        # Verify encoder hidden state at step 32 is strictly unchanged
        h1 = model.pos_enc(model.input_proj(x1))
        h2 = model.pos_enc(model.input_proj(x2))
        mask = torch.nn.Transformer.generate_square_subsequent_mask(64, dtype=h1.dtype)
        o1 = model.encoder(h1, mask=mask, is_causal=True)[:, 32, :]
        o2 = model.encoder(h2, mask=mask, is_causal=True)[:, 32, :]
    diff = float((o1 - o2).abs().max().item())
    assert diff == 0.0, f"Future perturbation leaked into step 32: max_diff={diff}"


def test_transformer_zero_init_residual_exact_zero() -> None:
    model = CausalTradingTransformer(out_dim=1)
    model.init_zero_residual_head()
    model.eval()
    with torch.no_grad():
        out = model(torch.randn(8, 64, 22))
    assert float(out.abs().max().item()) == 0.0


def test_signals_future_perturbation_invariance() -> None:
    panel = load_unsealed_panel()
    cut_t = int(panel.sel_start_idx + 24 * 30)  # 30 days into Selection, at 00:00Z
    while not panel.is_day_00[cut_t]:
        cut_t += 1

    panel_p = copy.copy(panel)
    for attr in ("close", "open_", "high", "low", "p_fill", "r_1h", "r_72h", "r_168h", "r_336h", "r_720h", "sigma_720", "sigma_ann"):
        arr = getattr(panel, attr).copy()
        arr[cut_t + 1 :] = arr[cut_t + 1 :] * 5.0 + 123.0
        setattr(panel_p, attr, arr)

    u_idxs = np.flatnonzero(panel.in_top30[cut_t])
    for model in (E6TSMOMSignal(), S1E6BTCBlendSignal(), N4BTCSpilloverSignal()):
        a = model.signal_at(panel, cut_t, u_idxs, panel.can_hold_next_top30)
        b = model.signal_at(panel_p, cut_t, u_idxs, panel_p.can_hold_next_top30)
        assert np.array_equal(a.idxs, b.idxs)
        assert np.allclose(a.signals, b.signals, atol=0.0, rtol=0.0)


@pytest.mark.skipif(not DEFAULT_T4_CHECKPOINT.exists() or not DEFAULT_T4_SCALER.exists(), reason="T4 checkpoint missing")
def test_t4_checkpoint_loads_and_matches_param_count() -> None:
    sig = T4ResidualSignal(DEFAULT_T4_CHECKPOINT, DEFAULT_T4_SCALER)
    total_params = sum(p.numel() for p in sig.model.parameters())
    assert total_params == 26_241
