"""Unit & invariant tests for the enlarged ~251k-param CrossAssetTradingTransformer."""

from __future__ import annotations

import numpy as np
import torch

from trade.device import benchmark_transformer_step, resolve_device
from trade.signals.cross_asset_mtf import (
    EXPECTED_M9A_PARAMS,
    EXPECTED_M9B_PARAMS,
    XASSET_IN_DIM,
    XASSET_SEQ_LEN,
    CrossAssetTradingTransformer,
    count_parameters,
)


def test_cross_asset_exact_param_counts() -> None:
    m9a = CrossAssetTradingTransformer(head_type="multi_horizon")
    m9b = CrossAssetTradingTransformer(head_type="scalar")
    assert count_parameters(m9a) == EXPECTED_M9A_PARAMS
    assert count_parameters(m9b) == EXPECTED_M9B_PARAMS


def test_cross_asset_temporal_causality() -> None:
    torch.manual_seed(20260801)
    model = CrossAssetTradingTransformer(head_type="multi_horizon")
    model.eval()
    x1 = torch.randn(2, 8, XASSET_SEQ_LEN, XASSET_IN_DIM)
    mask = torch.ones(2, 8, dtype=torch.bool)
    mask[0, 6:] = False

    # Perturb only early timesteps? No: verify modifying future day t+1 in a batch never changes day t!
    x2 = x1.clone()
    x2[1] = x2[1] + 50.0  # completely different day 1 cross-section
    with torch.no_grad():
        y1 = model(x1, mask)
        y2 = model(x2, mask)
    diff_day0 = float((y1[0] - y2[0]).abs().max().item())
    assert diff_day0 == 0.0, f"Cross-day leakage detected: {diff_day0}"


def test_cross_asset_coin_permutation_equivariance() -> None:
    torch.manual_seed(20260802)
    model = CrossAssetTradingTransformer(head_type="multi_horizon")
    model.eval()
    x = torch.randn(2, 10, XASSET_SEQ_LEN, XASSET_IN_DIM)
    mask = torch.tensor(
        [
            [True, True, True, True, True, True, False, False, False, False],
            [True, True, True, True, True, True, True, True, False, False],
        ],
        dtype=torch.bool,
    )
    perm = torch.tensor([3, 8, 0, 5, 9, 2, 1, 7, 4, 6], dtype=torch.long)
    with torch.no_grad():
        y_orig = model(x, mask)
        y_perm = model(x[:, perm], mask[:, perm])
    err = float((y_orig[:, perm] - y_perm).abs().max().item())
    assert err < 1e-5, f"Coin permutation equivariance broken: max diff={err}"


def test_cross_asset_padding_invariance_and_all_masked_safety() -> None:
    torch.manual_seed(20260803)
    model = CrossAssetTradingTransformer(head_type="multi_horizon")
    model.eval()
    x_clean = torch.randn(2, 8, XASSET_SEQ_LEN, XASSET_IN_DIM)
    mask = torch.tensor(
        [
            [True, True, True, True, False, False, False, False],
            [False, False, False, False, False, False, False, False],  # all-masked day!
        ],
        dtype=torch.bool,
    )
    x_dirty = x_clean.clone()
    x_dirty[0, 4:] = 1e4  # extreme garbage in padded slots
    x_dirty[1, :] = -1e4
    with torch.no_grad():
        y_clean = model(x_clean, mask)
        y_dirty = model(x_dirty, mask)

    assert torch.isfinite(y_dirty).all(), "NaN/inf detected with all-masked row!"
    assert float(y_dirty[1].abs().max().item()) == 0.0
    assert float(y_dirty[0, 4:].abs().max().item()) == 0.0
    active_diff = float((y_clean[0, :4] - y_dirty[0, :4]).abs().max().item())
    assert active_diff < 1e-5, f"Padding leaked into active coins: max diff={active_diff}"

    # Verify gradient flow on all-masked row is finite
    model.train()
    y_g = model(x_dirty, mask)
    loss = (y_g**2).sum()
    loss.backward()
    for name, p in model.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite gradient in {name}"


def test_cross_asset_zero_init_residual_identity() -> None:
    model = CrossAssetTradingTransformer(head_type="scalar")
    model.init_zero_residual_head()
    model.eval()
    x = torch.randn(3, 6, XASSET_SEQ_LEN, XASSET_IN_DIM)
    mask = torch.ones(3, 6, dtype=torch.bool)
    with torch.no_grad():
        out = model(x, mask)
    assert float(out.abs().max().item()) == 0.0


def test_device_cpu_benchmark_helper() -> None:
    dev = resolve_device("cpu")
    assert dev.type == "cpu"
    res = benchmark_transformer_step(dev, batch_size=2, n_coins=4, seq_len=16, n_warmup=1, n_iters=1)
    assert res["ms_per_step"] > 0.0
    assert np.isfinite(res["ms_per_step"])
