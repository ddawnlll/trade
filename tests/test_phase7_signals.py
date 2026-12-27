"""Unit & causality tests for Phase 7 daily features, M5_lin8, M6 Daily MTF, and trade.model."""

from __future__ import annotations

import copy

import numpy as np
import pytest
import torch

import trade.model as model_facade
from trade.data.panel import load_unsealed_panel
from trade.signals.daily_mtf import (
    EXPECTED_M6A_PARAMS,
    EXPECTED_M6BC_PARAMS,
    ContiguousChunkSampler,
    DailyMomentumTransformer,
)
from trade.signals.factors import NUM_DAILY_FEATURES, build_daily_features_12
from trade.signals.meta_linear import LinearMetaFactorPolicy


def test_model_facade_exports() -> None:
    for sym in (
        "CausalTradingTransformer",
        "DailyMomentumTransformer",
        "DailyMTFSignal",
        "E6TSMOMSignal",
        "LinearMetaFactorPolicy",
        "M5LinearSignal",
        "N4BTCSpilloverSignal",
        "S1E6BTCBlendSignal",
        "T4ResidualSignal",
        "build_signal_model",
    ):
        assert hasattr(model_facade, sym), f"Missing export {sym!r} in trade.model"


def test_daily_mtf_param_counts_and_causality() -> None:
    torch.manual_seed(20260701)
    m6a = DailyMomentumTransformer(head_type="multi_horizon")
    m6b = DailyMomentumTransformer(head_type="scalar")
    assert sum(p.numel() for p in m6a.parameters()) == EXPECTED_M6A_PARAMS
    assert sum(p.numel() for p in m6b.parameters()) == EXPECTED_M6BC_PARAMS

    m6b.init_zero_residual_head()
    m6b.eval()
    x1 = torch.randn(4, 32, NUM_DAILY_FEATURES)
    assert float(m6b(x1).abs().max().item()) == 0.0

    # Future-perturbation invariance inside encoder hidden state at step 15
    m6a.eval()
    x2 = x1.clone()
    x2[:, 16:, :] = 777.0
    with torch.no_grad():
        h1 = m6a.input_proj(x1) + m6a.pos_enc[:, :32, :]
        h2 = m6a.input_proj(x2) + m6a.pos_enc[:, :32, :]
        o1 = m6a.encoder(h1, mask=m6a.causal_mask[:32, :32], is_causal=True)[:, 15, :]
        o2 = m6a.encoder(h2, mask=m6a.causal_mask[:32, :32], is_causal=True)[:, 15, :]
    assert float((o1 - o2).abs().max().item()) == 0.0


def test_m5_linear_param_count_and_init() -> None:
    m5 = LinearMetaFactorPolicy()
    assert sum(p.numel() for p in m5.parameters()) == 8
    w = m5.weight.detach().numpy()
    assert w[0] == 1.0 and np.all(w[1:] == 0.0)


def test_contiguous_chunk_sampler_rt_p6_03() -> None:
    day_ts = (1_700_000_000_000 + np.arange(300, dtype=np.int64) * 86_400_000)
    sampler = ContiguousChunkSampler(day_ts, chunk_len=16, recent_days=60)
    rng = np.random.default_rng(20260701)
    for _ in range(50):
        c_rec, c_pri = sampler.sample_pair(matured_end_d=250, min_start_d=0, rng=rng)
        for ch in (c_rec, c_pri):
            assert len(ch) == 16
            assert len(np.unique(ch)) == 16
            assert np.all(np.diff(day_ts[ch]) == 86_400_000)
            assert ch[-1] <= 250


def test_daily_features_12_ofi_centered_and_causal() -> None:
    panel = load_unsealed_panel()
    f1 = build_daily_features_12(panel, assert_ofi_centered=True)
    assert f1["x_raw_daily"].shape[2] == NUM_DAILY_FEATURES
    ofi_mean = f1["ofi_diagnostics"]["pretrain_mean"]
    assert -0.15 <= ofi_mean <= 0.15, f"s_ofi_z Pre-train mean out of bounds: {ofi_mean}"

    # Future perturbation strictly > cut_t produces 0.0 diff at cut_t
    cut_d = int(np.flatnonzero(f1["day_idxs"] >= panel.sel_start_idx + 24 * 60)[0])
    cut_t = int(f1["day_idxs"][cut_d])

    panel_p = copy.copy(panel)
    for attr in ("close", "quote_volume", "taker_buy_quote_volume", "premium_close", "funding_per_h", "r_1h", "r_72h", "r_168h", "r_336h", "r_720h", "sigma_720"):
        arr = getattr(panel, attr).copy()
        arr[cut_t + 1 :] = arr[cut_t + 1 :] * 3.0 + 0.01
        setattr(panel_p, attr, arr)

    f2 = build_daily_features_12(panel_p, scaler_params=f1["scaler"], assert_ofi_centered=False)
    a = f1["x_raw_daily"][cut_d]
    b = f2["x_raw_daily"][cut_d]
    assert np.array_equal(np.isfinite(a), np.isfinite(b))
    ok = np.isfinite(a)
    assert float(np.max(np.abs(a[ok] - b[ok]))) == 0.0


def test_phase7_default_signals_path_and_preset_rt_p7_10() -> None:
    from trade.config import DEFAULT_M5_WEIGHTS, DEFAULT_PHASE7_SIGNALS, get_strategy_preset
    from trade.engine.backtest import build_signal_model

    if not (DEFAULT_PHASE7_SIGNALS.exists() and DEFAULT_M5_WEIGHTS.exists()):
        pytest.skip(
            "Phase 7 signal/weight artifacts absent in this checkout (gitignored checkpoints); "
            "retrain via research/phase7/run_phase7_models.py (see research/phase15/DATA_VERSION.md)"
        )
    m6b = build_signal_model(get_strategy_preset("m6b_dmtf"))
    assert m6b.name == "m6b_dmtf"
