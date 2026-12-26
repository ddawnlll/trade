"""Unit & GPU invariant tests for Phase 9 ~1.01M-param LargeCrossAssetTradingTransformer & RL env."""

from __future__ import annotations

import numpy as np
import torch

from trade.device import resolve_device
from trade.engine.rl_env import CryptoPerpTradingEnv
from trade.signals.base import SignalOutput
from trade.signals.cross_asset_mtf import XASSET_IN_DIM, XASSET_SEQ_LEN, count_parameters
from trade.signals.large_rl_transformer import (
    EXPECTED_M10_RL_PARAMS,
    EXPECTED_M10_SFT_MH_PARAMS,
    LargeCrossAssetTradingTransformer,
    train_m10b_ppo,
    train_m10c_grpo,
)


def test_large_rl_exact_param_counts() -> None:
    mh = LargeCrossAssetTradingTransformer(head_type="multi_horizon")
    rl = LargeCrossAssetTradingTransformer(head_type="rl_actor_critic")
    assert count_parameters(mh) == EXPECTED_M10_SFT_MH_PARAMS
    assert count_parameters(rl) == EXPECTED_M10_RL_PARAMS


def test_large_rl_causality_equivariance_padding_and_step0() -> None:
    dev = resolve_device("auto")
    torch.manual_seed(20260901)
    model = LargeCrossAssetTradingTransformer(head_type="rl_actor_critic").to(dev)
    model.init_zero_rl_heads()
    model.eval()

    x = torch.randn(2, 10, XASSET_SEQ_LEN, XASSET_IN_DIM, device=dev)
    mask = torch.tensor(
        [
            [True, True, True, True, True, True, False, False, False, False],
            [False] * 10,
        ],
        dtype=torch.bool,
        device=dev,
    )
    # 1. Step-0 zero-init identity
    with torch.no_grad():
        mu0, rm0, _ = model(x, mask, state_feats=torch.randn(2, 10, 3, device=dev))
    assert float(mu0.abs().max().item()) == 0.0
    assert float((rm0 - 1.0).abs().max().item()) == 0.0

    # Randomize heads slightly to test nontrivial propagation
    with torch.no_grad():
        model.actor_head.weight.normal_(0.0, 0.05)
        model.risk_mult_head[-1].weight.normal_(0.0, 0.05)

    # 2. Cross-day causality
    x_fut = x.clone()
    x_fut[1] = 123.0
    with torch.no_grad():
        y1, rm1, v1 = model(x, mask)
        y2, rm2, v2 = model(x_fut, mask)
    assert float((y1[0] - y2[0]).abs().max().item()) == 0.0
    assert float((rm1[0] - rm2[0]).abs().max().item()) == 0.0
    assert float((v1[0] - v2[0]).abs().max().item()) == 0.0

    # 3. Intra-sequence temporal_encoder causal mask
    k_cut = XASSET_SEQ_LEN // 2
    xt1 = x[0, :4].clone()
    xt2 = xt1.clone()
    xt2[:, k_cut + 1 :, :] = 999.0
    cm = model.causal_mask[:XASSET_SEQ_LEN, :XASSET_SEQ_LEN].to(dtype=xt1.dtype, device=dev)
    with torch.no_grad():
        h1 = model.temporal_norm(model.temporal_encoder(model.input_proj(xt1) + model.pos_enc[:, :XASSET_SEQ_LEN, :], mask=cm, is_causal=True))
        h2 = model.temporal_norm(model.temporal_encoder(model.input_proj(xt2) + model.pos_enc[:, :XASSET_SEQ_LEN, :], mask=cm, is_causal=True))
    assert float((h1[:, : k_cut + 1, :] - h2[:, : k_cut + 1, :]).abs().max().item()) == 0.0

    # 4. Coin permutation equivariance
    mask_p = torch.ones(2, 10, dtype=torch.bool, device=dev)
    mask_p[0, 6:] = False
    mask_p[1, 8:] = False
    perm = torch.tensor([3, 8, 0, 5, 9, 2, 1, 7, 4, 6], dtype=torch.long, device=dev)
    st = torch.randn(2, 10, 3, device=dev)
    with torch.no_grad():
        yo, rmo, vo = model(x, mask_p, state_feats=st)
        yp, rmp, vp = model(x[:, perm], mask_p[:, perm], state_feats=st[:, perm])
    assert float((yo[:, perm] - yp).abs().max().item()) < 1e-5
    assert float((rmo - rmp).abs().max().item()) < 1e-5
    assert float((vo - vp).abs().max().item()) < 1e-5

    # 5. active_mask padding invariance + all-masked finite zero safety
    x_pad = x.clone()
    x_pad[0, 6:] = 1e4
    x_pad[1, :] = -1e4
    with torch.no_grad():
        yc, _, _ = model(x, mask)
        yd, _, _ = model(x_pad, mask)
    assert torch.isfinite(yd).all()
    assert float((yc[0, :6] - yd[0, :6]).abs().max().item()) < 1e-5
    assert float(yd[1].abs().max().item()) == 0.0


def test_signal_output_backward_compat_risk_mult() -> None:
    s_def = SignalOutput(np.array([0]), np.array([0.5]), np.array([0.4]))
    assert s_def.risk_mult == 1.0
    s_rm = SignalOutput(np.array([0]), np.array([0.5]), np.array([0.4]), risk_mult=1.25)
    assert s_rm.risk_mult == 1.25


def test_rl_env_fees_funding_and_liquidation_ruin() -> None:
    t_len, n = 3, 2
    sa = torch.full((t_len, n), 0.50)
    r24 = torch.zeros((t_len, n))
    f24 = torch.full((t_len, n), 0.001)  # 10 bps funding drag for longs
    c1w = torch.full((t_len, n), 0.001)  # 10 bps one-way cost
    vm = torch.ones((t_len, n), dtype=torch.bool)
    env = CryptoPerpTradingEnv(sa, r24, f24, c1w, vm, daily_sigma_target=0.50, g_max=1.0, kappa_b=0.0)
    env.reset(batch_size=1)
    # Day 0: go fully long 1.0x total -> cost=0.001, fund=0.001 -> net_r = -0.002
    out0 = env.step(0, torch.ones((1, n)), torch.ones(1))
    assert abs(float(out0["net_r"][0].item()) - (-0.002)) < 1e-5
    assert not bool(out0["ruined"][0].item())

    # High-leverage crash -> cross-margin liquidation ruin & -10 penalty
    env_liq = CryptoPerpTradingEnv(sa, torch.full((t_len, n), -0.40), torch.zeros((t_len, n)), torch.zeros((t_len, n)), vm, daily_sigma_target=5.0, g_max=5.0, kappa_b=0.0)
    env_liq.reset(batch_size=1)
    out_liq = env_liq.step(0, torch.ones((1, n)), torch.ones(1))
    assert bool(out_liq["newly_ruined"][0].item()) is True
    assert float(env_liq.equity[0].item()) == 0.0
    assert float(out_liq["reward"][0].item()) < -10.0


def test_ppo_and_grpo_one_step_gpu_finite_grad_and_kl() -> None:
    dev = resolve_device("auto")
    rng = np.random.default_rng(7)
    d_len, n_sym = 32, 6
    x = rng.normal(size=(d_len, n_sym, 12)).astype(np.float32)
    sb = np.clip(rng.normal(scale=0.3, size=(d_len, n_sym)), -1.0, 1.0)
    sa = np.full((d_len, n_sym), 0.60)
    top30 = np.ones((d_len, n_sym), dtype=bool)
    miss = np.zeros((d_len, n_sym), dtype=np.int16)
    labels = {
        "ret_24h": rng.normal(scale=0.02, size=(d_len, n_sym)),
        "fund_24h": np.zeros((d_len, n_sym)),
        "cost_1w": np.full((d_len, n_sym), 0.00125),
    }
    tr_d = np.arange(0, 20, dtype=np.int64)
    va_d = np.arange(22, 32, dtype=np.int64)

    ref = LargeCrossAssetTradingTransformer(head_type="rl_actor_critic").to(dev)
    ref.init_zero_rl_heads()

    m_ppo, i_ppo = train_m10b_ppo(ref, x, sb, sa, top30, miss, labels, tr_d, va_d, dev, n_iters=1, ep_len=16, ppo_epochs=1, max_slots=6)
    assert np.isfinite(i_ppo["history"][0]["kl"])
    assert i_ppo["history"][0]["kl"] >= 0.0
    assert all(torch.isfinite(p).all() for p in m_ppo.parameters())

    m_grpo, i_grpo = train_m10c_grpo(ref, x, sb, sa, top30, miss, labels, tr_d, va_d, dev, n_iters=1, ep_len=16, group_size=4, max_slots=6)
    assert np.isfinite(i_grpo["history"][0]["kl"])
    assert i_grpo["history"][0]["kl"] >= 0.0
    assert all(torch.isfinite(p).all() for p in m_grpo.parameters())
    # RT-P9-04: step-0 KL at identical weights (with model.eval() during ratio) must be ~0.0 (< 1e-6)
    assert i_ppo["history"][0]["kl"] < 1e-5, f"Step-0 PPO phantom KL: {i_ppo['history'][0]['kl']}"
    assert i_grpo["history"][0]["kl"] < 1e-5, f"Step-0 GRPO phantom KL: {i_grpo['history'][0]['kl']}"


def test_rt_p9_01_causal_obs_mask_separated_from_label_mask() -> None:
    sa = torch.full((2, 2), 0.50)
    r24 = torch.tensor([[0.0, 0.0], [0.0, 0.0]])
    f24 = torch.zeros((2, 2))
    c1w = torch.full((2, 2), 0.001)
    obs_m = torch.tensor([[True, True], [True, True]])
    # Coin 1 has NaN future label at t=0 -> MUST still stay in obs_mask / state / sizing at t=0!
    lbl_m = torch.tensor([[True, False], [True, True]])
    env = CryptoPerpTradingEnv(sa, r24, f24, c1w, obs_m, label_mask=lbl_m, daily_sigma_target=0.50, g_max=1.0, kappa_b=0.0)
    env.reset(batch_size=1)
    out = env.step(0, torch.ones((1, 2)), torch.ones(1))
    # Coin 1 still gets nonzero weight in state_feats at t=1 (not prematurely dropped by future NaN!)
    assert float(out["next_state"][0, 1, 0].item()) > 0.1


def test_rt_p9_02_symbol_id_turnover_tracking_no_slot_phantom() -> None:
    # Day 0: slot 0 = sym 10, slot 1 = sym 20 (long sym 10 only: +1.0, sym 20: 0.0)
    # Day 1: coins SHIFT slots! slot 0 = sym 20, slot 1 = sym 10 (still long sym 10 only: +1.0, sym 20: 0.0)
    # True turnover on day 1 MUST be EXACTLY 0.0 (zero phantom slot-shift turnover!)
    sa = torch.full((2, 2), 0.50)
    r24 = torch.zeros((2, 2))
    f24 = torch.zeros((2, 2))
    c1w = torch.full((2, 2), 0.002)
    obs_m = torch.ones((2, 2), dtype=torch.bool)
    sym_ids = torch.tensor([[10, 20], [20, 10]], dtype=torch.long)
    env = CryptoPerpTradingEnv(
        sa, r24, f24, c1w, obs_m,
        sym_ids=sym_ids, n_global_syms=25,
        daily_sigma_target=0.50, g_max=1.0, kappa_b=0.0,
    )
    env.reset(batch_size=1)
    env.step(0, torch.tensor([[1.0, 0.0]]), torch.ones(1))
    out1 = env.step(1, torch.tensor([[0.0, 1.0]]), torch.ones(1))
    assert float(out1["cost_frac"][0].item()) == 0.0, f"Phantom slot-shift turnover charged: {out1['cost_frac'].item()}"

