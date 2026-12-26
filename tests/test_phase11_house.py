"""Unit, causality, epoch-isolation, stop-loss, and GPU RL tests for Phase 11 ("The House")."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from trade.config import AccountConfig, BacktestConfig, StrategyConfig, get_strategy_preset
from trade.data.panel import load_unsealed_panel
from trade.data.splits import PRETRAIN_LAST_H24_MS
from trade.device import resolve_device
from trade.engine.backtest import BacktestEngine
from trade.engine.house_rl_env import HouseCryptoPerpEnv, _enforce_net_cap_torch
from trade.risk.stops import (
    StopConfig,
    compute_asymmetric_barrier_labels,
    compute_atr_same_epoch,
    compute_cppi_mult,
    enforce_net_beta_cap,
)
from trade.signals.carry_ortho import CrossSectionalCarrySignal, OrthogonalTrendCarrySignal
from trade.signals.factors import _rolling_epoch_mean_std, _rolling_epoch_sum_count
from trade.signals.house_features import build_house_features_16
from trade.signals.house_rl_transformer import (
    HouseCrossAssetTransformer,
    HouseRuleSignal,
    count_parameters,
    encode_lev_cond,
    ev_pair_to_signal,
)
from trade.signals.base import SignalOutput


def test_factors_exact_zero_same_epoch_isolation_extreme_shock() -> None:
    t_len, n_sym = 300, 2
    epoch = np.zeros((t_len, n_sym), dtype=np.int32)
    epoch[150:, :] = 1
    arr = np.linspace(0.01, 0.05, t_len)[:, None] * np.ones((1, n_sym))
    mask = np.ones((t_len, n_sym), dtype=bool)

    m0, s0 = _rolling_epoch_mean_std(arr, mask, epoch, window=72, min_valid=24)
    sum0, cnt0 = _rolling_epoch_sum_count(arr, mask, epoch, window=72, min_valid=24)

    arr_shock = arr.copy()
    arr_shock[10:40, 0] = 999.0
    m1, s1 = _rolling_epoch_mean_std(arr_shock, mask, epoch, window=72, min_valid=24)
    sum1, cnt1 = _rolling_epoch_sum_count(arr_shock, mask, epoch, window=72, min_valid=24)

    assert float(np.nanmax(np.abs(m1[150:, :] - m0[150:, :]))) == 0.0
    assert float(np.nanmax(np.abs(s1[150:, :] - s0[150:, :]))) == 0.0
    assert float(np.nanmax(np.abs(sum1[150:, :] - sum0[150:, :]))) == 0.0
    assert np.array_equal(cnt1[150:, :], cnt0[150:, :])


def test_carry_cache_invalidation_and_finite_rm() -> None:
    panel = load_unsealed_panel()
    c = CrossSectionalCarrySignal(window_h=72)
    t = panel.sel_start_idx + 240
    u = np.flatnonzero(panel.in_top30[t] & panel.present[t] & np.isfinite(panel.p_fill[t]))
    out1 = c.signal_at(panel, t, u, panel.can_hold_next_top30)

    saved = panel.funding_per_h.copy()
    try:
        panel.funding_per_h[: t + 1] = -panel.funding_per_h[: t + 1]
        out2 = c.signal_at(panel, t, u, panel.can_hold_next_top30)
        assert float(np.max(np.abs(out2.signals - out1.signals))) > 1e-3
    finally:
        panel.funding_per_h[:] = saved

    class _NaNRM:
        def signal_at(self, pnl, ti, ui, ch):
            return SignalOutput(ui[:3], np.array([0.5, -0.5, 0.3]), np.array([0.5, 0.5, 0.5]), risk_mult=float("nan"))

    combo = OrthogonalTrendCarrySignal(_NaNRM(), c)
    co = combo.signal_at(panel, t, u, panel.can_hold_next_top30)
    assert math.isfinite(co.risk_mult) and co.risk_mult == 1.0


def test_cppi_and_net_beta_cap_invariants() -> None:
    assert compute_cppi_mult(100.0, 100.0, 0.22, 0.20) == 1.0
    assert abs(compute_cppi_mult(89.0, 100.0, 0.22, 0.20) - 0.50) < 1e-12
    assert compute_cppi_mult(70.0, 100.0, 0.22, 0.20) == 0.20
    assert compute_cppi_mult(100.0, 100.0) >= compute_cppi_mult(95.0, 100.0) >= compute_cppi_mult(80.0, 100.0)

    w = np.array([1.2, 1.0, 0.8, -0.4, -0.3])
    wp = enforce_net_beta_cap(w, net_cap=1.0, g_max=5.0)
    assert abs(float(np.sum(wp))) <= 1.0 + 1e-9
    assert float(np.sum(np.abs(wp))) <= 5.0 + 1e-9
    # Non-dominant (short) weights preserved exactly
    assert np.allclose(wp[3:], w[3:])

    wt = torch.tensor([w, -w], dtype=torch.float32)
    wpt = _enforce_net_cap_torch(wt, torch.tensor([[1.0], [1.0]]), torch.tensor([[5.0], [5.0]]))
    assert float(torch.max(torch.abs(wpt.sum(dim=1))).item()) <= 1.0 + 1e-6


def test_asymmetric_barrier_sl_wins_tie_and_gap_fill() -> None:
    t_len = 60
    px = np.full((t_len, 1), 100.0)
    op = px.copy()
    hi = np.full((t_len, 1), 102.0)
    lo = np.full((t_len, 1), 98.0)
    # Bar 26: simultaneous SL (low=90) and TP (high=130) AND adverse open gap=91
    op[26, 0] = 91.0
    hi[26, 0] = 130.0
    lo[26, 0] = 90.0
    fake_panel = SimpleNamespace(
        close=px, open_=op, high=hi, low=lo, p_fill=px, mark_close=px,
        present=np.ones((t_len, 1), dtype=bool),
        is_frozen=np.zeros((t_len, 1), dtype=bool),
        contract_epoch=np.zeros((t_len, 1), dtype=np.int32),
        funding_settles=np.zeros((t_len, 1), dtype=bool),
        funding_event_rate=np.zeros((t_len, 1)),
        next_bar_contiguous_same_epoch=np.ones((t_len, 1), dtype=bool),
        tier_half_spread_bps=np.full((t_len, 1), 2.0),
        tier_base_slip_bps=np.full((t_len, 1), 2.0),
        sigma_720=np.full((t_len, 1), 0.01),
        ts_ms=np.arange(t_len, dtype=np.int64) * 3_600_000,
    )
    sc = StopConfig(atr_window=24, atr_min_valid=18, sl_atr_mult=1.0, tp_r_mult=1.5, breakeven_r=10.0)
    lbl = compute_asymmetric_barrier_labels(fake_panel, sc, day_indices=np.array([25]), max_hold_h=10, cost_mult=1.0)
    assert bool(lbl["valid_long"][0, 0])
    assert bool(lbl["stopped_long_24h"][0, 0])
    # Gap-through SL fill at open=91 (not 96 stop, not 106 TP) -> gross = -0.09 before stressed costs!
    assert float(lbl["ret_24h_long_stopped"][0, 0]) < -0.09


def test_house_features_causality_and_pretrain_purge_bound() -> None:
    panel = load_unsealed_panel()
    atr = compute_atr_same_epoch(panel, 24, 18)
    f0 = build_house_features_16(panel, atr_arr=atr)
    day_idxs = f0["day_idxs"]
    t_mid_d = int(np.searchsorted(day_idxs, panel.sel_start_idx + 2400))
    t_cut = int(day_idxs[t_mid_d])

    # Perturb strictly future prices & funding > t_cut
    saved_c = panel.close.copy()
    saved_f = panel.funding_per_h.copy()
    try:
        panel.close[t_cut + 1 :] *= 1.5
        panel.funding_per_h[t_cut + 1 :] += 0.01
        f1 = build_house_features_16(panel, scaler_params=f0["scaler"])
        assert float(np.nanmax(np.abs(f1["x_raw_daily"][: t_mid_d + 1] - f0["x_raw_daily"][: t_mid_d + 1]))) == 0.0
    finally:
        panel.close[:] = saved_c
        panel.funding_per_h[:] = saved_f

    # Pre-train Val days end 2022-10-02 -> max(label_end_ts_ms) <= PRETRAIN_LAST_H24_MS
    val_mask = (f0["day_ts_ms"] >= 1651968000000) & (f0["day_ts_ms"] <= 1664668800000)
    val_days = day_idxs[val_mask]
    sc = StopConfig(net_cap=1.0)
    lbl_v = compute_asymmetric_barrier_labels(panel, sc, day_indices=val_days, max_hold_h=168, max_bar_idx=panel.pretrain_end_idx, atr_arr=atr)
    max_end = int(np.max(lbl_v["label_end_ts_ms"]))
    assert max_end <= PRETRAIN_LAST_H24_MS


def test_house_transformer_params_equivariance_lev_cond_and_ppo_gpu() -> None:
    dev = resolve_device("auto")
    sft = HouseCrossAssetTransformer(head_type="sft_asym").to(dev).eval()
    rl = HouseCrossAssetTransformer(head_type="rl_actor_critic").to(dev).eval()
    rl.load_sft_from(sft)
    rl.init_zero_rl_heads()
    assert 980_000 <= count_parameters(sft) <= 1_010_000
    assert 1_000_000 <= count_parameters(rl) <= 1_030_000

    torch.manual_seed(42)
    x = torch.randn((2, 6, 64, 16), device=dev)
    am = torch.tensor([[True, True, True, True, False, False], [True, True, True, True, True, True]], device=dev)
    lc1 = torch.tensor([encode_lev_cond(1.0, 0.12, 1.0), encode_lev_cond(1.0, 0.12, 1.0)], device=dev)
    lc5 = torch.tensor([encode_lev_cond(5.0, 0.60, 1.5), encode_lev_cond(5.0, 0.60, 1.5)], device=dev)

    with torch.no_grad():
        e1, _ = sft.forward_sft(x, am, lc1)
        e5, _ = sft.forward_sft(x, am, lc5)
        assert float((e5 - e1).abs().max().item()) > 1e-4

        # Permutation equivariance on active coins
        perm = torch.tensor([2, 0, 3, 1, 4, 5], device=dev)
        xp = x[:, perm]
        amp = am[:, perm]
        ep, _ = sft.forward_sft(xp, amp, lc1)
        assert float((ep - e1[:, perm]).abs().max().item()) < 1e-4

        # GPU HouseCryptoPerpEnv causal obs_mask & sym_ids
        env = HouseCryptoPerpEnv(
            sigma_ann=torch.full((4, 6), 0.5, device=dev),
            ret_long_24h=torch.full((4, 6), 0.01, device=dev),
            ret_short_24h=torch.full((4, 6), -0.01, device=dev),
            stopped_long_24h=torch.zeros((4, 6), dtype=torch.bool, device=dev),
            stopped_short_24h=torch.zeros((4, 6), dtype=torch.bool, device=dev),
            cost_1w=torch.full((4, 6), 0.001, device=dev),
            obs_mask=am[:1].expand(4, -1).clone(),
            label_mask=torch.zeros((4, 6), dtype=torch.bool, device=dev),
            sym_ids=torch.tensor([[0, 1, 2, 3, -1, -1]] * 4, device=dev),
            n_global_syms=6,
        )
        st0 = env.reset(batch_size=2, ann_sigma_targets=torch.tensor([0.12, 0.60], device=dev), g_max_vec=torch.tensor([1.0, 5.0], device=dev), net_cap_vec=torch.tensor([1.0, 1.5], device=dev))
        out0 = rl.forward_rl(x, am, torch.cat([lc1[:1], lc5[:1]], dim=0), st0)
        assert torch.all(torch.isfinite(out0["mu"]))
        assert torch.all((out0["risk_mult"] >= 0.25) & (out0["risk_mult"] <= 1.35))
        step_r = env.step(0, out0["mu"], out0["risk_mult"])
        assert torch.all(torch.isfinite(step_r["reward"]))


def test_h1_house_rule_backtest_conservation_and_net_cap() -> None:
    panel = load_unsealed_panel()
    cfg = BacktestConfig(
        get_strategy_preset("h1_house_rule_2x"),
        AccountConfig(10_000.0, "top30_pit"),
        "selection",
        skip_mc=True,
    )
    res = BacktestEngine(panel=panel).run(cfg, record_fills=True)
    m = res.metrics
    assert abs(float(m["conservation_err_usdt"])) < 1e-6
    assert m["stop_exits"] > 0
    assert 0.20 <= m["avg_cppi_mult"] <= 1.0
    assert m["max_abs_net_hourly"] <= 1.35  # net_cap=1.0 at rebalance (small drift allowed between daily rebal)
    assert res.fill_events is not None and len(res.fill_events) > 0


def test_rt_p11_03_paper_rejects_house_and_rt_p11_05_no_double_entry_fee() -> None:
    from trade.engine.paper import PaperTradingEngine

    for pname in ("h1_house_rule", "h2_house_lgbm", "h3_house_sft", "h4_house_ppo"):
        with pytest.raises(NotImplementedError):
            PaperTradingEngine(get_strategy_preset(pname), AccountConfig(100.0, "alt5_pit_nosurv"))

    # Stopped new long entry: r_long = -0.034 already includes entry c1w=0.002 + stressed exit.
    # Net return for weight=1.0 must equal -0.034 (NOT -0.036 double-charged!).
    env = HouseCryptoPerpEnv(
        sigma_ann=torch.full((2, 1), 0.5),
        ret_long_24h=torch.full((2, 1), -0.034),
        ret_short_24h=torch.full((2, 1), 0.0),
        stopped_long_24h=torch.ones((2, 1), dtype=torch.bool),
        stopped_short_24h=torch.zeros((2, 1), dtype=torch.bool),
        cost_1w=torch.full((2, 1), 0.002),
        obs_mask=torch.ones((2, 1), dtype=torch.bool),
        label_mask=torch.ones((2, 1), dtype=torch.bool),
        n_global_syms=1,
    )
    env.reset(batch_size=1, ann_sigma_targets=torch.tensor([1.0]), g_max_vec=torch.tensor([1.0]), net_cap_vec=torch.tensor([1.0]))
    out = env.step(0, torch.tensor([[1.0]]), torch.tensor([1.0]))
    assert abs(float(out["r_net"][0].item()) - (-0.034)) < 1e-6


def test_rt_p11_01_risk_mult_head_receives_nonzero_gradient() -> None:
    dev = resolve_device("auto")
    rl = HouseCrossAssetTransformer(head_type="rl_actor_critic").to(dev)
    rl.init_zero_rl_heads()
    rl.eval()
    x = torch.randn((1, 4, 64, 16), device=dev)
    am = torch.ones((1, 4), dtype=torch.bool, device=dev)
    lc = torch.tensor([encode_lev_cond(2.0, 0.24, 1.0)], device=dev)
    st = torch.zeros((1, 4, 4), device=dev)
    out = rl.forward_rl(x, am, lc, st)
    rm_std = 0.10
    rm_act = torch.clamp(out["risk_mult"].detach() + 0.05, 0.25, 1.35)
    lp_rm = -0.5 * (((rm_act - out["risk_mult"]) / rm_std) ** 2 + 2.0 * math.log(rm_std) + math.log(2.0 * math.pi))
    (-lp_rm.mean()).backward()
    grad = rl.risk_mult_head[-1].bias.grad
    assert grad is not None and float(grad.abs().item()) > 1e-4
