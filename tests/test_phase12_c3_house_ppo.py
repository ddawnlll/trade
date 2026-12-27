"""Unit, gradient, step-0 parity, deadband CPPI & backtest conservation tests for Phase 12."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from trade.config import AccountConfig, BacktestConfig, get_strategy_preset
from trade.data.panel import load_unsealed_panel
from trade.device import resolve_device
from trade.engine.backtest import BacktestEngine
from trade.engine.paper import PaperTradingEngine
from trade.risk.stops import compute_cppi_mult
from trade.signals.c3_house_ppo import (
    DAY_MS,
    WALK_EMBARGO_MS,
    C3HousePPOEnv,
    C3HousePPOTransformer,
    _gauss_lp,
    build_walkforward_schedule,
    count_parameters,
    select_walkforward_pool,
    walkforward_update_days,
)
from trade.signals.house_rl_transformer import encode_lev_cond


def test_deadband_cppi_monotonicity() -> None:
    assert compute_cppi_mult(100.0, 100.0, 0.35, 0.35, dd_start=0.08) == 1.0
    assert compute_cppi_mult(92.0, 100.0, 0.35, 0.35, dd_start=0.08) == 1.0
    mid = compute_cppi_mult(78.5, 100.0, 0.35, 0.35, dd_start=0.08)
    assert abs(mid - 0.50) < 1e-12
    assert compute_cppi_mult(60.0, 100.0, 0.35, 0.35, dd_start=0.08) == 0.35


def test_paper_rejects_phase12_presets() -> None:
    # Phase 16 adds live paper support for static k1_c3_house_static; RL presets remain rejected.
    for pname in ("k2_c3_intervals_ppo", "k3_c3_full_ppo", "k4_c3_full_ppo_nocppi"):
        with pytest.raises(NotImplementedError):
            PaperTradingEngine(get_strategy_preset(pname), AccountConfig(100.0, "alt5_pit_nosurv"))


def test_c3_house_ppo_step0_parity_and_all_head_gradients() -> None:
    dev = resolve_device("auto")
    model = C3HousePPOTransformer(intervals_only=False).to(dev)
    model.eval()
    assert 1_000_000 <= count_parameters(model) <= 1_050_000

    torch.manual_seed(7)
    x = torch.randn((2, 6, 64, 16), device=dev)
    am = torch.tensor([[True, True, True, True, False, False], [True, True, True, True, True, True]], device=dev)
    lc = torch.tensor([encode_lev_cond(2.0, 0.24, 1.5), encode_lev_cond(7.0, 0.84, 2.2)], device=dev)
    st = torch.zeros((2, 6, 4), device=dev)
    c3 = torch.tensor([[0.5, -0.4, 0.2, 0.0, 0.9, -0.9], [-0.6, 0.3, 0.8, -0.1, 0.4, -0.2]], device=dev)

    out = model.forward_rl(x, am, lc, st, c3)
    # Exact step-0 parity with C3 and (rm=1.0, bm=1.0, sl=10.0)
    assert float((out["mu"] - c3 * am.float()).abs().max().item()) < 1e-6
    assert float((out["risk_mult"] - 1.0).abs().max().item()) < 1e-6
    assert float((out["band_mult"] - 1.0).abs().max().item()) < 1e-6
    assert float((out["sl_atr_mult"] - 10.0).abs().max().item()) < 1e-6

    # All 4 stochastic heads MUST receive nonzero PPO policy gradients
    mf = am.float()
    a_c = torch.clamp(out["mu"].detach() + 0.05, -1.0, 1.0) * mf
    a_rm = torch.clamp(out["risk_mult"].detach() + 0.05, 0.40, 1.45)
    a_bm = torch.clamp(out["band_mult"].detach() + 0.08, 0.50, 2.00)
    a_sl = torch.clamp(out["sl_atr_mult"].detach() + 0.40, 6.0, 14.0)
    lp = (
        (_gauss_lp(a_c, out["mu"], 0.15) * mf).sum(dim=1)
        + _gauss_lp(a_rm, out["risk_mult"], 0.10)
        + _gauss_lp(a_bm, out["band_mult"], 0.12)
        + _gauss_lp(a_sl, out["sl_atr_mult"], 0.60)
    )
    (-lp.mean()).backward()
    for name, g in (
        ("actor_head", model.actor_head.bias.grad),
        ("risk_mult_head", model.risk_mult_head[-1].bias.grad),
        ("band_mult_head", model.band_mult_head[-1].bias.grad),
        ("sl_mult_head", model.sl_mult_head[-1].bias.grad),
    ):
        assert g is not None and float(g.abs().item()) > 1e-4, f"Zero grad on {name}!"

    # Permutation equivariance on active coins
    model.zero_grad(set_to_none=True)
    with torch.no_grad():
        o1 = model.forward_rl(x, am, lc, st, c3)
        perm = torch.tensor([2, 0, 3, 1, 4, 5], device=dev)
        o2 = model.forward_rl(x[:, perm], am[:, perm], lc, st[:, perm], c3[:, perm])
        assert float((o2["mu"] - o1["mu"][:, perm]).abs().max().item()) < 1e-5
        assert float((o2["risk_mult"] - o1["risk_mult"]).abs().max().item()) < 1e-5


def test_c3_house_env_3grid_interp_and_single_entry_fee() -> None:
    env = C3HousePPOEnv(
        sigma_ann=torch.full((2, 1), 0.5),
        ret_long_grid={6.0: torch.full((2, 1), -0.04), 10.0: torch.full((2, 1), -0.06), 14.0: torch.full((2, 1), -0.08)},
        ret_short_grid={6.0: torch.zeros((2, 1)), 10.0: torch.zeros((2, 1)), 14.0: torch.zeros((2, 1))},
        stp_long_grid={6.0: torch.ones((2, 1), dtype=torch.bool), 10.0: torch.ones((2, 1), dtype=torch.bool), 14.0: torch.zeros((2, 1), dtype=torch.bool)},
        stp_short_grid={6.0: torch.zeros((2, 1), dtype=torch.bool), 10.0: torch.zeros((2, 1), dtype=torch.bool), 14.0: torch.zeros((2, 1), dtype=torch.bool)},
        cost_1w=torch.full((2, 1), 0.002),
        obs_mask=torch.ones((2, 1), dtype=torch.bool),
        label_mask=torch.ones((2, 1), dtype=torch.bool),
        n_global_syms=1,
    )
    env.reset(batch_size=1, ann_sigma_targets=torch.tensor([1.0]), g_max_vec=torch.tensor([1.0]), net_cap_vec=torch.tensor([1.0]))
    # At sl=8.0 (midpoint between 6 and 10), stopped long return == -0.05 (NOT double-charged -0.052!)
    r = env.step(0, torch.tensor([[1.0]]), torch.tensor([1.0]), torch.tensor([1.0]), torch.tensor([8.0]))
    assert abs(float(r["r_net"][0].item()) - (-0.05)) < 1e-6


def test_k1_c3_house_static_5x_conservation() -> None:
    panel = load_unsealed_panel()
    cfg = BacktestConfig(get_strategy_preset("k1_c3_house_static_5x"), AccountConfig(10_000.0, "top30_pit"), "pretrain", skip_mc=True)
    res = BacktestEngine(panel=panel).run(cfg)
    m = res.metrics
    assert abs(float(m["conservation_err_usdt"])) < 1e-6
    assert m["liquidations"] == 0
    assert m["stop_exits"] > 0
    assert m["avg_sl_atr_mult"] == 10.0
    assert m["avg_band_mult"] == 1.0
    assert m["max_abs_net_hourly"] <= 2.5


def test_walkforward_schedule_and_matured_pool_causality() -> None:
    t0 = 1_665_532_800_000  # 2022-10-12T00:00:00Z
    n_days = 140
    day_ts = t0 + np.arange(n_days, dtype=np.int64) * DAY_MS
    sel_days = np.arange(20, n_days, dtype=np.int64)
    updates = walkforward_update_days(day_ts, sel_days, every_days=30)
    assert updates.tolist() == [50, 80, 110]
    # Labels end at day+24h+5m; embargo 24h -> only label_end+24h <= update_ts is eligible.
    label_end = day_ts + DAY_MS + 5 * 60_000
    upd = int(updates[2])  # day 110
    train, holdout, info = select_walkforward_pool(
        day_ts, label_end, np.arange(n_days, dtype=np.int64), upd,
        window_days=90, holdout_days=14, embargo_ms=WALK_EMBARGO_MS,
    )
    assert set(train.tolist()).isdisjoint(set(holdout.tolist()))
    assert holdout.tolist() == list(range(upd - 16, upd - 2))  # latest matured rows (2-day maturity + 24h embargo)
    assert int(np.max(label_end[train] + WALK_EMBARGO_MS)) <= int(day_ts[upd])
    assert int(np.max(label_end[holdout] + WALK_EMBARGO_MS)) <= int(day_ts[upd])
    assert int(np.min(train)) >= upd - 90
    assert info["matured_count"] == 88
    # Perturbing strictly future labels must not change the matured pool.
    label_end_future = label_end.copy()
    label_end_future[upd + 1 :] = 10**18
    train2, holdout2, _ = select_walkforward_pool(
        day_ts, label_end_future, np.arange(n_days, dtype=np.int64), upd,
        window_days=90, holdout_days=14, embargo_ms=WALK_EMBARGO_MS,
    )
    assert np.array_equal(train, train2) and np.array_equal(holdout, holdout2)


def test_walkforward_accept_revert_and_matured_logs(monkeypatch) -> None:
    import trade.signals.c3_house_ppo as c3h

    t0 = 1_665_532_800_000
    n_days = 100
    day_ts = t0 + np.arange(n_days, dtype=np.int64) * DAY_MS
    sel_days = np.arange(10, n_days, dtype=np.int64)
    history = np.arange(0, n_days, dtype=np.int64)
    label_end = day_ts + DAY_MS + 5 * 60_000
    model = C3HousePPOTransformer(intervals_only=True)
    calls = {"n": 0}

    def fake_score(model_arg, xs, c3, env_t, days, device, **kwargs):
        calls["n"] += 1
        # First update: old 0.0 -> new 1.0 (accepted); second update: old 1.0 -> new 0.5 (rejected).
        return (1.0 if calls["n"] == 2 else 0.0), {}

    def fake_update(model_arg, *args, **kwargs):
        with torch.no_grad():
            model_arg.actor_log_std.add_(0.01)
        return model_arg

    monkeypatch.setattr(c3h, "score_c3_house_policy", fake_score)
    monkeypatch.setattr(c3h, "_ppo_update_on_chunk", fake_update)
    sched = build_walkforward_schedule(
        model, np.zeros((n_days, 1), dtype=np.float32), np.zeros((n_days, 1), dtype=np.float32),
        {}, day_ts, label_end, history, sel_days,
        device=torch.device("cpu"), seed=7, intervals_only=True, valid_day_mask=np.ones(n_days, dtype=bool),
    )
    assert sched["n_updates"] == len(walkforward_update_days(day_ts, sel_days))
    assert sched["n_accepted"] == 1
    assert len(sched["checkpoints"]) == 1
    assert sched["logs"][0]["accepted"] is True
    assert sched["logs"][1]["accepted"] is False
    for log in sched["logs"]:
        assert log["max_train_label_end_ts_ms"] + WALK_EMBARGO_MS <= log["update_ts_ms"]
        assert log["max_holdout_label_end_ts_ms"] + WALK_EMBARGO_MS <= log["update_ts_ms"]
        assert log["chunk_last_day"] < log["update_day"]
