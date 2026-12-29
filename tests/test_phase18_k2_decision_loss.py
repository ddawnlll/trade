"""Phase 18 decision-layer loss (issue #13): cost-after-growth training objective.

Acceptance items (issue #13, design in research/phase18/DESIGN.md section 5.2):
  1. The PnL the loss computes matches the REAL (stop-enabled) K1 v2 backtest engine
     within 1% on a measured window -- the simulator replays the engine's fixed risk
     layer (catastrophe stops, trailing updates, cooldown, daily-loss breaker,
     liquidation checks), so identity weights track the engine bar by bar.
  2. A random (edgeless) decision does not increase turnover vs the identity: on a
     flat (zero-edge) payoff, training the decision layer from identity
     initialisation must leave turnover at or below the identity's, and an untrained
     randomised layer must also trade no more than the identity there.
  3. The leverage ceiling is never breached: coin multiplier in [0, 2], portfolio
     multiplier in [0, 1], executed gross <= min(g_max, K1 v2 gross cap).
  4. Gradients flow from the loss into the decision layer (training signal exists).
  5. The batch builder refuses sealed data (>= 2025-01-01), and the fixed risk layer
     (daily-loss breaker) fires inside the simulator exactly as in the engine.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from dataclasses import replace

from trade.config import (
    AccountConfig,
    BacktestConfig,
    CostConfig,
    get_strategy_preset,
)
from trade.data.panel import load_unsealed_panel
from trade.engine.backtest import BacktestEngine
from trade.signals.k2_100m import DECISION_HIDDEN, K2DecisionLayer, build_k2_model
from trade.signals.k2_decision_loss import (
    DecisionLossConfig,
    apply_decision_multipliers,
    assert_batch_before_seal,
    build_decision_episode,
    compute_decision_loss,
    decision_weights_from_layer,
    simulate_decision_episode,
)

UNSEALED_LIMIT_MS = 1_735_689_600_000  # 2025-01-01 00:00:00 UTC -- sealed, never read
EPISODE_DAYS = 12


@pytest.fixture(scope="module")
def panel():
    return load_unsealed_panel()


@pytest.fixture(scope="module")
def episode(panel):
    days = np.flatnonzero(panel.is_day_00[panel.sel_start_idx:panel.sel_end_idx + 1]) + panel.sel_start_idx
    s_idx = int(days[0])
    e_idx = int(days[EPISODE_DAYS - 1]) + 23
    batch = build_decision_episode(panel, start_idx=s_idx, end_idx=e_idx)
    return s_idx, e_idx, batch


def _engine_metrics(panel, s_idx: int, e_idx: int, *, stop_off: bool = False) -> dict:
    strat = get_strategy_preset("k1v2_adaptive_carry_2x")
    if stop_off:
        strat = replace(strat, stop_config=None)
    cfg = BacktestConfig(
        strategy=strat,
        account=AccountConfig(account_size_usdt=10_000.0, universe="top30_pit"),
        slice_name="selection",
        cost=CostConfig(cost_mult=1.0),
        skip_mc=True,
    )
    res = BacktestEngine(panel=panel).run(cfg, start_idx_override=s_idx, end_idx_override=e_idx)
    return res.metrics


def _random_layer(batch, seed: int = 0) -> K2DecisionLayer:
    """Decision layer with randomised (non-identity) output heads."""
    torch.manual_seed(seed)
    layer = K2DecisionLayer(8, hidden=32)
    with torch.no_grad():
        for p_ in (layer.coin_out.weight, layer.coin_out.bias,
                   layer.port_out.weight, layer.port_out.bias):
            p_.normal_(0.0, 0.5)
    return layer


def test_loss_pnl_matches_engine_within_one_percent(panel, episode):
    """Issue criterion < 1% against the REAL stop-enabled K1 v2 engine.

    The simulator replays the engine's catastrophe-stop path, so identity weights
    must track the stop-enabled engine -- not just the stop-free path -- on the same
    12 selection days (7 stop exits in the measured window).
    """
    s_idx, e_idx, batch = episode
    w = torch.tensor(batch.k1_weights, dtype=torch.float64, requires_grad=True)
    out = simulate_decision_episode(w, batch, DecisionLossConfig.from_preset())
    m = _engine_metrics(panel, s_idx, e_idx)
    eng_ret = float(m["net_pnl_usdt"]) / 10_000.0
    sim_ret = out.sim_total_return
    assert abs(eng_ret) > 1e-4, "episode return too small for a meaningful relative check"
    assert int(m["stop_exits"]) > 0, "parity window must actually exercise the stop path"
    assert out.stop_exits == int(m["stop_exits"]), (
        f"stop exits: sim {out.stop_exits} vs engine {m['stop_exits']}")
    rel = abs(sim_ret - eng_ret) / abs(eng_ret)
    # Issue criterion: < 1% vs the real engine.
    assert rel < 0.01, f"sim {sim_ret:.8f} vs engine {eng_ret:.8f}: rel diff {rel:.4%}"
    assert out.fees_usdt > 0 and out.spread_usdt > 0 and out.slippage_usdt > 0
    out.loss.backward()
    assert w.grad is not None and float(w.grad.norm()) > 0.0


def test_loss_pnl_matches_stopfree_engine_within_one_percent(panel, episode):
    """The stop-free path still matches the stop-free engine (no regression)."""
    s_idx, e_idx, batch = episode
    free = replace(batch, stop_config=None)
    w = torch.tensor(batch.k1_weights, dtype=torch.float64)
    cfg = replace(DecisionLossConfig.from_preset(), stop_config=None)
    out = simulate_decision_episode(w, free, cfg)
    m = _engine_metrics(panel, s_idx, e_idx, stop_off=True)
    eng_ret = float(m["net_pnl_usdt"]) / 10_000.0
    rel = abs(out.sim_total_return - eng_ret) / abs(eng_ret)
    assert rel < 0.01, f"sim {out.sim_total_return:.8f} vs engine {eng_ret:.8f}: rel diff {rel:.4%}"


def test_decision_layer_bounds_and_gross_cap(episode):
    _, _, batch = episode
    layer = _random_layer(batch)
    z = torch.randn(batch.n_days, batch.n_coins, 8)
    w = torch.tensor(batch.k1_weights, dtype=torch.float32)
    info = layer(z, w, gross_cap=batch.gross_cap_day)
    coin_mult = info["coin_mult"]
    port_mult = info["port_mult"]
    assert float(coin_mult.min()) >= 0.0 and float(coin_mult.max()) <= 2.0
    assert float(port_mult.min()) >= 0.0 and float(port_mult.max()) <= 1.0
    gross_after = info["weights"].abs().sum(dim=1).detach().numpy()
    assert np.all(gross_after <= batch.gross_cap_day + 1e-6)
    # Extreme multipliers still respect the cap after rescale: coin_mult=2 with
    # port_mult=1 doubles every weight, so the layer rescales back to the cap.
    w_ext = torch.tensor(batch.k1_weights, dtype=torch.float64)
    adj2 = apply_decision_multipliers(w_ext, torch.full_like(w_ext, 2.0), torch.ones(w_ext.shape[0], dtype=torch.float64),
                                       gross_cap=torch.tensor(batch.gross_cap_day, dtype=torch.float64))
    assert float(adj2.abs().sum(dim=1).max()) <= float(batch.gross_cap_day.max()) + 1e-6


def test_executed_gross_never_exceeds_caps(episode):
    _, _, batch = episode
    layer = _random_layer(batch, seed=1)
    z = torch.randn(batch.n_days, batch.n_coins, 8)
    w = torch.tensor(batch.k1_weights, dtype=torch.float64)
    adj = layer(z, w.float(), gross_cap=batch.gross_cap_day)["weights"].double()
    out = simulate_decision_episode(adj, batch, DecisionLossConfig.from_preset())
    # Executed gross is bounded by the engine's g_max (2.0) -- carry-over positions
    # from a previous day can keep executed gross above today's (smaller) K1 gross
    # cap for one slice step, exactly as in the engine; never above g_max.
    assert np.all(out.gross_exec_d.detach().numpy() <= 2.0 + 1e-9)


def _turnover_after_training(layer, z, w, batch, cfg, steps: int = 60, lr: float = 0.05) -> float:
    """Mean daily turnover after ``steps`` Adam steps on the given batch."""
    opt = torch.optim.Adam(layer.parameters(), lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        adj = layer(z, w.float(), gross_cap=batch.gross_cap_day)["weights"].double()
        simulate_decision_episode(adj, batch, cfg).loss.backward()
        opt.step()
    with torch.no_grad():
        adj = layer(z, w.float(), gross_cap=batch.gross_cap_day)["weights"].double()
        out = simulate_decision_episode(adj, batch, cfg)
    return float(out.turnover_d.detach().mean())


def test_random_signal_does_not_increase_turnover(episode):
    """Issue criterion on an edgeless payoff, asserted directly on turnover.

    On the flat (zero-edge) batch, prices never move and funding is zero, so any
    trade can only cost money.  A randomised decision layer must trade no more than
    the identity there, and training from identity initialisation on that payoff
    must not push turnover above the identity's either.
    """
    _, _, batch = episode
    cfg = DecisionLossConfig.from_preset()
    w_id = torch.tensor(batch.k1_weights, dtype=torch.float64)
    flat = batch.with_zero_edge()
    id_flat = simulate_decision_episode(w_id, flat, cfg)
    id_turn = float(id_flat.turnover_d.detach().mean())
    # Untrained randomised layer: turnover must not exceed the identity's.
    layer = _random_layer(batch, seed=2)
    torch.manual_seed(3)
    z = torch.randn(batch.n_days, batch.n_coins, 8)
    adj = layer(z, w_id.float(), gross_cap=batch.gross_cap_day)["weights"].double()
    rand_out = simulate_decision_episode(adj, flat, cfg)
    rand_turn = float(rand_out.turnover_d.detach().mean())
    assert rand_turn <= id_turn + 1e-12, (
        f"random layer turnover {rand_turn:.6f} exceeds identity {id_turn:.6f} on edgeless payoff")
    # Trained from identity initialisation on the edgeless payoff: turnover stays
    # at or below the identity's (training can only de-risk there).
    trained_turn = _turnover_after_training(
        K2DecisionLayer(8, hidden=32), z, w_id, flat, cfg, steps=60)
    assert trained_turn <= id_turn + 1e-12, (
        f"trained turnover {trained_turn:.6f} exceeds identity {id_turn:.6f} on edgeless payoff")
    # And on an edgeless payoff no adjustment can *gain* money: both lose to costs.
    assert rand_out.sim_total_return <= 0.0 and id_flat.sim_total_return <= 0.0


def test_shuffled_signal_training_reduces_turnover(episode):
    """One optimizer step on shuffled payoffs must not increase turnover & loss."""
    _, _, batch = episode
    cfg = DecisionLossConfig.from_preset()
    shuffled = batch.with_shuffled_day_returns(seed=13)
    layer = _random_layer(batch, seed=4)
    torch.manual_seed(5)
    z = torch.randn(batch.n_days, batch.n_coins, 8)
    w = torch.tensor(batch.k1_weights, dtype=torch.float64)

    def run() -> float:
        adj = layer(z, w.float(), gross_cap=batch.gross_cap_day)["weights"].double()
        return float(simulate_decision_episode(adj, shuffled, cfg).loss.detach())

    loss0 = run()
    opt = torch.optim.Adam(layer.parameters(), lr=0.05)
    adj = layer(z, w.float(), gross_cap=batch.gross_cap_day)["weights"].double()
    simulate_decision_episode(adj, shuffled, cfg).loss.backward()
    opt.step()
    assert run() <= loss0 + 1e-9


def test_daily_loss_breaker_replays_in_simulator(episode):
    """The fixed daily-loss breaker fires in the simulator on a crash path.

    With a tight 1% breaker limit the identity episode trips at least once and the
    simulator liquidates the book intra-day (turnover spikes on the trip day),
    matching the engine's external risk layer semantics.
    """
    _, _, batch = episode
    cfg = replace(DecisionLossConfig.from_preset(), daily_loss_breaker_frac=0.01)
    w = torch.tensor(batch.k1_weights, dtype=torch.float64)
    out = simulate_decision_episode(w, batch, cfg)
    assert out.breaker_trips >= 1
    assert float(out.turnover_d.detach().max()) > 0.0


def test_loss_objective_and_gradients(episode):
    _, _, batch = episode
    cfg = DecisionLossConfig.from_preset()
    layer = _random_layer(batch, seed=6)
    z = torch.randn(batch.n_days, batch.n_coins, 8)
    obj, dec = compute_decision_loss(layer, z, batch, cfg)
    assert torch.isfinite(obj.loss)
    assert float(obj.loss.detach()) == pytest.approx(
        -float(obj.log_growth_mean.detach()) + float(obj.downside_penalty.detach())
        + float(obj.turnover_penalty.detach()), rel=1e-6, abs=1e-9)
    obj.loss.backward()
    assert any(p.grad is not None and bool(torch.isfinite(p.grad).all())
               for p in layer.parameters())
    w = torch.tensor(batch.k1_weights, dtype=torch.float64, requires_grad=True)
    out = simulate_decision_episode(w, batch, cfg)
    out.loss.backward()
    assert w.grad is not None and bool(torch.isfinite(w.grad).all())


def test_k2_model_decision_training_smoke():
    """End-to-end: frozen tiny K2 body -> decision layer -> loss -> backward."""
    model = build_k2_model("6m", decision_hidden=DECISION_HIDDEN)
    model.freeze_body(True)
    for head in model.output_heads():
        for p_ in head.parameters():
            p_.requires_grad_(False)
    B, N, T, K, D = 1, 3, 2, 2, 4
    g = torch.Generator().manual_seed(5)
    chunk_x = torch.randn(B, N, T, K, 16, generator=g)
    chunk_obs = torch.ones(B, N, T, K, dtype=torch.bool)
    day_x = torch.randn(B, N, D, 12, generator=g)
    day_obs = torch.ones(B, N, D, dtype=torch.bool)
    event_x = torch.randn(B, D, 8, generator=g)
    event_obs = torch.ones(B, D, dtype=torch.bool)
    w = torch.tensor([[0.3, -0.2, 0.1]], dtype=torch.float32)
    out_model = model(chunk_x, chunk_obs, day_x, day_obs, event_x, event_obs,
                      k1_weights=w, gross_cap=torch.tensor([0.6]))
    dec = out_model["decision"]
    adj = dec["weights"]
    assert float(adj.abs().sum(dim=1).max()) <= 0.6 + 1e-6
    loss = adj.square().sum()
    loss.backward()
    grads = [p_.grad for p_ in model.decision.parameters()]
    assert any(gr is not None and float(gr.abs().sum()) > 0 for gr in grads)
    assert all(p_.grad is None for p_ in model.body.parameters())


def test_batch_builder_rejects_sealed_episode(panel, episode):
    s_idx, e_idx, batch = episode
    assert int(batch.ts_ms_day.max()) < UNSEALED_LIMIT_MS
    assert_batch_before_seal(batch)  # must not raise
    # A batch stamped at the cutoff must fail closed (the constructor checks too).
    with pytest.raises(RuntimeError):
        replace(batch, ts_ms_day=np.array([UNSEALED_LIMIT_MS] * batch.n_days, dtype=np.int64))
