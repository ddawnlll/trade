"""Phase 18 K2 model code (issue #10): locked parameter counts, causality, coin-order
invariance, explicit missing-data markers and the untrained decision layer = K1 v2 identity.

Acceptance items (issue #10, design in research/phase18/DESIGN.md section 5):
  1. 100M body = 99,230,208 parameters + input/output; the number is locked by this test.
  2. Causality: changing the future leaves past outputs unchanged.
  3. Coin order permutation leaves the result identical.
  4. Untrained decision layer reproduces K1 v2 (max |diff| <= 1e-6).
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from trade.config import get_strategy_preset
from trade.data.panel import load_unsealed_panel
from trade.engine.backtest import build_signal_model
from trade.portfolio.covariance import estimate_shrunk_covariance_ann
from trade.portfolio.sizing import vol_norm_weights
from trade.risk.stops import enforce_net_beta_cap
from trade.signals.k2_100m import (
    CHUNKS_PER_DAY,
    DAY_LEN,
    DECISION_PARAM_BUDGET,
    EXPECTED_BLOCK_PARAMS,
    EXPECTED_BODY_BY_AXIS_100M,
    EXPECTED_BODY_PARAMS,
    EXPECTED_DECISION_PARAMS,
    EXPECTED_INPUT_PARAMS,
    EXPECTED_OUTPUT_PARAMS,
    EXPECTED_TOTAL_PARAMS,
    PRETRAIN_HORIZONS,
    PRETRAIN_TARGETS,
    SIZE_CONFIGS,
    SIZE_NAMES,
    TIME_DAYS,
    K2DecisionLayer,
    build_k2_model,
    count_parameters,
    parameter_report,
)

UNSEALED_LIMIT_MS = 1_735_689_600_000  # 2025-01-01 00:00:00 UTC -- sealed, never read


def _inputs(
    *, seed: int = 7, B: int = 1, N: int = 2, T: int = 2, K: int = 2, D: int = 4
) -> dict[str, torch.Tensor]:
    """Small deterministic K2 input dict (real feature widths, tiny windows)."""
    g = torch.Generator().manual_seed(seed)
    return {
        "chunk_x": torch.randn(B, N, T, K, 16, generator=g),
        "chunk_obs": torch.ones(B, N, T, K, dtype=torch.bool),
        "day_x": torch.randn(B, N, D, 12, generator=g),
        "day_obs": torch.ones(B, N, D, dtype=torch.bool),
        "event_x": torch.randn(B, D, 8, generator=g),
        "event_obs": torch.ones(B, D, dtype=torch.bool),
    }


def _maxdiff(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).abs().max()) if a.numel() else 0.0


@pytest.fixture(scope="module")
def model_100m():
    """One 100M model for the behaviour tests (eval mode, never mutated)."""
    torch.manual_seed(20261228)
    model = build_k2_model("100m")
    model.eval()
    return model


@pytest.fixture(scope="module")
def panel():
    return load_unsealed_panel()


# --------------------------------------------------------------------------- #
# 1. Locked parameter counts: one code builds 6M, 25M and 100M
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("size", ["6m", "25m"])
def test_locked_parameter_counts_small_sizes(size: str) -> None:
    model = build_k2_model(size)
    rep = parameter_report(model)
    assert rep["body"] == EXPECTED_BODY_PARAMS[size]
    assert rep["body"] == model.config.n_layers * EXPECTED_BLOCK_PARAMS[size]
    assert sum(rep["body_by_axis"].values()) == rep["body"]
    assert rep["input"] == EXPECTED_INPUT_PARAMS[size]
    assert rep["output"] == EXPECTED_OUTPUT_PARAMS[size]
    assert rep["decision"] == EXPECTED_DECISION_PARAMS[size]
    assert rep["decision"] < DECISION_PARAM_BUDGET
    assert rep["total"] == EXPECTED_TOTAL_PARAMS[size]
    assert rep["total"] == rep["body"] + rep["input"] + rep["output"] + rep["decision"]
    assert count_parameters(model) == rep["total"]
    model.assert_expected_params()
    # design: 6.3M (d=256, 8 layers) and 25.2M (d=512, 8 layers)
    assert model.config.n_layers == 8
    assert (model.config.d_model, model.config.d_ff) == ((256, 1024) if size == "6m" else (512, 2048))
    del model


def test_100m_body_is_99230208_params_plus_input_output(model_100m) -> None:
    cfg = SIZE_CONFIGS["100m"]
    # DESIGN.md table: 8 time + 2 day + 3 cross + 1 event blocks at d=768, 12 heads, ff=3072
    assert (cfg.d_model, cfg.n_heads, cfg.d_ff) == (768, 12, 3072)
    assert cfg.axis_layers == {"time": 8, "day": 2, "cross": 3, "event": 1}
    assert cfg.n_layers == 14
    # one pre-LN block: qkv+out+biases (4d^2+4d) + FFN (2*d*ff + ff + d) + 2 LayerNorms (4d)
    d, ff = 768, 3072
    block = (4 * d * d + 4 * d) + (2 * d * ff + ff + d) + 4 * d
    assert block == 7_087_872 == EXPECTED_BLOCK_PARAMS["100m"]
    assert 14 * block == 99_230_208 == EXPECTED_BODY_PARAMS["100m"]
    assert {k: v * block for k, v in cfg.axis_layers.items()} == EXPECTED_BODY_BY_AXIS_100M

    rep = parameter_report(model_100m)
    assert rep["size"] == "100m"
    assert rep["body"] == 99_230_208  # the locked number of the acceptance item
    assert rep["body_by_axis"] == EXPECTED_BODY_BY_AXIS_100M
    assert sum(rep["body_by_axis"].values()) == rep["body"]
    assert rep["input"] == 59_904 > 0  # input encoders (3 x [values + missing mask] + absent tokens)
    assert rep["output"] == 37_681 > 0  # pretrain head 6*4*2 + rank head
    assert rep["decision"] == 55_618
    assert rep["decision"] < DECISION_PARAM_BUDGET == 200_000
    assert rep["total"] == 99_383_411 == EXPECTED_TOTAL_PARAMS["100m"]
    assert rep["total"] == rep["body"] + rep["input"] + rep["output"] + rep["decision"]
    assert count_parameters(model_100m) == rep["total"]
    model_100m.assert_expected_params()
    # No coin identity anywhere: there is no embedding table in the model.
    assert not any(isinstance(m, torch.nn.Embedding) for m in model_100m.modules())


def test_all_three_sizes_run_the_same_code() -> None:
    for size in SIZE_NAMES:
        model = build_k2_model(size).eval()
        inp = _inputs(seed=5, N=2, T=1, K=2, D=2)
        with torch.no_grad():
            out = model(**inp)
        d = model.config.d_model
        assert tuple(out["z"].shape) == (1, 2, d)
        assert tuple(out["z_day"].shape) == (1, 2, 2, d)
        assert tuple(out["pretrain"].shape) == (1, 2, 2, len(PRETRAIN_HORIZONS), len(PRETRAIN_TARGETS), 2)
        assert tuple(out["rank"].shape) == (1, 2, 2)
        assert all(torch.isfinite(out[k]).all() for k in ("z", "z_day", "pretrain", "rank"))
        del model


# --------------------------------------------------------------------------- #
# 2. Causality: changing the future never changes a past output
# --------------------------------------------------------------------------- #
def test_causality_time_stack_token_and_daily_summary() -> None:
    torch.manual_seed(20261228)
    model = build_k2_model("100m").eval()
    inp = _inputs(seed=7, B=1, N=2, T=2, K=2, D=4)
    with torch.no_grad():
        ds0, tok0 = model.body.encode_time(inp["chunk_x"], inp["chunk_obs"])

    # Perturb time-day 1 (flattened chunk positions K..2K-1): future of time-day 0.
    cx = inp["chunk_x"].clone()
    cx[:, :, 1] = torch.randn_like(cx[:, :, 1]) * 50.0
    co = inp["chunk_obs"].clone()
    co[:, :, 1, 0] = False
    with torch.no_grad():
        ds1, tok1 = model.body.encode_time(cx, co)
    assert _maxdiff(tok0[:, :, : inp["chunk_x"].shape[3]], tok1[:, :, : inp["chunk_x"].shape[3]]) == 0.0
    assert _maxdiff(ds0[:, :, :1], ds1[:, :, :1]) == 0.0
    assert _maxdiff(tok0[:, :, inp["chunk_x"].shape[3] :], tok1[:, :, inp["chunk_x"].shape[3] :]) > 1e-3
    assert _maxdiff(ds0[:, :, 1:], ds1[:, :, 1:]) > 1e-3

    # Perturb chunk 1 inside time-day 0: chunk position 0 (past) must not move.
    cx2 = inp["chunk_x"].clone()
    cx2[:, :, 0, 1] = torch.randn_like(cx2[:, :, 0, 1]) * 50.0
    co2 = inp["chunk_obs"].clone()
    co2[:, :, 0, 1] = False
    with torch.no_grad():
        _ds2, tok2 = model.body.encode_time(cx2, co2)
    assert _maxdiff(tok0[:, :, 0], tok2[:, :, 0]) == 0.0
    assert _maxdiff(tok0[:, :, 1:], tok2[:, :, 1:]) > 1e-3
    del model


def test_causality_future_perturbation_leaves_past_outputs_unchanged(model_100m) -> None:
    inp = _inputs(seed=7, B=1, N=2, T=2, K=2, D=4)  # time window covers the last T=2 day slots
    with torch.no_grad():
        base = model_100m(**inp, return_states=True)

    # (a) Chunks of the last time-day changed (future of time-day 0): only later outputs move.
    a = _inputs(seed=7, B=1, N=2, T=2, K=2, D=4)
    a["chunk_x"][:, :, 1] = torch.randn_like(a["chunk_x"][:, :, 1]) * 50.0
    a["chunk_obs"][:, :, 1] = ~a["chunk_obs"][:, :, 1]
    with torch.no_grad():
        out_a = model_100m(**a, return_states=True)
    assert _maxdiff(base["day_summaries"][:, :, :1], out_a["day_summaries"][:, :, :1]) == 0.0
    assert _maxdiff(base["day_states"][:, :, :3], out_a["day_states"][:, :, :3]) == 0.0
    assert _maxdiff(base["z_day"][:, :3], out_a["z_day"][:, :3]) == 0.0
    assert _maxdiff(base["day_states"][:, :, 3], out_a["day_states"][:, :, 3]) > 1e-3
    assert _maxdiff(base["z_day"][:, 3], out_a["z_day"][:, 3]) > 1e-3

    # (b) Day features of days 2,3 changed (future of days 0,1): past day outputs stay fixed.
    b = _inputs(seed=7, B=1, N=2, T=2, K=2, D=4)
    b["day_x"][:, :, 2:] = torch.randn_like(b["day_x"][:, :, 2:]) * 50.0
    b["day_obs"][:, :, 2:] = ~b["day_obs"][:, :, 2:]
    with torch.no_grad():
        out_b = model_100m(**b, return_states=True)
    assert _maxdiff(base["day_states"][:, :, :2], out_b["day_states"][:, :, :2]) == 0.0
    assert _maxdiff(base["z_day"][:, :2], out_b["z_day"][:, :2]) == 0.0
    assert _maxdiff(base["day_states"][:, :, 2:], out_b["day_states"][:, :, 2:]) > 1e-3
    assert _maxdiff(base["z_day"][:, 2:], out_b["z_day"][:, 2:]) > 1e-3

    # (c) Event features of days 2,3 changed: past event states and past coin outputs stay fixed.
    c = _inputs(seed=7, B=1, N=2, T=2, K=2, D=4)
    c["event_x"][:, 2:] = torch.randn_like(c["event_x"][:, 2:]) * 50.0
    c["event_obs"][:, 2:] = ~c["event_obs"][:, 2:]
    with torch.no_grad():
        out_c = model_100m(**c, return_states=True)
    assert _maxdiff(base["event_states"][:, :2], out_c["event_states"][:, :2]) == 0.0
    assert _maxdiff(base["z_day"][:, :2], out_c["z_day"][:, :2]) == 0.0
    assert _maxdiff(base["event_states"][:, 2:], out_c["event_states"][:, 2:]) > 1e-3
    assert _maxdiff(base["z_day"][:, 3], out_c["z_day"][:, 3]) > 1e-3


# --------------------------------------------------------------------------- #
# 3. Coin order permutation invariance (no coin identity)
# --------------------------------------------------------------------------- #
def test_coin_order_permutation_invariance_body(model_100m) -> None:
    B, N, T, K, D = 1, 5, 2, 2, 3
    inp = _inputs(seed=21, B=B, N=N, T=T, K=K, D=D)
    inp["day_obs"][0, 4, :] = False  # slot 4 is an inactive (padded) coin every day
    g = torch.Generator().manual_seed(22)
    k1 = torch.randn(B, N, generator=g) * 0.4
    k1[0, 4] = 0.0
    perm = torch.tensor([3, 0, 4, 1, 2])
    # Coin slots are axis 1 of the chunk and day tensors; event tensors carry no coin axis.
    permuted = {
        "chunk_x": inp["chunk_x"][:, perm],
        "chunk_obs": inp["chunk_obs"][:, perm],
        "day_x": inp["day_x"][:, perm],
        "day_obs": inp["day_obs"][:, perm],
        "event_x": inp["event_x"],
        "event_obs": inp["event_obs"],
    }

    with torch.no_grad():
        out = model_100m(**inp, k1_weights=k1)
        out_p = model_100m(**permuted, k1_weights=k1[:, perm])

    assert _maxdiff(out["z"][:, perm], out_p["z"]) <= 1e-5
    assert _maxdiff(out["z_day"][:, :, perm], out_p["z_day"]) <= 1e-5
    assert _maxdiff(out["day_states"][:, perm], out_p["day_states"]) <= 1e-5
    assert _maxdiff(out["pretrain"][:, :, perm], out_p["pretrain"]) <= 1e-5
    assert _maxdiff(out["rank"][:, :, perm], out_p["rank"]) <= 1e-5
    assert _maxdiff(out["decision"]["weights"][:, perm], out_p["decision"]["weights"]) <= 1e-5
    assert _maxdiff(out["decision"]["coin_mult"][:, perm], out_p["decision"]["coin_mult"]) <= 1e-5
    assert _maxdiff(out["decision"]["port_mult"], out_p["decision"]["port_mult"]) <= 1e-6

    # the inactive slot is exactly zero, active coins really differ (not a vacuous test)
    assert float(out["z"][0, 4].abs().max()) == 0.0
    assert float(out["decision"]["weights"][0, 4]) == 0.0
    assert float(out["z"][0, :4].std()) > 1e-2


def test_coin_order_permutation_invariance_decision_layer() -> None:
    torch.manual_seed(31)
    dec = K2DecisionLayer(768).eval()
    with torch.no_grad():
        for p in dec.parameters():
            p.add_(torch.randn_like(p) * 0.15)  # non-trivial multipliers (not the identity)
    g = torch.Generator().manual_seed(32)
    z = torch.randn(2, 9, 768, generator=g)
    k1 = torch.randn(2, 9, generator=g) * 0.4
    mask = torch.ones(2, 9, dtype=torch.bool)
    mask[0, 6:] = False
    perm = torch.tensor([4, 0, 8, 2, 6, 1, 7, 3, 5])
    with torch.no_grad():
        out = dec(z, k1, coin_mask=mask)
        out_p = dec(z[:, perm], k1[:, perm], coin_mask=mask[:, perm])
    assert float((out["coin_mult"] - 1.0).abs().max()) > 1e-2  # weights are randomised
    assert _maxdiff(out["weights"][:, perm], out_p["weights"]) <= 1e-5
    assert _maxdiff(out["coin_mult"][:, perm], out_p["coin_mult"]) <= 1e-5
    assert _maxdiff(out["port_mult"], out_p["port_mult"]) <= 1e-6


# --------------------------------------------------------------------------- #
# 4. Untrained decision layer = K1 v2 (diff <= 1e-6)
# --------------------------------------------------------------------------- #
def test_untrained_decision_layer_reproduces_k1v2_synthetic() -> None:
    torch.manual_seed(20261228)
    dec = K2DecisionLayer(768).eval()  # d=768: 100M body representation width
    assert count_parameters(dec) == EXPECTED_DECISION_PARAMS["100m"] == 55_618
    assert count_parameters(dec) < DECISION_PARAM_BUDGET == 200_000

    g = torch.Generator().manual_seed(11)
    z = torch.randn(3, 8, 768, generator=g)
    w = torch.randn(3, 8, generator=g) * 0.5
    w[0, 0] = 0.0  # K1 v2 has flat (zero) weights on some coins
    w[1, 3] = 0.0
    mask = torch.ones(3, 8, dtype=torch.bool)
    mask[0, 7] = False
    mask[2, :2] = False
    with torch.no_grad():
        out = dec(z, w, coin_mask=mask)
    expected = torch.where(mask, w, torch.zeros_like(w))
    diff = _maxdiff(out["weights"], expected)
    assert diff <= 1e-6, f"untrained decision layer differs from K1 v2 weights by {diff:.3e}"
    assert _maxdiff(out["coin_mult"], torch.ones_like(out["coin_mult"])) == 0.0  # 2*sigmoid(0) == 1
    assert float((out["port_mult"] - 1.0).abs().max()) <= 1e-6  # clamp(1 + 0) with -1e-7 offset
    assert float(out["weights"][~mask].abs().max()) == 0.0

    # Same identity in float64 (no dtype-specific magic).
    dec64 = K2DecisionLayer(768).double().eval()
    with torch.no_grad():
        out64 = dec64(z.double(), w.double(), coin_mask=mask)
    assert _maxdiff(out64["weights"], expected.double()) <= 1e-6


def test_untrained_decision_layer_is_trainable_identity_init() -> None:
    """The zero-init identity is not a dead end: gradients reach both output heads."""
    torch.manual_seed(41)
    dec = K2DecisionLayer(768).train()
    g = torch.Generator().manual_seed(42)
    z = torch.randn(1, 4, 768, generator=g)
    w = torch.randn(1, 4, generator=g) * 0.5
    mask = torch.ones(1, 4, dtype=torch.bool)
    out = dec(z, w, coin_mask=mask)
    target = torch.tensor([[0.1, -0.2, 0.05, 0.3]])
    loss = ((out["weights"] - target) ** 2).sum() + (out["port_mult"] - 0.5).pow(2).sum()
    loss.backward()
    assert dec.coin_out.weight.grad is not None and float(dec.coin_out.weight.grad.norm()) > 0.0
    assert dec.port_out.weight.grad is not None and float(dec.port_out.weight.grad.norm()) > 0.0
    assert dec.port_out.bias.grad is not None and float(dec.port_out.bias.grad.abs()) > 0.0


def _k1v2_target_weights(panel, t: int) -> tuple[np.ndarray, np.ndarray]:
    """Replicate the BacktestEngine daily-rebalance sizing chain for k1v2_adaptive_carry_2x."""
    strat = get_strategy_preset("k1v2_adaptive_carry_2x")
    sig_model = build_signal_model(strat)
    can_hold = panel.can_hold_next_top30
    u_mask = (
        panel.in_top30[t] & panel.present[t] & np.isfinite(panel.p_fill[t]) & (panel.p_fill[t] > 0.0)
    )
    u_idxs = np.flatnonzero(u_mask)
    sig_out = sig_model.signal_at(panel, t, u_idxs, can_hold)
    e_idxs = np.asarray(sig_out.idxs, dtype=np.int64)
    sig_vec = np.asarray(sig_out.signals, dtype=np.float64).copy()
    cov_ann = estimate_shrunk_covariance_ann(
        panel.r_1h[max(0, t - 719) : t + 1, e_idxs],
        lambda_cov=strat.lambda_cov,
        sigma_ann_floor=strat.sigma_ann_floor,
    )
    w = vol_norm_weights(sig_vec, sig_out.sigma_ann, cov_ann, strat.sigma_target, strat.g_max)
    if strat.stop_config is not None and strat.stop_config.net_cap is not None:
        w = enforce_net_beta_cap(w, strat.stop_config.net_cap, strat.g_max)
    return e_idxs, np.asarray(w, dtype=np.float64)


def test_untrained_decision_layer_reproduces_real_k1v2_weights(panel) -> None:
    """Real K1 v2 target weights from the unsealed panel, adjusted by an untrained decision layer."""
    lo = panel.sel_start_idx + 24 * 60
    days = np.flatnonzero(panel.is_day_00[lo:]) + lo
    assert len(days) > 100
    dec = K2DecisionLayer(768).eval()
    max_diff = 0.0
    for ti in (0, len(days) // 2, len(days) - 1):
        t = int(days[ti])
        assert int(panel.ts_ms[t]) < UNSEALED_LIMIT_MS  # never touch >= 2025-01-01 (sealed)
        e_idxs, w = _k1v2_target_weights(panel, t)
        assert w.size >= 20 and np.isfinite(w).all()
        assert 0.2 < float(np.abs(w).sum()) <= 2.0 + 1e-9  # non-trivial K1 v2 portfolio
        assert bool((w > 0).any()) and bool((w < 0).any())
        z = torch.randn(1, w.size, 768, generator=torch.Generator().manual_seed(1000 + ti))
        k1 = torch.tensor(w, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            out = dec(z, k1, coin_mask=torch.ones(1, w.size, dtype=torch.bool))
        diff = _maxdiff(out["weights"], k1)
        max_diff = max(max_diff, diff)
        assert diff <= 1e-6, f"t={t}: untrained decision layer differs from K1 v2 by {diff:.3e}"
        assert float(out["gross"]) <= float(k1.abs().sum()) + 1e-6
    assert max_diff <= 1e-6


# --------------------------------------------------------------------------- #
# Design bounds of the decision layer (0-2x per coin, 0-1 portfolio, same gross cap)
# --------------------------------------------------------------------------- #
def test_decision_layer_bounds_and_gross_cap_cannot_increase_leverage() -> None:
    torch.manual_seed(3)
    dec = K2DecisionLayer(768).eval()
    with torch.no_grad():
        for p in dec.parameters():
            p.add_(torch.randn_like(p) * 0.15)  # trained-looking, non-trivial multipliers
    g = torch.Generator().manual_seed(12)
    B, N = 4, 10
    z = torch.randn(B, N, 768, generator=g)
    k1 = torch.randn(B, N, generator=g) * 0.3
    k1[:, 0] = 0.0
    mask = torch.ones(B, N, dtype=torch.bool)
    mask[0, 8:] = False
    mask[1, 5:] = False
    with torch.no_grad():
        out = dec(z, k1, coin_mask=mask)
    k1m = k1 * mask

    assert bool((out["coin_mult"] >= 0.0).all()) and bool((out["coin_mult"] <= 2.0).all())
    assert bool((out["port_mult"] >= 0.0).all()) and bool((out["port_mult"] <= 1.0).all())
    assert float((out["coin_mult"] - 1.0).abs().max()) > 1e-2  # layer is non-trivial here
    assert float(out["port_mult"].min()) < 1.0 - 1e-3
    assert _maxdiff(out["weights"], k1m) > 1e-3
    # per-coin weight between 0 and 2x its K1 v2 magnitude, sign kept
    assert float((out["weights"].abs() - 2.0 * k1m.abs()).max()) <= 1e-6
    assert float((out["weights"] * k1m).min()) >= -1e-9
    # gross never exceeds the K1 v2 gross -> the model cannot add leverage
    assert float((out["gross"] - k1m.abs().sum(dim=1)).max()) <= 1e-6
    assert float(out["weights"][~mask].abs().max()) == 0.0
    # explicit ceiling (e.g. preset g_max) is respected as well
    with torch.no_grad():
        capped = dec(z, k1, coin_mask=mask, gross_cap=0.05)
    assert float(capped["gross"].max()) <= 0.05 + 1e-9


# --------------------------------------------------------------------------- #
# Missing data markers: never silently zero-filled
# --------------------------------------------------------------------------- #
def test_missing_data_markers_are_explicit(model_100m) -> None:
    inp = _inputs(seed=9, B=1, N=2, T=1, K=2, D=2)

    def run(**overrides):
        args = dict(inp)
        args.update(overrides)
        with torch.no_grad():
            return model_100m(**args)

    base = run()
    assert all(torch.isfinite(base[k]).all() for k in ("z", "z_day", "pretrain", "rank"))

    # (a) A NaN feature is a missing marker, not a zero measurement.
    cx_nan = inp["chunk_x"].clone()
    cx_nan[0, 0, 0, 0, 3] = float("nan")
    cx_zero = inp["chunk_x"].clone()
    cx_zero[0, 0, 0, 0, 3] = 0.0
    assert _maxdiff(run(chunk_x=cx_nan)["z"], run(chunk_x=cx_zero)["z"]) > 1e-3
    # NaN and +inf are both "missing" -> identical outputs.
    cx_inf = inp["chunk_x"].clone()
    cx_inf[0, 0, 0, 0, 3] = float("inf")
    assert _maxdiff(run(chunk_x=cx_nan)["z"], run(chunk_x=cx_inf)["z"]) == 0.0

    # (b) An absent chunk (chunk_obs False) ignores its raw content and is not a zero chunk.
    obs_off = inp["chunk_obs"].clone()
    obs_off[0, 0, 0, 0] = False
    cx_garbage = inp["chunk_x"].clone()
    cx_garbage[0, 0, 0, 0] = 1e6
    assert _maxdiff(run(chunk_x=cx_garbage, chunk_obs=obs_off)["z"], run(chunk_obs=obs_off)["z"]) == 0.0
    cx_zzz = inp["chunk_x"].clone()
    cx_zzz[0, 0, 0, 0] = 0.0
    assert _maxdiff(run(chunk_x=cx_zzz, chunk_obs=obs_off)["z"], run(chunk_x=cx_zzz)["z"]) > 1e-3

    # (c) An absent coin-day (day_obs False) is isolated: zero output, garbage ignored.
    day_off = inp["day_obs"].clone()
    day_off[0, 1, 1] = False
    out_off = run(day_obs=day_off)
    dx_garbage = inp["day_x"].clone()
    dx_garbage[0, 1, 1] = 1e6
    out_off_garbage = run(day_obs=day_off, day_x=dx_garbage)
    assert float(out_off["z_day"][0, 1, 1].abs().max()) == 0.0
    assert _maxdiff(out_off["z_day"], out_off_garbage["z_day"]) == 0.0

    # (d) An absent event day (event_obs False) is a marker, not a zero event vector.
    ev_off = inp["event_obs"].clone()
    ev_off[0, 1] = False
    ex_zero = inp["event_x"].clone()
    ex_zero[0, 1] = 0.0
    assert _maxdiff(run(event_obs=ev_off)["z"], run(event_x=ex_zero)["z"]) > 1e-3

    # (e) Everything missing is still finite and returns exactly zero positions.
    all_nan = torch.full_like(inp["chunk_x"], float("nan"))
    out_none = run(
        chunk_x=all_nan,
        chunk_obs=torch.zeros_like(inp["chunk_obs"]),
        day_x=torch.full_like(inp["day_x"], float("nan")),
        day_obs=torch.zeros_like(inp["day_obs"]),
        event_x=torch.full_like(inp["event_x"], float("nan")),
        event_obs=torch.zeros_like(inp["event_obs"]),
    )
    assert all(
        torch.isfinite(out_none[k]).all()
        for k in ("z", "z_day", "pretrain", "rank", "day_states", "day_summaries", "event_states")
    )
    assert float(out_none["z"].abs().max()) == 0.0
    assert float(out_none["day_summaries"].abs().max()) == 0.0


def test_window_constants_match_design() -> None:
    # DESIGN.md section 5: 1-min bars -> 15-min chunks -> 14-day time window; 128-day day window.
    assert TIME_DAYS == 14
    assert CHUNKS_PER_DAY == 96  # 1440 / 15
    assert DAY_LEN == 128
    for size in SIZE_NAMES:
        assert SIZE_CONFIGS[size].size == size
