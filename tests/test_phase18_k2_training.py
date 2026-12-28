"""Phase 18 K2 training pipeline (issue #11): resume identity, spend ceiling,
chunk counting and the CPU smoke benchmark numbers used in the PR page.

Acceptance items (issue #11):
  1. Interrupted training resumed gives the same result as uninterrupted.
  2. Measured chunks/hour and a full-training cost estimate for 100M.
  3. No Modal app left open after a run (policy + the app's cleanup check;
     the GPU run itself needs the owner, RULES.md forbids it here).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from trade.signals.k2_100m import build_k2_model
from trade.training.checkpoint import (
    CheckpointError,
    ResumeMismatchError,
    TrainConfig,
    load_checkpoint,
    save_checkpoint,
    seed_everything,
)
from trade.training.cost import (
    GPU_HOURLY_USD,
    SpentLedger,
    estimate_training_cost,
    open_app_policy,
    require_spend_ceiling,
)
from trade.training.pretrain import (
    TensorPretrainDataset,
    count_coin_days,
    make_state,
    pretrain_loss,
    restore_into,
    run_smoke,
    train_steps,
)

SEALED_MS = 1_735_689_600_000


def _dataset(seed: int = 11, rows: int = 8) -> TensorPretrainDataset:
    """Fixed synthetic dataset (built once; generators never advance globally)."""
    g = torch.Generator().manual_seed(20261228)
    return TensorPretrainDataset(
        seed=seed,
        chunk_x=torch.randn(rows, 4, 2, 2, 16, generator=g),
        chunk_obs=torch.ones(rows, 4, 2, 2, dtype=torch.bool),
        day_x=torch.randn(rows, 4, 3, 12, generator=g),
        day_obs=torch.ones(rows, 4, 3, dtype=torch.bool),
        event_x=torch.randn(rows, 3, 8, generator=g),
        event_obs=torch.ones(rows, 3, dtype=torch.bool),
        target=torch.randn(rows, 3, 4, 6, 4, generator=g) * 0.01,
        batch_days=2,
    )


def _cfg(**kw) -> TrainConfig:
    base = dict(size="6m", seed=11, max_steps=8, warmup_steps=2)
    base.update(kw)
    return TrainConfig(**base)


def _max_weight_diff(a, b) -> float:
    return max(
        float((a[k] - b[k]).abs().max())
        for k in a
        if a[k].dtype.is_floating_point
    )


def _model_and_state(cfg: TrainConfig):
    """Build the model under the run seed, then the training state (the contract).

    ``make_state`` re-seeds for the training RNG stream; building the model
    after ``seed_everything`` makes the initial weights identical in a straight
    run and in a resumed run, which is exactly the resume identity.
    """
    seed_everything(cfg.seed)
    model = build_k2_model(cfg.size)
    return model, make_state(model, cfg)


# --------------------------------------------------------------------------- #
# 1. Resume identity: interrupted + resumed == uninterrupted, bit-for-bit
# --------------------------------------------------------------------------- #
def test_interrupted_training_resumes_to_the_same_result(tmp_path):
    cfg = _cfg()
    ds = _dataset()
    # Straight run: 4 steps, no interruption.
    m1, st1 = _model_and_state(cfg)
    train_steps(m1, ds, cfg, n_steps=4, state=st1)
    straight = {k: v.detach().clone() for k, v in m1.state_dict().items()}

    # Interrupted run: 2 steps, checkpoint, fresh model/optimizer, resume, 2 steps.
    m2, st2 = _model_and_state(cfg)
    train_steps(m2, ds, cfg, n_steps=2, state=st2)
    ckpt = tmp_path / "k2.pt"
    save_checkpoint(
        ckpt, model=m2, optimizer=st2.opt, scheduler=st2.sched, config=cfg, step=st2.step
    )
    m3, st3 = _model_and_state(cfg)
    info = load_checkpoint(
        ckpt, model=m3, optimizer=st3.opt, scheduler=st3.sched, config=cfg
    )
    restore_into(st3, cfg, info)
    assert st3.step == 2
    train_steps(m3, ds, cfg, n_steps=2, state=st3)

    assert _max_weight_diff(straight, m3.state_dict()) == 0.0
    assert st3.losses == st1.losses[2:]


def test_resume_refuses_wrong_seed_and_wrong_step(tmp_path):
    cfg = _cfg()
    ds = _dataset()
    m, st = _model_and_state(cfg)
    train_steps(m, ds, cfg, n_steps=1, state=st)
    ckpt = tmp_path / "k2.pt"
    save_checkpoint(ckpt, model=m, optimizer=st.opt, scheduler=st.sched, config=cfg, step=st.step)

    other = _cfg(seed=12)
    m2, st2 = _model_and_state(other)
    with pytest.raises(ResumeMismatchError):
        load_checkpoint(ckpt, model=m2, optimizer=st2.opt, scheduler=st2.sched, config=other)
    with pytest.raises(ResumeMismatchError):
        load_checkpoint(ckpt, model=m2, expect_step=99)


def test_corrupt_checkpoint_fails_closed(tmp_path):
    cfg = _cfg()
    m, st = _model_and_state(cfg)
    ckpt = tmp_path / "k2.pt"
    save_checkpoint(ckpt, model=m, optimizer=st.opt, scheduler=st.sched, config=cfg, step=0)
    raw = ckpt.read_bytes()
    bad = tmp_path / "bad.pt"
    bad.write_bytes(raw[: len(raw) // 2])  # truncated
    with pytest.raises(CheckpointError):
        load_checkpoint(bad, model=build_k2_model("6m"))
    with pytest.raises(CheckpointError):
        load_checkpoint(tmp_path / "missing.pt", model=build_k2_model("6m"))


def test_sealed_data_is_refused():
    with pytest.raises(ValueError):
        TrainConfig(size="6m", seed=11, train_end_ms=SEALED_MS)
    g = torch.Generator().manual_seed(1)
    with pytest.raises(ValueError):
        TensorPretrainDataset(
            seed=11,
            chunk_x=torch.randn(2, 4, 1, 1, 16, generator=g),
            chunk_obs=torch.ones(2, 4, 1, 1, dtype=torch.bool),
            day_x=torch.randn(2, 4, 1, 12, generator=g),
            day_obs=torch.ones(2, 4, 1, dtype=torch.bool),
            event_x=torch.randn(2, 1, 8, generator=g),
            event_obs=torch.ones(2, 1, dtype=torch.bool),
            target=torch.zeros(2, 1, 4, 6, 4),
            decision_day_ms=np.array([SEALED_MS, SEALED_MS]),
        )


# --------------------------------------------------------------------------- #
# 2. Spend ceiling + cost estimate
# --------------------------------------------------------------------------- #
def test_spend_ceiling_is_mandatory_and_stops_training(tmp_path):
    with pytest.raises(Exception, match="ceiling"):
        require_spend_ceiling(None)
    assert require_spend_ceiling(50) == 50.0

    ledger = SpentLedger.load(tmp_path / "ledger.json")
    # 1 GPU-hour on A100 = $2.69; cap $2.69 -> 100% spent -> stop flag set.
    ledger.record(gpu="A100", gpu_seconds=3600.0, label="smoke")
    st = ledger.status(cap_usd=2.69)
    assert st["spent_usd"] == pytest.approx(2.69)
    assert st["fraction_of_cap"] == pytest.approx(1.0)
    assert st["stop"] is True and st["warn"] is True
    assert ledger.would_cross(gpu="A100", extra_seconds=60.0, cap_usd=2.69) is True
    # Reloaded from disk keeps the same total (no double counting, no loss).
    assert SpentLedger.load(tmp_path / "ledger.json").spent_usd == pytest.approx(2.69)


def test_cost_estimate_uses_design_prices():
    assert GPU_HOURLY_USD == {"A100": 2.69, "H100": 4.29}
    est = estimate_training_cost(chunks=1_000_000, chunks_per_hour=100_000.0, gpu="A100")
    # 10 h compute * 1.15 overhead = 11.5 h * $2.69 = $30.935
    assert est.gpu_hours == pytest.approx(11.5)
    assert est.usd == pytest.approx(30.935)
    with pytest.raises(ValueError):
        estimate_training_cost(chunks=1, chunks_per_hour=1.0, gpu="V100")


def test_chunk_counting_from_real_universe():
    # Real monthly universe (issue #3): round-1 train window ends 2021-12-24.
    uni = Path("data/panel_v3/monthly_universe.parquet")
    if not uni.exists():  # CI checkouts without the panel still run the math
        ms = np.array([1593561600000, 1596240000000], dtype=np.int64)
    else:
        import pyarrow.parquet as pq

        ms = pq.read_table(uni, columns=["month_start_ms"]).column(0).to_numpy()
    counts = count_coin_days(ms, train_end_ms=1_640_332_800_000)  # 2021-12-24 00:00Z
    assert counts["coin_months"] > 0
    assert counts["chunks_upper_96_per_day"] > 0
    assert counts["chunks_upper_96_per_day"] == 96 * counts["coin_days_upper"]


# --------------------------------------------------------------------------- #
# 3. Smoke benchmark + no-open-app policy
# --------------------------------------------------------------------------- #
def test_smoke_benchmark_reports_chunks_per_hour():
    cfg = _cfg(size="6m")
    ds = _dataset()
    model, _st = _model_and_state(cfg)
    rep = run_smoke(model, ds, cfg, n_steps=1, warmup_steps=0)
    assert rep.chunks_per_step > 0
    assert rep.chunks_per_hour > 0
    assert np.isfinite(rep.first_loss)
    d = rep.to_dict()
    assert json.dumps(d)  # serialisable for the PR page / Modal log


def test_no_open_app_policy_is_declared():
    pol = open_app_policy()
    assert pol["left_open_apps_allowed"] is False  # type: ignore[comparison-overlap]
    assert pol["post_run_app_list_check"] is True
    assert pol["ephemeral_app_per_stage"] is True


def test_modal_app_file_declares_owner_gate_and_timeouts():
    text = (Path("research/phase18") / "modal_k2.py").read_text()
    assert "OWNER APPROVAL REQUIRED" in text
    assert "require_spend_ceiling" in text
    # Smoke is capped too, not only train: the ceiling call must appear at
    # least twice (once per GPU stage) and the smoke stage forwards it.
    assert text.count("require_spend_ceiling(") >= 2
    assert 'max_spend_usd=max_spend_usd, gpu=gpu' in text
    assert "cleanup_check" in text
    assert "modal app" in text.lower()
    # No silent GPU launch path: entrypoint only forwards explicit stages.
    assert 'stage == "smoke"' in text and 'stage == "train"' in text
    assert "LIVE_ORDERS_DISABLED" not in text  # no order surface anywhere
