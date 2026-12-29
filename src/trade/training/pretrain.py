"""K2 pretrain training loop + smoke benchmark for the K2 pipeline (issue #11).

The loop trains K2Model's pretrain head (next-horizon return/vol/volume/
funding distributions, DESIGN.md section 5.1) with a Gaussian NLL on observed
coin-days. It is dataset-agnostic: any object returning ``PretrainBatch`` works.
Each step consumes fixed-size day batches; ``train_steps`` is the one place
where resume semantics live:

* step counter, optimizer, scheduler and all RNGs are restored from the
  checkpoint before the first resumed step (see ``checkpoint.py``);
* batches come from a seeded generator keyed by (seed, step), so the resumed
  step sees exactly the batch the uninterrupted run would have seen;
* ``stop_at_step`` lets a caller interrupt after N steps and later resume --
  the tests prove the interrupted+resumed trajectory equals the straight one.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np
import torch
import torch.nn as nn

from trade.signals.k2_100m import PRETRAIN_HORIZONS, PRETRAIN_TARGETS, K2Model
from trade.training.checkpoint import SEALED_CUTOFF_MS, TrainConfig, adamw_steps, seed_everything

N_HORIZONS = len(PRETRAIN_HORIZONS)   # 6
N_TARGETS = len(PRETRAIN_TARGETS)     # 4
DIST_PARAMS = 2                       # (mean, log_scale)


@dataclass(frozen=True)
class PretrainBatch:
    """One K2 input batch plus the pretrain targets on the same day grid."""

    chunk_x: torch.Tensor
    chunk_obs: torch.Tensor
    day_x: torch.Tensor
    day_obs: torch.Tensor
    event_x: torch.Tensor
    event_obs: torch.Tensor
    # (B, D, N, H, T) future values; NaN where the target is unobservable.
    target: torch.Tensor

    def to(self, device: torch.device) -> PretrainBatch:
        return PretrainBatch(
            chunk_x=self.chunk_x.to(device), chunk_obs=self.chunk_obs.to(device),
            day_x=self.day_x.to(device), day_obs=self.day_obs.to(device),
            event_x=self.event_x.to(device), event_obs=self.event_obs.to(device),
            target=self.target.to(device),
        )

    @property
    def chunks(self) -> int:
        """15-min chunks in this batch (all coins), the throughput unit."""
        cx = self.chunk_x
        return int(cx.numel() // max(cx.shape[-1], 1))

    @property
    def coin_days(self) -> int:
        return int(self.day_obs.sum().item())

    def inputs(self) -> dict[str, torch.Tensor]:
        return {
            "chunk_x": self.chunk_x, "chunk_obs": self.chunk_obs,
            "day_x": self.day_x, "day_obs": self.day_obs,
            "event_x": self.event_x, "event_obs": self.event_obs,
        }


class PretrainDataset(Protocol):
    """Seeded batch source. ``batch_at(step)`` must be a pure function of step."""

    def batch_at(self, step: int) -> PretrainBatch: ...


@dataclass
class TensorPretrainDataset:
    """In-memory pretrain dataset: fixed tensors, seeded step -> batch mapping.

    Batches are drawn with a generator seeded by ``(seed, step)`` so resuming
    at step k reproduces the uninterrupted run's batch k exactly, with no
    hidden iterator state to restore.
    """

    seed: int
    chunk_x: torch.Tensor
    chunk_obs: torch.Tensor
    day_x: torch.Tensor
    day_obs: torch.Tensor
    event_x: torch.Tensor
    event_obs: torch.Tensor
    target: torch.Tensor
    batch_days: int = 4
    decision_day_ms: np.ndarray | None = None  # (B_total,) day timestamps of rows

    def __post_init__(self) -> None:
        B = int(self.chunk_x.shape[0])
        if not (self.chunk_obs.shape[0] == self.day_x.shape[0] == self.event_x.shape[0] == self.target.shape[0] == B):
            raise ValueError("all tensors must share the leading row axis")
        if self.decision_day_ms is not None:
            if int(self.decision_day_ms.shape[0]) != B:
                raise ValueError("decision_day_ms length must match the row axis")
            if B and int(np.max(self.decision_day_ms)) >= SEALED_CUTOFF_MS:
                raise ValueError("dataset contains sealed data (>= 2025-01-01)")
        if self.batch_days < 1:
            raise ValueError("batch_days must be >= 1")

    @property
    def n_rows(self) -> int:
        return int(self.chunk_x.shape[0])

    def batch_at(self, step: int) -> PretrainBatch:
        g = torch.Generator().manual_seed(int(self.seed) * 1_000_003 + int(step))
        idx = torch.randint(0, self.n_rows, (self.batch_days,), generator=g)
        return PretrainBatch(
            chunk_x=self.chunk_x[idx], chunk_obs=self.chunk_obs[idx],
            day_x=self.day_x[idx], day_obs=self.day_obs[idx],
            event_x=self.event_x[idx], event_obs=self.event_obs[idx],
            target=self.target[idx],
        )


def gaussian_nll(
    pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    """Masked Gaussian NLL of the pretrain head.

    ``pred`` ``(B,D,N,H,T,2)`` = (mean, log_scale); ``target`` ``(B,D,N,H,T)``;
    ``mask`` ``(B,D,N,H,T)`` float 0/1 (observed coin-day-horizon-target cells).
    Mean over masked cells.
    """
    mean = pred[..., 0]
    log_scale = pred[..., 1].clamp(-7.0, 3.0)
    var = torch.exp(2.0 * log_scale)
    nll = 0.5 * (((target - mean) ** 2) / var + 2.0 * log_scale)
    m = mask.to(nll.dtype)
    denom = m.sum().clamp(min=1.0)
    return (nll * m).sum() / denom


def pretrain_loss(model: K2Model, batch: PretrainBatch) -> torch.Tensor:
    out = model(**batch.inputs())
    finite = torch.isfinite(batch.target)
    # day_obs is (B,N,D); pretrain/target are (B,D,N,H,T): transpose to (B,D,N,1,1).
    obs_bdn = batch.day_obs.to(torch.bool).permute(0, 2, 1).unsqueeze(-1).unsqueeze(-1)
    m = (obs_bdn & finite).to(out["pretrain"].dtype)
    tgt = torch.where(finite, batch.target, torch.zeros_like(batch.target))
    return gaussian_nll(out["pretrain"], tgt, m)


def count_coin_days(universe_month_ms: np.ndarray, train_end_ms: int) -> dict[str, Any]:
    """Chunk/coin-day counts for a training window from the monthly universe.

    ``universe_month_ms``: month_start_ms of every coin-month in the universe
    (monthly_universe.parquet). A coin-month counts toward training when its
    month starts on/before ``train_end_ms``; chunks assume 96/day every day of
    the month (an upper-bound planning number, stated as such).
    """
    ms = np.asarray(universe_month_ms, dtype=np.int64)
    if ms.size == 0:
        raise ValueError("empty universe")
    in_win = ms[ms <= int(train_end_ms)]
    uniq = np.unique(ms)
    days = {}
    for i, m in enumerate(uniq):
        nxt = uniq[i + 1] if i + 1 < len(uniq) else int(m) + 31 * 86_400_000
        days[int(m)] = int(round((int(nxt) - int(m)) / 86_400_000))
    chunks = int(sum(96 * days[int(m)] for m in in_win))
    return {
        "coin_months": int(in_win.size),
        "coin_days_upper": int(sum(days[int(m)] for m in in_win)),
        "chunks_upper_96_per_day": chunks,
        "train_end_ms": int(train_end_ms),
        "note": "upper bound: 96 chunks/coin-day, no missing-minute deduction",
    }


@dataclass
class TrainState:
    """Live training state; ``state_dict`` round-trips through checkpoints."""

    model: K2Model
    opt: torch.optim.Optimizer
    sched: torch.optim.lr_scheduler.LRScheduler
    step: int = 0
    losses: list[float] = field(default_factory=list)

    def checkpoint_kwargs(self) -> dict[str, Any]:
        return {"model": self.model, "optimizer": self.opt, "scheduler": self.sched, "step": self.step}


def make_state(model: K2Model, cfg: TrainConfig) -> TrainState:
    """Fresh state: seed everything, then build optimizer/scheduler on the model.

    The model must already be built under the same seed (``build_k2_model``
    after ``seed_everything(cfg.seed)``); ``make_state`` re-seeds so the
    training RNG stream starts identically in every run, straight or resumed.
    """
    seed_everything(cfg.seed)
    opt, sched = adamw_steps(model, cfg)
    return TrainState(model=model, opt=opt, sched=sched)


def restore_into(
    state: TrainState, cfg: TrainConfig, info: dict[str, Any]
) -> TrainState:
    """Re-seed then load checkpoint weights/opt/sched/RNG into ``state``.

    ``load_checkpoint`` already restored the RNG states stored in the file;
    calling ``restore_into`` after constructing a fresh state with the same
    config therefore reproduces the interrupted trajectory exactly.
    """
    if info["config"] != cfg:
        raise ValueError("checkpoint config does not match the resume config")
    state.step = int(info["step"])
    return state


def train_steps(
    model: K2Model,
    dataset: PretrainDataset,
    cfg: TrainConfig,
    *,
    n_steps: int,
    state: TrainState | None = None,
    device: torch.device | None = None,
    on_step: Any = None,
) -> TrainState:
    """Run ``n_steps`` optimizer steps from ``state`` (fresh at step 0 by default).

    ``on_step(state)`` is called after each step (used for spend-cap checks and
    checkpoint writes in the caller, never inside this function).
    """
    if n_steps < 0:
        raise ValueError("n_steps must be >= 0")
    dev = device or torch.device("cpu")
    st = state if state is not None else make_state(model, cfg)
    model.to(dev)
    model.train()
    for _ in range(n_steps):
        batch = dataset.batch_at(st.step).to(dev)
        st.opt.zero_grad(set_to_none=True)
        loss = pretrain_loss(model, batch)
        if not bool(torch.isfinite(loss.detach()).item()):
            raise FloatingPointError(f"non-finite pretrain loss at step {st.step}: {float(loss.detach())}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        st.opt.step()
        st.sched.step()
        st.step += 1
        st.losses.append(float(loss.detach().item()))
        if on_step is not None:
            on_step(st)
    return st


def train_until(
    model: K2Model,
    dataset: PretrainDataset,
    cfg: TrainConfig,
    *,
    stop_at_step: int,
    state: TrainState | None = None,
    device: torch.device | None = None,
) -> TrainState:
    """Train until ``stop_at_step`` (exclusive resume point for interruption tests)."""
    st = state if state is not None else make_state(model, cfg)
    if stop_at_step < st.step:
        raise ValueError(f"stop_at_step={stop_at_step} < current step {st.step}")
    return train_steps(model, dataset, cfg, n_steps=stop_at_step - st.step, state=st, device=device)


@dataclass(frozen=True)
class PretrainSmokeReport:
    size: str
    device: str
    steps: int
    seconds: float
    chunks_per_step: int
    chunks_per_second: float
    chunks_per_hour: float
    peak_memory_mb: float
    params: int
    first_loss: float
    last_loss: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "size": self.size, "device": self.device, "steps": int(self.steps),
            "seconds": float(self.seconds), "chunks_per_step": int(self.chunks_per_step),
            "chunks_per_second": float(self.chunks_per_second),
            "chunks_per_hour": float(self.chunks_per_hour),
            "peak_memory_mb": float(self.peak_memory_mb),
            "params": int(self.params),
            "first_loss": float(self.first_loss), "last_loss": float(self.last_loss),
        }


def run_smoke(
    model: K2Model,
    dataset: PretrainDataset,
    cfg: TrainConfig,
    *,
    n_steps: int = 3,
    device: torch.device | None = None,
    warmup_steps: int = 1,
) -> PretrainSmokeReport:
    """Timed forward+backward+step benchmark on ``dataset`` batches (real loop)."""
    dev = device or torch.device("cpu")
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    st = make_state(model, cfg)
    model.to(dev)
    chunks_per_step = dataset.batch_at(0).chunks
    for _ in range(max(warmup_steps, 0)):  # untimed warmup
        train_steps(model, dataset, cfg, n_steps=1, state=st, device=dev)
    t0 = time.perf_counter()
    losses_before = len(st.losses)
    train_steps(model, dataset, cfg, n_steps=n_steps, state=st, device=dev)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    secs = time.perf_counter() - t0
    peak = 0.0
    if dev.type == "cuda":
        peak = float(torch.cuda.max_memory_allocated(dev)) / (1024.0**2)
    timed_losses = st.losses[losses_before:]
    cps = chunks_per_step * n_steps / secs if secs > 0 else 0.0
    return PretrainSmokeReport(
        size=cfg.size, device=str(dev), steps=int(n_steps), seconds=float(secs),
        chunks_per_step=int(chunks_per_step),
        chunks_per_second=float(cps), chunks_per_hour=float(cps * 3600.0),
        peak_memory_mb=float(peak),
        params=int(sum(p.numel() for p in model.parameters())),
        first_loss=float(timed_losses[0]) if timed_losses else float("nan"),
        last_loss=float(timed_losses[-1]) if timed_losses else float("nan"),
    )


__all__ = [
    "DIST_PARAMS",
    "N_HORIZONS",
    "N_TARGETS",
    "PretrainBatch",
    "PretrainDataset",
    "PretrainSmokeReport",
    "TensorPretrainDataset",
    "TrainState",
    "count_coin_days",
    "gaussian_nll",
    "make_state",
    "pretrain_loss",
    "restore_into",
    "run_smoke",
    "train_steps",
    "train_until",
]
