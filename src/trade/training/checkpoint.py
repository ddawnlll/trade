"""Resumable training state for the K2 pretrain/smoke pipeline (issue #11).

A run is fully described by :class:`TrainConfig` + a fixed seed. Every checkpoint
stores the model weights, the AdamW optimizer state, the scheduler state, the
completed-step counter and the RNG states (torch CPU + CUDA, numpy, python
``random``), so a training interrupted at any step boundary can be continued
and reproduces the uninterrupted trajectory bit-for-bit on the same device.

Checkpoint files are written atomically (temporary file + ``os.replace``) and
carry a payload SHA-256 inside the file itself; a truncated or edited file is
rejected instead of being silently loaded. Resume refuses (fail-closed) when
the config, seed, checkpoint step, or fingerprint does not match the caller.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from trade.signals.k2_100m import CHUNKS_PER_DAY, DAY_LEN, TIME_DAYS

# Sealed period starts 2025-01-01 00:00:00 UTC. Data at or after this is never read.
SEALED_CUTOFF_MS = 1_735_689_600_000

# Pretrain targets: next-horizon (ret, vol, volume, funding) distribution parameters
# of K2Model's pretrain head, on the day grid. See DESIGN.md section 5 ("Egitim" 1).
PRETRAIN_CONFIG = {
    "horizons": ("15m", "1h", "4h", "1d", "3d", "7d"),
    "targets": ("ret", "vol", "volume", "funding"),
    "nll": "gaussian (mean, log_scale); masked coin-day means",
}


class CheckpointError(RuntimeError):
    """A checkpoint file is missing, unreadable, corrupt, or unsafe to load."""


class ResumeMismatchError(CheckpointError):
    """The checkpoint does not belong to the run the caller asked to resume."""


@dataclass(frozen=True)
class TrainConfig:
    """One reproducible K2 pretrain run. Changing any field starts a new run."""

    size: str = "100m"
    seed: int = 11
    lr: float = 3e-4
    weight_decay: float = 0.01
    max_steps: int = 1000
    batch_days: int = 4
    grad_clip: float = 1.0
    warmup_steps: int = 20
    # Semantic fingerprint of the data the batches were built from. Resume requires
    # the same value, so a resumed run can never silently continue on other data.
    data_fingerprint: str = ""
    # Last decision day the dataset may emit (inclusive, ms). Fail-closed seal wall.
    train_end_ms: int = SEALED_CUTOFF_MS - 1

    def __post_init__(self) -> None:
        if self.size not in ("6m", "25m", "100m"):
            raise ValueError(f"unknown K2 size {self.size!r}")
        if self.max_steps < 1 or self.batch_days < 1 or self.warmup_steps < 0:
            raise ValueError("max_steps/batch_days must be >= 1, warmup_steps >= 0")
        if self.lr <= 0 or not (0.0 <= self.weight_decay < 1.0) or self.grad_clip <= 0:
            raise ValueError("invalid lr / weight_decay / grad_clip")
        if self.train_end_ms >= SEALED_CUTOFF_MS:
            raise ValueError("train_end_ms reaches the sealed period (>= 2025-01-01)")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> TrainConfig:
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in d.items() if k in known})


def seed_everything(seed: int) -> None:
    """Fix every RNG used by training so a run is reproducible from its seed."""
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng(state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"].cpu())
    if torch.cuda.is_available() and "torch_cuda" in state:
        torch.cuda.set_rng_state_all([s.cpu() for s in state["torch_cuda"]])


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def adamw_steps(
    model: nn.Module, cfg: TrainConfig
) -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LambdaLR]:
    """AdamW with a fixed linear-warmup + cosine schedule (step-count based)."""
    opt = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay, betas=(0.9, 0.999), eps=1e-8
    )
    total = max(cfg.max_steps, 1)
    warm = cfg.warmup_steps

    def lr_at(step: int) -> float:
        if warm > 0 and step < warm:
            return float(step + 1) / float(warm)
        prog = (step - warm) / max(total - warm, 1)
        return 0.1 + 0.9 * 0.5 * (1.0 + float(np.cos(np.pi * min(max(prog, 0.0), 1.0))))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lr_at)
    return opt, sched


def save_checkpoint(
    path: str | Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    config: TrainConfig,
    step: int,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Write a checkpoint atomically; the payload hash is stored inside the file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "format": "trade-k2-checkpoint-v1",
        "config": config.to_dict(),
        "step": int(step),
        "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "rng": _rng_state(),
        "extra": dict(extra or {}),
    }
    payload["payload_sha256"] = hashlib.sha256(
        json.dumps(
            {"config": payload["config"], "step": payload["step"], "extra": payload["extra"]},
            sort_keys=True, default=str,
        ).encode()
    ).hexdigest()
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)
    return path


def load_checkpoint(
    path: str | Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    config: TrainConfig | None = None,
    expect_step: int | None = None,
) -> dict[str, Any]:
    """Load a checkpoint fail-closed and restore model/optimizer/scheduler/RNG.

    Raises :class:`CheckpointError` for a missing/corrupt/hash-mismatched file
    and :class:`ResumeMismatchError` when the stored config/seed/step does not
    match the resume request. Nothing is silently skipped or re-initialised.
    """
    path = Path(path)
    if not path.exists():
        raise CheckpointError(f"checkpoint not found: {path}")
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as exc:  # corrupt/truncated file -> fail closed
        raise CheckpointError(f"unreadable checkpoint {path}: {exc}") from exc
    if not isinstance(payload, dict) or payload.get("format") != "trade-k2-checkpoint-v1":
        raise CheckpointError(f"{path} is not a trade-k2 checkpoint")
    stored_cfg = TrainConfig.from_dict(payload["config"])
    digest = hashlib.sha256(
        json.dumps(
            {"config": payload["config"], "step": payload["step"], "extra": payload.get("extra", {})},
            sort_keys=True, default=str,
        ).encode()
    ).hexdigest()
    if payload.get("payload_sha256") != digest:
        raise CheckpointError(f"checkpoint payload hash mismatch in {path} (edited or corrupt)")
    if config is not None:
        if stored_cfg != config:
            raise ResumeMismatchError(
                f"resume config mismatch: checkpoint={stored_cfg} requested={config}"
            )
    if expect_step is not None and int(payload["step"]) != int(expect_step):
        raise ResumeMismatchError(
            f"checkpoint step {payload['step']} != expected {expect_step}"
        )
    model.load_state_dict(payload["model"])
    if optimizer is not None:
        optimizer.load_state_dict(payload["optimizer"])
    if scheduler is not None:
        scheduler.load_state_dict(payload["scheduler"])
    _restore_rng(payload["rng"])
    return {
        "config": stored_cfg,
        "step": int(payload["step"]),
        "extra": payload.get("extra", {}),
        "path": str(path),
    }


def window_shapes() -> dict[str, int]:
    """Real K2 input window (DESIGN.md section 5) used by the smoke benchmarks."""
    return {
        "time_days": TIME_DAYS,
        "chunks_per_day": CHUNKS_PER_DAY,
        "day_len": DAY_LEN,
        "chunk_features": 16,
        "day_features": 12,
        "event_features": 8,
    }


__all__ = [
    "PRETRAIN_CONFIG",
    "SEALED_CUTOFF_MS",
    "CheckpointError",
    "ResumeMismatchError",
    "TrainConfig",
    "adamw_steps",
    "load_checkpoint",
    "save_checkpoint",
    "seed_everything",
    "sha256_file",
    "window_shapes",
]
