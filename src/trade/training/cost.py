"""Spend ceiling and full-training cost estimate for the Modal pipeline (#11).

Modal prices below are the DESIGN.md section 8 values (2026-12-27): A100 80 GB
$2.69/h and H100 $4.29/h. The ceiling logic never looks at any bill it cannot
measure: every run appends its measured GPU-seconds to a local JSON ledger,
and training stops itself when the next step would cross the ceiling (or the
warning fraction of it). A ceiling of ``None`` is rejected: a GPU run without
a spend ceiling cannot start.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

GPU_HOURLY_USD: dict[str, float] = {"A100": 2.69, "H100": 4.29}
SPEND_STOP_FRACTION = 0.90          # stop for real at 90% of the ceiling
SPEND_WARN_FRACTION = 0.75          # warn at 75%
COST_CAP_USD = 50.0                 # DESIGN.md stop 2 ceiling (total)


class SpendCeilingError(RuntimeError):
    """Raised before a GPU run starts when no spend ceiling is configured."""


@dataclass(frozen=True)
class CostEstimate:
    gpu: str
    hourly_usd: float
    chunks: int                 # measured-throughput estimate inputs (full corpus)
    chunks_per_hour: float
    gpu_hours: float
    usd: float
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "gpu": self.gpu,
            "hourly_usd": self.hourly_usd,
            "chunks": int(self.chunks),
            "chunks_per_hour": float(self.chunks_per_hour),
            "gpu_hours": float(self.gpu_hours),
            "usd": float(self.usd),
            "note": self.note,
        }


def estimate_training_cost(
    *,
    chunks: int,
    chunks_per_hour: float,
    gpu: str = "A100",
    epochs: float = 1.0,
    overhead_fraction: float = 0.15,
) -> CostEstimate:
    """Full-training cost from a measured chunk throughput on one GPU class.

    ``overhead_fraction`` covers image build, data staging and checkpoint
    writes around the pure compute time; it is stated, never hidden.
    """
    g = str(gpu).upper()
    if g not in GPU_HOURLY_USD:
        raise ValueError(f"unknown GPU {gpu!r}; expected one of {sorted(GPU_HOURLY_USD)}")
    if chunks < 0 or chunks_per_hour <= 0 or epochs <= 0:
        raise ValueError("chunks >= 0, chunks_per_hour > 0 and epochs > 0 required")
    total_chunks = float(chunks) * float(epochs)
    hours = total_chunks / float(chunks_per_hour) * (1.0 + float(overhead_fraction))
    return CostEstimate(
        gpu=g,
        hourly_usd=GPU_HOURLY_USD[g],
        chunks=int(round(total_chunks)),
        chunks_per_hour=float(chunks_per_hour),
        gpu_hours=hours,
        usd=hours * GPU_HOURLY_USD[g],
        note=(
            f"{epochs:g} epoch(s) over {chunks:,} chunks at {chunks_per_hour:,.0f} chunks/h, "
            f"+{overhead_fraction:.0%} overhead; price from DESIGN.md sec.8."
        ),
    )


@dataclass
class SpentLedger:
    """Append-only local record of measured GPU seconds per run."""

    path: Path | None = None
    entries: list[dict[str, Any]] = field(default_factory=list)

    @classmethod
    def load(cls, path: str | Path | None) -> SpentLedger:
        if path is None:
            return cls(path=None)
        p = Path(path)
        if not p.exists():
            return cls(path=p)
        data = json.loads(p.read_text())
        return cls(path=p, entries=list(data.get("entries", [])))

    def save(self) -> None:
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(self.path.suffix + ".tmp")
            tmp.write_text(json.dumps({"entries": self.entries}, indent=1))
            tmp.replace(self.path)

    @property
    def spent_usd(self) -> float:
        return float(sum(float(e["usd"]) for e in self.entries))

    def record(self, *, gpu: str, gpu_seconds: float, label: str = "") -> dict[str, Any]:
        g = str(gpu).upper()
        if g not in GPU_HOURLY_USD:
            raise ValueError(f"unknown GPU {gpu!r}")
        if gpu_seconds < 0:
            raise ValueError("gpu_seconds must be >= 0")
        entry = {
            "gpu": g,
            "gpu_seconds": float(gpu_seconds),
            "usd": float(gpu_seconds) * GPU_HOURLY_USD[g] / 3600.0,
            "label": label,
            "recorded_wall_s": round(time.time(), 1),
        }
        self.entries.append(entry)
        self.save()
        return entry

    def would_cross(self, *, gpu: str, extra_seconds: float, cap_usd: float) -> bool:
        g = str(gpu).upper()
        extra_usd = float(extra_seconds) * GPU_HOURLY_USD[g] / 3600.0
        return self.spent_usd + extra_usd > float(cap_usd)

    def status(self, *, cap_usd: float) -> dict[str, Any]:
        cap = float(cap_usd)
        spent = self.spent_usd
        frac = spent / cap if cap > 0 else float("inf")
        return {
            "cap_usd": cap,
            "spent_usd": spent,
            "fraction_of_cap": frac,
            "warn": bool(frac >= SPEND_WARN_FRACTION),
            "stop": bool(frac >= SPEND_STOP_FRACTION),
            "entries": len(self.entries),
        }


def require_spend_ceiling(cap_usd: float | None) -> float:
    """Fail closed: a GPU run without an explicit positive ceiling cannot start."""
    if cap_usd is None or float(cap_usd) <= 0:
        raise SpendCeilingError(
            "no spend ceiling configured: pass --max-spend-usd (DESIGN.md stop: 50 USD total)"
        )
    return float(cap_usd)


def open_app_policy() -> dict[str, Any]:
    """How the pipeline guarantees no Modal app is left open after a run.

    The real guard lives in ``modal_k2.py``: one ephemeral ``modal run`` per
    stage, ``timeout`` on every function, checkpoints on a persistent Volume,
    and a final ``modal app list`` check. This function only declares the
    contract so both the app and the tests read the same words.
    """
    return {
        "ephemeral_app_per_stage": True,
        "function_timeouts_seconds": {"smoke": 1800, "train": 24 * 3600, "cleanup_check": 300},
        "persistent_volume_for_checkpoints": "trade-phase18-k2",
        "post_run_app_list_check": True,
        "left_open_apps_allowed": False,
    }


__all__ = [
    "COST_CAP_USD",
    "GPU_HOURLY_USD",
    "SPEND_STOP_FRACTION",
    "SPEND_WARN_FRACTION",
    "CostEstimate",
    "SpendCeilingError",
    "SpentLedger",
    "estimate_training_cost",
    "open_app_policy",
    "require_spend_ceiling",
]
