"""External UTC daily-loss circuit breaker strictly outside any signal model."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

MS_PER_UTC_DAY: int = 86_400_000


class DailyLossBreaker:
    """Halts all trading for the rest of the UTC day if equity drops >= ``limit_frac``."""

    def __init__(self, limit_frac: float = 0.25, manual_reset_required: bool = False) -> None:
        if not math.isfinite(limit_frac) or not (0.0 < limit_frac < 1.0):
            raise ValueError(f"limit_frac must be in (0, 1), got {limit_frac!r}")
        self.limit_frac: float = float(limit_frac)
        self.manual_reset_required: bool = bool(manual_reset_required)
        self.current_day_id: int | None = None
        self.day_start_equity: float | None = None
        self.halted_today: bool = False
        self.trip_events: list[dict[str, Any]] = []

    def reset_manual(self, new_equity: float | None = None) -> None:
        """Manually clear a halted state."""
        self.halted_today = False
        if new_equity is not None:
            if not math.isfinite(new_equity) or new_equity <= 0.0:
                raise ValueError(f"new_equity must be finite and > 0, got {new_equity!r}")
            self.day_start_equity = float(new_equity)

    def update(self, ts_ms: int, equity_usdt: float) -> bool:
        """Update breaker with UTC ms timestamp and equity; return True if halted."""
        day_id = int(ts_ms) // MS_PER_UTC_DAY
        eq = float(equity_usdt)
        if not math.isfinite(eq):
            self.halted_today = True
            return True

        # RT-P7-01 FIX: Check drawdown against the active day_start_equity BEFORE
        # rolling the anchor forward at 00:00 UTC so 23:00Z -> 00:00Z crashes cannot bypass the breaker.
        tripped_on_rollover = False
        if self.day_start_equity is not None:
            threshold = self.day_start_equity * (1.0 - self.limit_frac)
            if not self.halted_today and eq <= threshold:
                self.halted_today = True
                dd = (
                    (self.day_start_equity - eq) / self.day_start_equity
                    if self.day_start_equity > 0.0
                    else 1.0
                )
                self.trip_events.append(
                    {
                        "day_id": day_id,
                        "ts_ms": int(ts_ms),
                        "day_start_equity": self.day_start_equity,
                        "trip_equity": eq,
                        "drawdown_frac": dd,
                    }
                )
                if self.current_day_id is not None and day_id != self.current_day_id:
                    tripped_on_rollover = True

        if self.current_day_id is None or day_id != self.current_day_id:
            self.current_day_id = day_id
            self.day_start_equity = eq
            if not self.manual_reset_required and not tripped_on_rollover:
                self.halted_today = False
        return self.halted_today

    def apply(self, ts_ms: int, equity_usdt: float, proposed_positions: np.ndarray) -> np.ndarray:
        """Zero out proposed positions when halted."""
        halted = self.update(ts_ms, equity_usdt)
        pos = np.asarray(proposed_positions, dtype=np.float64)
        return np.zeros_like(pos, dtype=np.float64) if halted else pos.copy()

    def to_dict(self) -> dict[str, Any]:
        return {
            "limit_frac": self.limit_frac,
            "manual_reset_required": self.manual_reset_required,
            "current_day_id": self.current_day_id,
            "day_start_equity": self.day_start_equity,
            "halted_today": self.halted_today,
            "trip_events": list(self.trip_events),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DailyLossBreaker":
        br = cls(
            limit_frac=float(data.get("limit_frac", 0.25)),
            manual_reset_required=bool(data.get("manual_reset_required", False)),
        )
        br.current_day_id = data.get("current_day_id")
        br.day_start_equity = data.get("day_start_equity")
        br.halted_today = bool(data.get("halted_today", False))
        br.trip_events = list(data.get("trip_events", []))
        return br
