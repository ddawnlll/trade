"""Signal interface dataclasses."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class SignalOutput:
    """Bar-t causal signals in [-1, 1] for eligible coins."""

    idxs: np.ndarray       # int64 global symbol indices
    signals: np.ndarray    # float64 values in [-1, 1]
    sigma_ann: np.ndarray          # float64 annualized volatility per coin
    risk_mult: float = 1.0         # optional causal portfolio vol multiplier
    band_mult: float = 1.0         # optional causal no-trade buffer multiplier [0.50, 2.00]
    sl_atr_mult: float | None = None  # optional causal catastrophe stop ATR multiple [6.0, 14.0]


class SignalModel(Protocol):
    """Protocol implemented by all strictly-causal trading signals."""

    name: str

    def signal_at(self, panel: object, t: int, u_idxs: np.ndarray, can_hold_all: np.ndarray) -> SignalOutput:
        """Compute causal signal strictly from observations <= bar t close."""
        ...
