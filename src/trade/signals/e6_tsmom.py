"""E6 multi-horizon volatility-normalized tanh TSMOM signal ({72, 168, 336, 720}h)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from trade.signals.base import SignalOutput


def compute_e6_at(
    panel: Any,
    t: int,
    u_idxs: np.ndarray,
    can_hold_all: np.ndarray,
) -> SignalOutput:
    """Compute exact causal E6 signal at bar ``t`` for universe indices ``u_idxs``."""
    elig = (
        panel.tradable[t, u_idxs]
        & (~panel.is_frozen[t, u_idxs])
        & np.isfinite(panel.sigma_ann[t, u_idxs])
        & np.isfinite(panel.sigma_720[t, u_idxs])
        & (panel.sigma_720[t, u_idxs] > 0.0)
        & panel.valid_72h[t, u_idxs]
        & panel.valid_168h[t, u_idxs]
        & panel.valid_336h[t, u_idxs]
        & panel.valid_720h[t, u_idxs]
        & can_hold_all[t, u_idxs]
    )
    e_idxs = u_idxs[elig]
    if len(e_idxs) == 0:
        empty_i = np.array([], dtype=np.int64)
        empty_f = np.array([], dtype=np.float64)
        return SignalOutput(empty_i, empty_f, empty_f)

    sig720 = panel.sigma_720[t, e_idxs]
    sig_ann = panel.sigma_ann[t, e_idxs]
    s = 0.25 * (
        np.tanh(panel.r_72h[t, e_idxs] / (sig720 * math.sqrt(72.0)))
        + np.tanh(panel.r_168h[t, e_idxs] / (sig720 * math.sqrt(168.0)))
        + np.tanh(panel.r_336h[t, e_idxs] / (sig720 * math.sqrt(336.0)))
        + np.tanh(panel.r_720h[t, e_idxs] / (sig720 * math.sqrt(720.0)))
    )
    return SignalOutput(e_idxs, s, sig_ann)


def compute_e6_scalar(
    r_72: float,
    r_168: float,
    r_336: float,
    r_720: float,
    sigma_720: float,
) -> float:
    """Single-symbol E6 signal helper for live paper trading."""
    if not (math.isfinite(sigma_720) and sigma_720 > 0.0):
        return float("nan")
    vals = (r_72, r_168, r_336, r_720)
    if not all(math.isfinite(v) for v in vals):
        return float("nan")
    return 0.25 * (
        math.tanh(r_72 / (sigma_720 * math.sqrt(72.0)))
        + math.tanh(r_168 / (sigma_720 * math.sqrt(168.0)))
        + math.tanh(r_336 / (sigma_720 * math.sqrt(336.0)))
        + math.tanh(r_720 / (sigma_720 * math.sqrt(720.0)))
    )


class E6TSMOMSignal:
    """Stateless E6 TSMOM signal model."""

    name: str = "e6"

    def signal_at(self, panel: Any, t: int, u_idxs: np.ndarray, can_hold_all: np.ndarray) -> SignalOutput:
        return compute_e6_at(panel, t, u_idxs, can_hold_all)
