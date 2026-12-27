"""Phase 13 meta-labeling gate wrapper: zero base signals whose episode win-probability is too low.

The gate probability matrix ``prob (D, N)`` and the locked threshold ``thr`` are produced by the
Phase 13 training run (pretrain-internal val only) and stored in an NPZ artifact with keys
``prob``, ``day_ts_ms``, optional ``symbols`` and optional scalar ``thr``. Direction and magnitude
of base signals are never changed — gated trades become exactly 0.0 (abstention), mirroring
``HouseRuleSignal`` semantics but with a learned, episode-level gate instead of a fixed ``|s|`` cut.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from trade.signals.base import SignalModel, SignalOutput


class MetaGatedSignal:
    """Wrap a base SignalModel with a learned per-(day, coin) abstention gate from an NPZ artifact."""

    def __init__(
        self,
        base_model: SignalModel,
        *,
        npz_path: str | Path,
        prob_key: str = "prob",
        threshold: float | None = None,
        name: str = "meta13_gated",
    ) -> None:
        self.base_model = base_model
        self.name = name
        data = np.load(npz_path, allow_pickle=False)
        self._prob = np.asarray(data[prob_key], dtype=np.float64)
        self._ts_to_row = {int(ts): i for i, ts in enumerate(data["day_ts_ms"])}
        self._sym_to_col: dict[str, int] | None = (
            {str(s): i for i, s in enumerate(data["symbols"])} if "symbols" in data else None
        )
        if threshold is not None:
            self.threshold = float(threshold)
        elif "thr" in data:
            self.threshold = float(np.asarray(data["thr"]).reshape(-1)[0])
        else:
            self.threshold = 0.50

    def signal_at(self, panel: Any, t: int, u_idxs: np.ndarray, can_hold_all: np.ndarray) -> SignalOutput:
        base = self.base_model.signal_at(panel, t, u_idxs, can_hold_all)
        if len(base.idxs) == 0:
            return base
        row = self._ts_to_row.get(int(panel.ts_ms[t]))
        if row is None:
            return SignalOutput(base.idxs, np.zeros(len(base.idxs), dtype=np.float64), base.sigma_ann,
                                risk_mult=base.risk_mult, band_mult=base.band_mult, sl_atr_mult=base.sl_atr_mult)
        out = np.array(base.signals, dtype=np.float64, copy=True)
        for k, g in enumerate(base.idxs):
            g_int = int(g)
            col = self._sym_to_col.get(panel.symbols[g_int], -1) if self._sym_to_col is not None else g_int
            if 0 <= col < self._prob.shape[1]:
                p = float(self._prob[row, col])
                if not (math.isfinite(p) and p >= self.threshold):
                    out[k] = 0.0
        return SignalOutput(base.idxs, out, base.sigma_ann,
                            risk_mult=base.risk_mult, band_mult=base.band_mult, sl_atr_mult=base.sl_atr_mult)


__all__ = ["MetaGatedSignal"]
