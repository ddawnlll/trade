"""Volatility-normalized portfolio sizing and scale-invariant no-trade buffer."""

from __future__ import annotations

import numpy as np


def vol_norm_weights(
    s_vec: np.ndarray,
    sigma_ann: np.ndarray,
    cov_ann: np.ndarray,
    sigma_target: float,
    g_max: float,
) -> np.ndarray:
    """Scale raw inverse-vol signals ``s / sigma_ann`` to ``min(sigma_target / port_vol, g_max / gross)``."""
    s = np.asarray(s_vec, dtype=np.float64)
    sig = np.asarray(sigma_ann, dtype=np.float64)
    if s.size == 0:
        return np.zeros(0, dtype=np.float64)
    w_raw = s / sig
    gross_raw = float(np.sum(np.abs(w_raw)))
    if not np.isfinite(gross_raw) or gross_raw <= 1e-12:
        return np.zeros_like(w_raw)
    port_var = float(w_raw @ cov_ann @ w_raw)
    port_vol = float(np.sqrt(max(port_var, 0.0)))
    scale = min(float(sigma_target) / max(port_vol, 1e-8), float(g_max) / max(gross_raw, 1e-8))
    return w_raw * scale


def compute_no_trade_buffer(
    w_tgt: np.ndarray,
    c_rt_vec: np.ndarray,
    sigma_target: float,
    kappa_b: float = 4.0,
) -> np.ndarray:
    """Scale-invariant proportional-cost buffer ``delta_i`` (Davis-Norman / Rogers)."""
    n_act = len(w_tgt)
    if n_act == 0:
        return np.zeros(0, dtype=np.float64)
    gross_tgt = float(np.sum(np.abs(w_tgt)))
    avg_slot = max(gross_tgt, 0.05) / float(n_act)
    c_rt = np.maximum(np.asarray(c_rt_vec, dtype=np.float64), 0.0)
    mult = np.clip(float(kappa_b) * (c_rt ** (1.0 / 3.0)) * (float(sigma_target) ** (2.0 / 3.0)), 0.10, 0.40)
    return avg_slot * mult


def apply_exec_slice(
    w_prev: np.ndarray,
    w_tgt: np.ndarray,
    frac: float,
    active_mask: np.ndarray,
) -> np.ndarray:
    """Slice non-forced rebalance deltas: execute ``frac`` of (w_tgt - w_prev) today (Phase 15 Step 3).

    Only entries where ``active_mask`` is True move (partially) toward target; all other
    entries keep their target weight untouched. ``frac=1`` is the identity (legacy behavior).
    Forced exits/flips are excluded by the caller via the mask, so risk exits stay immediate.
    """
    prev = np.asarray(w_prev, dtype=np.float64)
    tgt = np.asarray(w_tgt, dtype=np.float64)
    if frac >= 1.0:
        return tgt.copy()
    out = tgt.copy()
    act = np.asarray(active_mask, dtype=bool)
    out[act] = prev[act] + float(frac) * (tgt[act] - prev[act])
    return out
