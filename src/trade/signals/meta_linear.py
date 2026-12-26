"""M5_lin8: 8-parameter zero-intercept VolNorm-aligned direct L_log linear meta-factor model."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from trade.config import DEFAULT_M5_WEIGHTS
from trade.signals.base import SignalOutput
from trade.signals.factors import CORE_FACTOR_NAMES, NUM_CORE_FACTORS, build_daily_features_12

DAILY_VOL_TARGET_1X: float = 0.12 / math.sqrt(365.0)


def volnorm_llog_loss(
    signals: torch.Tensor,
    sigma_ann: torch.Tensor,
    ret_24h: torch.Tensor,
    fund_24h: torch.Tensor,
    cost_1w: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    daily_sigma_target: float = DAILY_VOL_TARGET_1X,
    g_max: float = 1.0,
    m_cost: float = 2.0,
    eps_c: float = 1e-4,
    lambda_var: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable VolNorm-scaled direct net-of-cost log-growth loss over contiguous days.

    All input tensors have shape ``(T_chunk, N)`` where consecutive rows MUST be 1 day apart.
    ``m_cost`` scales the 1-way taker cost penalty inside the smoothed turnover term
    (default ``2.0`` = conservative 2x cost regularization matching Phase 7 training).
    Returns ``(loss, mean_daily_log_r)``.
    """
    m = valid_mask.to(signals.dtype)
    sig_safe = torch.clamp(sigma_ann, min=0.10)
    w_raw = (signals / sig_safe) * m
    sigma_d = sig_safe / math.sqrt(365.0)

    port_vol = torch.sqrt(torch.sum((w_raw * sigma_d) ** 2, dim=1, keepdim=True) + 1e-12)
    gross_raw = torch.sum(torch.abs(w_raw), dim=1, keepdim=True) + 1e-12
    scale = torch.minimum(daily_sigma_target / port_vol, g_max / gross_raw)
    a = w_raw * scale  # (T, N)

    gross_pnl = torch.sum(a * (ret_24h - fund_24h) * m, dim=1)
    # Turnover strictly between consecutive days inside contiguous chunk
    if a.size(0) >= 2:
        da = a[1:] - a[:-1]
        turn_cost = torch.sum(m_cost * cost_1w[1:] * torch.sqrt(da * da + eps_c * eps_c), dim=1)
        net_r = gross_pnl[1:] - turn_cost
    else:
        net_r = gross_pnl

    net_r_safe = torch.clamp(net_r, min=-0.95)
    log_r = torch.log1p(net_r_safe)
    mean_log_r = torch.mean(log_r)
    var_r = torch.var(net_r_safe, unbiased=False) if net_r_safe.numel() >= 2 else torch.tensor(0.0, device=signals.device)
    loss = -mean_log_r + 0.5 * lambda_var * var_r
    return loss, mean_log_r


class LinearMetaFactorPolicy(nn.Module):
    """8-parameter zero-intercept linear factor policy initialized at E6."""

    def __init__(self, n_factors: int = NUM_CORE_FACTORS) -> None:
        super().__init__()
        init_w = torch.zeros(n_factors, dtype=torch.float32)
        init_w[0] = 1.0  # s_E6 anchor
        self.weight = nn.Parameter(init_w)

    def forward(self, x_core: torch.Tensor) -> torch.Tensor:
        return torch.tanh(torch.matmul(x_core, self.weight))


def compute_daily_labels_and_costs(panel: Any, day_idxs: np.ndarray) -> dict[str, np.ndarray]:
    """Compute realized 24h p_bar_5m log returns, 24h funding drag, and 1-way 1x taker cost.

    Strictly marks labels NaN when ``t + 24`` exits same epoch or lacks valid ``p_bar_5m``.
    """
    d_len = len(day_idxs)
    n_sym = len(panel.symbols)
    ret_24h = np.full((d_len, n_sym), np.nan, dtype=np.float64)
    fund_24h = np.full((d_len, n_sym), np.nan, dtype=np.float64)
    cost_1w = np.full((d_len, n_sym), 0.00125, dtype=np.float64)
    label_end_ms = np.full(d_len, -1, dtype=np.int64)
    t_len = len(panel.ts_ms)

    for di, t_np in enumerate(day_idxs):
        t = int(t_np)
        t_end = t + 24
        if t_end >= t_len:
            continue
        label_end_ms[di] = int(panel.ts_ms[t_end]) + 5 * 60_000  # p_bar_5m closes at +5m
        p0 = panel.p_fill[t]
        p1 = panel.p_fill[t_end]
        same_ep = (panel.contract_epoch[t] >= 0) & (panel.contract_epoch[t] == panel.contract_epoch[t_end])
        ok = same_ep & np.isfinite(p0) & (p0 > 0.0) & np.isfinite(p1) & (p1 > 0.0) & (~panel.is_frozen[t]) & (~panel.is_frozen[t_end])
        with np.errstate(divide="ignore", invalid="ignore"):
            ret_24h[di] = np.where(ok, np.log(p1 / p0), np.nan)
        # Sum settled funding strictly inside (t, t + 24]
        f_slice = np.where(panel.funding_settles[t + 1 : t_end + 1] & np.isfinite(panel.funding_event_rate[t + 1 : t_end + 1]), panel.funding_event_rate[t + 1 : t_end + 1], 0.0)
        fund_24h[di] = np.where(ok, np.sum(f_slice, axis=0), np.nan)

        hs = np.where(np.isfinite(panel.tier_half_spread_bps[t]), panel.tier_half_spread_bps[t], 2.0)
        bs = np.where(np.isfinite(panel.tier_base_slip_bps[t]), panel.tier_base_slip_bps[t], 2.0)
        s7 = np.where(np.isfinite(panel.sigma_720[t]), panel.sigma_720[t], 0.0)
        cost_1w[di] = 0.0005 + (hs + bs) * 1e-4 + 0.05 * s7

    return {
        "ret_24h": ret_24h,
        "fund_24h": fund_24h,
        "cost_1w": cost_1w,
        "label_end_ms": label_end_ms,
    }


def train_m5_linear(
    x_core_daily: np.ndarray,
    sigma_ann_daily: np.ndarray,
    top30_daily: np.ndarray,
    labels: dict[str, np.ndarray],
    pretrain_day_indices: np.ndarray,
    *,
    epochs: int = 30,
    lr: float = 2e-2,
    shrinkage: float = 0.02,
    seed: int = 20260701,
) -> dict[str, Any]:
    """Train 8-param zero-intercept M5_lin8 strictly on Pre-training daily panels."""
    if shrinkage < 0.0:
        raise ValueError(f"shrinkage must be >= 0.0, got {shrinkage}")
    torch.manual_seed(seed)
    idx = np.asarray(pretrain_day_indices, dtype=np.int64)
    # Require contiguous Pre-training day indices
    assert np.all(np.diff(idx) == 1), "M5 training indices must be contiguous daily bars."

    xc = x_core_daily[idx]  # (D_pre, N, 8)
    sa = sigma_ann_daily[idx]
    r24 = labels["ret_24h"][idx]
    f24 = labels["fund_24h"][idx]
    c1w = labels["cost_1w"][idx]
    valid = (
        top30_daily[idx]
        & np.all(np.isfinite(xc), axis=2)
        & np.isfinite(sa) & (sa > 0.0)
        & np.isfinite(r24) & np.isfinite(f24)
    )
    xc_t = torch.from_numpy(np.where(valid[:, :, None], xc, 0.0).astype(np.float32))
    sa_t = torch.from_numpy(np.where(valid, sa, 1.0).astype(np.float32))
    r24_t = torch.from_numpy(np.where(valid, r24, 0.0).astype(np.float32))
    f24_t = torch.from_numpy(np.where(valid, f24, 0.0).astype(np.float32))
    c1w_t = torch.from_numpy(np.where(np.isfinite(c1w), c1w, 0.00125).astype(np.float32))
    v_t = torch.from_numpy(valid)

    model = LinearMetaFactorPolicy(NUM_CORE_FACTORS)
    w_e6 = torch.zeros(NUM_CORE_FACTORS, dtype=torch.float32)
    w_e6[0] = 1.0
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    loss_hist: list[float] = []

    for _ in range(epochs):
        opt.zero_grad()
        sig = model(xc_t)
        loss_obj, _ = volnorm_llog_loss(
            sig, sa_t, r24_t, f24_t, c1w_t, v_t, m_cost=2.0, eps_c=1e-4, lambda_var=0.5
        )
        reg = shrinkage * torch.sum((model.weight - w_e6) ** 2)
        loss = loss_obj + reg
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        loss_hist.append(float(loss.item()))

    w_np = model.weight.detach().cpu().numpy().astype(np.float64)
    with torch.no_grad():
        s_all = model(torch.from_numpy(np.where(np.isfinite(x_core_daily), x_core_daily, 0.0).astype(np.float32))).numpy().astype(np.float64)
    all_ok = np.all(np.isfinite(x_core_daily), axis=2)
    s_all = np.where(all_ok, s_all, np.nan)
    return {
        "weights": {name: float(w_np[i]) for i, name in enumerate(CORE_FACTOR_NAMES)},
        "weights_vec": [float(v) for v in w_np],
        "shrinkage": float(shrinkage),
        "loss_history": loss_hist,
        "daily_signals": s_all,
        "n_train_days": int(len(idx)),
        "n_valid_coin_days": int(np.sum(valid)),
    }


class M5LinearSignal:
    """SignalModel wrapper for trained 8-parameter M5_lin8 meta-factor policy."""

    name: str = "m5_lin8"

    def __init__(
        self,
        weights_path: Path | None = DEFAULT_M5_WEIGHTS,
        precomputed_daily: np.ndarray | None = None,
        day_ts_ms: np.ndarray | None = None,
    ) -> None:
        self.weights_path = Path(weights_path) if weights_path is not None else None
        self.weights: np.ndarray | None = None
        if self.weights_path is not None and self.weights_path.exists():
            data = json.loads(self.weights_path.read_text(encoding="utf-8"))
            self.weights = np.asarray(data["weights_vec"], dtype=np.float64)
        self._precomp: np.ndarray | None = precomputed_daily
        self._ts_to_d: dict[int, int] | None = (
            {int(ts): i for i, ts in enumerate(day_ts_ms)} if day_ts_ms is not None else None
        )
        self._cache_panel_id: int | None = None

    def attach_precomputed(self, daily_signals: np.ndarray, day_ts_ms: np.ndarray) -> None:
        self._precomp = np.asarray(daily_signals, dtype=np.float64)
        self._ts_to_d = {int(ts): i for i, ts in enumerate(day_ts_ms)}

    def _ensure_computed(self, panel: Any) -> None:
        if self._precomp is not None and self._ts_to_d is not None:
            return
        if self.weights is None:
            raise FileNotFoundError(f"M5 weights file not found: {self.weights_path}")
        feats = build_daily_features_12(panel, assert_ofi_centered=False)
        xc = feats["x_core_daily"]
        all_ok = np.all(np.isfinite(xc), axis=2)
        raw = np.einsum("dnk,k->dn", np.where(all_ok[:, :, None], xc, 0.0), self.weights)
        self._precomp = np.where(all_ok, np.tanh(raw), np.nan)
        self._ts_to_d = {int(ts): i for i, ts in enumerate(feats["day_ts_ms"])}
        self._cache_panel_id = id(panel)

    def signal_at(self, panel: Any, t: int, u_idxs: np.ndarray, can_hold_all: np.ndarray) -> SignalOutput:
        self._ensure_computed(panel)
        assert self._precomp is not None and self._ts_to_d is not None
        d = self._ts_to_d.get(int(panel.ts_ms[t]))
        if d is None or len(u_idxs) == 0:
            return SignalOutput(np.array([], dtype=np.int64), np.array([], dtype=np.float64), np.array([], dtype=np.float64))
        s_row = self._precomp[d, u_idxs]
        sig_ann = panel.sigma_ann[t, u_idxs]
        ok = (
            panel.tradable[t, u_idxs]
            & (~panel.is_frozen[t, u_idxs])
            & can_hold_all[t, u_idxs]
            & np.isfinite(sig_ann) & (sig_ann > 0.0)
            & np.isfinite(s_row)
        )
        return SignalOutput(u_idxs[ok], np.clip(s_row[ok], -1.0, 1.0), sig_ann[ok])
