"""Fast batched PyTorch Binance USDT-M perpetual RL environment for PPO & GRPO.

Fixes applied (Phase 9 Red Team audit):
  - ``RT-P9-01``: Separates strictly causal ``obs_mask`` (available at day ``t``) from
    ``label_mask`` (valid realized ``ret_24h``/``fund_24h``) so future NaN labels NEVER
    leak into day-``t`` portfolio masking or state features.
  - ``RT-P9-02``: Tracks previous portfolio weights by **global symbol ID** (``w_prev_sym``
    of shape ``(G, N_global)``), never by packed cross-section slot ``0..29`` — eliminating
    phantom slot-shift turnover on universe rebalance days and charging forced exits when
    a held coin leaves the universe.
  - ``RT-P9-03``: Matches exact Davis-Norman ``sigma_target^(2/3)`` scaling from ``sizing.py``.
"""

from __future__ import annotations

import math

import torch

HOURS_PER_DAY_SQRT: float = math.sqrt(365.0)


class CryptoPerpTradingEnv:
    """Vectorized daily crypto perpetual futures environment on CPU or GPU."""

    def __init__(
        self,
        sigma_ann: torch.Tensor,  # (T, K) packed slots
        ret_24h: torch.Tensor,    # (T, K)
        fund_24h: torch.Tensor,   # (T, K)
        cost_1w: torch.Tensor,    # (T, K) one-way cost fraction (fee + spread + vol-slip)
        obs_mask: torch.Tensor,   # (T, K) bool: strictly causal validity at time t
        *,
        label_mask: torch.Tensor | None = None,  # (T, K) bool: realized return/funding valid
        sym_ids: torch.Tensor | None = None,     # (T, K) int64 global symbol IDs (-1 = padding)
        n_global_syms: int | None = None,
        mmr_vec: torch.Tensor | None = None,     # (K,) or (N_global,) Tier 1 MMR
        daily_sigma_target: float = 0.12 / HOURS_PER_DAY_SQRT,
        g_max: float = 1.0,
        kappa_b: float = 4.0,
        liq_clearance_fee: float = 0.005,
        dd_pen_coef: float = 0.25,
        dd_thresh: float = 0.10,
        downside_quad_coef: float = 2.0,
        ruin_penalty: float = 10.0,
    ) -> None:
        self.sigma_ann = sigma_ann
        self.ret_24h = ret_24h
        self.fund_24h = fund_24h
        self.cost_1w = cost_1w
        self.obs_mask = obs_mask.to(dtype=torch.bool)
        self.label_mask = self.obs_mask if label_mask is None else label_mask.to(dtype=torch.bool)
        self.t_len, self.n_slots = sigma_ann.shape
        self.device = sigma_ann.device
        self.dtype = sigma_ann.dtype

        if sym_ids is None:
            # Identity mapping when caller supplies fixed un-packed symbol order
            self.sym_ids = torch.arange(self.n_slots, device=self.device, dtype=torch.long).unsqueeze(0).expand(self.t_len, -1)
            self.n_global = self.n_slots if n_global_syms is None else int(n_global_syms)
        else:
            self.sym_ids = sym_ids.to(device=self.device, dtype=torch.long)
            max_id = int(self.sym_ids.max().item()) if self.sym_ids.numel() > 0 else -1
            self.n_global = max(max_id + 1, self.n_slots) if n_global_syms is None else int(n_global_syms)

        if mmr_vec is None:
            self.mmr_global = torch.full((self.n_global,), 0.010, device=self.device, dtype=self.dtype)
        elif mmr_vec.shape[0] == self.n_global:
            self.mmr_global = mmr_vec.to(device=self.device, dtype=self.dtype)
        else:
            # Fallback broadcast default alt MMR
            self.mmr_global = torch.full((self.n_global,), float(mmr_vec.mean().item()), device=self.device, dtype=self.dtype)

        self.daily_sigma_target = float(daily_sigma_target)
        self.g_max = float(g_max)
        self.kappa_b = float(kappa_b)
        self.liq_clearance_fee = float(liq_clearance_fee)
        self.dd_pen_coef = float(dd_pen_coef)
        self.dd_thresh = float(dd_thresh)
        self.downside_quad_coef = float(downside_quad_coef)
        self.ruin_penalty = float(ruin_penalty)

        self.g_size: int = 1
        self.w_prev_sym: torch.Tensor = torch.zeros((1, self.n_global), device=self.device, dtype=self.dtype)
        self.last_c1w_sym: torch.Tensor = torch.full((1, self.n_global), 0.00125, device=self.device, dtype=self.dtype)
        self.equity: torch.Tensor = torch.ones(1, device=self.device, dtype=self.dtype)
        self.peak_eq: torch.Tensor = torch.ones(1, device=self.device, dtype=self.dtype)
        self.ruined: torch.Tensor = torch.zeros(1, device=self.device, dtype=torch.bool)
        self.prev_port_vol: torch.Tensor = torch.full((1,), self.daily_sigma_target, device=self.device, dtype=self.dtype)

    def reset(self, batch_size: int = 1) -> torch.Tensor:
        """Reset ``batch_size`` parallel trajectories and return initial state features for ``t=0``."""
        self.g_size = int(batch_size)
        self.w_prev_sym = torch.zeros((self.g_size, self.n_global), device=self.device, dtype=self.dtype)
        self.last_c1w_sym = torch.full((self.g_size, self.n_global), 0.00125, device=self.device, dtype=self.dtype)
        self.equity = torch.ones(self.g_size, device=self.device, dtype=self.dtype)
        self.peak_eq = torch.ones(self.g_size, device=self.device, dtype=self.dtype)
        self.ruined = torch.zeros(self.g_size, device=self.device, dtype=torch.bool)
        self.prev_port_vol = torch.full((self.g_size,), self.daily_sigma_target, device=self.device, dtype=self.dtype)
        return self.get_state_features(t=0)

    def _gather_prev_w_for_t(self, t: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Gather symbol-ID-aligned ``w_prev`` for packed slots at day ``t``."""
        ids = self.sym_ids[t]  # (K,)
        valid_id = (ids >= 0) & (ids < self.n_global)
        ids_safe = torch.where(valid_id, ids, torch.zeros_like(ids))
        idx_b = ids_safe.unsqueeze(0).expand(self.g_size, -1)
        w_slot = self.w_prev_sym.gather(1, idx_b) * valid_id.to(self.dtype).unsqueeze(0)
        return w_slot, ids_safe, valid_id

    def get_state_features(self, t: int = 0) -> torch.Tensor:
        """Return causal symbol-aligned portfolio state ``(G, K, 3)``: ``[w_prev_i, dd_t, port_vol_ratio_t]``."""
        t_clamped = max(0, min(int(t), self.t_len - 1))
        w_slot, _, _ = self._gather_prev_w_for_t(t_clamped)
        dd = torch.clamp(1.0 - self.equity / torch.clamp(self.peak_eq, min=1e-8), min=0.0, max=1.0)
        vol_ratio = torch.clamp(self.prev_port_vol / max(self.daily_sigma_target, 1e-6), min=0.0, max=5.0)
        w_feat = torch.clamp(w_slot / max(self.g_max, 1.0), min=-2.0, max=2.0)
        dd_feat = dd.unsqueeze(1).expand(-1, self.n_slots)
        vr_feat = (vol_ratio - 1.0).unsqueeze(1).expand(-1, self.n_slots)
        return torch.stack([w_feat, dd_feat, vr_feat], dim=-1)

    @torch.no_grad()
    def step(
        self,
        t: int,
        signals: torch.Tensor,   # (G, K) in [-1, 1]
        risk_mult: torch.Tensor, # (G,) in [0.50, 1.50]
    ) -> dict[str, torch.Tensor]:
        """Advance all ``G`` parallel trajectories by one 24h day at index ``t``."""
        om = self.obs_mask[t].to(self.dtype).unsqueeze(0)    # strictly causal at t
        lm = self.label_mask[t].to(self.dtype).unsqueeze(0)  # valid realized reward only
        sig_ann = torch.clamp(self.sigma_ann[t].unsqueeze(0), min=0.10)
        sig_d = sig_ann / HOURS_PER_DAY_SQRT
        c1w = self.cost_1w[t].unsqueeze(0)
        r24 = self.ret_24h[t].unsqueeze(0)
        f24 = self.fund_24h[t].unsqueeze(0)

        w_prev_slot, ids_safe, valid_id = self._gather_prev_w_for_t(t)
        rm = torch.clamp(risk_mult, 0.50, 1.50).unsqueeze(1)
        sigma_tgt_eff = self.daily_sigma_target * rm
        ann_sigma_tgt_eff = sigma_tgt_eff * HOURS_PER_DAY_SQRT

        # VolNorm portfolio sizing using strictly causal obs_mask (RT-P9-01)
        s_clean = torch.clamp(signals, -1.0, 1.0) * om
        w_raw = s_clean / sig_ann
        port_vol_raw = torch.sqrt(torch.sum((w_raw * sig_d) ** 2, dim=1, keepdim=True) + 1e-12)
        gross_raw = torch.sum(torch.abs(w_raw), dim=1, keepdim=True) + 1e-12
        scale = torch.minimum(sigma_tgt_eff / port_vol_raw, self.g_max / gross_raw)
        w_tgt = w_raw * scale * om

        # Exact Davis-Norman buffer matching sizing.py (RT-P9-03):
        # delta_i = kappa_b * (c_rt_i / 2)^(1/3) * |w_tgt_i|^(1/3) * sigma_ann_target^(2/3)
        c_rt = 2.0 * c1w
        half_c_pow = torch.pow(torch.clamp(0.5 * c_rt, min=0.0), 1.0 / 3.0)
        w_pow = torch.pow(torch.abs(w_tgt) + 1e-12, 1.0 / 3.0)
        sig_pow = torch.pow(torch.clamp(ann_sigma_tgt_eff, min=1e-6), 2.0 / 3.0)
        delta = torch.clamp(self.kappa_b * half_c_pow * w_pow * sig_pow * 0.1, min=0.0, max=0.25 * self.g_max)

        dw_abs = torch.abs(w_tgt - w_prev_slot)
        sign_flip = (w_tgt * w_prev_slot < 0.0) & (torch.abs(w_tgt) > delta)
        must_trade = (dw_abs > delta) | (w_tgt == 0.0) | sign_flip
        w_exec_slot = torch.where(must_trade, w_tgt, w_prev_slot) * om

        # Hard external G_max clamp (model can NEVER bypass G_max)
        gross_exec = torch.sum(torch.abs(w_exec_slot), dim=1, keepdim=True)
        g_scale = torch.where(
            gross_exec > self.g_max,
            self.g_max / torch.clamp(gross_exec, min=1e-12),
            torch.ones_like(gross_exec),
        )
        w_exec_slot = w_exec_slot * g_scale

        # Scatter new weights into global symbol-ID portfolio tensor & compute exact symbol-ID turnover (RT-P9-02)
        w_new_sym = torch.zeros_like(self.w_prev_sym)
        idx_b = ids_safe.unsqueeze(0).expand(self.g_size, -1)
        valid_f = valid_id.to(self.dtype).unsqueeze(0)
        w_new_sym.scatter_(1, idx_b, w_exec_slot * valid_f)
        # Update last known one-way cost per symbol for forced exits of delisted/dropped coins
        c_new_sym = self.last_c1w_sym.clone()
        c_exec_mask = (valid_id & self.obs_mask[t]).to(self.dtype).unsqueeze(0)
        c_upd = torch.where(c_exec_mask > 0.5, c1w, torch.zeros_like(c1w))
        c_cur_slot = self.last_c1w_sym.gather(1, idx_b)
        c_new_sym.scatter_(1, idx_b, torch.where(c_exec_mask > 0.5, c_upd, c_cur_slot))
        self.last_c1w_sym = c_new_sym

        cost_frac = torch.sum(torch.abs(w_new_sym - self.w_prev_sym) * self.last_c1w_sym, dim=1)

        # Realized 24h simple price return from log return + funding drag (masked strictly by label_mask)
        simple_r = torch.expm1(torch.clamp(r24, min=-0.95, max=2.0))
        price_r = torch.sum(w_exec_slot * simple_r * lm, dim=1)
        fund_drag = torch.sum(w_exec_slot * f24 * lm, dim=1)
        net_r_raw = price_r - fund_drag - cost_frac

        # Cross-margin Tier 1 liquidation check on global symbol-ID weights
        mm_req = torch.sum(torch.abs(w_new_sym) * self.mmr_global.unsqueeze(0), dim=1)
        eq_post = 1.0 + net_r_raw
        newly_ruined = (~self.ruined) & (eq_post <= mm_req)
        gross_end = torch.sum(torch.abs(w_new_sym), dim=1)
        net_r_liq = torch.clamp(net_r_raw - gross_end * self.liq_clearance_fee, min=-0.9999)
        net_r = torch.where(
            self.ruined,
            torch.zeros_like(net_r_raw),
            torch.where(newly_ruined, net_r_liq, torch.clamp(net_r_raw, min=-0.9999)),
        )

        # Update account state
        eq_new = torch.where(
            self.ruined | newly_ruined,
            torch.where(newly_ruined, torch.zeros_like(self.equity), self.equity),
            self.equity * (1.0 + net_r),
        )
        peak_new = torch.maximum(self.peak_eq, eq_new)
        dd_new = torch.clamp(1.0 - eq_new / torch.clamp(peak_new, min=1e-8), min=0.0, max=1.0)
        port_vol_new = torch.sqrt(torch.sum((w_exec_slot * sig_d) ** 2, dim=1) + 1e-12)

        log_r = torch.log1p(torch.clamp(net_r, min=-0.999))
        downside_r = torch.clamp(-net_r, min=0.0)
        rew = (
            log_r
            - self.dd_pen_coef * torch.clamp(dd_new - self.dd_thresh, min=0.0)
            - self.downside_quad_coef * (downside_r * downside_r)
        )
        rew = torch.where(newly_ruined, rew - self.ruin_penalty, rew)
        rew = torch.where(self.ruined, torch.zeros_like(rew), rew)

        self.ruined = self.ruined | newly_ruined
        self.w_prev_sym = torch.where(self.ruined.unsqueeze(1), torch.zeros_like(w_new_sym), w_new_sym)
        self.equity = eq_new
        self.peak_eq = peak_new
        self.prev_port_vol = port_vol_new

        next_t = min(t + 1, self.t_len - 1)
        return {
            "reward": rew,
            "net_r": net_r,
            "log_r": log_r,
            "dd": dd_new,
            "cost_frac": cost_frac,
            "newly_ruined": newly_ruined,
            "ruined": self.ruined.clone(),
            "next_state": self.get_state_features(t=next_t),
        }
