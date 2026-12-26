"""GPU-vectorized leverage-aware & asymmetric-stop RL environment (Phase 11 "The House").

Inherits Phase 9 Red Team fixes:
  - ``RT-P9-01``: Strict separation of causal ``obs_mask`` from realized ``label_mask``.
  - ``RT-P9-02``: Previous weights and cooldown tracked by **global symbol ID** (``N_global``),
    never packed cross-section slot ``0..K-1``.
  - ``RT-P9-03``: Exact Davis-Norman ``sigma_target^(2/3)`` buffer scaling.

Adds House risk mechanics:
  - Precomputed exact intra-day asymmetric stopped returns (``ret_long_24h``, ``ret_short_24h``,
    ``stopped_long``, ``stopped_short``), applying ``24h`` cooldown mask when stopped.
  - Vectorized net-beta cap projection ``|sum(w)| <= net_cap * cppi_mult``.
  - CPPI drawdown cushion ``clip((dd_limit - dd) / dd_limit, floor, 1.0)``.
  - Multi-leverage parallel trajectories (``g_max_vec``, ``sigma_target_vec``, ``net_cap_vec``).
  - Drawdown-constrained Kelly / Prospect-Theory reward:
    ``log(1 + r_net) - 2.5 * relu(-r_net)^2 - 0.50 * relu(dd - 0.08)^2 - 0.25 * (eq/mm < 2.0) - 10.0 * ruin``.
"""

from __future__ import annotations

import math

import torch

HOURS_PER_DAY_SQRT: float = math.sqrt(365.0)


def _enforce_net_cap_torch(
    w: torch.Tensor,      # (G, K)
    net_cap: torch.Tensor,# (G, 1)
    g_max: torch.Tensor,  # (G, 1)
) -> torch.Tensor:
    """Vectorized projection enforcing ``|sum(w)| <= net_cap`` and ``sum(|w|) <= g_max``."""
    net = torch.sum(w, dim=1, keepdim=True)
    pos_mask = w > 0.0
    neg_mask = w < 0.0
    pos_sum = torch.sum(torch.where(pos_mask, w, torch.zeros_like(w)), dim=1, keepdim=True)
    neg_abs = torch.sum(torch.where(neg_mask, -w, torch.zeros_like(w)), dim=1, keepdim=True)

    # Positive excess
    too_long = net > net_cap
    target_pos = torch.clamp(neg_abs + net_cap, min=0.0)
    scale_pos = torch.where(too_long & (pos_sum > 1e-12), torch.clamp(target_pos / torch.clamp(pos_sum, min=1e-12), max=1.0), torch.ones_like(pos_sum))

    # Negative excess
    too_short = net < -net_cap
    target_neg = torch.clamp(pos_sum + net_cap, min=0.0)
    scale_neg = torch.where(too_short & (neg_abs > 1e-12), torch.clamp(target_neg / torch.clamp(neg_abs, min=1e-12), max=1.0), torch.ones_like(neg_abs))

    out = torch.where(pos_mask, w * scale_pos, torch.where(neg_mask, w * scale_neg, torch.zeros_like(w)))
    gross = torch.sum(torch.abs(out), dim=1, keepdim=True)
    g_scale = torch.where(gross > g_max, g_max / torch.clamp(gross, min=1e-12), torch.ones_like(gross))
    return out * g_scale


class HouseCryptoPerpEnv:
    """Multi-leverage GPU RL environment with asymmetric stop outcomes, CPPI & net-beta cap."""

    def __init__(
        self,
        sigma_ann: torch.Tensor,          # (T, K)
        ret_long_24h: torch.Tensor,       # (T, K) net stopped 24h long return (incl entry+exit+fund!)
        ret_short_24h: torch.Tensor,      # (T, K) net stopped 24h short return
        stopped_long_24h: torch.Tensor,   # (T, K) bool
        stopped_short_24h: torch.Tensor,  # (T, K) bool
        cost_1w: torch.Tensor,            # (T, K) one-way cost fraction
        obs_mask: torch.Tensor,           # (T, K) bool strictly causal at day t
        *,
        label_mask: torch.Tensor | None = None,  # (T, K) bool
        sym_ids: torch.Tensor | None = None,     # (T, K) int64
        n_global_syms: int | None = None,
        mmr_vec: torch.Tensor | None = None,
        kappa_b: float = 4.0,
        cppi_dd_limit: float = 0.22,
        cppi_floor: float = 0.20,
        liq_clearance_fee: float = 0.005,
        downside_quad_coef: float = 2.5,
        dd_pen_coef: float = 0.50,
        dd_thresh: float = 0.08,
        margin_warn_pen: float = 0.25,
        ruin_penalty: float = 10.0,
    ) -> None:
        self.sigma_ann = sigma_ann
        self.ret_long_24h = ret_long_24h
        self.ret_short_24h = ret_short_24h
        self.stopped_long_24h = stopped_long_24h.to(dtype=torch.bool)
        self.stopped_short_24h = stopped_short_24h.to(dtype=torch.bool)
        self.cost_1w = cost_1w
        self.obs_mask = obs_mask.to(dtype=torch.bool)
        self.label_mask = self.obs_mask if label_mask is None else label_mask.to(dtype=torch.bool)
        self.t_len, self.n_slots = sigma_ann.shape
        self.device = sigma_ann.device
        self.dtype = sigma_ann.dtype

        if sym_ids is None:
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
            self.mmr_global = torch.full((self.n_global,), float(mmr_vec.mean().item()), device=self.device, dtype=self.dtype)

        self.kappa_b = float(kappa_b)
        self.cppi_dd_limit = float(cppi_dd_limit)
        self.cppi_floor = float(cppi_floor)
        self.liq_clearance_fee = float(liq_clearance_fee)
        self.downside_quad_coef = float(downside_quad_coef)
        self.dd_pen_coef = float(dd_pen_coef)
        self.dd_thresh = float(dd_thresh)
        self.margin_warn_pen = float(margin_warn_pen)
        self.ruin_penalty = float(ruin_penalty)

        # Trajectory buffers initialized by reset()
        self.g_size: int = 1
        self.daily_sigma_target_vec = torch.full((1, 1), 0.12 / HOURS_PER_DAY_SQRT, device=self.device, dtype=self.dtype)
        self.g_max_vec = torch.full((1, 1), 1.0, device=self.device, dtype=self.dtype)
        self.net_cap_vec = torch.full((1, 1), 1.0, device=self.device, dtype=self.dtype)
        self.w_prev_sym = torch.zeros((1, self.n_global), device=self.device, dtype=self.dtype)
        self.cooldown_sym = torch.zeros((1, self.n_global), device=self.device, dtype=torch.bool)
        self.last_c1w_sym = torch.full((1, self.n_global), 0.00125, device=self.device, dtype=self.dtype)
        self.equity = torch.ones(1, device=self.device, dtype=self.dtype)
        self.peak_eq = torch.ones(1, device=self.device, dtype=self.dtype)
        self.ruined = torch.zeros(1, device=self.device, dtype=torch.bool)
        self.prev_port_vol = torch.full((1,), 0.12 / HOURS_PER_DAY_SQRT, device=self.device, dtype=self.dtype)

    def reset(
        self,
        batch_size: int = 1,
        *,
        ann_sigma_targets: torch.Tensor | None = None,  # (G,)
        g_max_vec: torch.Tensor | None = None,          # (G,)
        net_cap_vec: torch.Tensor | None = None,        # (G,)
    ) -> torch.Tensor:
        self.g_size = int(batch_size)
        if ann_sigma_targets is None:
            ast = torch.full((self.g_size,), 0.12, device=self.device, dtype=self.dtype)
        else:
            ast = ann_sigma_targets.to(device=self.device, dtype=self.dtype).reshape(self.g_size)
        if g_max_vec is None:
            gm = torch.full((self.g_size,), 1.0, device=self.device, dtype=self.dtype)
        else:
            gm = g_max_vec.to(device=self.device, dtype=self.dtype).reshape(self.g_size)
        if net_cap_vec is None:
            nc = gm.clone()
        else:
            nc = net_cap_vec.to(device=self.device, dtype=self.dtype).reshape(self.g_size)

        self.daily_sigma_target_vec = (ast / HOURS_PER_DAY_SQRT).unsqueeze(1)
        self.g_max_vec = gm.unsqueeze(1)
        self.net_cap_vec = nc.unsqueeze(1)
        self.w_prev_sym = torch.zeros((self.g_size, self.n_global), device=self.device, dtype=self.dtype)
        self.cooldown_sym = torch.zeros((self.g_size, self.n_global), device=self.device, dtype=torch.bool)
        self.last_c1w_sym = torch.full((self.g_size, self.n_global), 0.00125, device=self.device, dtype=self.dtype)
        self.equity = torch.ones(self.g_size, device=self.device, dtype=self.dtype)
        self.peak_eq = torch.ones(self.g_size, device=self.device, dtype=self.dtype)
        self.ruined = torch.zeros(self.g_size, device=self.device, dtype=torch.bool)
        self.prev_port_vol = self.daily_sigma_target_vec.squeeze(1).clone()
        return self.get_state_features(t=0)

    def _gather_prev_for_t(self, t: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        ids = self.sym_ids[t]
        valid_id = (ids >= 0) & (ids < self.n_global)
        ids_safe = torch.where(valid_id, ids, torch.zeros_like(ids))
        idx_b = ids_safe.unsqueeze(0).expand(self.g_size, -1)
        vf = valid_id.to(self.dtype).unsqueeze(0)
        w_slot = self.w_prev_sym.gather(1, idx_b) * vf
        cd_slot = self.cooldown_sym.gather(1, idx_b) & valid_id.unsqueeze(0)
        return w_slot, cd_slot, ids_safe, valid_id

    def _cppi_mult(self) -> torch.Tensor:
        dd = torch.clamp(1.0 - self.equity / torch.clamp(self.peak_eq, min=1e-8), min=0.0, max=1.0)
        raw = (self.cppi_dd_limit - dd) / max(self.cppi_dd_limit, 1e-6)
        return torch.clamp(raw, min=self.cppi_floor, max=1.0)

    def get_state_features(self, t: int = 0) -> torch.Tensor:
        """Causal state ``(G, K, 4)``: ``[w_prev_i / g_max, dd_t, port_vol_ratio - 1, cppi_mult]``."""
        t_c = max(0, min(int(t), self.t_len - 1))
        w_slot, _, _, _ = self._gather_prev_for_t(t_c)
        dd = torch.clamp(1.0 - self.equity / torch.clamp(self.peak_eq, min=1e-8), min=0.0, max=1.0)
        cppi = self._cppi_mult()
        dst = torch.clamp(self.daily_sigma_target_vec.squeeze(1), min=1e-6)
        vr = torch.clamp(self.prev_port_vol / dst, min=0.0, max=5.0)
        w_feat = torch.clamp(w_slot / torch.clamp(self.g_max_vec, min=1.0), min=-2.0, max=2.0)
        return torch.stack(
            [
                w_feat,
                dd.unsqueeze(1).expand(-1, self.n_slots),
                (vr - 1.0).unsqueeze(1).expand(-1, self.n_slots),
                cppi.unsqueeze(1).expand(-1, self.n_slots),
            ],
            dim=-1,
        )

    @torch.no_grad()
    def step(
        self,
        t: int,
        signals: torch.Tensor,    # (G, K) in [-1, 1]
        risk_mult: torch.Tensor,  # (G,) in [0.25, 1.35]
    ) -> dict[str, torch.Tensor]:
        om_bool = self.obs_mask[t].unsqueeze(0)
        om = om_bool.to(dtype=self.dtype)
        lm = self.label_mask[t].to(dtype=self.dtype).unsqueeze(0)
        sig_ann = torch.clamp(self.sigma_ann[t].unsqueeze(0), min=0.10)
        sig_d = sig_ann / HOURS_PER_DAY_SQRT
        c1w = self.cost_1w[t].unsqueeze(0)
        r_long = self.ret_long_24h[t].unsqueeze(0)
        r_short = self.ret_short_24h[t].unsqueeze(0)
        stp_l = self.stopped_long_24h[t].unsqueeze(0)
        stp_s = self.stopped_short_24h[t].unsqueeze(0)

        w_prev_slot, cd_slot, ids_safe, valid_id = self._gather_prev_for_t(t)
        cppi = self._cppi_mult().unsqueeze(1)
        rm = torch.clamp(risk_mult, 0.25, 1.35).unsqueeze(1)
        sigma_tgt_eff = self.daily_sigma_target_vec * rm * cppi
        ann_sigma_tgt_eff = sigma_tgt_eff * HOURS_PER_DAY_SQRT
        net_cap_eff = self.net_cap_vec * cppi

        # Cooldown suppresses re-entry on recently stopped coins
        s_clean = torch.clamp(signals, -1.0, 1.0) * om * (~cd_slot).to(self.dtype)
        w_raw = s_clean / sig_ann
        port_vol_raw = torch.sqrt(torch.sum((w_raw * sig_d) ** 2, dim=1, keepdim=True) + 1e-12)
        gross_raw = torch.sum(torch.abs(w_raw), dim=1, keepdim=True) + 1e-12
        scale = torch.minimum(sigma_tgt_eff / port_vol_raw, self.g_max_vec / gross_raw)
        w_tgt = w_raw * scale * om
        w_tgt = _enforce_net_cap_torch(w_tgt, net_cap_eff, self.g_max_vec)

        # Exact Davis-Norman buffer
        c_rt = 2.0 * c1w
        half_c_pow = torch.pow(torch.clamp(0.5 * c_rt, min=0.0), 1.0 / 3.0)
        w_pow = torch.pow(torch.abs(w_tgt) + 1e-12, 1.0 / 3.0)
        sig_pow = torch.pow(torch.clamp(ann_sigma_tgt_eff, min=1e-6), 2.0 / 3.0)
        delta = torch.minimum(
            torch.clamp(self.kappa_b * half_c_pow * w_pow * sig_pow * 0.1, min=0.0),
            0.25 * self.g_max_vec,
        )

        dw_abs = torch.abs(w_tgt - w_prev_slot)
        sign_flip = (w_tgt * w_prev_slot < 0.0) & (torch.abs(w_tgt) > delta)
        exec_mask = (dw_abs > delta) | (w_tgt == 0.0) | sign_flip
        w_exec_slot = torch.where(exec_mask, w_tgt, w_prev_slot) * om

        # Track global symbol-ID weights (RT-P9-02)
        w_new_sym = torch.zeros_like(self.w_prev_sym)
        active_id_idx = valid_id.nonzero(as_tuple=True)[0]
        if active_id_idx.numel() > 0:
            w_new_sym.scatter_(1, ids_safe[active_id_idx].unsqueeze(0).expand(self.g_size, -1), w_exec_slot[:, active_id_idx])
            self.last_c1w_sym.scatter_(1, ids_safe[active_id_idx].unsqueeze(0).expand(self.g_size, -1), c1w[:, active_id_idx].expand(self.g_size, -1))

        # Exact stopped 24h return: ret_long/ret_short already include entry, funding & stressed stop exit cost.
        # Add incremental rebalance cost only on unchanged/flipped legs to avoid double-counting.
        dw_sym = torch.abs(w_new_sym - self.w_prev_sym)
        turn_cost_all = torch.sum(dw_sym * self.last_c1w_sym, dim=1)
        pos_long = w_exec_slot > 0.0
        pos_short = w_exec_slot < 0.0
        r_side = torch.where(pos_long, r_long, torch.where(pos_short, r_short, torch.zeros_like(r_long)))
        # r_side already includes full entry cost c1w on |w_exec_slot|; refund it here
        # so turn_cost_all charges incremental entry/flip/rebalance cost exactly once (RT-P11-05).
        entry_refund = torch.sum(torch.abs(w_exec_slot) * c1w * lm, dim=1)
        port_raw = torch.sum(torch.abs(w_exec_slot) * r_side * lm, dim=1) + entry_refund
        # For newly stopped positions, exit happens inside 24h -> reset w_prev_sym to 0 & set 24h cooldown!
        stopped_slot = ((pos_long & stp_l) | (pos_short & stp_s)) & (lm > 0.5)
        w_after_stop_slot = torch.where(stopped_slot, torch.zeros_like(w_exec_slot), w_exec_slot)
        w_after_stop_sym = torch.zeros_like(self.w_prev_sym)
        cd_new_sym = torch.zeros_like(self.cooldown_sym)
        if active_id_idx.numel() > 0:
            idx_exp = ids_safe[active_id_idx].unsqueeze(0).expand(self.g_size, -1)
            w_after_stop_sym.scatter_(1, idx_exp, w_after_stop_slot[:, active_id_idx])
            cd_new_sym.scatter_(1, idx_exp, stopped_slot[:, active_id_idx])

        # Approximate incremental exit fee on non-stopped active weights kept open at end of 24h
        # (r_side includes normal exit cost c1w, so refund c1w on non-stopped coins still held at t+1)
        r_net = port_raw - turn_cost_all + torch.sum(torch.abs(w_after_stop_slot) * c1w * lm, dim=1)

        # Cross-margin MMR liquidation check
        mm_req = torch.sum(torch.abs(w_new_sym) * self.mmr_global.unsqueeze(0), dim=1)
        gross_end = torch.sum(torch.abs(w_new_sym), dim=1)
        eq_post = self.equity * (1.0 + r_net)
        mm_amt = self.equity * mm_req
        eq_over_mm = torch.where(mm_amt > 1e-12, eq_post / torch.clamp(mm_amt, min=1e-12), torch.full_like(eq_post, 100.0))
        hit_liq = (~self.ruined) & (gross_end > 1e-8) & (eq_post <= mm_amt)
        if bool(hit_liq.any()):
            eq_post = torch.where(hit_liq, torch.clamp(eq_post - self.equity * gross_end * self.liq_clearance_fee, min=0.0), eq_post)
            r_net = torch.where(hit_liq, eq_post / torch.clamp(self.equity, min=1e-12) - 1.0, r_net)

        eq_new = torch.where(self.ruined, self.equity, torch.clamp(eq_post, min=0.0))
        peak_new = torch.maximum(self.peak_eq, eq_new)
        dd_new = torch.clamp(1.0 - eq_new / torch.clamp(peak_new, min=1e-8), min=0.0, max=1.0)
        ruined_new = self.ruined | hit_liq | (eq_new <= 1e-6)

        log_ret = torch.log(torch.clamp(1.0 + r_net, min=1e-4))
        down_pen = self.downside_quad_coef * (torch.relu(-r_net) ** 2)
        dd_pen = self.dd_pen_coef * (torch.relu(dd_new - self.dd_thresh) ** 2)
        mm_pen = self.margin_warn_pen * (eq_over_mm < 2.0).to(self.dtype) * (gross_end > 1e-8).to(self.dtype)
        reward = log_ret - down_pen - dd_pen - mm_pen - self.ruin_penalty * hit_liq.to(self.dtype)
        reward = torch.where(self.ruined, torch.zeros_like(reward), reward)

        self.w_prev_sym = torch.where(ruined_new.unsqueeze(1), torch.zeros_like(w_after_stop_sym), w_after_stop_sym)
        self.cooldown_sym = torch.where(ruined_new.unsqueeze(1), torch.zeros_like(cd_new_sym), cd_new_sym)
        self.equity = eq_new
        self.peak_eq = peak_new
        self.ruined = ruined_new
        self.prev_port_vol = torch.sqrt(torch.sum((w_after_stop_slot * sig_d) ** 2, dim=1) + 1e-12)

        return {
            "reward": reward,
            "r_net": torch.where(self.ruined & (~hit_liq), torch.zeros_like(r_net), r_net),
            "dd": dd_new,
            "eq_over_mm": eq_over_mm,
            "ruined": ruined_new,
            "stopped_count": stopped_slot.sum(dim=1),
            "next_state": self.get_state_features(t=min(t + 1, self.t_len - 1)),
        }
