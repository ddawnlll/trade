"""Phase 12 — ``C3 + H4_house_ppo`` Hybrid with RL Post-Trained Execution Intervals.

Combines the proven zero-ML orthogonal edge of ``C3_ortho_n4_carry`` (50% N4 + 50% C2_carry168)
with a ~1.01M-param leverage-conditioned GPU PPO policy post-training BOTH:
  - Execution intervals / risk controls:
      * ``risk_mult_t in [0.40, 1.45]`` (portfolio risk scaling, 0-init -> 1.0)
      * ``band_mult_t in [0.50, 2.00]`` (Davis-Norman no-trade buffer mult, 0-init -> 1.0)
      * ``sl_atr_mult_t in [6.0, 14.0]`` (catastrophe stop-loss multiple, 0-init -> 10.0)
  - Optional bounded coin refinement around ``C3`` (``K3/K4``; disabled in ``K2`` intervals-only):
      * ``scale_i in [0.75, 1.25]``, ``res_i in [-0.25, +0.25]`` (0-init -> exact ``C3``).

Fixes inherited from Phase 11 Red Team audit:
  - ``RT-P11-01``: ALL 4 stochastic action heads (``a_coin``, ``risk_mult``, ``band_mult``,
    ``sl_atr_mult``) are explicitly sampled and summed into ``logp`` -> genuine PPO gradients.
  - ``RT-P11-02``: ``C3HousePPOEnv`` consumes strictly ``max_hold_h=24`` stopped-return grids.
  - ``RT-P11-05``: Full ``|w_exec_slot| * c1w`` entry-fee refund prevents double-charging.
"""

from __future__ import annotations

import copy
import hashlib
import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from trade.data.splits import SEALED_CUTOFF_MS
from trade.signals.base import SignalOutput
from trade.signals.e6_tsmom import compute_e6_at
from trade.signals.house_features import NUM_HOUSE_FEATURES
from trade.signals.house_rl_transformer import (
    HOUSE_CROSS_LAYERS,
    HOUSE_D_FF,
    HOUSE_D_MODEL,
    HOUSE_DROPOUT,
    HOUSE_LEV_DIM,
    HOUSE_N_HEADS,
    HOUSE_SEQ_LEN,
    HOUSE_STATE_DIM,
    HOUSE_TEMPORAL_LAYERS,
    _sinusoidal_pe,
    count_parameters,
    encode_lev_cond,
)

HOURS_PER_DAY_SQRT: float = math.sqrt(365.0)
SL_GRID: tuple[float, float, float] = (6.0, 10.0, 14.0)

# Locked Phase 12 causal walk-forward post-train schedule (Sec 3.5 of prereg).
DAY_MS: int = 86_400_000
WALK_UPDATE_EVERY_DAYS: int = 30
WALK_WINDOW_DAYS: int = 180
WALK_HOLDOUT_DAYS: int = 14
WALK_EMBARGO_MS: int = 24 * 3_600_000
WALK_UPDATE_ITERS: int = 1
WALK_PPO_EPOCHS: int = 1
WALK_CHUNK_DAYS: int = 64
WALK_LR: float = 5e-5
WALK_RM_STD: float = 0.10
WALK_BM_STD: float = 0.12
WALK_SL_STD: float = 0.60

P12_LEV_TIERS: tuple[dict[str, Any], ...] = (
    {"tier": "1x", "suffix": "s12", "sigma_target": 0.12, "g_max": 1.0, "net_cap": 1.0},
    {"tier": "2x", "suffix": "lev2x_s24", "sigma_target": 0.24, "g_max": 2.0, "net_cap": 1.5},
    {"tier": "5x", "suffix": "lev5x_s60", "sigma_target": 0.60, "g_max": 5.0, "net_cap": 2.2},
    {"tier": "7x", "suffix": "lev7x_s84", "sigma_target": 0.84, "g_max": 7.0, "net_cap": 2.2},
)


def _interp_3grid(
    sl_m: torch.Tensor,  # (G, 1) in [6, 14]
    g6: torch.Tensor,    # (1, K)
    g10: torch.Tensor,   # (1, K)
    g14: torch.Tensor,   # (1, K)
) -> torch.Tensor:
    """Piecewise-linear interpolation across ``SL in {6.0, 10.0, 14.0}`` for each trajectory."""
    lo_zone = sl_m <= 10.0
    a_lo = torch.clamp((sl_m - 6.0) / 4.0, 0.0, 1.0)
    a_hi = torch.clamp((sl_m - 10.0) / 4.0, 0.0, 1.0)
    v_lo = (1.0 - a_lo) * g6 + a_lo * g10
    v_hi = (1.0 - a_hi) * g10 + a_hi * g14
    return torch.where(lo_zone, v_lo, v_hi)


class C3HouseNPZSignal:
    """Causal lookup wrapper reading ``(sig, risk_mult, band_mult, sl_atr_mult)`` from ``signals_phase12.npz``."""

    def __init__(self, name: str, npz_path: str, tier: str, prefix: str) -> None:
        self.name = name
        self.npz_path = npz_path
        data = np.load(npz_path, allow_pickle=False)
        self._ts_to_row = {int(ts): i for i, ts in enumerate(data["day_ts_ms"])}
        self._sym_to_col = {str(s): i for i, s in enumerate(data["symbols"])} if "symbols" in data else None
        self._sig = np.asarray(data[f"sig_{prefix}_{tier}"], dtype=np.float64)
        self._rm = np.asarray(data[f"rm_{prefix}_{tier}"], dtype=np.float64)
        self._bm = np.asarray(data[f"bm_{prefix}_{tier}"], dtype=np.float64)
        self._sl = np.asarray(data[f"sl_{prefix}_{tier}"], dtype=np.float64)

    def signal_at(self, panel: Any, t: int, u_idxs: np.ndarray, can_hold_all: np.ndarray) -> SignalOutput:
        base = compute_e6_at(panel, t, u_idxs, can_hold_all)
        if len(base.idxs) == 0:
            return base
        row = self._ts_to_row.get(int(panel.ts_ms[t]))
        if row is None:
            return SignalOutput(base.idxs, np.zeros(len(base.idxs), dtype=np.float64), base.sigma_ann)
        sig_out = np.zeros(len(base.idxs), dtype=np.float64)
        for k, g in enumerate(base.idxs):
            col = int(g) if self._sym_to_col is None else self._sym_to_col.get(panel.symbols[int(g)], -1)
            if 0 <= col < self._sig.shape[1]:
                v = float(self._sig[row, col])
                if math.isfinite(v):
                    sig_out[k] = float(np.clip(v, -1.0, 1.0))
        rm = float(np.clip(self._rm[row], 0.40, 1.45)) if math.isfinite(float(self._rm[row])) else 1.0
        bm = float(np.clip(self._bm[row], 0.50, 2.00)) if math.isfinite(float(self._bm[row])) else 1.0
        sl = float(np.clip(self._sl[row], 6.0, 14.0)) if math.isfinite(float(self._sl[row])) else 10.0
        return SignalOutput(base.idxs, sig_out, base.sigma_ann, risk_mult=rm, band_mult=bm, sl_atr_mult=sl)


class C3HousePPOTransformer(nn.Module):
    """~1.01M-param leverage-conditioned GPU PPO policy anchored on ``C3_ortho_n4_carry``."""

    def __init__(
        self,
        in_dim: int = NUM_HOUSE_FEATURES,
        seq_len: int = HOUSE_SEQ_LEN,
        d_model: int = HOUSE_D_MODEL,
        n_heads: int = HOUSE_N_HEADS,
        d_ff: int = HOUSE_D_FF,
        n_temporal_layers: int = HOUSE_TEMPORAL_LAYERS,
        n_cross_layers: int = HOUSE_CROSS_LAYERS,
        dropout: float = HOUSE_DROPOUT,
        intervals_only: bool = False,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.seq_len = int(seq_len)
        self.d_model = int(d_model)
        self.intervals_only = bool(intervals_only)

        self.input_proj = nn.Linear(in_dim, d_model)
        self.register_buffer("pos_enc", _sinusoidal_pe(self.seq_len, d_model), persistent=False)
        self.drop = nn.Dropout(dropout)

        t_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_ff, dropout=dropout,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.temporal_encoder = nn.TransformerEncoder(t_layer, num_layers=n_temporal_layers, enable_nested_tensor=False)
        self.temporal_norm = nn.LayerNorm(d_model)

        c_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_ff, dropout=dropout,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.cross_encoder = nn.TransformerEncoder(c_layer, num_layers=n_cross_layers, enable_nested_tensor=False)
        self.final_norm = nn.LayerNorm(d_model)
        self.lev_embed = nn.Linear(HOUSE_LEV_DIM, d_model)
        self.state_proj = nn.Linear(HOUSE_STATE_DIM, d_model)

        self.register_buffer(
            "causal_mask",
            nn.Transformer.generate_square_subsequent_mask(self.seq_len, dtype=torch.float32),
            persistent=False,
        )

        # Bounded coin-level refinement around C3 (disabled when intervals_only=True)
        self.scale_head = nn.Linear(d_model, 1)
        self.actor_head = nn.Linear(d_model, 1)
        self.actor_log_std = nn.Parameter(torch.full((1,), -1.8, dtype=torch.float32))

        # Portfolio interval / risk heads (0-init final linear -> exact step-0: rm=1.0, bm=1.0, sl=10.0)
        self.risk_mult_head = nn.Sequential(nn.Linear(d_model, 64), nn.GELU(), nn.Linear(64, 1))
        self.band_mult_head = nn.Sequential(nn.Linear(d_model, 64), nn.GELU(), nn.Linear(64, 1))
        self.sl_mult_head = nn.Sequential(nn.Linear(d_model, 64), nn.GELU(), nn.Linear(64, 1))
        self.critic_head = nn.Sequential(nn.Linear(d_model, 64), nn.GELU(), nn.Linear(64, 1))

        self.init_zero_heads()

    def init_zero_heads(self) -> None:
        nn.init.zeros_(self.state_proj.weight)
        nn.init.zeros_(self.state_proj.bias)
        nn.init.zeros_(self.scale_head.weight)
        nn.init.zeros_(self.scale_head.bias)
        nn.init.zeros_(self.actor_head.weight)
        nn.init.zeros_(self.actor_head.bias)
        for seq in (self.risk_mult_head, self.band_mult_head, self.sl_mult_head):
            last = seq[-1]
            assert isinstance(last, nn.Linear)
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)
        with torch.no_grad():
            self.actor_log_std.fill_(-1.8)

    def forward_rl(
        self,
        x: torch.Tensor,            # (B, N, L, 16)
        active_mask: torch.Tensor,  # (B, N) bool
        lev_cond: torch.Tensor,     # (B, 3)
        state: torch.Tensor,        # (B, N, 4)
        c3_base: torch.Tensor,      # (B, N) in [-1, 1]
    ) -> dict[str, torch.Tensor]:
        bsz, n_coins, seq_l, feat_d = x.shape
        am = active_mask.to(dtype=torch.bool)
        am_f = am.unsqueeze(-1).to(dtype=x.dtype)
        xt = x.reshape(bsz * n_coins, seq_l, feat_d)
        h = self.drop(self.input_proj(xt) + self.pos_enc[:, :seq_l, :])
        cm = self.causal_mask[:seq_l, :seq_l].to(dtype=h.dtype, device=h.device)
        h = self.temporal_encoder(h, mask=cm, is_causal=True)
        h = self.temporal_norm(h)
        h_last = h[:, -1, :].reshape(bsz, n_coins, self.d_model) * am_f

        any_active = am.any(dim=1)
        safe_pad = ~am
        if not bool(any_active.all()):
            safe_pad = safe_pad.clone()
            safe_pad[~any_active, 0] = False

        h_cross = self.cross_encoder(h_last, src_key_padding_mask=safe_pad)
        h_out = self.final_norm(h_cross)
        le = self.lev_embed(lev_cond.to(dtype=h_out.dtype, device=h_out.device)).unsqueeze(1)
        hs = (h_out + le + self.state_proj(state.to(dtype=h_out.dtype))) * am_f

        c3_c = torch.clamp(c3_base.to(dtype=hs.dtype), -1.0, 1.0)
        if self.intervals_only:
            mu = c3_c * am.to(dtype=hs.dtype)
        else:
            sc_i = 1.0 + 0.25 * torch.tanh(self.scale_head(hs).squeeze(-1))
            res_i = 0.25 * torch.tanh(self.actor_head(hs).squeeze(-1))
            mu = torch.clamp(c3_c * sc_i + res_i, -1.0, 1.0) * am.to(dtype=hs.dtype)

        denom = am_f.sum(dim=1).clamp(min=1.0)
        h_pool = hs.sum(dim=1) / denom  # (B, D)

        t_rm = torch.tanh(self.risk_mult_head(h_pool).squeeze(-1))
        risk_mult = torch.where(t_rm >= 0.0, 1.0 + 0.45 * t_rm, 1.0 + 0.60 * t_rm)  # [0.40, 1.45]

        t_bm = torch.tanh(self.band_mult_head(h_pool).squeeze(-1))
        band_mult = torch.where(t_bm >= 0.0, 1.0 + 1.00 * t_bm, 1.0 + 0.50 * t_bm)  # [0.50, 2.00]

        sl_atr_mult = 10.0 + 4.0 * torch.tanh(self.sl_mult_head(h_pool).squeeze(-1))  # [6.0, 14.0]
        value = self.critic_head(h_pool).squeeze(-1)

        return {
            "mu": mu,
            "log_std": self.actor_log_std.expand_as(mu),
            "risk_mult": risk_mult,
            "band_mult": band_mult,
            "sl_atr_mult": sl_atr_mult,
            "value": value,
        }


class C3HousePPOEnv:
    """Multi-leverage GPU RL env with dynamic ``(risk_mult, band_mult, sl_atr_mult)``, deadband CPPI & net cap."""

    def __init__(
        self,
        sigma_ann: torch.Tensor,          # (T, K)
        ret_long_grid: dict[float, torch.Tensor],   # {6.0, 10.0, 14.0} -> (T, K)
        ret_short_grid: dict[float, torch.Tensor],
        stp_long_grid: dict[float, torch.Tensor],
        stp_short_grid: dict[float, torch.Tensor],
        cost_1w: torch.Tensor,            # (T, K)
        obs_mask: torch.Tensor,           # (T, K) bool
        *,
        label_mask: torch.Tensor | None = None,
        sym_ids: torch.Tensor | None = None,
        n_global_syms: int | None = None,
        mmr_vec: torch.Tensor | None = None,
        kappa_b: float = 4.0,
        cppi_dd_start: float = 0.08,
        cppi_dd_limit: float = 0.35,
        cppi_floor: float = 0.35,
        use_cppi: bool = True,
        liq_clearance_fee: float = 0.005,
        downside_quad_coef: float = 1.5,
        dd_pen_coef: float = 0.35,
        dd_thresh: float = 0.15,
        margin_warn_pen: float = 0.25,
        ruin_penalty: float = 10.0,
    ) -> None:
        self.sigma_ann = sigma_ann
        self.rl6, self.rl10, self.rl14 = ret_long_grid[6.0], ret_long_grid[10.0], ret_long_grid[14.0]
        self.rs6, self.rs10, self.rs14 = ret_short_grid[6.0], ret_short_grid[10.0], ret_short_grid[14.0]
        self.sl6 = stp_long_grid[6.0].to(dtype=sigma_ann.dtype)
        self.sl10 = stp_long_grid[10.0].to(dtype=sigma_ann.dtype)
        self.sl14 = stp_long_grid[14.0].to(dtype=sigma_ann.dtype)
        self.ss6 = stp_short_grid[6.0].to(dtype=sigma_ann.dtype)
        self.ss10 = stp_short_grid[10.0].to(dtype=sigma_ann.dtype)
        self.ss14 = stp_short_grid[14.0].to(dtype=sigma_ann.dtype)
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
        self.cppi_dd_start = float(cppi_dd_start)
        self.cppi_dd_limit = float(cppi_dd_limit)
        self.cppi_floor = float(cppi_floor)
        self.use_cppi = bool(use_cppi)
        self.liq_clearance_fee = float(liq_clearance_fee)
        self.downside_quad_coef = float(downside_quad_coef)
        self.dd_pen_coef = float(dd_pen_coef)
        self.dd_thresh = float(dd_thresh)
        self.margin_warn_pen = float(margin_warn_pen)
        self.ruin_penalty = float(ruin_penalty)

        self.g_size = 1
        self.reset(1)

    def reset(
        self,
        batch_size: int = 1,
        *,
        ann_sigma_targets: torch.Tensor | None = None,
        g_max_vec: torch.Tensor | None = None,
        net_cap_vec: torch.Tensor | None = None,
    ) -> torch.Tensor:
        self.g_size = int(batch_size)
        ast = torch.full((self.g_size,), 0.12, device=self.device, dtype=self.dtype) if ann_sigma_targets is None else ann_sigma_targets.to(device=self.device, dtype=self.dtype).reshape(self.g_size)
        gm = torch.full((self.g_size,), 1.0, device=self.device, dtype=self.dtype) if g_max_vec is None else g_max_vec.to(device=self.device, dtype=self.dtype).reshape(self.g_size)
        nc = gm.clone() if net_cap_vec is None else net_cap_vec.to(device=self.device, dtype=self.dtype).reshape(self.g_size)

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
        return self.w_prev_sym.gather(1, idx_b) * vf, self.cooldown_sym.gather(1, idx_b) & valid_id.unsqueeze(0), ids_safe, valid_id

    def _cppi_mult(self) -> torch.Tensor:
        if not self.use_cppi:
            return torch.ones(self.g_size, device=self.device, dtype=self.dtype)
        dd = torch.clamp(1.0 - self.equity / torch.clamp(self.peak_eq, min=1e-8), min=0.0, max=1.0)
        raw = (self.cppi_dd_limit - dd) / max(self.cppi_dd_limit - self.cppi_dd_start, 1e-6)
        return torch.where(dd <= self.cppi_dd_start, torch.ones_like(dd), torch.clamp(raw, min=self.cppi_floor, max=1.0))

    def get_state_features(self, t: int = 0) -> torch.Tensor:
        t_c = max(0, min(int(t), self.t_len - 1))
        w_slot, _, _, _ = self._gather_prev_for_t(t_c)
        dd = torch.clamp(1.0 - self.equity / torch.clamp(self.peak_eq, min=1e-8), min=0.0, max=1.0)
        cppi = self._cppi_mult()
        dst = torch.clamp(self.daily_sigma_target_vec.squeeze(1), min=1e-6)
        vr = torch.clamp(self.prev_port_vol / dst, min=0.0, max=5.0)
        w_feat = torch.clamp(w_slot / torch.clamp(self.g_max_vec, min=1.0), min=-2.0, max=2.0)
        return torch.stack(
            [w_feat, dd.unsqueeze(1).expand(-1, self.n_slots), (vr - 1.0).unsqueeze(1).expand(-1, self.n_slots), cppi.unsqueeze(1).expand(-1, self.n_slots)],
            dim=-1,
        )

    @torch.no_grad()
    def step(
        self,
        t: int,
        signals: torch.Tensor,      # (G, K)
        risk_mult: torch.Tensor,    # (G,) in [0.40, 1.45]
        band_mult: torch.Tensor,    # (G,) in [0.50, 2.00]
        sl_atr_mult: torch.Tensor,  # (G,) in [6.0, 14.0]
    ) -> dict[str, torch.Tensor]:
        # Local import avoids an engine-package circular import when this module is imported first.
        from trade.engine.house_rl_env import _enforce_net_cap_torch

        om = self.obs_mask[t].to(dtype=self.dtype).unsqueeze(0)
        lm = self.label_mask[t].to(dtype=self.dtype).unsqueeze(0)
        sig_ann = torch.clamp(self.sigma_ann[t].unsqueeze(0), min=0.10)
        sig_d = sig_ann / HOURS_PER_DAY_SQRT
        c1w = self.cost_1w[t].unsqueeze(0)

        sl_m = torch.clamp(sl_atr_mult, 6.0, 14.0).unsqueeze(1)
        r_long = _interp_3grid(sl_m, self.rl6[t].unsqueeze(0), self.rl10[t].unsqueeze(0), self.rl14[t].unsqueeze(0))
        r_short = _interp_3grid(sl_m, self.rs6[t].unsqueeze(0), self.rs10[t].unsqueeze(0), self.rs14[t].unsqueeze(0))
        stp_l = _interp_3grid(sl_m, self.sl6[t].unsqueeze(0), self.sl10[t].unsqueeze(0), self.sl14[t].unsqueeze(0)) >= 0.5
        stp_s = _interp_3grid(sl_m, self.ss6[t].unsqueeze(0), self.ss10[t].unsqueeze(0), self.ss14[t].unsqueeze(0)) >= 0.5

        w_prev_slot, cd_slot, ids_safe, valid_id = self._gather_prev_for_t(t)
        cppi = self._cppi_mult().unsqueeze(1)
        rm = torch.clamp(risk_mult, 0.40, 1.45).unsqueeze(1)
        bm = torch.clamp(band_mult, 0.50, 2.00).unsqueeze(1)
        sigma_tgt_eff = self.daily_sigma_target_vec * rm * cppi
        ann_sigma_tgt_eff = sigma_tgt_eff * HOURS_PER_DAY_SQRT
        net_cap_eff = self.net_cap_vec * cppi

        s_clean = torch.clamp(signals, -1.0, 1.0) * om * (~cd_slot).to(self.dtype)
        w_raw = s_clean / sig_ann
        port_vol_raw = torch.sqrt(torch.sum((w_raw * sig_d) ** 2, dim=1, keepdim=True) + 1e-12)
        gross_raw = torch.sum(torch.abs(w_raw), dim=1, keepdim=True) + 1e-12
        scale = torch.minimum(sigma_tgt_eff / port_vol_raw, self.g_max_vec / gross_raw)
        w_tgt = _enforce_net_cap_torch(w_raw * scale * om, net_cap_eff, self.g_max_vec)

        c_rt = 2.0 * c1w
        half_c_pow = torch.pow(torch.clamp(0.5 * c_rt, min=0.0), 1.0 / 3.0)
        w_pow = torch.pow(torch.abs(w_tgt) + 1e-12, 1.0 / 3.0)
        sig_pow = torch.pow(torch.clamp(ann_sigma_tgt_eff, min=1e-6), 2.0 / 3.0)
        delta = torch.minimum(torch.clamp((self.kappa_b * bm) * half_c_pow * w_pow * sig_pow * 0.1, min=0.0), 0.25 * self.g_max_vec)

        dw_abs = torch.abs(w_tgt - w_prev_slot)
        sign_flip = (w_tgt * w_prev_slot < 0.0) & (torch.abs(w_tgt) > delta)
        exec_mask = (dw_abs > delta) | (w_tgt == 0.0) | sign_flip
        w_exec_slot = torch.where(exec_mask, w_tgt, w_prev_slot) * om

        w_new_sym = torch.zeros_like(self.w_prev_sym)
        active_id_idx = valid_id.nonzero(as_tuple=True)[0]
        if active_id_idx.numel() > 0:
            idx_exp = ids_safe[active_id_idx].unsqueeze(0).expand(self.g_size, -1)
            w_new_sym.scatter_(1, idx_exp, w_exec_slot[:, active_id_idx])
            self.last_c1w_sym.scatter_(1, idx_exp, c1w[:, active_id_idx].expand(self.g_size, -1))

        # Exact single entry-fee accounting (RT-P11-05 fixed)
        dw_sym = torch.abs(w_new_sym - self.w_prev_sym)
        turn_cost_all = torch.sum(dw_sym * self.last_c1w_sym, dim=1)
        pos_long = w_exec_slot > 0.0
        pos_short = w_exec_slot < 0.0
        r_side = torch.where(pos_long, r_long, torch.where(pos_short, r_short, torch.zeros_like(r_long)))
        entry_refund = torch.sum(torch.abs(w_exec_slot) * c1w * lm, dim=1)
        port_raw = torch.sum(torch.abs(w_exec_slot) * r_side * lm, dim=1) + entry_refund

        stopped_slot = ((pos_long & stp_l) | (pos_short & stp_s)) & (lm > 0.5)
        w_after_stop_slot = torch.where(stopped_slot, torch.zeros_like(w_exec_slot), w_exec_slot)
        w_after_stop_sym = torch.zeros_like(self.w_prev_sym)
        cd_new_sym = torch.zeros_like(self.cooldown_sym)
        if active_id_idx.numel() > 0:
            idx_exp = ids_safe[active_id_idx].unsqueeze(0).expand(self.g_size, -1)
            w_after_stop_sym.scatter_(1, idx_exp, w_after_stop_slot[:, active_id_idx])
            cd_new_sym.scatter_(1, idx_exp, stopped_slot[:, active_id_idx])

        r_net = port_raw - turn_cost_all + torch.sum(torch.abs(w_after_stop_slot) * c1w * lm, dim=1)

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
            "ruined": ruined_new,
            "next_state": self.get_state_features(t=min(t + 1, self.t_len - 1)),
        }


def _gauss_lp(x: torch.Tensor, mu: torch.Tensor, std: float | torch.Tensor) -> torch.Tensor:
    s = std if isinstance(std, torch.Tensor) else torch.tensor(float(std), device=x.device, dtype=x.dtype)
    return -0.5 * (((x - mu) / s) ** 2 + 2.0 * torch.log(s) + math.log(2.0 * math.pi))


def rollout_c3_house_signals(
    model: C3HousePPOTransformer,
    xs_all: np.ndarray,
    c3_packed: np.ndarray,
    env_t: dict[str, Any],
    day_range: np.ndarray,
    tier: dict[str, Any],
    device: torch.device,
    *,
    use_cppi: bool = True,
) -> dict[str, np.ndarray]:
    """Deterministic causal evaluation rollout for one leverage tier across ``day_range``."""
    model.eval()
    n_days, _ = env_t["obs_mask"].shape
    n_sym = env_t["mmr_vec"].shape[0]
    sig_out = np.zeros((n_days, n_sym), dtype=np.float64)
    rm_out = np.ones(n_days, dtype=np.float64)
    bm_out = np.ones(n_days, dtype=np.float64)
    sl_out = np.full(n_days, 10.0, dtype=np.float64)

    env = C3HousePPOEnv(
        sigma_ann=env_t["sigma_ann"],
        ret_long_grid=env_t["ret_long_grid"],
        ret_short_grid=env_t["ret_short_grid"],
        stp_long_grid=env_t["stp_long_grid"],
        stp_short_grid=env_t["stp_short_grid"],
        cost_1w=env_t["cost_1w"],
        obs_mask=env_t["obs_mask"],
        label_mask=env_t["label_mask"],
        sym_ids=env_t["sym_ids"],
        n_global_syms=n_sym,
        mmr_vec=env_t["mmr_vec"],
        use_cppi=use_cppi,
    )
    lc = torch.tensor([encode_lev_cond(tier["g_max"], tier["sigma_target"], tier["net_cap"])], dtype=torch.float32, device=device)
    env.reset(
        batch_size=1,
        ann_sigma_targets=torch.tensor([tier["sigma_target"]], dtype=torch.float32, device=device),
        g_max_vec=torch.tensor([tier["g_max"]], dtype=torch.float32, device=device),
        net_cap_vec=torch.tensor([tier["net_cap"]], dtype=torch.float32, device=device),
    )
    sids_np = env_t["sym_ids"].cpu().numpy()
    r_nets = []
    eqs = [1.0]
    with torch.no_grad():
        for di in day_range:
            d_i = int(di)
            xb = torch.from_numpy(xs_all[d_i : d_i + 1]).to(device)
            mb = env_t["obs_mask"][d_i : d_i + 1]
            c3b = torch.from_numpy(c3_packed[d_i : d_i + 1]).to(device)
            st = env.get_state_features(t=d_i)
            out = model.forward_rl(xb, mb, lc, st, c3b)
            step_r = env.step(d_i, out["mu"], out["risk_mult"], out["band_mult"], out["sl_atr_mult"])
            r_nets.append(float(step_r["r_net"][0].item()))
            eqs.append(float(env.equity[0].item()))
            ids = sids_np[d_i]
            ok = ids >= 0
            sig_out[d_i, ids[ok]] = out["mu"][0].cpu().numpy()[ok]
            rm_out[d_i] = float(out["risk_mult"][0].item())
            bm_out[d_i] = float(out["band_mult"][0].item())
            sl_out[d_i] = float(out["sl_atr_mult"][0].item())
    eq_arr = np.asarray(eqs, dtype=np.float64)
    pk = np.maximum.accumulate(eq_arr)
    dd_max = float(np.max(1.0 - eq_arr / np.maximum(pk, 1e-8)))
    logg = float(np.log(max(eq_arr[-1], 1e-6)) / max(len(day_range) / 365.0, 1e-6))
    return {"sig": sig_out, "rm": rm_out, "bm": bm_out, "sl": sl_out, "logg": logg, "max_dd": dd_max}


def _state_dict_sha256(state: dict[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for k in sorted(state):
        h.update(k.encode("utf-8"))
        h.update(state[k].detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def walkforward_update_days(
    day_ts_ms: np.ndarray,
    sel_days: np.ndarray,
    *,
    every_days: int = WALK_UPDATE_EVERY_DAYS,
) -> np.ndarray:
    """Return Selection day indices at ``sel_start + k*every_days`` (k >= 1)."""
    dr = np.asarray(sel_days, dtype=np.int64)
    if dr.size == 0:
        return np.empty(0, dtype=np.int64)
    ts = np.asarray(day_ts_ms, dtype=np.int64)
    ts_sel = ts[dr]
    t0 = int(ts_sel[0])
    last = int(ts_sel[-1])
    step_ms = int(every_days) * DAY_MS
    out: list[int] = []
    k = 1
    while t0 + k * step_ms <= last:
        target = t0 + k * step_ms
        pos = int(np.searchsorted(ts_sel, target, side="left"))
        if pos < dr.size:
            d = int(dr[pos])
            if not out or out[-1] != d:
                out.append(d)
        k += 1
    return np.asarray(out, dtype=np.int64)


def select_walkforward_pool(
    day_ts_ms: np.ndarray,
    label_end_ms: np.ndarray,
    history_days: np.ndarray,
    update_day: int,
    *,
    window_days: int = WALK_WINDOW_DAYS,
    holdout_days: int = WALK_HOLDOUT_DAYS,
    embargo_ms: int = WALK_EMBARGO_MS,
    valid_day_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Split matured, unsealed history into (train_pool, latest holdout) for one update.

    Strictly causal: every selected row has ``label_end + embargo <= update_ts`` and
    ``day_ts <= update_ts``. Timestamps are asserted strictly below ``SEALED_CUTOFF_MS``.
    """
    ts = np.asarray(day_ts_ms, dtype=np.int64)
    le = np.asarray(label_end_ms, dtype=np.int64)
    hd = np.asarray(history_days, dtype=np.int64)
    hd = hd[hd >= 0]
    upd_day = int(update_day)
    upd_ts = int(ts[upd_day])
    lo = upd_ts - int(window_days) * DAY_MS
    elig = (
        (hd <= upd_day)
        & (ts[hd] <= upd_ts)
        & (ts[hd] >= lo)
        & (le[hd] >= 0)
        & (le[hd] + int(embargo_ms) <= upd_ts)
    )
    if valid_day_mask is not None:
        elig = elig & np.asarray(valid_day_mask, dtype=bool)[hd]
    chosen = hd[elig]
    chosen = chosen[np.argsort(ts[chosen], kind="stable")]
    if chosen.size > 0:
        assert int(np.max(ts[chosen])) < SEALED_CUTOFF_MS, "walk-forward pool reached sealed cutoff"
        assert int(np.max(le[chosen])) < SEALED_CUTOFF_MS, "walk-forward label reached sealed cutoff"
    info = {
        "matured_count": int(chosen.size),
        "window_start_ts_ms": int(lo),
        "max_label_end_ts_ms": int(np.max(le[chosen])) if chosen.size else -1,
    }
    if chosen.size <= int(holdout_days):
        return chosen[:0], chosen, info
    holdout = chosen[-int(holdout_days):]
    train_pool = chosen[:-int(holdout_days)]
    assert set(int(x) for x in train_pool).isdisjoint(set(int(x) for x in holdout))
    assert np.all(le[train_pool] + int(embargo_ms) <= upd_ts)
    assert np.all(le[holdout] + int(embargo_ms) <= upd_ts)
    return train_pool, holdout, info


def score_c3_house_policy(
    model: C3HousePPOTransformer,
    xs_all: np.ndarray,
    c3_packed: np.ndarray,
    env_t: dict[str, Any],
    days: np.ndarray,
    device: torch.device,
    *,
    use_cppi: bool = True,
    tiers: tuple[dict[str, Any], ...] = P12_LEV_TIERS,
) -> tuple[float, dict[str, Any]]:
    """Deterministic multi-tier holdout score ``mean(logg - 1.5*max(0, DD-0.22))``."""
    ds = np.asarray(days, dtype=np.int64)
    if ds.size == 0:
        return -1e9, {}
    scores: list[float] = []
    details: dict[str, Any] = {}
    for ti in tiers:
        rv = rollout_c3_house_signals(model, xs_all, c3_packed, env_t, ds, ti, device, use_cppi=use_cppi)
        sc = float(rv["logg"] - 1.5 * max(0.0, rv["max_dd"] - 0.22))
        scores.append(sc)
        details[ti["tier"]] = {
            "score": round(sc, 6),
            "logg": round(float(rv["logg"]), 6),
            "max_dd": round(float(rv["max_dd"]), 6),
        }
    return float(np.mean(scores)), details


def _ppo_update_on_chunk(
    model: C3HousePPOTransformer,
    xs_all: np.ndarray,
    c3_packed: np.ndarray,
    env_t: dict[str, Any],
    c_days: np.ndarray,
    *,
    device: torch.device,
    intervals_only: bool,
    lr: float = WALK_LR,
    ppo_epochs: int = WALK_PPO_EPOCHS,
    beta_kl: float = 0.008,
    clip_eps: float = 0.20,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    rm_std: float = WALK_RM_STD,
    bm_std: float = WALK_BM_STD,
    sl_std: float = WALK_SL_STD,
) -> C3HousePPOTransformer:
    """Run PPO updates for one matured contiguous chunk; mutates and returns ``model``."""
    ref_model = copy.deepcopy(model).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    n_sym = env_t["mmr_vec"].shape[0]
    g_sz = len(P12_LEV_TIERS)
    lc_g = torch.tensor([encode_lev_cond(t["g_max"], t["sigma_target"], t["net_cap"]) for t in P12_LEV_TIERS], dtype=torch.float32, device=device)
    ast_g = torch.tensor([t["sigma_target"] for t in P12_LEV_TIERS], dtype=torch.float32, device=device)
    gm_g = torch.tensor([t["g_max"] for t in P12_LEV_TIERS], dtype=torch.float32, device=device)
    nc_g = torch.tensor([t["net_cap"] for t in P12_LEV_TIERS], dtype=torch.float32, device=device)

    env = C3HousePPOEnv(
        sigma_ann=env_t["sigma_ann"],
        ret_long_grid=env_t["ret_long_grid"],
        ret_short_grid=env_t["ret_short_grid"],
        stp_long_grid=env_t["stp_long_grid"],
        stp_short_grid=env_t["stp_short_grid"],
        cost_1w=env_t["cost_1w"],
        obs_mask=env_t["obs_mask"],
        label_mask=env_t["label_mask"],
        sym_ids=env_t["sym_ids"],
        n_global_syms=n_sym,
        mmr_vec=env_t["mmr_vec"],
        use_cppi=True,
    )
    env.reset(batch_size=g_sz, ann_sigma_targets=ast_g, g_max_vec=gm_g, net_cap_vec=nc_g)
    model.eval()

    st_buf, ac_buf, rm_buf, bm_buf, sl_buf, lp_buf, v_buf, r_buf, d_buf = [], [], [], [], [], [], [], [], []
    with torch.no_grad():
        for di in c_days:
            d_i = int(di)
            xb = torch.from_numpy(xs_all[d_i : d_i + 1]).to(device).expand(g_sz, -1, -1, -1)
            mb = env_t["obs_mask"][d_i : d_i + 1].expand(g_sz, -1)
            mf = mb.to(torch.float32)
            c3b = torch.from_numpy(c3_packed[d_i : d_i + 1]).to(device).expand(g_sz, -1)
            st_t = env.get_state_features(t=d_i)
            out = model.forward_rl(xb, mb, lc_g, st_t, c3b)
            if intervals_only:
                a_coin = out["mu"]
                lp_coin = torch.zeros(g_sz, device=device)
            else:
                std_c = torch.exp(torch.clamp(out["log_std"], -3.0, -0.5))
                a_coin = torch.clamp(out["mu"] + std_c * torch.randn_like(out["mu"]), -1.0, 1.0) * mf
                lp_coin = (_gauss_lp(a_coin, out["mu"], std_c) * mf).sum(dim=1)
            rm_a = torch.clamp(out["risk_mult"] + rm_std * torch.randn_like(out["risk_mult"]), 0.40, 1.45)
            bm_a = torch.clamp(out["band_mult"] + bm_std * torch.randn_like(out["band_mult"]), 0.50, 2.00)
            sl_a = torch.clamp(out["sl_atr_mult"] + sl_std * torch.randn_like(out["sl_atr_mult"]), 6.0, 14.0)
            lp = (
                lp_coin
                + _gauss_lp(rm_a, out["risk_mult"], rm_std)
                + _gauss_lp(bm_a, out["band_mult"], bm_std)
                + _gauss_lp(sl_a, out["sl_atr_mult"], sl_std)
            )
            step_r = env.step(d_i, a_coin, rm_a, bm_a, sl_a)
            st_buf.append(st_t)
            ac_buf.append(a_coin)
            rm_buf.append(rm_a)
            bm_buf.append(bm_a)
            sl_buf.append(sl_a)
            lp_buf.append(lp)
            v_buf.append(out["value"])
            r_buf.append(step_r["reward"])
            d_buf.append(step_r["ruined"].to(torch.float32))

    t_len = len(c_days)
    advs = torch.zeros((t_len, g_sz), dtype=torch.float32, device=device)
    rets = torch.zeros((t_len, g_sz), dtype=torch.float32, device=device)
    gae = torch.zeros(g_sz, dtype=torch.float32, device=device)
    next_v = torch.zeros(g_sz, dtype=torch.float32, device=device)
    for k in range(t_len - 1, -1, -1):
        nd = 1.0 - d_buf[k]
        delta = r_buf[k] + gamma * next_v * nd - v_buf[k]
        gae = delta + gamma * gae_lambda * nd * gae
        advs[k] = gae
        rets[k] = gae + v_buf[k]
        next_v = v_buf[k]
    advs = (advs - advs.mean()) / advs.std().clamp(min=1e-6)

    model.eval()
    for _ in range(ppo_epochs):
        for k in range(0, t_len, 8):
            opt.zero_grad(set_to_none=True)
            loss_acc = torch.tensor(0.0, device=device)
            cnt = 0
            for j in range(k, min(k + 8, t_len)):
                d_i = int(c_days[j])
                xb = torch.from_numpy(xs_all[d_i : d_i + 1]).to(device).expand(g_sz, -1, -1, -1)
                mb = env_t["obs_mask"][d_i : d_i + 1].expand(g_sz, -1)
                mf = mb.to(torch.float32)
                c3b = torch.from_numpy(c3_packed[d_i : d_i + 1]).to(device).expand(g_sz, -1)
                out = model.forward_rl(xb, mb, lc_g, st_buf[j], c3b)
                with torch.no_grad():
                    ro = ref_model.forward_rl(xb, mb, lc_g, st_buf[j], c3b)
                if intervals_only:
                    lp_c = torch.zeros(g_sz, device=device)
                    kl_c = torch.tensor(0.0, device=device)
                else:
                    std_c = torch.exp(torch.clamp(out["log_std"], -3.0, -0.5))
                    lp_c = (_gauss_lp(ac_buf[j], out["mu"], std_c) * mf).sum(dim=1)
                    kl_c = (((out["mu"] - ro["mu"]) ** 2) * mf).sum() / mf.sum().clamp(min=1.0)
                lp = (
                    lp_c
                    + _gauss_lp(rm_buf[j], out["risk_mult"], rm_std)
                    + _gauss_lp(bm_buf[j], out["band_mult"], bm_std)
                    + _gauss_lp(sl_buf[j], out["sl_atr_mult"], sl_std)
                )
                ratio = torch.exp(torch.clamp(lp - lp_buf[j], -5.0, 5.0))
                aj = advs[j]
                pi_loss = -torch.minimum(ratio * aj, torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * aj).mean()
                v_loss = F.mse_loss(out["value"], rets[j])
                kl_int = (
                    ((out["risk_mult"] - ro["risk_mult"]) ** 2).mean()
                    + ((out["band_mult"] - ro["band_mult"]) ** 2).mean()
                    + (((out["sl_atr_mult"] - ro["sl_atr_mult"]) / 4.0) ** 2).mean()
                )
                loss_acc = loss_acc + pi_loss + 0.5 * v_loss + beta_kl * (kl_c + kl_int)
                cnt += 1
            (loss_acc / max(cnt, 1)).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    return model


def build_walkforward_schedule(
    initial_model: C3HousePPOTransformer,
    xs_all: np.ndarray,
    c3_packed: np.ndarray,
    env_t: dict[str, Any],
    day_ts_ms: np.ndarray,
    label_end_ms: np.ndarray,
    history_days: np.ndarray,
    sel_days: np.ndarray,
    *,
    device: torch.device,
    seed: int,
    intervals_only: bool,
    valid_day_mask: np.ndarray | None = None,
    update_iters: int = WALK_UPDATE_ITERS,
) -> dict[str, Any]:
    """Build causal walk-forward PPO checkpoints on matured Selection labels (Sec 3.5)."""
    updates = walkforward_update_days(day_ts_ms, sel_days)
    model = copy.deepcopy(initial_model).to(device).eval()
    checkpoints: list[dict[str, Any]] = []
    logs: list[dict[str, Any]] = []
    for uidx, upd in enumerate(updates, start=1):
        upd_day = int(upd)
        train_pool, holdout, pinfo = select_walkforward_pool(
            day_ts_ms, label_end_ms, history_days, upd_day,
            window_days=WALK_WINDOW_DAYS, holdout_days=WALK_HOLDOUT_DAYS,
            embargo_ms=WALK_EMBARGO_MS, valid_day_mask=valid_day_mask,
        )
        entry: dict[str, Any] = {
            "update_idx": int(uidx),
            "update_day": upd_day,
            "update_ts_ms": int(day_ts_ms[upd_day]),
            "n_train": int(train_pool.size),
            "n_holdout": int(holdout.size),
            **pinfo,
        }
        if train_pool.size == 0 or holdout.size == 0:
            entry.update({"skipped": True, "accepted": False})
            logs.append(entry)
            continue
        old_score, old_det = score_c3_house_policy(model, xs_all, c3_packed, env_t, holdout, device, use_cppi=True)
        rng = np.random.default_rng(int(seed) + 10_000 * int(uidx))
        candidate = copy.deepcopy(model).to(device).eval()
        clen = min(WALK_CHUNK_DAYS, int(train_pool.size))
        chunk_start = int(rng.integers(0, int(train_pool.size) - clen + 1))
        chunk = train_pool[chunk_start : chunk_start + clen]
        for it in range(int(update_iters)):
            torch.manual_seed(int(seed) + 20_000 * int(uidx) + it)
            candidate = _ppo_update_on_chunk(
                candidate, xs_all, c3_packed, env_t, chunk,
                device=device, intervals_only=intervals_only,
                lr=WALK_LR, ppo_epochs=WALK_PPO_EPOCHS,
            )
        new_score, new_det = score_c3_house_policy(candidate, xs_all, c3_packed, env_t, holdout, device, use_cppi=True)
        accepted = bool(math.isfinite(new_score) and math.isfinite(old_score) and new_score > old_score)
        entry.update({
            "skipped": False,
            "chunk_days": int(clen),
            "chunk_first_day": int(chunk[0]),
            "chunk_last_day": int(chunk[-1]),
            "max_train_label_end_ts_ms": int(np.max(label_end_ms[train_pool])),
            "max_holdout_label_end_ts_ms": int(np.max(label_end_ms[holdout])),
            "old_score": round(float(old_score), 6),
            "new_score": round(float(new_score), 6),
            "old_details": old_det,
            "new_details": new_det,
            "accepted": accepted,
        })
        if accepted:
            model.load_state_dict(candidate.state_dict())
            cpu_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            digest = _state_dict_sha256(cpu_state)
            checkpoints.append({"update_day": upd_day, "update_idx": int(uidx), "state": cpu_state, "sha256": digest})
            entry["state_sha256"] = digest
        logs.append(entry)
    final_state = checkpoints[-1]["state"] if checkpoints else {k: v.detach().cpu().clone() for k, v in initial_model.state_dict().items()}
    return {
        "model": model,
        "checkpoints": checkpoints,
        "logs": logs,
        "final_state": final_state,
        "final_state_sha256": _state_dict_sha256(final_state),
        "n_updates": int(len(updates)),
        "n_accepted": int(sum(1 for l in logs if l.get("accepted"))),
    }


def rollout_walkforward_c3_house_signals(
    initial_model: C3HousePPOTransformer,
    checkpoints: list[dict[str, Any]],
    xs_all: np.ndarray,
    c3_packed: np.ndarray,
    env_t: dict[str, Any],
    day_range: np.ndarray,
    tier: dict[str, Any],
    device: torch.device,
    *,
    use_cppi: bool = True,
) -> dict[str, Any]:
    """Deterministic causal walk-forward rollout: accepted checkpoint at day ``d`` is applied before signal ``d``."""
    model = copy.deepcopy(initial_model).to(device).eval()
    n_days, _ = env_t["obs_mask"].shape
    n_sym = env_t["mmr_vec"].shape[0]
    sig_out = np.zeros((n_days, n_sym), dtype=np.float64)
    rm_out = np.ones(n_days, dtype=np.float64)
    bm_out = np.ones(n_days, dtype=np.float64)
    sl_out = np.full(n_days, 10.0, dtype=np.float64)

    env = C3HousePPOEnv(
        sigma_ann=env_t["sigma_ann"],
        ret_long_grid=env_t["ret_long_grid"],
        ret_short_grid=env_t["ret_short_grid"],
        stp_long_grid=env_t["stp_long_grid"],
        stp_short_grid=env_t["stp_short_grid"],
        cost_1w=env_t["cost_1w"],
        obs_mask=env_t["obs_mask"],
        label_mask=env_t["label_mask"],
        sym_ids=env_t["sym_ids"],
        n_global_syms=n_sym,
        mmr_vec=env_t["mmr_vec"],
        use_cppi=use_cppi,
    )
    lc = torch.tensor([encode_lev_cond(tier["g_max"], tier["sigma_target"], tier["net_cap"])], dtype=torch.float32, device=device)
    env.reset(
        batch_size=1,
        ann_sigma_targets=torch.tensor([tier["sigma_target"]], dtype=torch.float32, device=device),
        g_max_vec=torch.tensor([tier["g_max"]], dtype=torch.float32, device=device),
        net_cap_vec=torch.tensor([tier["net_cap"]], dtype=torch.float32, device=device),
    )
    sids_np = env_t["sym_ids"].cpu().numpy()
    cp_map = {int(cp["update_day"]): cp["state"] for cp in checkpoints}
    r_nets: list[float] = []
    eqs = [1.0]
    applied: list[int] = []
    with torch.no_grad():
        for di in day_range:
            d_i = int(di)
            if d_i in cp_map:
                model.load_state_dict(cp_map[d_i])
                applied.append(d_i)
            xb = torch.from_numpy(xs_all[d_i : d_i + 1]).to(device)
            mb = env_t["obs_mask"][d_i : d_i + 1]
            c3b = torch.from_numpy(c3_packed[d_i : d_i + 1]).to(device)
            st = env.get_state_features(t=d_i)
            out = model.forward_rl(xb, mb, lc, st, c3b)
            step_r = env.step(d_i, out["mu"], out["risk_mult"], out["band_mult"], out["sl_atr_mult"])
            r_nets.append(float(step_r["r_net"][0].item()))
            eqs.append(float(env.equity[0].item()))
            ids = sids_np[d_i]
            ok = ids >= 0
            sig_out[d_i, ids[ok]] = out["mu"][0].cpu().numpy()[ok]
            rm_out[d_i] = float(out["risk_mult"][0].item())
            bm_out[d_i] = float(out["band_mult"][0].item())
            sl_out[d_i] = float(out["sl_atr_mult"][0].item())
    eq_arr = np.asarray(eqs, dtype=np.float64)
    pk = np.maximum.accumulate(eq_arr)
    dd_max = float(np.max(1.0 - eq_arr / np.maximum(pk, 1e-8)))
    logg = float(np.log(max(eq_arr[-1], 1e-6)) / max(len(day_range) / 365.0, 1e-6))
    return {
        "sig": sig_out, "rm": rm_out, "bm": bm_out, "sl": sl_out,
        "logg": logg, "max_dd": dd_max, "applied_checkpoints": applied,
    }


def train_c3_house_ppo_seed(
    xs_all: np.ndarray,
    c3_packed: np.ndarray,
    env_t_pre: dict[str, Any],
    train_days: np.ndarray,
    val_days: np.ndarray,
    *,
    device: torch.device,
    seed: int = 20261201,
    intervals_only: bool = False,
    n_iters: int = 14,
    ppo_epochs: int = 2,
    lr: float = 8e-5,
    beta_kl: float = 0.008,
    clip_eps: float = 0.20,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    chunk_days: int = 64,
) -> dict[str, Any]:
    """Train 1 seed of ``C3HousePPOTransformer`` (~1.01M params) on RX 7800 XT GPU (Pre-train ONLY)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    model = C3HousePPOTransformer(intervals_only=intervals_only).to(device)
    ref_model = copy.deepcopy(model).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    n_sym = env_t_pre["mmr_vec"].shape[0]
    g_sz = len(P12_LEV_TIERS)
    lc_g = torch.tensor([encode_lev_cond(t["g_max"], t["sigma_target"], t["net_cap"]) for t in P12_LEV_TIERS], dtype=torch.float32, device=device)
    ast_g = torch.tensor([t["sigma_target"] for t in P12_LEV_TIERS], dtype=torch.float32, device=device)
    gm_g = torch.tensor([t["g_max"] for t in P12_LEV_TIERS], dtype=torch.float32, device=device)
    nc_g = torch.tensor([t["net_cap"] for t in P12_LEV_TIERS], dtype=torch.float32, device=device)

    env = C3HousePPOEnv(
        sigma_ann=env_t_pre["sigma_ann"],
        ret_long_grid=env_t_pre["ret_long_grid"],
        ret_short_grid=env_t_pre["ret_short_grid"],
        stp_long_grid=env_t_pre["stp_long_grid"],
        stp_short_grid=env_t_pre["stp_short_grid"],
        cost_1w=env_t_pre["cost_1w"],
        obs_mask=env_t_pre["obs_mask"],
        label_mask=env_t_pre["label_mask"],
        sym_ids=env_t_pre["sym_ids"],
        n_global_syms=n_sym,
        mmr_vec=env_t_pre["mmr_vec"],
        use_cppi=True,
    )

    rm_std, bm_std, sl_std = 0.10, 0.12, 0.60
    best_score = -1e9
    best_state = copy.deepcopy(model.state_dict())
    best_iter = 0
    history = []

    for it in range(1, n_iters + 1):
        max_st = max(0, len(train_days) - chunk_days)
        st_off = int(rng.integers(0, max_st + 1)) if max_st > 0 else 0
        c_days = train_days[st_off : st_off + chunk_days]

        env.reset(batch_size=g_sz, ann_sigma_targets=ast_g, g_max_vec=gm_g, net_cap_vec=nc_g)
        model.eval()  # RT-P9-04: eval mode during rollout/old_logp/KL

        st_buf, ac_buf, rm_buf, bm_buf, sl_buf, lp_buf, v_buf, r_buf, d_buf = [], [], [], [], [], [], [], [], []
        with torch.no_grad():
            for di in c_days:
                d_i = int(di)
                xb = torch.from_numpy(xs_all[d_i : d_i + 1]).to(device).expand(g_sz, -1, -1, -1)
                mb = env_t_pre["obs_mask"][d_i : d_i + 1].expand(g_sz, -1)
                mf = mb.to(torch.float32)
                c3b = torch.from_numpy(c3_packed[d_i : d_i + 1]).to(device).expand(g_sz, -1)
                st_t = env.get_state_features(t=d_i)
                out = model.forward_rl(xb, mb, lc_g, st_t, c3b)

                if intervals_only:
                    a_coin = out["mu"]
                    lp_coin = torch.zeros(g_sz, device=device)
                else:
                    std_c = torch.exp(torch.clamp(out["log_std"], -3.0, -0.5))
                    a_coin = torch.clamp(out["mu"] + std_c * torch.randn_like(out["mu"]), -1.0, 1.0) * mf
                    lp_coin = (_gauss_lp(a_coin, out["mu"], std_c) * mf).sum(dim=1)

                # ALL 3 interval heads stochastically sampled into logp (RT-P11-01 fixed!)
                rm_a = torch.clamp(out["risk_mult"] + rm_std * torch.randn_like(out["risk_mult"]), 0.40, 1.45)
                bm_a = torch.clamp(out["band_mult"] + bm_std * torch.randn_like(out["band_mult"]), 0.50, 2.00)
                sl_a = torch.clamp(out["sl_atr_mult"] + sl_std * torch.randn_like(out["sl_atr_mult"]), 6.0, 14.0)
                lp = lp_coin + _gauss_lp(rm_a, out["risk_mult"], rm_std) + _gauss_lp(bm_a, out["band_mult"], bm_std) + _gauss_lp(sl_a, out["sl_atr_mult"], sl_std)

                step_r = env.step(d_i, a_coin, rm_a, bm_a, sl_a)
                st_buf.append(st_t)
                ac_buf.append(a_coin)
                rm_buf.append(rm_a)
                bm_buf.append(bm_a)
                sl_buf.append(sl_a)
                lp_buf.append(lp)
                v_buf.append(out["value"])
                r_buf.append(step_r["reward"])
                d_buf.append(step_r["ruined"].to(torch.float32))

        t_len = len(c_days)
        advs = torch.zeros((t_len, g_sz), dtype=torch.float32, device=device)
        rets = torch.zeros((t_len, g_sz), dtype=torch.float32, device=device)
        gae = torch.zeros(g_sz, dtype=torch.float32, device=device)
        next_v = torch.zeros(g_sz, dtype=torch.float32, device=device)
        for k in range(t_len - 1, -1, -1):
            nd = 1.0 - d_buf[k]
            delta = r_buf[k] + gamma * next_v * nd - v_buf[k]
            gae = delta + gamma * gae_lambda * nd * gae
            advs[k] = gae
            rets[k] = gae + v_buf[k]
            next_v = v_buf[k]
        advs = (advs - advs.mean()) / advs.std().clamp(min=1e-6)

        model.eval()
        for _ in range(ppo_epochs):
            for k in range(0, t_len, 8):
                opt.zero_grad(set_to_none=True)
                loss_acc = torch.tensor(0.0, device=device)
                cnt = 0
                for j in range(k, min(k + 8, t_len)):
                    d_i = int(c_days[j])
                    xb = torch.from_numpy(xs_all[d_i : d_i + 1]).to(device).expand(g_sz, -1, -1, -1)
                    mb = env_t_pre["obs_mask"][d_i : d_i + 1].expand(g_sz, -1)
                    mf = mb.to(torch.float32)
                    c3b = torch.from_numpy(c3_packed[d_i : d_i + 1]).to(device).expand(g_sz, -1)
                    out = model.forward_rl(xb, mb, lc_g, st_buf[j], c3b)
                    with torch.no_grad():
                        ro = ref_model.forward_rl(xb, mb, lc_g, st_buf[j], c3b)
                    if intervals_only:
                        lp_c = torch.zeros(g_sz, device=device)
                        kl_c = torch.tensor(0.0, device=device)
                    else:
                        std_c = torch.exp(torch.clamp(out["log_std"], -3.0, -0.5))
                        lp_c = (_gauss_lp(ac_buf[j], out["mu"], std_c) * mf).sum(dim=1)
                        kl_c = (((out["mu"] - ro["mu"]) ** 2) * mf).sum() / mf.sum().clamp(min=1.0)
                    lp = lp_c + _gauss_lp(rm_buf[j], out["risk_mult"], rm_std) + _gauss_lp(bm_buf[j], out["band_mult"], bm_std) + _gauss_lp(sl_buf[j], out["sl_atr_mult"], sl_std)
                    ratio = torch.exp(torch.clamp(lp - lp_buf[j], -5.0, 5.0))
                    aj = advs[j]
                    pi_loss = -torch.minimum(ratio * aj, torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * aj).mean()
                    v_loss = F.mse_loss(out["value"], rets[j])
                    kl_int = (
                        ((out["risk_mult"] - ro["risk_mult"]) ** 2).mean()
                        + ((out["band_mult"] - ro["band_mult"]) ** 2).mean()
                        + (((out["sl_atr_mult"] - ro["sl_atr_mult"]) / 4.0) ** 2).mean()
                    )
                    loss_acc = loss_acc + pi_loss + 0.5 * v_loss + beta_kl * (kl_c + kl_int)
                    cnt += 1
                (loss_acc / max(cnt, 1)).backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

        # Early-stop strictly on internal Pre-train Val across {2x, 5x, 7x}
        sc_tiers = []
        diag_5x = {}
        for ti in P12_LEV_TIERS[1:]:
            rv = rollout_c3_house_signals(model, xs_all, c3_packed, env_t_pre, val_days, ti, device, use_cppi=True)
            sc_tiers.append(rv["logg"] - 1.5 * max(0.0, rv["max_dd"] - 0.22))
            if ti["tier"] == "5x":
                diag_5x = {"rm": float(np.mean(rv["rm"][val_days])), "bm": float(np.mean(rv["bm"][val_days])), "sl": float(np.mean(rv["sl"][val_days])), "logg": rv["logg"], "dd": rv["max_dd"]}
        vsc = float(np.mean(sc_tiers))
        history.append({"iter": it, "val_score": round(vsc, 4), **{k: round(v, 4) for k, v in diag_5x.items()}})
        if vsc > best_score:
            best_score = vsc
            best_state = copy.deepcopy(model.state_dict())
            best_iter = it

    model.load_state_dict(best_state)
    model.eval()
    return {"model": model, "n_params": count_parameters(model), "best_iter": int(best_iter), "best_val_score": float(best_score), "history": history}
