"""Phase 14 Looped ~10M Cross-Asset Transformer (recurrent-depth / weight-shared loops).

Architecture (strictly causal in time, permutation-equivariant across coins, zero coin ID embedding):
  - Input: ``x`` ``(B_days, N_coins, L=64, F=16)``, ``active_mask`` ``(B_days, N_coins)``, ``lev_cond`` ``(B, 3)``
  - ``input_proj``: ``Linear(16, 384)`` + fixed sinusoidal PE (``L=64``)
  - Temporal stack: 3 unique causal ``TransformerEncoderLayer(384, 4, 1664, dropout=0.25, GELU, norm_first)``
    **re-applied recurrently ``R_temporal=3`` times** (weight-shared loop; stochastic loop-drop in training)
  - Cross-asset stack: 2 unique ``TransformerEncoderLayer`` blocks across active coins,
    **re-applied ``R_cross=2`` times** (``src_key_padding_mask = ~active_mask``)
  - Leverage conditioning ``Linear(3, 384)`` added to every coin representation (House pattern)
  - Heads:
    - multi-horizon pretrain: ``Linear(384, 4)`` for H={1,3,7,14}d + aux vol/funding heads -> ``9,376,390`` params
    - RL actor-critic: state_proj + actor + log_std + risk_mult MLP + critic MLP -> ``9,425,796`` params

Unique-parameter accounting (locked; assert in tests/Modal run):
  encoder layer = 1,872,896 (attn 591,360 + FFN 1,280,000 + norms 1,536)
  core = 5 unique layers (9,364,480) + input_proj (6,528) + lev_embed (1,536) + 2 LayerNorms (1,536) = 9,374,080
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from trade.signals.cross_asset_mtf import XASSET_HORIZONS_H
from trade.signals.house_features import NUM_HOUSE_FEATURES
from trade.signals.house_rl_transformer import HOUSE_LEV_DIM, HOUSE_STATE_DIM, encode_lev_cond

LOOPED_IN_DIM: int = NUM_HOUSE_FEATURES  # 16 daily features
LOOPED_SEQ_LEN: int = 64
LOOPED_D_MODEL: int = 384
LOOPED_N_HEADS: int = 4
LOOPED_D_FF: int = 1664
LOOPED_TEMPORAL_UNIQUE: int = 3
LOOPED_CROSS_UNIQUE: int = 2
LOOPED_TEMPORAL_LOOPS: int = 3
LOOPED_CROSS_LOOPS: int = 2
LOOPED_DROPOUT: float = 0.25
LOOPED_LOOP_DROP_P: float = 0.10
INIT_ACTOR_LOG_STD: float = -1.6
RES_SCALE: float = 0.50

EXPECTED_LOOPED_CORE_PARAMS: int = 9_374_080
EXPECTED_LOOPED_MH_PARAMS: int = 9_376_390
EXPECTED_LOOPED_RL_PARAMS: int = 9_425_796


def count_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def _sinusoidal_pe(seq_len: int, d_model: int) -> torch.Tensor:
    pos = torch.arange(seq_len, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10_000.0) / d_model))
    pe = torch.zeros(seq_len, d_model, dtype=torch.float32)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe.unsqueeze(0)


class LoopedCrossAssetTradingTransformer(nn.Module):
    """~9.4M unique-parameter causal temporal + cross-asset Transformer with recurrent looped stacks."""

    def __init__(
        self,
        in_dim: int = LOOPED_IN_DIM,
        seq_len: int = LOOPED_SEQ_LEN,
        d_model: int = LOOPED_D_MODEL,
        n_heads: int = LOOPED_N_HEADS,
        d_ff: int = LOOPED_D_FF,
        n_temporal_unique: int = LOOPED_TEMPORAL_UNIQUE,
        n_cross_unique: int = LOOPED_CROSS_UNIQUE,
        temporal_loops: int = LOOPED_TEMPORAL_LOOPS,
        cross_loops: int = LOOPED_CROSS_LOOPS,
        dropout: float = LOOPED_DROPOUT,
        head_type: str = "multi_horizon",
    ) -> None:
        super().__init__()
        if head_type not in ("multi_horizon", "rl_actor_critic"):
            raise ValueError(f"Unsupported head_type: {head_type!r}")
        self.in_dim = int(in_dim)
        self.seq_len = int(seq_len)
        self.d_model = int(d_model)
        self.head_type = head_type
        self.temporal_loops = int(temporal_loops)
        self.cross_loops = int(cross_loops)

        self.input_proj = nn.Linear(in_dim, d_model)
        self.register_buffer("pos_enc", _sinusoidal_pe(self.seq_len, d_model), persistent=False)
        self.drop = nn.Dropout(dropout)

        def _layer() -> nn.TransformerEncoderLayer:
            return nn.TransformerEncoderLayer(
                d_model=d_model, nhead=n_heads, dim_feedforward=d_ff, dropout=dropout,
                activation="gelu", batch_first=True, norm_first=True,
            )

        self.temporal_encoder = nn.TransformerEncoder(_layer(), num_layers=n_temporal_unique, enable_nested_tensor=False)
        self.temporal_norm = nn.LayerNorm(d_model)
        self.cross_encoder = nn.TransformerEncoder(_layer(), num_layers=n_cross_unique, enable_nested_tensor=False)
        self.final_norm = nn.LayerNorm(d_model)
        self.lev_embed = nn.Linear(HOUSE_LEV_DIM, d_model)
        self.register_buffer(
            "causal_mask",
            nn.Transformer.generate_square_subsequent_mask(self.seq_len, dtype=torch.float32),
            persistent=False,
        )

        if head_type == "multi_horizon":
            self.sft_head = nn.Linear(d_model, len(XASSET_HORIZONS_H))
            self.aux_vol_head = nn.Linear(d_model, 1)
            self.aux_funding_head = nn.Linear(d_model, 1)
        else:
            self.state_proj = nn.Linear(HOUSE_STATE_DIM, d_model)
            self.actor_head = nn.Linear(d_model, 1)
            self.actor_log_std = nn.Parameter(torch.full((1,), INIT_ACTOR_LOG_STD, dtype=torch.float32))
            self.risk_mult_head = nn.Sequential(nn.Linear(d_model, 64), nn.GELU(), nn.Linear(64, 1))
            self.critic_head = nn.Sequential(nn.Linear(d_model, 64), nn.GELU(), nn.Linear(64, 1))

    # -- param-count assertions (only meaningful at locked default sizes) --
    def assert_expected_params(self) -> None:
        if (
            self.d_model == LOOPED_D_MODEL and self.in_dim == LOOPED_IN_DIM
            and self.temporal_encoder.num_layers == LOOPED_TEMPORAL_UNIQUE
            and self.cross_encoder.num_layers == LOOPED_CROSS_UNIQUE
        ):
            n = count_parameters(self)
            exp = EXPECTED_LOOPED_MH_PARAMS if self.head_type == "multi_horizon" else EXPECTED_LOOPED_RL_PARAMS
            assert n == exp, f"Looped param count {n} != expected {exp}"

    def init_zero_rl_heads(self) -> None:
        """Zero-init state_proj/actor/risk_mult-final so step-0 == M8 anchor and risk_mult == 1.0."""
        assert self.head_type == "rl_actor_critic"
        nn.init.zeros_(self.state_proj.weight)
        nn.init.zeros_(self.state_proj.bias)
        nn.init.zeros_(self.actor_head.weight)
        nn.init.zeros_(self.actor_head.bias)
        final_rm = self.risk_mult_head[-1]
        assert isinstance(final_rm, nn.Linear)
        nn.init.zeros_(final_rm.weight)
        nn.init.zeros_(final_rm.bias)
        with torch.no_grad():
            self.actor_log_std.fill_(INIT_ACTOR_LOG_STD)

    def load_backbone_from(self, other: "LoopedCrossAssetTradingTransformer") -> None:
        self.input_proj.load_state_dict(other.input_proj.state_dict())
        self.temporal_encoder.load_state_dict(other.temporal_encoder.state_dict())
        self.temporal_norm.load_state_dict(other.temporal_norm.state_dict())
        self.cross_encoder.load_state_dict(other.cross_encoder.state_dict())
        self.final_norm.load_state_dict(other.final_norm.state_dict())
        self.lev_embed.load_state_dict(other.lev_embed.state_dict())

    def encode_backbone(
        self,
        x: torch.Tensor,
        active_mask: torch.Tensor,
        lev_cond: torch.Tensor,
        *,
        loop_drop_p: float = 0.0,
    ) -> torch.Tensor:
        """Encode ``(B, N, L, F)`` + mask + lev_cond into ``(B, N, d_model)`` with recurrent loops."""
        bsz, n_coins, seq_l, feat_d = x.shape
        am = active_mask.to(dtype=torch.bool)
        xt = x.reshape(bsz * n_coins, seq_l, feat_d)
        h = self.drop(self.input_proj(xt) + self.pos_enc[:, :seq_l, :])
        cm = self.causal_mask[:seq_l, :seq_l].to(dtype=h.dtype, device=h.device)
        for r in range(self.temporal_loops):
            if r > 0 and self.training and loop_drop_p > 0.0:
                if float(torch.rand((), device=h.device).item()) < loop_drop_p:
                    break
            h = self.temporal_encoder(h, mask=cm, is_causal=True)
        h = self.temporal_norm(h)
        h_last = h[:, -1, :].reshape(bsz, n_coins, self.d_model)

        am_f = am.unsqueeze(-1).to(dtype=h_last.dtype)
        h_last = h_last * am_f
        any_active = am.any(dim=1)
        safe_pad = ~am
        if not bool(any_active.all()):
            safe_pad = safe_pad.clone()
            safe_pad[~any_active, 0] = False
        hc = h_last
        for r in range(self.cross_loops):
            if r > 0 and self.training and loop_drop_p > 0.0:
                if float(torch.rand((), device=h.device).item()) < loop_drop_p:
                    break
            hc = self.cross_encoder(hc, src_key_padding_mask=safe_pad)
        h_out = self.final_norm(hc)
        le = self.lev_embed(lev_cond.to(dtype=h_out.dtype, device=h_out.device)).unsqueeze(1)
        return (h_out + le) * am_f

    def forward_mh(
        self,
        x: torch.Tensor,
        active_mask: torch.Tensor,
        lev_cond: torch.Tensor,
        *,
        loop_drop_p: float = LOOPED_LOOP_DROP_P,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(mh_pred (B,N,4), aux_pred (B,N,2) [vol, funding])``."""
        assert self.head_type == "multi_horizon"
        h = self.encode_backbone(x, active_mask, lev_cond, loop_drop_p=loop_drop_p)
        am_f = active_mask.to(dtype=h.dtype).unsqueeze(-1)
        mh = self.sft_head(h) * am_f
        aux = torch.cat([self.aux_vol_head(h), self.aux_funding_head(h)], dim=-1) * am_f
        return mh, aux

    def forward_rl(
        self,
        x: torch.Tensor,
        active_mask: torch.Tensor,
        lev_cond: torch.Tensor,
        state_feats: torch.Tensor,
        base_signal: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Return dict with residual ``mu`` over ``base_signal``, ``risk_mult in [0.50, 1.50]``, ``value``."""
        assert self.head_type == "rl_actor_critic"
        h = self.encode_backbone(x, active_mask, lev_cond, loop_drop_p=0.0)
        am_f = active_mask.to(dtype=h.dtype).unsqueeze(-1)
        hs = (h + self.state_proj(state_feats.to(dtype=h.dtype))) * am_f
        res = RES_SCALE * torch.tanh(self.actor_head(hs).squeeze(-1))
        mu = torch.clamp(base_signal.to(dtype=h.dtype) + res, -1.0, 1.0) * active_mask.to(dtype=h.dtype)
        denom = am_f.sum(dim=1).clamp(min=1.0)
        h_pool = (hs * am_f).sum(dim=1) / denom
        rm_raw = self.risk_mult_head(h_pool).squeeze(-1)
        risk_mult = 1.0 + 0.50 * torch.tanh(rm_raw)
        value = self.critic_head(h_pool).squeeze(-1)
        return {
            "mu": mu,
            "res_mu": res * active_mask.to(dtype=h.dtype),
            "log_std": self.actor_log_std.expand_as(mu),
            "risk_mult": risk_mult,
            "value": value,
        }

    def forward(self, x: torch.Tensor, active_mask: torch.Tensor, lev_cond: torch.Tensor, **kwargs):
        if self.head_type == "multi_horizon":
            return self.forward_mh(x, active_mask, lev_cond, loop_drop_p=float(kwargs.get("loop_drop_p", 0.0)))
        return self.forward_rl(
            x, active_mask, lev_cond,
            kwargs["state_feats"], kwargs["base_signal"],
        )


__all__ = [
    "LOOPED_CROSS_LOOPS",
    "LOOPED_CROSS_UNIQUE",
    "LOOPED_D_FF",
    "LOOPED_D_MODEL",
    "LOOPED_IN_DIM",
    "LOOPED_LOOP_DROP_P",
    "LOOPED_N_HEADS",
    "LOOPED_SEQ_LEN",
    "LOOPED_TEMPORAL_LOOPS",
    "LOOPED_TEMPORAL_UNIQUE",
    "EXPECTED_LOOPED_CORE_PARAMS",
    "EXPECTED_LOOPED_MH_PARAMS",
    "EXPECTED_LOOPED_RL_PARAMS",
    "LoopedCrossAssetTradingTransformer",
    "count_parameters",
    "encode_lev_cond",
]
