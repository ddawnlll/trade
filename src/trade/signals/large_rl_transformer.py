"""~1.01M-parameter GPU LargeCrossAssetTradingTransformer with SFT, PPO & GRPO post-training.

Architecture (zero coin ID embedding -> strictly permutation-equivariant across coins):
  - ``input_proj``: ``Linear(12, 128)`` + fixed sinusoidal PE (``L=64d``) -> ``1,664``
  - ``temporal_encoder``: 3 causal ``TransformerEncoderLayer(128, 4, 512, dropout=0.25, GELU, norm_first)`` -> ``594,816``
  - ``temporal_norm``: ``LayerNorm(128)`` -> ``256``
  - ``cross_encoder``: 2 cross-asset ``TransformerEncoderLayer(128, 4, 512, dropout=0.25, GELU, norm_first)`` -> ``396,544``
  - ``final_norm``: ``LayerNorm(128)`` -> ``256``
  - **Shared backbone subtotal: ``993,536`` params**
  - SFT multi-horizon head (``head_type="multi_horizon"``): ``Linear(128, 4)`` -> **``994,052``** total
  - RL actor-critic heads (``head_type="rl_actor_critic"``):
      ``state_proj (512) + actor_head (129) + actor_log_std (1) + risk_mult_head (8,321) + critic_head (8,321)``
      -> **``1,010,820``** total params/seed.
"""

from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from trade.device import peak_memory_mb, reset_peak_memory, sync_device
from trade.engine.rl_env import CryptoPerpTradingEnv
from trade.signals.cross_asset_mtf import (
    XASSET_HORIZONS_H,
    XASSET_IN_DIM,
    XASSET_SEQ_LEN,
    build_day_cross_section_batch,
    count_parameters,
)
from trade.signals.meta_linear import DAILY_VOL_TARGET_1X, volnorm_llog_loss

LARGE_D_MODEL: int = 128
LARGE_N_HEADS: int = 4
LARGE_D_FF: int = 512
LARGE_TEMPORAL_LAYERS: int = 3
LARGE_CROSS_LAYERS: int = 2
LARGE_DROPOUT: float = 0.25
LARGE_STATE_DIM: int = 3

EXPECTED_LARGE_BACKBONE_PARAMS: int = 993_536
EXPECTED_M10_SFT_MH_PARAMS: int = 994_052
EXPECTED_M10_RL_PARAMS: int = 1_010_820

INIT_ACTOR_LOG_STD: float = -1.6  # std ~ 0.20 in residual raw space
RES_SCALE: float = 0.50


def _sinusoidal_pe(seq_len: int, d_model: int) -> torch.Tensor:
    pos = torch.arange(seq_len, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10_000.0) / d_model))
    pe = torch.zeros(seq_len, d_model, dtype=torch.float32)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe.unsqueeze(0)


class LargeCrossAssetTradingTransformer(nn.Module):
    """~1.01M-parameter causal temporal + cross-asset Transformer with RL actor-critic heads."""

    def __init__(
        self,
        in_dim: int = XASSET_IN_DIM,
        seq_len: int = XASSET_SEQ_LEN,
        d_model: int = LARGE_D_MODEL,
        n_heads: int = LARGE_N_HEADS,
        d_ff: int = LARGE_D_FF,
        n_temporal_layers: int = LARGE_TEMPORAL_LAYERS,
        n_cross_layers: int = LARGE_CROSS_LAYERS,
        dropout: float = LARGE_DROPOUT,
        head_type: str = "rl_actor_critic",
    ) -> None:
        super().__init__()
        if head_type not in ("multi_horizon", "rl_actor_critic"):
            raise ValueError(f"Unsupported head_type: {head_type!r}")
        self.in_dim = int(in_dim)
        self.seq_len = int(seq_len)
        self.d_model = int(d_model)
        self.head_type = head_type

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

        self.register_buffer(
            "causal_mask",
            nn.Transformer.generate_square_subsequent_mask(self.seq_len, dtype=torch.float32),
            persistent=False,
        )

        if head_type == "multi_horizon":
            self.sft_head = nn.Linear(d_model, len(XASSET_HORIZONS_H))
        else:
            self.state_proj = nn.Linear(LARGE_STATE_DIM, d_model)
            self.actor_head = nn.Linear(d_model, 1)
            self.actor_log_std = nn.Parameter(torch.full((1,), INIT_ACTOR_LOG_STD, dtype=torch.float32))
            self.risk_mult_head = nn.Sequential(
                nn.Linear(d_model, 64), nn.GELU(), nn.Linear(64, 1)
            )
            self.critic_head = nn.Sequential(
                nn.Linear(d_model, 64), nn.GELU(), nn.Linear(64, 1)
            )

    def init_zero_rl_heads(self) -> None:
        """Zero-init state_proj, actor_head, and risk_mult final layer (step-0 == M8, m_t == 1.0)."""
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

    def load_backbone_from(self, other: "LargeCrossAssetTradingTransformer") -> None:
        self.input_proj.load_state_dict(other.input_proj.state_dict())
        self.temporal_encoder.load_state_dict(other.temporal_encoder.state_dict())
        self.temporal_norm.load_state_dict(other.temporal_norm.state_dict())
        self.cross_encoder.load_state_dict(other.cross_encoder.state_dict())
        self.final_norm.load_state_dict(other.final_norm.state_dict())

    def encode_backbone(self, x: torch.Tensor, active_mask: torch.Tensor) -> torch.Tensor:
        """Encode ``(B, N, L, F)`` + ``active_mask (B, N)`` into ``(B, N, d_model)``."""
        bsz, n_coins, seq_l, feat_d = x.shape
        am = active_mask.to(dtype=torch.bool)
        xt = x.reshape(bsz * n_coins, seq_l, feat_d)
        h = self.drop(self.input_proj(xt) + self.pos_enc[:, :seq_l, :])
        cm = self.causal_mask[:seq_l, :seq_l].to(dtype=h.dtype, device=h.device)
        h = self.temporal_encoder(h, mask=cm, is_causal=True)
        h = self.temporal_norm(h)
        h_last = h[:, -1, :].reshape(bsz, n_coins, self.d_model)

        am_f = am.unsqueeze(-1).to(dtype=h_last.dtype)
        h_last = h_last * am_f

        any_active = am.any(dim=1)
        safe_pad_mask = ~am
        if not bool(any_active.all()):
            safe_pad_mask = safe_pad_mask.clone()
            safe_pad_mask[~any_active] = False

        hc = self.cross_encoder(h_last, src_key_padding_mask=safe_pad_mask)
        hc = self.final_norm(hc)
        return hc * am_f

    def forward_heads(
        self,
        h_base: torch.Tensor,      # (B, N, d_model)
        active_mask: torch.Tensor, # (B, N) bool
        state_feats: torch.Tensor | None = None, # (B, N, 3)
        *,
        return_rm_raw: bool = False,
    ) -> Any:
        """Return ``(mu_raw (B,N), risk_mult (B,), value (B,))`` (plus optional ``rm_raw``)."""
        am_f = active_mask.to(dtype=h_base.dtype).unsqueeze(-1)
        if state_feats is not None:
            h = (h_base + self.state_proj(state_feats)) * am_f
        else:
            h = h_base * am_f
        mu_raw = self.actor_head(h).squeeze(-1) * active_mask.to(dtype=h_base.dtype)

        denom = torch.clamp(am_f.sum(dim=1), min=1.0)
        h_pool = h.sum(dim=1) / denom  # (B, d_model)
        rm_raw = self.risk_mult_head(h_pool).squeeze(-1)
        # m_t in [0.50, 1.50], exactly 1.0 when final layer is zero-initialized
        risk_mult = 1.0 + 0.50 * torch.tanh(rm_raw)
        value = self.critic_head(h_pool).squeeze(-1)
        if return_rm_raw:
            return mu_raw, risk_mult, value, rm_raw
        return mu_raw, risk_mult, value

    def forward(
        self,
        x: torch.Tensor,
        active_mask: torch.Tensor,
        state_feats: torch.Tensor | None = None,
    ) -> Any:
        h = self.encode_backbone(x, active_mask)
        if self.head_type == "multi_horizon":
            return self.sft_head(h) * active_mask.to(dtype=h.dtype).unsqueeze(-1)
        return self.forward_heads(h, active_mask, state_feats=state_feats)


# ---------------------------------------------------------------------------
# Tensor Builder Helpers
# ---------------------------------------------------------------------------

def _build_env_tensors(
    x_std_daily: np.ndarray,
    s_base_daily: np.ndarray,
    sigma_ann_daily: np.ndarray,
    top30_daily: np.ndarray,
    missing_count_daily: np.ndarray,
    labels: dict[str, np.ndarray],
    day_indices: np.ndarray,
    device: torch.device,
    *,
    max_slots: int = 30,
) -> dict[str, Any]:
    """Pack a contiguous range of days into fixed-slot GPU tensors for fast SFT/RL.

    Separates strictly causal ``obs_mask`` (available at day ``t``, RT-P9-01) from
    ``label_mask`` (realized ``ret_24h``/``fund_24h`` finite) and returns global
    ``sym_ids`` so ``CryptoPerpTradingEnv`` tracks turnover by symbol ID (RT-P9-02).
    """
    n_global = int(x_std_daily.shape[1])
    xb, mb, idxb = build_day_cross_section_batch(
        x_std_daily, top30_daily & np.isfinite(s_base_daily), missing_count_daily, day_indices, max_slots=max_slots
    )
    t_c = len(day_indices)
    sb = np.zeros((t_c, max_slots), dtype=np.float32)
    sa = np.ones((t_c, max_slots), dtype=np.float32)
    r24 = np.zeros((t_c, max_slots), dtype=np.float32)
    f24 = np.zeros((t_c, max_slots), dtype=np.float32)
    c1w = np.full((t_c, max_slots), 0.00125, dtype=np.float32)
    obs_m = np.zeros((t_c, max_slots), dtype=bool)
    lbl_m = np.zeros((t_c, max_slots), dtype=bool)
    for bi, di_np in enumerate(day_indices):
        di = int(di_np)
        vs = mb[bi]
        if not np.any(vs):
            continue
        syms = idxb[bi, vs]
        sb_s = s_base_daily[di, syms]
        sa_s = sigma_ann_daily[di, syms]
        r_s = labels["ret_24h"][di, syms]
        f_s = labels["fund_24h"][di, syms]
        c_s = labels["cost_1w"][di, syms]
        ok_obs = np.isfinite(sb_s) & np.isfinite(sa_s) & (sa_s > 0.0)
        ok_lbl = ok_obs & np.isfinite(r_s) & np.isfinite(f_s)
        sb[bi, vs] = np.where(ok_obs, sb_s, 0.0)
        sa[bi, vs] = np.where(ok_obs, sa_s, 1.0)
        r24[bi, vs] = np.where(ok_lbl, r_s, 0.0)
        f24[bi, vs] = np.where(ok_lbl, f_s, 0.0)
        c1w[bi, vs] = np.where(np.isfinite(c_s), c_s, 0.00125)
        obs_m[bi, vs] = ok_obs
        lbl_m[bi, vs] = ok_lbl

    return {
        "x": torch.from_numpy(xb).to(device),
        "m": torch.from_numpy(mb).to(device),
        "sb": torch.from_numpy(sb).to(device),
        "sa": torch.from_numpy(sa).to(device),
        "r24": torch.from_numpy(r24).to(device),
        "f24": torch.from_numpy(f24).to(device),
        "c1w": torch.from_numpy(c1w).to(device),
        "vm": torch.from_numpy(lbl_m).to(device),
        "obs_m": torch.from_numpy(obs_m).to(device),
        "sym_ids": torch.from_numpy(idxb).to(device),
        "n_global": n_global,
        "idxb": idxb,
        "day_indices": np.asarray(day_indices, dtype=np.int64),
    }


def rollout_deterministic_signals(
    model: LargeCrossAssetTradingTransformer,
    x_std_daily: np.ndarray,
    s_base_daily: np.ndarray,
    sigma_ann_daily: np.ndarray,
    active_daily: np.ndarray,
    missing_count_daily: np.ndarray,
    labels: dict[str, np.ndarray],
    day_indices: np.ndarray,
    device: torch.device,
    *,
    max_slots: int = 30,
    g_max: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Run strictly causal sequential deterministic rollout returning ``(sig_daily, rm_daily, stats)``."""
    model.eval()
    d_len, n_sym, _ = x_std_daily.shape
    sig_out = np.full((d_len, n_sym), np.nan, dtype=np.float64)
    rm_out = np.ones(d_len, dtype=np.float64)

    # Note: for symbols outside training top30 slot order, keep slot-based causal env strictly aligned
    ct = _build_env_tensors(
        x_std_daily, s_base_daily, sigma_ann_daily, active_daily, missing_count_daily, labels, day_indices, device, max_slots=max_slots
    )
    env = CryptoPerpTradingEnv(
        ct["sa"], ct["r24"], ct["f24"], ct["c1w"], ct["obs_m"],
        label_mask=ct["vm"],
        sym_ids=ct["sym_ids"],
        n_global_syms=ct["n_global"],
        daily_sigma_target=DAILY_VOL_TARGET_1X * g_max,
        g_max=g_max,
    )
    state = env.reset(batch_size=1)

    log_rs: list[float] = []
    eqs: list[float] = [1.0]
    ruined_any = False

    with torch.no_grad():
        # Encode causal backbone in chunks of 32 days (no cross-day attention!)
        t_c = len(day_indices)
        h_all = torch.empty((t_c, max_slots, model.d_model), device=device, dtype=torch.float32)
        for st in range(0, t_c, 32):
            h_all[st : st + 32] = model.encode_backbone(ct["x"][st : st + 32], ct["m"][st : st + 32])

        for ti in range(t_c):
            di = int(day_indices[ti])
            hb = h_all[ti : ti + 1]
            mb = ct["m"][ti : ti + 1]
            mu_raw, rm, _ = model.forward_heads(hb, mb, state_feats=state)
            res = RES_SCALE * torch.tanh(mu_raw)
            sig = torch.clamp(ct["sb"][ti : ti + 1] + res, -1.0, 1.0)
            step_out = env.step(ti, sig, rm)
            state = step_out["next_state"]

            log_rs.append(float(step_out["log_r"][0].item()))
            eqs.append(float(env.equity[0].item()))
            ruined_any = ruined_any or bool(step_out["ruined"][0].item())

            rm_out[di] = float(rm[0].item())
            m_np = ct["m"][ti].cpu().numpy()
            if np.any(m_np):
                syms = ct["idxb"][ti, m_np]
                sig_out[di, syms] = sig[0, m_np].cpu().numpy().astype(np.float64)

    eq_arr = np.asarray(eqs, dtype=np.float64)
    peak = np.maximum.accumulate(np.maximum(eq_arr, 0.0))
    max_dd = float(np.max(np.where(peak > 0.0, 1.0 - eq_arr / peak, 0.0)))
    ann_logg = float(np.mean(log_rs) * 365.0) if log_rs else 0.0
    score = ann_logg - 1.5 * max_dd - (10.0 if ruined_any else 0.0)
    return sig_out, rm_out, {
        "ann_log_growth": ann_logg,
        "max_dd": max_dd,
        "ruined": float(ruined_any),
        "val_score": float(score),
        "rm_mean": float(np.mean(rm_out[day_indices])) if len(day_indices) > 0 else 1.0,
        "rm_min": float(np.min(rm_out[day_indices])) if len(day_indices) > 0 else 1.0,
        "rm_max": float(np.max(rm_out[day_indices])) if len(day_indices) > 0 else 1.0,
    }


# ---------------------------------------------------------------------------
# Stage 1: SFT Warm-Start (M10a_1m_sft = frozen pi_ref)
# ---------------------------------------------------------------------------

def train_m10a_sft(
    x_std_daily: np.ndarray,
    s_base_daily: np.ndarray,
    sigma_ann_daily: np.ndarray,
    top30_daily: np.ndarray,
    missing_count_daily: np.ndarray,
    mh_targets: np.ndarray,
    mh_masks: np.ndarray,
    labels: dict[str, np.ndarray],
    train_days: np.ndarray,
    val_days: np.ndarray,
    device: torch.device,
    *,
    seed: int = 20260901,
    pre_epochs: int = 20,
    pre_patience: int = 5,
    ft_epochs: int = 18,
    ft_patience: int = 5,
    batch_size: int = 16,
    chunk_len: int = 32,
    lr_pre: float = 3e-4,
    lr_ft: float = 1e-4,
    weight_decay: float = 3e-2,
    beta_res: float = 0.05,
    max_slots: int = 30,
) -> tuple[LargeCrossAssetTradingTransformer, dict[str, Any]]:
    """Stage 1a multi-horizon pretrain + Stage 1b zero-init M8-residual VolNorm L_log SFT."""
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)

    # --- Stage 1a: Multi-horizon Huber pretrain ---
    pre_model = LargeCrossAssetTradingTransformer(head_type="multi_horizon").to(device)
    assert count_parameters(pre_model) == EXPECTED_M10_SFT_MH_PARAMS

    x_tr, m_tr, idx_tr = build_day_cross_section_batch(x_std_daily, top30_daily, missing_count_daily, train_days, max_slots=max_slots)
    x_va, m_va, idx_va = build_day_cross_section_batch(x_std_daily, top30_daily, missing_count_daily, val_days, max_slots=max_slots)
    n_h = len(XASSET_HORIZONS_H)

    def _gather(ds: np.ndarray, mb: np.ndarray, idxb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        yb = np.zeros((len(ds), max_slots, n_h), dtype=np.float32)
        ym = np.zeros((len(ds), max_slots, n_h), dtype=np.float32)
        for bi, di_np in enumerate(ds):
            di = int(di_np)
            vs = mb[bi]
            if np.any(vs):
                syms = idxb[bi, vs]
                yb[bi, vs] = np.where(mh_masks[di, syms], mh_targets[di, syms], 0.0)
                ym[bi, vs] = mh_masks[di, syms].astype(np.float32)
        return yb, ym

    y_tr, ym_tr = _gather(train_days, m_tr, idx_tr)
    y_va, ym_va = _gather(val_days, m_va, idx_va)

    opt_p = torch.optim.AdamW(pre_model.parameters(), lr=lr_pre, weight_decay=weight_decay)
    sched_p = torch.optim.lr_scheduler.CosineAnnealingLR(opt_p, T_max=pre_epochs, eta_min=lr_pre * 0.05)
    huber = nn.HuberLoss(reduction="none", delta=1.0)
    reset_peak_memory(device)

    best_pre_val = float("inf")
    best_pre_ep = 0
    best_pre_state = copy.deepcopy(pre_model.state_dict())
    no_imp = 0
    for ep in range(1, pre_epochs + 1):
        pre_model.train()
        perm = rng.permutation(len(train_days))
        for st in range(0, len(train_days), batch_size):
            bi = perm[st : st + batch_size]
            xb = torch.from_numpy(x_tr[bi]).to(device)
            mb = torch.from_numpy(m_tr[bi]).to(device)
            yb = torch.from_numpy(y_tr[bi]).to(device)
            ymb = torch.from_numpy(ym_tr[bi]).to(device)
            opt_p.zero_grad()
            pred = pre_model(xb, mb)
            loss = (huber(pred, yb) * ymb).sum() / torch.clamp(ymb.sum(), min=1.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(pre_model.parameters(), 1.0)
            opt_p.step()
        sched_p.step()

        pre_model.eval()
        with torch.no_grad():
            vn, vd = 0.0, 0.0
            for st in range(0, len(val_days), 32):
                pred = pre_model(torch.from_numpy(x_va[st : st + 32]).to(device), torch.from_numpy(m_va[st : st + 32]).to(device))
                yb = torch.from_numpy(y_va[st : st + 32]).to(device)
                ymb = torch.from_numpy(ym_va[st : st + 32]).to(device)
                vn += float((huber(pred, yb) * ymb).sum().item())
                vd += float(ymb.sum().item())
            vl = vn / max(vd, 1.0)
        if vl < best_pre_val - 1e-5:
            best_pre_val, best_pre_ep, no_imp = vl, ep, 0
            best_pre_state = copy.deepcopy(pre_model.state_dict())
        else:
            no_imp += 1
            if no_imp >= pre_patience:
                break
    pre_model.load_state_dict(best_pre_state)

    # --- Stage 1b: Actor-critic model with zero-init RL heads trained via differentiable VolNorm L_log ---
    model = LargeCrossAssetTradingTransformer(head_type="rl_actor_critic").to(device)
    model.load_backbone_from(pre_model)
    model.init_zero_rl_heads()
    assert count_parameters(model) == EXPECTED_M10_RL_PARAMS

    train_ct = [
        _build_env_tensors(
            x_std_daily, s_base_daily, sigma_ann_daily, top30_daily, missing_count_daily, labels,
            train_days[st : st + chunk_len], device, max_slots=max_slots,
        )
        for st in range(0, len(train_days), chunk_len)
        if len(train_days[st : st + chunk_len]) >= 2
    ]
    val_ct = _build_env_tensors(
        x_std_daily, s_base_daily, sigma_ann_daily, top30_daily, missing_count_daily, labels, val_days, device, max_slots=max_slots
    )

    def _sft_chunk_loss(ct: dict[str, Any]) -> torch.Tensor:
        hb = model.encode_backbone(ct["x"], ct["m"])
        mu_raw, _, _ = model.forward_heads(hb, ct["m"], state_feats=None)
        res = RES_SCALE * torch.tanh(mu_raw)
        sig = torch.clamp(ct["sb"] + res, -1.0, 1.0)
        l_obj, _ = volnorm_llog_loss(
            sig, ct["sa"], ct["r24"], ct["f24"], ct["c1w"], ct["vm"],
            daily_sigma_target=DAILY_VOL_TARGET_1X, g_max=1.0, m_cost=2.0, eps_c=1e-4, lambda_var=0.5,
        )
        vmf = ct["vm"].to(res.dtype)
        return l_obj + beta_res * (torch.sum((res * vmf) ** 2) / torch.clamp(vmf.sum(), min=1.0))

    # Step-0 check: exact identity with M8_lin8_cal and m_t == 1.0
    model.eval()
    with torch.no_grad():
        mu0, rm0, _ = model(val_ct["x"][:16], val_ct["m"][:16], state_feats=None)
        step0_mu_err = float(mu0.abs().max().item())
        step0_rm_err = float((rm0 - 1.0).abs().max().item())
        assert step0_mu_err == 0.0 and step0_rm_err == 0.0
        val0 = float(_sft_chunk_loss(val_ct).item())

    # Freeze critic/state/risk_mult during pure SFT stage so only backbone + actor_head adapt cleanly
    sft_params = [
        p for n, p in model.named_parameters()
        if not n.startswith(("critic_head", "risk_mult_head", "state_proj", "actor_log_std"))
    ]
    opt_f = torch.optim.AdamW(sft_params, lr=lr_ft, weight_decay=weight_decay)
    best_ft_val = val0
    best_ft_ep = 0
    best_ft_state = copy.deepcopy(model.state_dict())
    no_imp = 0

    for ep in range(1, ft_epochs + 1):
        model.train()
        for ct in train_ct:
            opt_f.zero_grad()
            loss = _sft_chunk_loss(ct)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(sft_params, 1.0)
            opt_f.step()
        model.eval()
        with torch.no_grad():
            vl = float(_sft_chunk_loss(val_ct).item())
        if vl < best_ft_val - 1e-6:
            best_ft_val, best_ft_ep, no_imp = vl, ep, 0
            best_ft_state = copy.deepcopy(model.state_dict())
        else:
            no_imp += 1
            if no_imp >= ft_patience:
                break

    sync_device(device)
    model.load_state_dict(best_ft_state)
    info = {
        "seed": int(seed),
        "n_params_sft_mh": EXPECTED_M10_SFT_MH_PARAMS,
        "n_params_rl": EXPECTED_M10_RL_PARAMS,
        "pre_best_ep": int(best_pre_ep),
        "pre_best_val": float(best_pre_val),
        "ft_val0": float(val0),
        "ft_best_ep": int(best_ft_ep),
        "ft_best_val": float(best_ft_val),
        "step0_mu_err": step0_mu_err,
        "step0_rm_err": step0_rm_err,
        "peak_vram_mb": round(peak_memory_mb(device), 2),
    }
    return model, info


# ---------------------------------------------------------------------------
# Stage 2A: Clipped PPO with KL-to-reference (M10b_1m_ppo)
# ---------------------------------------------------------------------------

def _gaussian_logp(act: torch.Tensor, mu: torch.Tensor, std: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    lp = -0.5 * (((act - mu) / std) ** 2 + 2.0 * torch.log(std) + math.log(2.0 * math.pi))
    return (lp * mask).sum(dim=-1) / torch.clamp(mask.sum(dim=-1), min=1.0)


def _gaussian_kl(mu_p: torch.Tensor, std_p: torch.Tensor, mu_ref: torch.Tensor, std_ref: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    kl = torch.log(std_ref / std_p) + (std_p * std_p + (mu_p - mu_ref) ** 2) / (2.0 * std_ref * std_ref) - 0.5
    return (kl * mask).sum(dim=-1) / torch.clamp(mask.sum(dim=-1), min=1.0)


def train_m10b_ppo(
    ref_model: LargeCrossAssetTradingTransformer,
    x_std_daily: np.ndarray,
    s_base_daily: np.ndarray,
    sigma_ann_daily: np.ndarray,
    top30_daily: np.ndarray,
    missing_count_daily: np.ndarray,
    labels: dict[str, np.ndarray],
    train_days: np.ndarray,
    val_days: np.ndarray,
    device: torch.device,
    *,
    seed: int = 20260901,
    n_iters: int = 18,
    ep_len: int = 64,
    ppo_epochs: int = 2,
    lr: float = 5e-5,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    clip_eps: float = 0.20,
    beta_kl: float = 0.05,
    c_val: float = 0.5,
    c_ent: float = 0.005,
    max_slots: int = 30,
) -> tuple[LargeCrossAssetTradingTransformer, dict[str, Any]]:
    """On-policy clipped PPO post-training anchored by KL(pi || pi_ref) to frozen M10a."""
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed + 100)

    pi_ref = copy.deepcopy(ref_model).to(device)
    pi_ref.eval()
    for p in pi_ref.parameters():
        p.requires_grad_(False)

    model = copy.deepcopy(ref_model).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    reset_peak_memory(device)

    # Pre-cache frozen reference backbone outputs for all train days
    tr_ct = _build_env_tensors(
        x_std_daily, s_base_daily, sigma_ann_daily, top30_daily, missing_count_daily, labels, train_days, device, max_slots=max_slots
    )
    with torch.no_grad():
        ref_h_all = torch.empty((len(train_days), max_slots, pi_ref.d_model), device=device, dtype=torch.float32)
        for st in range(0, len(train_days), 32):
            ref_h_all[st : st + 32] = pi_ref.encode_backbone(tr_ct["x"][st : st + 32], tr_ct["m"][st : st + 32])

    _, _, val0_st = rollout_deterministic_signals(
        model, x_std_daily, s_base_daily, sigma_ann_daily, top30_daily, missing_count_daily, labels, val_days, device, max_slots=max_slots
    )
    best_score = float(val0_st["val_score"])
    best_iter = 0
    best_state = copy.deepcopy(model.state_dict())
    history: list[dict[str, float]] = []

    max_start = max(0, len(train_days) - ep_len)
    for it in range(1, n_iters + 1):
        s0 = int(rng.integers(0, max_start + 1))
        sl = slice(s0, min(s0 + ep_len, len(train_days)))
        t_ep = sl.stop - sl.start
        env = CryptoPerpTradingEnv(
            tr_ct["sa"][sl], tr_ct["r24"][sl], tr_ct["f24"][sl], tr_ct["c1w"][sl], tr_ct["obs_m"][sl],
            label_mask=tr_ct["vm"][sl],
            sym_ids=tr_ct["sym_ids"][sl],
            n_global_syms=tr_ct["n_global"],
        )
        state = env.reset(batch_size=1)

        # Rollout trajectory (jointly sample residual signals AND risk multiplier m_t)
        states_buf = torch.empty((t_ep, max_slots, LARGE_STATE_DIM), device=device, dtype=torch.float32)
        acts_buf = torch.empty((t_ep, max_slots), device=device, dtype=torch.float32)
        rm_acts_buf = torch.empty(t_ep, device=device, dtype=torch.float32)
        old_lp_buf = torch.empty(t_ep, device=device, dtype=torch.float32)
        old_val_buf = torch.empty(t_ep, device=device, dtype=torch.float32)
        rew_buf = torch.empty(t_ep, device=device, dtype=torch.float32)
        done_buf = torch.empty(t_ep, device=device, dtype=torch.float32)
        ref_mu_buf = torch.empty((t_ep, max_slots), device=device, dtype=torch.float32)
        ref_rm_mu_buf = torch.empty(t_ep, device=device, dtype=torch.float32)
        ref_std_val = torch.exp(torch.clamp(pi_ref.actor_log_std, -3.0, -0.5)).detach()
        rm_std = torch.tensor(0.20, device=device, dtype=torch.float32)

        model.eval()
        with torch.no_grad():
            h_roll = model.encode_backbone(tr_ct["x"][sl], tr_ct["m"][sl])
            cur_std = torch.exp(torch.clamp(model.actor_log_std, -3.0, -0.5))
            for ti in range(t_ep):
                states_buf[ti] = state[0]
                mb = tr_ct["m"][sl][ti : ti + 1]
                mu_r, _, val, rm_mu = model.forward_heads(h_roll[ti : ti + 1], mb, state_feats=state, return_rm_raw=True)
                mu_ref, _, _, rm_ref_mu = pi_ref.forward_heads(ref_h_all[sl][ti : ti + 1], mb, state_feats=state, return_rm_raw=True)
                act = mu_r + torch.randn_like(mu_r) * cur_std
                rm_act = rm_mu + torch.randn_like(rm_mu) * rm_std
                rm_exec = 1.0 + 0.50 * torch.tanh(rm_act)
                res = RES_SCALE * torch.tanh(act)
                sig = torch.clamp(tr_ct["sb"][sl][ti : ti + 1] + res, -1.0, 1.0)
                st_out = env.step(ti, sig, rm_exec)
                acts_buf[ti] = act[0]
                rm_acts_buf[ti] = rm_act[0]
                lp_sig = _gaussian_logp(act, mu_r, cur_std, mb.to(torch.float32))[0]
                lp_rm = (-0.5 * (((rm_act - rm_mu) / rm_std) ** 2 + 2.0 * torch.log(rm_std) + math.log(2.0 * math.pi)))[0]
                old_lp_buf[ti] = lp_sig + 0.25 * lp_rm
                old_val_buf[ti] = val[0]
                rew_buf[ti] = st_out["reward"][0]
                done_buf[ti] = st_out["newly_ruined"][0].to(torch.float32)
                ref_mu_buf[ti] = mu_ref[0]
                ref_rm_mu_buf[ti] = rm_ref_mu[0]
                state = st_out["next_state"]

        # GAE advantage computation
        adv = torch.zeros(t_ep, device=device, dtype=torch.float32)
        last_gae = 0.0
        for ti in reversed(range(t_ep)):
            nxt_v = 0.0 if ti == t_ep - 1 else float(old_val_buf[ti + 1].item())
            non_term = 1.0 - float(done_buf[ti].item())
            delta = float(rew_buf[ti].item()) + gamma * nxt_v * non_term - float(old_val_buf[ti].item())
            last_gae = delta + gamma * gae_lambda * non_term * last_gae
            adv[ti] = last_gae
        ret = adv + old_val_buf
        adv_norm = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-6)

        # Clipped PPO updates with FULL end-to-end backbone + risk_mult_head gradient
        # Keep model.eval() during ratio/KL forward so dropout noise does not inflate step-0 KL (RT-P9-04)
        model.eval()
        last_kl, last_loss = 0.0, 0.0
        mb_f = tr_ct["m"][sl].to(torch.float32)
        for _ in range(ppo_epochs):
            opt.zero_grad()
            hb = model.encode_backbone(tr_ct["x"][sl], tr_ct["m"][sl])
            mu_n, _, val_n, rm_mu_n = model.forward_heads(hb, tr_ct["m"][sl], state_feats=states_buf, return_rm_raw=True)
            std_n = torch.exp(torch.clamp(model.actor_log_std, -3.0, -0.5))
            lp_sig = _gaussian_logp(acts_buf, mu_n, std_n, mb_f)
            lp_rm = -0.5 * (((rm_acts_buf - rm_mu_n) / rm_std) ** 2 + 2.0 * torch.log(rm_std) + math.log(2.0 * math.pi))
            new_lp = lp_sig + 0.25 * lp_rm
            ratio = torch.exp(torch.clamp(new_lp - old_lp_buf, -10.0, 10.0))
            surr1 = ratio * adv_norm
            surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_norm
            pol_loss = -torch.mean(torch.minimum(surr1, surr2))
            val_loss = torch.mean((val_n - ret) ** 2)
            kl_sig = torch.mean(_gaussian_kl(mu_n, std_n, ref_mu_buf, ref_std_val, mb_f))
            kl_rm = torch.mean(((rm_mu_n - ref_rm_mu_buf) ** 2) / (2.0 * rm_std * rm_std))
            kl_pen = kl_sig + 0.25 * kl_rm
            ent = 0.5 * (1.0 + math.log(2.0 * math.pi) + 2.0 * torch.log(std_n))
            loss = pol_loss + c_val * val_loss + beta_kl * kl_pen - c_ent * ent
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            last_kl = float(kl_pen.item())
            last_loss = float(loss.item())

        _, _, val_st = rollout_deterministic_signals(
            model, x_std_daily, s_base_daily, sigma_ann_daily, top30_daily, missing_count_daily, labels, val_days, device, max_slots=max_slots
        )
        sc = float(val_st["val_score"])
        history.append({"iter": it, "loss": last_loss, "kl": last_kl, "val_score": sc, "val_logg": val_st["ann_log_growth"], "val_dd": val_st["max_dd"], "rm_mean": val_st["rm_mean"]})
        if sc > best_score + 1e-5:
            best_score, best_iter = sc, it
            best_state = copy.deepcopy(model.state_dict())

    sync_device(device)
    model.load_state_dict(best_state)
    return model, {
        "seed": int(seed),
        "val_score_iter0": float(val0_st["val_score"]),
        "best_iter": int(best_iter),
        "best_val_score": float(best_score),
        "n_iters": int(n_iters),
        "beta_kl": float(beta_kl),
        "peak_vram_mb": round(peak_memory_mb(device), 2),
        "history": history,
    }


# ---------------------------------------------------------------------------
# Stage 2B: Critic-Free GRPO with KL-to-reference (M10c_1m_grpo)
# ---------------------------------------------------------------------------

def train_m10c_grpo(
    ref_model: LargeCrossAssetTradingTransformer,
    x_std_daily: np.ndarray,
    s_base_daily: np.ndarray,
    sigma_ann_daily: np.ndarray,
    top30_daily: np.ndarray,
    missing_count_daily: np.ndarray,
    labels: dict[str, np.ndarray],
    train_days: np.ndarray,
    val_days: np.ndarray,
    device: torch.device,
    *,
    seed: int = 20260901,
    n_iters: int = 18,
    ep_len: int = 64,
    group_size: int = 8,
    lr: float = 5e-5,
    clip_eps: float = 0.20,
    beta_kl: float = 0.05,
    max_slots: int = 30,
) -> tuple[LargeCrossAssetTradingTransformer, dict[str, Any]]:
    """Critic-free Group-Relative Policy Optimization (G=8 parallel rollouts) anchored to M10a."""
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed + 200)

    pi_ref = copy.deepcopy(ref_model).to(device)
    pi_ref.eval()
    for p in pi_ref.parameters():
        p.requires_grad_(False)

    model = copy.deepcopy(ref_model).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    reset_peak_memory(device)

    tr_ct = _build_env_tensors(
        x_std_daily, s_base_daily, sigma_ann_daily, top30_daily, missing_count_daily, labels, train_days, device, max_slots=max_slots
    )
    with torch.no_grad():
        ref_h_all = torch.empty((len(train_days), max_slots, pi_ref.d_model), device=device, dtype=torch.float32)
        for st in range(0, len(train_days), 32):
            ref_h_all[st : st + 32] = pi_ref.encode_backbone(tr_ct["x"][st : st + 32], tr_ct["m"][st : st + 32])

    _, _, val0_st = rollout_deterministic_signals(
        model, x_std_daily, s_base_daily, sigma_ann_daily, top30_daily, missing_count_daily, labels, val_days, device, max_slots=max_slots
    )
    best_score = float(val0_st["val_score"])
    best_iter = 0
    best_state = copy.deepcopy(model.state_dict())
    history: list[dict[str, float]] = []

    max_start = max(0, len(train_days) - ep_len)
    ref_std_val = torch.exp(torch.clamp(pi_ref.actor_log_std, -3.0, -0.5)).detach()

    for it in range(1, n_iters + 1):
        s0 = int(rng.integers(0, max_start + 1))
        sl = slice(s0, min(s0 + ep_len, len(train_days)))
        t_ep = sl.stop - sl.start
        env = CryptoPerpTradingEnv(
            tr_ct["sa"][sl], tr_ct["r24"][sl], tr_ct["f24"][sl], tr_ct["c1w"][sl], tr_ct["obs_m"][sl],
            label_mask=tr_ct["vm"][sl],
            sym_ids=tr_ct["sym_ids"][sl],
            n_global_syms=tr_ct["n_global"],
        )
        state = env.reset(batch_size=group_size)  # (G, N, 3)

        states_buf = torch.empty((t_ep, group_size, max_slots, LARGE_STATE_DIM), device=device, dtype=torch.float32)
        acts_buf = torch.empty((t_ep, group_size, max_slots), device=device, dtype=torch.float32)
        rm_acts_buf = torch.empty((t_ep, group_size), device=device, dtype=torch.float32)
        old_lp_buf = torch.empty((t_ep, group_size), device=device, dtype=torch.float32)
        ref_mu_buf = torch.empty((t_ep, group_size, max_slots), device=device, dtype=torch.float32)
        ref_rm_mu_buf = torch.empty((t_ep, group_size), device=device, dtype=torch.float32)
        log_r_buf = torch.empty((t_ep, group_size), device=device, dtype=torch.float32)
        eq_buf = torch.empty((t_ep + 1, group_size), device=device, dtype=torch.float32)
        eq_buf[0] = 1.0
        ruin_any = torch.zeros(group_size, device=device, dtype=torch.float32)
        rm_std = torch.tensor(0.20, device=device, dtype=torch.float32)

        model.eval()
        with torch.no_grad():
            h_roll = model.encode_backbone(tr_ct["x"][sl], tr_ct["m"][sl])  # (T_ep, N, D)
            cur_std = torch.exp(torch.clamp(model.actor_log_std, -3.0, -0.5))
            for ti in range(t_ep):
                states_buf[ti] = state
                mb_g = tr_ct["m"][sl][ti : ti + 1].expand(group_size, -1)
                hb_g = h_roll[ti : ti + 1].expand(group_size, -1, -1)
                rh_g = ref_h_all[sl][ti : ti + 1].expand(group_size, -1, -1)
                mu_r, _, _, rm_mu = model.forward_heads(hb_g, mb_g, state_feats=state, return_rm_raw=True)
                mu_ref, _, _, rm_ref_mu = pi_ref.forward_heads(rh_g, mb_g, state_feats=state, return_rm_raw=True)
                act = mu_r + torch.randn_like(mu_r) * cur_std
                rm_act = rm_mu + torch.randn_like(rm_mu) * rm_std
                rm_exec = 1.0 + 0.50 * torch.tanh(rm_act)
                res = RES_SCALE * torch.tanh(act)
                sig = torch.clamp(tr_ct["sb"][sl][ti : ti + 1].expand(group_size, -1) + res, -1.0, 1.0)
                st_out = env.step(ti, sig, rm_exec)
                acts_buf[ti] = act
                rm_acts_buf[ti] = rm_act
                lp_sig = _gaussian_logp(act, mu_r, cur_std, mb_g.to(torch.float32))
                lp_rm = -0.5 * (((rm_act - rm_mu) / rm_std) ** 2 + 2.0 * torch.log(rm_std) + math.log(2.0 * math.pi))
                old_lp_buf[ti] = lp_sig + 0.25 * lp_rm
                ref_mu_buf[ti] = mu_ref
                ref_rm_mu_buf[ti] = rm_ref_mu
                log_r_buf[ti] = st_out["log_r"]
                eq_buf[ti + 1] = env.equity
                ruin_any = torch.maximum(ruin_any, st_out["ruined"].to(torch.float32))
                state = st_out["next_state"]

        # Group-relative episode return & normalized advantage (critic-free!)
        peak = torch.cummax(torch.clamp(eq_buf, min=0.0), dim=0).values
        dd_all = torch.where(peak > 0.0, 1.0 - eq_buf / torch.clamp(peak, min=1e-8), torch.zeros_like(eq_buf))
        max_dd = torch.max(dd_all, dim=0).values
        ann_logg = log_r_buf.mean(dim=0) * 365.0
        ep_ret = ann_logg - 1.5 * max_dd - 10.0 * ruin_any
        adv_g = (ep_ret - ep_ret.mean()) / (ep_ret.std(unbiased=False) + 1e-6)  # (G,)
        adv_tg = adv_g.unsqueeze(0).expand(t_ep, -1)

        # Single exact end-to-end GRPO gradient update through full 1.01M backbone + risk_mult_head
        # Keep model.eval() during ratio/KL forward so dropout noise does not inflate step-0 KL (RT-P9-04)
        model.eval()
        opt.zero_grad()
        hb = model.encode_backbone(tr_ct["x"][sl], tr_ct["m"][sl])  # (T_ep, N, D)
        hb_flat = hb.unsqueeze(1).expand(-1, group_size, -1, -1).reshape(t_ep * group_size, max_slots, model.d_model)
        mb_flat = tr_ct["m"][sl].unsqueeze(1).expand(-1, group_size, -1).reshape(t_ep * group_size, max_slots)
        st_flat = states_buf.reshape(t_ep * group_size, max_slots, LARGE_STATE_DIM)
        mu_n, _, _, rm_mu_n = model.forward_heads(hb_flat, mb_flat, state_feats=st_flat, return_rm_raw=True)
        std_n = torch.exp(torch.clamp(model.actor_log_std, -3.0, -0.5))
        mb_ff = mb_flat.to(torch.float32)
        lp_sig = _gaussian_logp(acts_buf.reshape(t_ep * group_size, max_slots), mu_n, std_n, mb_ff).view(t_ep, group_size)
        lp_rm = (-0.5 * (((rm_acts_buf.reshape(t_ep * group_size) - rm_mu_n) / rm_std) ** 2 + 2.0 * torch.log(rm_std) + math.log(2.0 * math.pi))).view(t_ep, group_size)
        new_lp = lp_sig + 0.25 * lp_rm
        ratio = torch.exp(torch.clamp(new_lp - old_lp_buf, -10.0, 10.0))
        surr1 = ratio * adv_tg
        surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_tg
        pol_loss = -torch.mean(torch.minimum(surr1, surr2))
        kl_sig = torch.mean(_gaussian_kl(mu_n, std_n, ref_mu_buf.reshape(t_ep * group_size, max_slots), ref_std_val, mb_ff))
        kl_rm = torch.mean(((rm_mu_n - ref_rm_mu_buf.reshape(t_ep * group_size)) ** 2) / (2.0 * rm_std * rm_std))
        kl_pen = kl_sig + 0.25 * kl_rm
        loss = pol_loss + beta_kl * kl_pen
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        _, _, val_st = rollout_deterministic_signals(
            model, x_std_daily, s_base_daily, sigma_ann_daily, top30_daily, missing_count_daily, labels, val_days, device, max_slots=max_slots
        )
        sc = float(val_st["val_score"])
        history.append({"iter": it, "loss": float(loss.item()), "kl": float(kl_pen.item()), "val_score": sc, "val_logg": val_st["ann_log_growth"], "val_dd": val_st["max_dd"], "rm_mean": val_st["rm_mean"]})
        if sc > best_score + 1e-5:
            best_score, best_iter = sc, it
            best_state = copy.deepcopy(model.state_dict())

    sync_device(device)
    model.load_state_dict(best_state)
    return model, {
        "seed": int(seed),
        "val_score_iter0": float(val0_st["val_score"]),
        "best_iter": int(best_iter),
        "best_val_score": float(best_score),
        "n_iters": int(n_iters),
        "group_size": int(group_size),
        "beta_kl": float(beta_kl),
        "peak_vram_mb": round(peak_memory_mb(device), 2),
        "history": history,
    }
