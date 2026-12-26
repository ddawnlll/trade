"""Enlarged ~251k-parameter GPU Cross-Asset Temporal + Cross-Sectional Transformer (Phase 8).

Architecture (strictly causal in time, permutation-equivariant across coins, zero coin ID embedding):
  - Input: ``x`` ``(B_days, N_coins, L=64, F=12)``, ``active_mask`` ``(B_days, N_coins)``
  - ``input_proj``: ``Linear(12, 64)`` + fixed sinusoidal PE (``L=64``)
  - 3 Temporal Causal ``TransformerEncoderLayer`` blocks (``d_model=64, nhead=4, d_ff=256, dropout=0.20, GELU, norm_first``)
  - Take final timestep ``h[:, -1, :]`` -> ``(B_days, N_coins, 64)``
  - 2 Cross-Asset Self-Attention ``TransformerEncoderLayer`` blocks across active coins on day ``t`` only
    (``src_key_padding_mask = ~active_mask`` -> zero leakage from padded/inactive coins)
  - Heads:
    - ``M9a`` (``multi_horizon``): ``Linear(64, 4)`` predicting ``H={1,3,7,14}d`` vol-normalized log returns -> ``251,268`` params
    - ``M9b`` (``scalar``): zero-init ``Linear(64, 1)`` residual over ``M8_lin8_cal`` -> ``251,073`` params
"""

from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from trade.device import peak_memory_mb, reset_peak_memory, sync_device
from trade.signals.meta_linear import DAILY_VOL_TARGET_1X, volnorm_llog_loss

XASSET_IN_DIM: int = 12
XASSET_SEQ_LEN: int = 64
XASSET_D_MODEL: int = 64
XASSET_N_HEADS: int = 4
XASSET_D_FF: int = 256
XASSET_TEMPORAL_LAYERS: int = 3
XASSET_CROSS_LAYERS: int = 2
XASSET_DROPOUT: float = 0.20
XASSET_HORIZONS_H: tuple[int, ...] = (24, 72, 168, 336)  # 1d, 3d, 7d, 14d
EXPECTED_M9A_PARAMS: int = 251_268
EXPECTED_M9B_PARAMS: int = 251_073
MAX_MISSING_DAILY_FEATS: int = 3


def _sinusoidal_pe(seq_len: int, d_model: int) -> torch.Tensor:
    pos = torch.arange(seq_len, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10_000.0) / d_model))
    pe = torch.zeros(seq_len, d_model, dtype=torch.float32)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe.unsqueeze(0)


class CrossAssetTradingTransformer(nn.Module):
    """~251k-parameter causal temporal + permutation-equivariant cross-asset Transformer."""

    def __init__(
        self,
        in_dim: int = XASSET_IN_DIM,
        seq_len: int = XASSET_SEQ_LEN,
        d_model: int = XASSET_D_MODEL,
        n_heads: int = XASSET_N_HEADS,
        d_ff: int = XASSET_D_FF,
        n_temporal_layers: int = XASSET_TEMPORAL_LAYERS,
        n_cross_layers: int = XASSET_CROSS_LAYERS,
        dropout: float = XASSET_DROPOUT,
        head_type: str = "multi_horizon",
    ) -> None:
        super().__init__()
        if head_type not in ("multi_horizon", "scalar"):
            raise ValueError(f"Unsupported head_type: {head_type!r}")
        self.in_dim = int(in_dim)
        self.seq_len = int(seq_len)
        self.d_model = int(d_model)
        self.head_type = head_type

        self.input_proj = nn.Linear(in_dim, d_model)
        self.register_buffer("pos_enc", _sinusoidal_pe(self.seq_len, d_model), persistent=False)
        self.drop = nn.Dropout(dropout)

        t_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.temporal_encoder = nn.TransformerEncoder(t_layer, num_layers=n_temporal_layers, enable_nested_tensor=False)
        self.temporal_norm = nn.LayerNorm(d_model)

        c_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.cross_encoder = nn.TransformerEncoder(c_layer, num_layers=n_cross_layers, enable_nested_tensor=False)
        self.final_norm = nn.LayerNorm(d_model)

        out_dim = len(XASSET_HORIZONS_H) if head_type == "multi_horizon" else 1
        self.head = nn.Linear(d_model, out_dim)

        self.register_buffer(
            "causal_mask",
            nn.Transformer.generate_square_subsequent_mask(self.seq_len, dtype=torch.float32),
            persistent=False,
        )

    def init_zero_residual_head(self) -> None:
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def load_backbone_from(self, other: "CrossAssetTradingTransformer") -> None:
        self.input_proj.load_state_dict(other.input_proj.state_dict())
        self.temporal_encoder.load_state_dict(other.temporal_encoder.state_dict())
        self.temporal_norm.load_state_dict(other.temporal_norm.state_dict())
        self.cross_encoder.load_state_dict(other.cross_encoder.state_dict())
        self.final_norm.load_state_dict(other.final_norm.state_dict())

    def forward(self, x: torch.Tensor, active_mask: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Parameters
        ----------
        x : Tensor of shape ``(B, N, L, F)``
        active_mask : Bool tensor of shape ``(B, N)`` where ``True`` = active coin.
        """
        bsz, n_coins, seq_l, feat_d = x.shape
        am = active_mask.to(dtype=torch.bool)

        # Temporal causal encoding independently per (day, coin)
        xt = x.reshape(bsz * n_coins, seq_l, feat_d)
        h = self.drop(self.input_proj(xt) + self.pos_enc[:, :seq_l, :])
        cm = self.causal_mask[:seq_l, :seq_l].to(dtype=h.dtype, device=h.device)
        h = self.temporal_encoder(h, mask=cm, is_causal=True)
        h = self.temporal_norm(h)
        h_last = h[:, -1, :].reshape(bsz, n_coins, self.d_model)

        # Zero out padded/inactive coin slots before cross-asset attention
        am_f = am.unsqueeze(-1).to(dtype=h_last.dtype)
        h_last = h_last * am_f

        # Guard rows with zero active coins against all-True padding mask NaN softmax
        any_active = am.any(dim=1)
        safe_pad_mask = ~am
        if not bool(any_active.all()):
            safe_pad_mask = safe_pad_mask.clone()
            safe_pad_mask[~any_active] = False

        hc = self.cross_encoder(h_last, src_key_padding_mask=safe_pad_mask)
        hc = self.final_norm(hc)
        out = self.head(hc)
        return out * am_f


def count_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def compute_multihorizon_targets_4h(
    panel: Any,
    day_idxs: np.ndarray,
    purge_end_ms: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Vol-normalized H={1,3,7,14}-day p_bar_5m log-return targets strictly <= ``purge_end_ms``."""
    d_len = len(day_idxs)
    n_sym = len(panel.symbols)
    t_len = len(panel.ts_ms)
    n_h = len(XASSET_HORIZONS_H)
    targets = np.full((d_len, n_sym, n_h), np.nan, dtype=np.float32)
    masks = np.zeros((d_len, n_sym, n_h), dtype=bool)
    sig_floor = 0.10 / math.sqrt(8_760.0)

    for di, t_np in enumerate(day_idxs):
        t = int(t_np)
        p0 = panel.p_fill[t]
        ep0 = panel.contract_epoch[t]
        s7 = np.maximum(np.where(np.isfinite(panel.sigma_720[t]), panel.sigma_720[t], sig_floor), sig_floor)
        for hi, h in enumerate(XASSET_HORIZONS_H):
            te = t + h
            if te >= t_len:
                continue
            if int(panel.ts_ms[te]) + 3_600_000 > purge_end_ms:
                continue
            p1 = panel.p_fill[te]
            ok = (
                (ep0 >= 0) & (ep0 == panel.contract_epoch[te])
                & (~panel.is_frozen[t]) & (~panel.is_frozen[te])
                & np.isfinite(p0) & (p0 > 0.0) & np.isfinite(p1) & (p1 > 0.0)
            )
            with np.errstate(divide="ignore", invalid="ignore"):
                y = np.log(p1 / p0) / (s7 * math.sqrt(float(h)))
            ok = ok & np.isfinite(y)
            targets[di, ok, hi] = np.clip(y[ok], -10.0, 10.0).astype(np.float32)
            masks[di, ok, hi] = True
    return targets, masks


def build_day_cross_section_batch(
    x_std_daily: np.ndarray,
    active_daily: np.ndarray,
    missing_count_daily: np.ndarray,
    day_indices: np.ndarray,
    *,
    max_slots: int = 30,
    seq_len: int = XASSET_SEQ_LEN,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Gather padded ``(B, max_slots, seq_len, F)`` cross-sections strictly causally."""
    b = len(day_indices)
    feat_d = x_std_daily.shape[2]
    x_b = np.zeros((b, max_slots, seq_len, feat_d), dtype=np.float32)
    m_b = np.zeros((b, max_slots), dtype=bool)
    idx_b = np.full((b, max_slots), -1, dtype=np.int64)

    for bi, di_np in enumerate(day_indices):
        di = int(di_np)
        syms = np.flatnonzero(active_daily[di] & (missing_count_daily[di] <= MAX_MISSING_DAILY_FEATS))
        if len(syms) > max_slots:
            syms = syms[:max_slots]
        k = len(syms)
        if k == 0:
            continue
        s0 = max(0, di - seq_len + 1)
        w = di - s0 + 1
        seg = np.transpose(x_std_daily[s0 : di + 1, syms, :], (1, 0, 2))  # (k, w, F)
        x_b[bi, :k, seq_len - w :, :] = seg
        m_b[bi, :k] = True
        idx_b[bi, :k] = syms
    return x_b, m_b, idx_b


def _predict_m9a_on_days(
    model: CrossAssetTradingTransformer,
    x_std_daily: np.ndarray,
    active_daily: np.ndarray,
    missing_count_daily: np.ndarray,
    day_indices: np.ndarray,
    device: torch.device,
    *,
    batch_size: int = 32,
    max_slots: int = 30,
) -> np.ndarray:
    model.eval()
    n_sym = x_std_daily.shape[1]
    out = np.full((len(x_std_daily), n_sym), np.nan, dtype=np.float64)
    w_h = np.array([0.15, 0.25, 0.30, 0.30], dtype=np.float64)
    with torch.no_grad():
        for st in range(0, len(day_indices), batch_size):
            ds = day_indices[st : st + batch_size]
            xb, mb, idxb = build_day_cross_section_batch(
                x_std_daily, active_daily, missing_count_daily, ds, max_slots=max_slots
            )
            pred = model(torch.from_numpy(xb).to(device), torch.from_numpy(mb).to(device)).cpu().numpy().astype(np.float64)
            for bi, di_np in enumerate(ds):
                di = int(di_np)
                valid_s = mb[bi]
                if np.any(valid_s):
                    syms = idxb[bi, valid_s]
                    out[di, syms] = np.tanh(pred[bi, valid_s] @ w_h)
    return out


def _predict_m9b_on_days(
    model: CrossAssetTradingTransformer,
    x_std_daily: np.ndarray,
    s_base_daily: np.ndarray,
    active_daily: np.ndarray,
    missing_count_daily: np.ndarray,
    day_indices: np.ndarray,
    device: torch.device,
    *,
    batch_size: int = 32,
    max_slots: int = 30,
) -> np.ndarray:
    model.eval()
    n_sym = x_std_daily.shape[1]
    out = np.full((len(x_std_daily), n_sym), np.nan, dtype=np.float64)
    act_fin = active_daily & np.isfinite(s_base_daily)
    with torch.no_grad():
        for st in range(0, len(day_indices), batch_size):
            ds = day_indices[st : st + batch_size]
            xb, mb, idxb = build_day_cross_section_batch(
                x_std_daily, act_fin, missing_count_daily, ds, max_slots=max_slots
            )
            raw = model(torch.from_numpy(xb).to(device), torch.from_numpy(mb).to(device)).squeeze(-1).cpu().numpy().astype(np.float64)
            for bi, di_np in enumerate(ds):
                di = int(di_np)
                valid_s = mb[bi]
                if np.any(valid_s):
                    syms = idxb[bi, valid_s]
                    out[di, syms] = np.clip(s_base_daily[di, syms] + 0.50 * np.tanh(raw[bi, valid_s]), -1.0, 1.0)
    return out


def train_m9a_xasset(
    x_std_daily: np.ndarray,
    missing_count_daily: np.ndarray,
    top30_daily: np.ndarray,
    targets: np.ndarray,
    target_masks: np.ndarray,
    train_day_indices: np.ndarray,
    val_day_indices: np.ndarray,
    device: torch.device,
    *,
    seed: int = 20260801,
    max_epochs: int = 35,
    patience: int = 6,
    batch_size: int = 16,
    lr: float = 5e-4,
    weight_decay: float = 3e-2,
    max_slots: int = 30,
) -> tuple[CrossAssetTradingTransformer, dict[str, Any], np.ndarray]:
    """Train M9a multi-horizon CrossAssetTradingTransformer with internal Pre-train early stopping."""
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)

    model = CrossAssetTradingTransformer(head_type="multi_horizon").to(device)
    assert count_parameters(model) == EXPECTED_M9A_PARAMS, f"Got {count_parameters(model)}"

    # Pre-build train & val tensors for blazing GPU throughput
    x_tr, m_tr, idx_tr = build_day_cross_section_batch(
        x_std_daily, top30_daily, missing_count_daily, train_day_indices, max_slots=max_slots
    )
    x_va, m_va, idx_va = build_day_cross_section_batch(
        x_std_daily, top30_daily, missing_count_daily, val_day_indices, max_slots=max_slots
    )

    n_h = len(XASSET_HORIZONS_H)
    def _gather_y(ds: np.ndarray, mb: np.ndarray, idxb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        yb = np.zeros((len(ds), max_slots, n_h), dtype=np.float32)
        ym = np.zeros((len(ds), max_slots, n_h), dtype=np.float32)
        for bi, di_np in enumerate(ds):
            di = int(di_np)
            vs = mb[bi]
            if np.any(vs):
                syms = idxb[bi, vs]
                tm = target_masks[di, syms]
                tv = targets[di, syms]
                yb[bi, vs] = np.where(tm, tv, 0.0)
                ym[bi, vs] = tm.astype(np.float32)
        return yb, ym

    y_tr, ym_tr = _gather_y(train_day_indices, m_tr, idx_tr)
    y_va, ym_va = _gather_y(val_day_indices, m_va, idx_va)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs, eta_min=lr * 0.05)
    huber = nn.HuberLoss(reduction="none", delta=1.0)

    best_val = float("inf")
    best_ep = 0
    best_state = copy.deepcopy(model.state_dict())
    no_imp = 0
    tr_hist: list[float] = []
    va_hist: list[float] = []

    reset_peak_memory(device)
    n_tr = len(train_day_indices)

    for ep in range(1, max_epochs + 1):
        model.train()
        perm = rng.permutation(n_tr)
        ep_loss = 0.0
        n_b = 0
        for st in range(0, n_tr, batch_size):
            bi = perm[st : st + batch_size]
            xb = torch.from_numpy(x_tr[bi]).to(device)
            mb = torch.from_numpy(m_tr[bi]).to(device)
            yb = torch.from_numpy(y_tr[bi]).to(device)
            ymb = torch.from_numpy(ym_tr[bi]).to(device)
            opt.zero_grad()
            pred = model(xb, mb)
            l_mat = huber(pred, yb) * ymb
            loss = l_mat.sum() / torch.clamp(ymb.sum(), min=1.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_loss += float(loss.item())
            n_b += 1
        sched.step()
        tr_l = ep_loss / max(n_b, 1)

        model.eval()
        with torch.no_grad():
            va_num = 0.0
            va_den = 0.0
            for st in range(0, len(val_day_indices), 32):
                xb = torch.from_numpy(x_va[st : st + 32]).to(device)
                mb = torch.from_numpy(m_va[st : st + 32]).to(device)
                yb = torch.from_numpy(y_va[st : st + 32]).to(device)
                ymb = torch.from_numpy(ym_va[st : st + 32]).to(device)
                pred = model(xb, mb)
                va_num += float((huber(pred, yb) * ymb).sum().item())
                va_den += float(ymb.sum().item())
            va_l = va_num / max(va_den, 1.0)

        tr_hist.append(tr_l)
        va_hist.append(va_l)
        if va_l < best_val - 1e-5:
            best_val = va_l
            best_ep = ep
            best_state = copy.deepcopy(model.state_dict())
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience:
                break

    sync_device(device)
    model.load_state_dict(best_state)
    all_days = np.arange(len(x_std_daily), dtype=np.int64)
    sig_all = _predict_m9a_on_days(model, x_std_daily, top30_daily, missing_count_daily, all_days, device, max_slots=max_slots)
    info = {
        "seed": int(seed),
        "best_epoch": int(best_ep),
        "epochs_ran": int(len(tr_hist)),
        "best_val_loss": float(best_val),
        "train_loss_history": tr_hist,
        "val_loss_history": va_hist,
        "peak_vram_mb": round(peak_memory_mb(device), 2),
        "n_params": count_parameters(model),
    }
    return model, info, sig_all


def train_m9b_xasset_hybrid(
    m9a_model: CrossAssetTradingTransformer,
    x_std_daily: np.ndarray,
    s_base_daily: np.ndarray,
    sigma_ann_daily: np.ndarray,
    top30_daily: np.ndarray,
    missing_count_daily: np.ndarray,
    labels: dict[str, np.ndarray],
    train_day_indices: np.ndarray,
    val_day_indices: np.ndarray,
    device: torch.device,
    *,
    seed: int = 20260801,
    max_epochs: int = 20,
    patience: int = 5,
    chunk_len: int = 32,
    lr: float = 2e-4,
    weight_decay: float = 3e-2,
    beta_res: float = 0.05,
    m_cost: float = 2.0,
    lambda_var: float = 0.5,
    max_slots: int = 30,
) -> tuple[CrossAssetTradingTransformer, dict[str, Any], np.ndarray]:
    """Post-train zero-init M8-residual CrossAssetTradingTransformer with internal Pre-train early stop."""
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    model = CrossAssetTradingTransformer(head_type="scalar").to(device)
    model.load_backbone_from(m9a_model)
    model.init_zero_residual_head()
    assert count_parameters(model) == EXPECTED_M9B_PARAMS, f"Got {count_parameters(model)}"

    # Verify exact step-0 parity with s_base_daily (M8_lin8_cal)
    s0 = _predict_m9b_on_days(
        model, x_std_daily, s_base_daily, top30_daily, missing_count_daily,
        val_day_indices[: min(32, len(val_day_indices))], device, max_slots=max_slots,
    )
    ok0 = np.isfinite(s0) & np.isfinite(s_base_daily)
    step0_err = float(np.max(np.abs(s0[ok0] - np.clip(s_base_daily[ok0], -1.0, 1.0)))) if np.any(ok0) else 0.0
    assert step0_err == 0.0, f"M9b step-0 parity violated: {step0_err}"

    def _build_chunk_tensors(ds: np.ndarray) -> dict[str, torch.Tensor]:
        xb, mb, idxb = build_day_cross_section_batch(
            x_std_daily, top30_daily & np.isfinite(s_base_daily), missing_count_daily, ds, max_slots=max_slots
        )
        t_c = len(ds)
        sb = np.zeros((t_c, max_slots), dtype=np.float32)
        sa = np.ones((t_c, max_slots), dtype=np.float32)
        r24 = np.zeros((t_c, max_slots), dtype=np.float32)
        f24 = np.zeros((t_c, max_slots), dtype=np.float32)
        c1w = np.full((t_c, max_slots), 0.00125, dtype=np.float32)
        vm = np.zeros((t_c, max_slots), dtype=bool)
        for bi, di_np in enumerate(ds):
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
            ok = np.isfinite(sb_s) & np.isfinite(sa_s) & (sa_s > 0.0) & np.isfinite(r_s) & np.isfinite(f_s)
            sb[bi, vs] = np.where(ok, sb_s, 0.0)
            sa[bi, vs] = np.where(ok, sa_s, 1.0)
            r24[bi, vs] = np.where(ok, r_s, 0.0)
            f24[bi, vs] = np.where(ok, f_s, 0.0)
            c1w[bi, vs] = np.where(np.isfinite(c_s), c_s, 0.00125)
            vm[bi, vs] = ok
        return {
            "x": torch.from_numpy(xb).to(device),
            "m": torch.from_numpy(mb).to(device),
            "sb": torch.from_numpy(sb).to(device),
            "sa": torch.from_numpy(sa).to(device),
            "r24": torch.from_numpy(r24).to(device),
            "f24": torch.from_numpy(f24).to(device),
            "c1w": torch.from_numpy(c1w).to(device),
            "vm": torch.from_numpy(vm).to(device),
        }

    train_chunks = []
    for st in range(0, len(train_day_indices), chunk_len):
        ch = train_day_indices[st : st + chunk_len]
        if len(ch) >= 2:
            assert np.all(np.diff(ch) == 1), "Non-contiguous train chunk in M9b!"
            train_chunks.append(_build_chunk_tensors(ch))
    assert np.all(np.diff(val_day_indices) == 1), "Non-contiguous val window in M9b!"
    val_chunk = _build_chunk_tensors(val_day_indices)

    def _chunk_loss(ct: dict[str, torch.Tensor]) -> torch.Tensor:
        raw = model(ct["x"], ct["m"]).squeeze(-1)
        res = 0.50 * torch.tanh(raw)
        sig = torch.clamp(ct["sb"] + res, -1.0, 1.0)
        l_obj, _ = volnorm_llog_loss(
            sig, ct["sa"], ct["r24"], ct["f24"], ct["c1w"], ct["vm"],
            daily_sigma_target=DAILY_VOL_TARGET_1X, g_max=1.0,
            m_cost=m_cost, eps_c=1e-4, lambda_var=lambda_var,
        )
        vmf = ct["vm"].to(res.dtype)
        pen = beta_res * (torch.sum((res * vmf) ** 2) / torch.clamp(vmf.sum(), min=1.0))
        return l_obj + pen

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    best_val = float("inf")
    best_ep = 0
    best_state = copy.deepcopy(model.state_dict())
    no_imp = 0
    tr_hist: list[float] = []
    va_hist: list[float] = []

    reset_peak_memory(device)
    # Record epoch-0 baseline validation loss (step-0 M8_lin8_cal identity)
    model.eval()
    with torch.no_grad():
        val0 = float(_chunk_loss(val_chunk).item())
    best_val = val0

    for ep in range(1, max_epochs + 1):
        model.train()
        ep_loss = 0.0
        for ct in train_chunks:
            opt.zero_grad()
            loss = _chunk_loss(ct)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_loss += float(loss.item())
        tr_l = ep_loss / max(len(train_chunks), 1)

        model.eval()
        with torch.no_grad():
            va_l = float(_chunk_loss(val_chunk).item())
        tr_hist.append(tr_l)
        va_hist.append(va_l)
        if va_l < best_val - 1e-6:
            best_val = va_l
            best_ep = ep
            best_state = copy.deepcopy(model.state_dict())
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience:
                break

    sync_device(device)
    model.load_state_dict(best_state)
    all_days = np.arange(len(x_std_daily), dtype=np.int64)
    sig_all = _predict_m9b_on_days(
        model, x_std_daily, s_base_daily, top30_daily, missing_count_daily, all_days, device, max_slots=max_slots
    )
    info = {
        "seed": int(seed),
        "best_epoch": int(best_ep),
        "epochs_ran": int(len(tr_hist)),
        "val_loss_epoch0": float(val0),
        "best_val_loss": float(best_val),
        "step0_parity_err": float(step0_err),
        "train_loss_history": tr_hist,
        "val_loss_history": va_hist,
        "peak_vram_mb": round(peak_memory_mb(device), 2),
        "n_params": count_parameters(model),
    }
    return model, info, sig_all
