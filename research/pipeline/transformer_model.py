"""Causal Trading Transformer & 22-Feature Causal Builder for Phase 6 Stage 6B.

Strictly implements the locked specification in
``research/phase6/phase6_preregistration.md`` (Section 4):
  - Zero Open Interest (OI) inputs globally.
  - Architecture: ``CausalTradingTransformer``
      * in_dim = 22 (no coin ID embedding)
      * d_model = 32, n_heads = 4, n_layers = 2, d_ff = 128, dropout = 0.10
      * Fixed sinusoidal positional encoding buffer (1, 64, 32)
      * Pre-norm TransformerEncoder (GELU, batch_first=True, norm_first=True,
        enable_nested_tensor=False) with upper-triangular causal mask (is_causal=True)
      * Final LayerNorm(32)
      * Shared backbone trainable params: 26,208
        (proj: 736 + encoder: 25,408 + norm: 64 = 26,208)
      * ``head_type="quantile"`` (T1): Linear(32, 21) -> 693 params (total: 26,901)
        for |H|=3 ({1, 4, 24}h) x |Q|=7 ({0.02, 0.10, 0.25, 0.50, 0.75, 0.90, 0.98})
      * ``head_type="scalar"`` (T2/T3/T4): Linear(32, 1) -> 33 params (total: 26,241)
  - Helper ``init_zero_residual_head()`` guarantees step-0 ``f_theta(X) == 0.0``.
  - Helper ``build_features_22(...)`` combines exact ``compute_features_14_fast``
    + 4 TSMOM ``tanh`` features + 4 new causal features
    (``ofi_24h``, ``ofi_168h``, ``premium_mom_168h``, ``funding_delta_72h``),
    strict ``contract_epoch`` / ``is_frozen`` masking, and zero-leak z-score
    standardization fit strictly on Pre-training ``top30_pit`` valid rows.

Research code only — no live orders, no exchange keys, no real money.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from research.phase3.run_phase3_models import compute_features_14_fast
from research.pipeline.features import FEATURE_CLIP, FEATURE_NAMES
from research.pipeline.splits import HOUR_MS

# ---------------------------------------------------------------------------
# Locked Phase 6B Constants (phase6_preregistration.md Sec 4)
# ---------------------------------------------------------------------------
SEED_P6_TORCH: int = 20260601
IN_DIM_P6: int = 22
D_MODEL_P6: int = 32
N_HEADS_P6: int = 4
N_LAYERS_P6: int = 2
D_FF_P6: int = 128
DROPOUT_P6: float = 0.10
SEQ_LEN_P6: int = 64

HORIZONS_P6: tuple[int, ...] = (1, 4, 24)
QUANTILES_P6: tuple[float, ...] = (0.02, 0.10, 0.25, 0.50, 0.75, 0.90, 0.98)
NUM_QUANTILE_OUTS: int = len(HORIZONS_P6) * len(QUANTILES_P6)  # 21

FEATURES_22_NAMES: tuple[str, ...] = FEATURE_NAMES + (
    "tsmom_72h",
    "tsmom_168h",
    "tsmom_336h",
    "tsmom_720h",
    "ofi_24h",
    "ofi_168h",
    "premium_mom_168h",
    "funding_delta_72h",
)

assert len(FEATURES_22_NAMES) == IN_DIM_P6

# Expected exact parameter counts (verified on torch 2.16.0+cpu)
EXPECTED_BACKBONE_PARAMS: int = 26_208
EXPECTED_QUANTILE_HEAD_PARAMS: int = 693
EXPECTED_SCALAR_HEAD_PARAMS: int = 33
EXPECTED_T1_TOTAL_PARAMS: int = EXPECTED_BACKBONE_PARAMS + EXPECTED_QUANTILE_HEAD_PARAMS  # 26,901
EXPECTED_SCALAR_TOTAL_PARAMS: int = EXPECTED_BACKBONE_PARAMS + EXPECTED_SCALAR_HEAD_PARAMS  # 26,241

# Feature / scaler bounds
STD_FLOOR: float = 1e-6
MAX_MISSING_FEATS_QUERY: int = 5  # exclude bar t from loss if > 5 of 22 missing (>25%)


# ---------------------------------------------------------------------------
# PyTorch Model
# ---------------------------------------------------------------------------
def _build_sinusoidal_pe(seq_len: int, d_model: int) -> torch.Tensor:
    """Fixed sinusoidal positional encoding buffer of shape (1, seq_len, d_model)."""
    pos = torch.arange(seq_len, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(
        torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10_000.0) / d_model)
    )
    pe = torch.zeros(seq_len, d_model, dtype=torch.float32)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe.unsqueeze(0)


class CausalTradingTransformer(nn.Module):
    """Small deterministic pre-norm causal Transformer with zero coin ID embedding.

    Supports both:
      - ``head_type="quantile"`` (T1): outputs (B, 21) = (|H|=3 x |Q|=7) at last token.
      - ``head_type="scalar"``   (T2/T3/T4): outputs (B, 1) raw logit at last token.
    """

    def __init__(
        self,
        in_dim: int = IN_DIM_P6,
        d_model: int = D_MODEL_P6,
        n_heads: int = N_HEADS_P6,
        n_layers: int = N_LAYERS_P6,
        d_ff: int = D_FF_P6,
        dropout: float = DROPOUT_P6,
        seq_len: int = SEQ_LEN_P6,
        head_type: str = "scalar",
    ) -> None:
        super().__init__()
        if head_type not in ("quantile", "scalar"):
            raise ValueError(f"Unsupported head_type={head_type!r}; expected 'quantile' or 'scalar'.")
        self.in_dim = int(in_dim)
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.n_layers = int(n_layers)
        self.d_ff = int(d_ff)
        self.dropout = float(dropout)
        self.seq_len = int(seq_len)
        self.head_type = head_type

        self.input_proj = nn.Linear(self.in_dim, self.d_model)
        self.register_buffer("pos_enc", _build_sinusoidal_pe(self.seq_len, self.d_model), persistent=False)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=self.n_heads,
            dim_feedforward=self.d_ff,
            dropout=self.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        # enable_nested_tensor=False cleanly suppresses norm_first warning and ensures CPU determinism
        self.encoder = nn.TransformerEncoder(
            enc_layer,
            num_layers=self.n_layers,
            enable_nested_tensor=False,
        )
        self.final_norm = nn.LayerNorm(self.d_model)

        out_dim = NUM_QUANTILE_OUTS if head_type == "quantile" else 1
        self.head = nn.Linear(self.d_model, out_dim)

        # Register strict upper-triangular causal mask (0 on/below diag, -inf strictly above)
        causal_mask = nn.Transformer.generate_square_subsequent_mask(self.seq_len, dtype=torch.float32)
        self.register_buffer("causal_mask", causal_mask, persistent=False)

    def encode_sequence(self, x: torch.Tensor) -> torch.Tensor:
        """Encode input sequence (B, S, in_dim) -> (B, S, d_model) with strict causality."""
        seq_l = int(x.shape[1])
        if seq_l > self.seq_len:
            raise ValueError(f"Input sequence length {seq_l} exceeds max seq_len {self.seq_len}.")
        h = self.input_proj(x) + self.pos_enc[:, :seq_l, :].to(dtype=x.dtype, device=x.device)
        mask = self.causal_mask[:seq_l, :seq_l].to(dtype=x.dtype, device=x.device)
        h = self.encoder(h, mask=mask, is_causal=True)
        h = self.final_norm(h)
        return h

    def forward(self, x: torch.Tensor, return_all_steps: bool = False) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Tensor of shape (B, S, in_dim).
            return_all_steps: If True, apply head to every step -> (B, S, out_dim)
                (useful for T0 causal future-perturbation testing). Otherwise
                apply head to last token ``[:, -1, :]`` -> (B, out_dim).
        """
        h = self.encode_sequence(x)
        if return_all_steps:
            return self.head(h)
        return self.head(h[:, -1, :])

    def init_zero_residual_head(self) -> None:
        """Zero-initialize final scalar head so step-0 ``f_theta(X) == 0.0`` identically."""
        with torch.no_grad():
            self.head.weight.zero_()
            if self.head.bias is not None:
                self.head.bias.zero_()

    def backbone_state_dict(self) -> dict[str, torch.Tensor]:
        """Extract shared backbone weights (proj + encoder + final_norm) for T1 -> T2 warm start."""
        return {
            "input_proj": {k: v.detach().clone() for k, v in self.input_proj.state_dict().items()},
            "encoder": {k: v.detach().clone() for k, v in self.encoder.state_dict().items()},
            "final_norm": {k: v.detach().clone() for k, v in self.final_norm.state_dict().items()},
        }

    def load_backbone_state_dict(self, state: dict[str, Any]) -> None:
        """Load shared backbone weights (proj + encoder + final_norm)."""
        self.input_proj.load_state_dict(state["input_proj"])
        self.encoder.load_state_dict(state["encoder"])
        self.final_norm.load_state_dict(state["final_norm"])

    def count_params(self) -> dict[str, int]:
        """Return trainable parameter counts by component."""
        p_proj = sum(p.numel() for p in self.input_proj.parameters() if p.requires_grad)
        p_enc = sum(p.numel() for p in self.encoder.parameters() if p.requires_grad)
        p_norm = sum(p.numel() for p in self.final_norm.parameters() if p.requires_grad)
        p_head = sum(p.numel() for p in self.head.parameters() if p.requires_grad)
        p_backbone = p_proj + p_enc + p_norm
        return {
            "input_proj": int(p_proj),
            "encoder": int(p_enc),
            "final_norm": int(p_norm),
            "backbone": int(p_backbone),
            "head": int(p_head),
            "total": int(p_backbone + p_head),
        }


def init_zero_residual_head(model: CausalTradingTransformer) -> CausalTradingTransformer:
    """Module-level helper calling ``model.init_zero_residual_head()`` and returning model."""
    model.init_zero_residual_head()
    return model


# ---------------------------------------------------------------------------
# Strict Same-Epoch Causal Rolling Helpers (Zero Cross-Epoch / Frozen Leak)
# ---------------------------------------------------------------------------
def _rolling_epoch_sum_count(
    values: np.ndarray,
    valid_mask: np.ndarray,
    epoch: np.ndarray,
    window: int,
    min_valid: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Causal rolling sum & count strictly within same contract_epoch segments."""
    t_len, n_sym = values.shape
    out_sum = np.full((t_len, n_sym), np.nan, dtype=np.float64)
    out_cnt = np.zeros((t_len, n_sym), dtype=np.int32)

    for j in range(n_sym):
        ep_col = epoch[:, j]
        chg = np.flatnonzero(ep_col[1:] != ep_col[:-1]) + 1
        starts = np.concatenate(([0], chg))
        ends = np.concatenate((chg, [t_len]))
        val_col = values[:, j]
        vm_col = valid_mask[:, j]
        for s, e in zip(starts, ends):
            if ep_col[s] < 0 or (e - s) < min_valid:
                continue
            vm_seg = vm_col[s:e]
            if not np.any(vm_seg):
                continue
            v_seg = np.where(vm_seg, val_col[s:e], 0.0)
            m_seg = vm_seg.astype(np.int32)
            cs_v = np.concatenate(([0.0], np.cumsum(v_seg, dtype=np.float64)))
            cs_m = np.concatenate(([0], np.cumsum(m_seg, dtype=np.int32)))
            idx = np.arange(1, e - s + 1)
            lo = np.maximum(0, idx - window)
            cnt = cs_m[idx] - cs_m[lo]
            sm = cs_v[idx] - cs_v[lo]
            ok = cnt >= min_valid
            out_cnt[s:e, j] = cnt
            out_sum[s:e, j] = np.where(ok, sm, np.nan)
    return out_sum, out_cnt


def _rolling_epoch_mean_std(
    values: np.ndarray,
    valid_mask: np.ndarray,
    epoch: np.ndarray,
    window: int,
    min_valid: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Causal rolling mean & ddof=1 std strictly within same contract_epoch segments."""
    t_len, n_sym = values.shape
    out_mean = np.full((t_len, n_sym), np.nan, dtype=np.float64)
    out_std = np.full((t_len, n_sym), np.nan, dtype=np.float64)

    for j in range(n_sym):
        ep_col = epoch[:, j]
        chg = np.flatnonzero(ep_col[1:] != ep_col[:-1]) + 1
        starts = np.concatenate(([0], chg))
        ends = np.concatenate((chg, [t_len]))
        val_col = values[:, j]
        vm_col = valid_mask[:, j]
        for s, e in zip(starts, ends):
            if ep_col[s] < 0 or (e - s) < min_valid:
                continue
            vm_seg = vm_col[s:e]
            if not np.any(vm_seg):
                continue
            ser = pd.Series(np.where(vm_seg, val_col[s:e], np.nan))
            rm = ser.rolling(window=window, min_periods=min_valid).mean().to_numpy(dtype=np.float64)
            rs = ser.rolling(window=window, min_periods=min_valid).std(ddof=1).to_numpy(dtype=np.float64)
            out_mean[s:e, j] = rm
            out_std[s:e, j] = rs
    return out_mean, out_std


# ---------------------------------------------------------------------------
# Exact 22-Feature Causal Builder + Zero-Leak Pre-Training Scaler
# ---------------------------------------------------------------------------
def build_features_22(
    panel: Any,
    r2: Any,
    trades: np.ndarray,
    ttnf: np.ndarray,
    quote_volume: np.ndarray,
    taker_buy_quote_volume: np.ndarray,
    premium_close: np.ndarray,
    funding_interval_h: np.ndarray,
    *,
    scaler_params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build exact 22 causal features and standardize strictly on Pre-training top30_pit.

    Args:
        panel: PanelData from ``research.phase2.run_phase2_edges``.
        r2: R2Features from ``research.phase2.run_phase2_round2``.
        trades, ttnf, quote_volume, taker_buy_quote_volume, premium_close,
        funding_interval_h: float64 arrays of shape (T, N) aligned to ``panel``.
        scaler_params: Optional pre-fit scaler dict (for inference/testing). If None,
            fit mean/std (ddof=1, std floor 1e-6) STRICTLY on Pre-training
            ``in_top30`` valid rows.

    Returns:
        Dict with:
          - ``x_raw``: (T, N, 22) float64 unstandardized clipped features (with NaNs intact)
          - ``x_std``: (T, N, 22) float32 standardized clipped [-5, 5], NaNs replaced with 0.0
          - ``missing_count``: (T, N) int16 count of NaN features at each (t, i) query step
          - ``sigma_1h``: (T, N) float64 720h hourly return std from compute_features_14_fast
          - ``scaler``: dict with feature_names, mean, std, n_valid_rows, fit_slice
    """
    t_len, n_sym = panel.close.shape
    frozen_mask = panel.is_frozen | (~panel.present)
    epoch = panel.contract_epoch

    # 1. Exact 14 Monograph Base Features (reuses Phase 3 fast exact implementation)
    ohlcv_dict = {
        "open": panel.open_,
        "high": panel.high,
        "low": panel.low,
        "close": panel.close,
        "volume": panel.volume,
        "contract_epoch": epoch,
        "trades": trades,
    }
    fund_dict = {
        "funding_per_h": panel.funding_per_h,
        "time_to_next_funding": ttnf,
    }
    hod = ((panel.ts_ms // HOUR_MS) % 24).astype(np.float64)
    x14, sigma_1h = compute_features_14_fast(ohlcv_dict, fund_dict, panel.btc_idx, hod, frozen_mask)

    x_raw = np.full((t_len, n_sym, IN_DIM_P6), np.nan, dtype=np.float64)
    x_raw[:, :, :14] = x14

    # Common active non-frozen mask A_{i,u}
    active = (
        panel.present
        & (~panel.is_frozen)
        & (epoch >= 0)
        & np.isfinite(panel.close)
        & (panel.close > 0.0)
    )

    # 2. 4 TSMOM Anchor Features: tanh(R_L / (sigma_720 * sqrt(L)))
    sig720_ok = np.isfinite(panel.sigma_720) & (panel.sigma_720 > 0.0) & active
    with np.errstate(divide="ignore", invalid="ignore"):
        tsmom_specs = (
            (14, panel.r_72h, panel.valid_72h, 72.0),
            (15, panel.r_168h, panel.valid_168h, 168.0),
            (16, panel.r_336h, panel.valid_336h, 336.0),
            (17, r2.r_720h, r2.valid_720h, 720.0),
        )
        for col_i, r_mat, v_mat, L in tsmom_specs:
            ok = sig720_ok & v_mat & np.isfinite(r_mat)
            x_raw[:, :, col_i] = np.where(
                ok,
                np.tanh(r_mat / (panel.sigma_720 * math.sqrt(L))),
                np.nan,
            )

    # 3. New Phase 6B Features (4): ofi_24h, ofi_168h, premium_mom_168h, funding_delta_72h
    # 3a. Flow mask F & hourly OFI
    qv = np.asarray(quote_volume, dtype=np.float64)
    tbqv = np.asarray(taker_buy_quote_volume, dtype=np.float64)
    flow_mask = (
        active
        & np.isfinite(qv)
        & (qv > 0.0)
        & np.isfinite(tbqv)
        & (tbqv >= 0.0)
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        ofi_1h = np.where(flow_mask, np.clip(2.0 * tbqv / qv - 1.0, -1.0, 1.0), np.nan)

    _, sigma_ofi_720 = _rolling_epoch_mean_std(ofi_1h, flow_mask, epoch, window=720, min_valid=168)
    tbqv_sum_24, _ = _rolling_epoch_sum_count(tbqv, flow_mask, epoch, window=24, min_valid=20)
    qv_sum_24, _ = _rolling_epoch_sum_count(qv, flow_mask, epoch, window=24, min_valid=20)
    tbqv_sum_168, _ = _rolling_epoch_sum_count(tbqv, flow_mask, epoch, window=168, min_valid=135)
    qv_sum_168, _ = _rolling_epoch_sum_count(qv, flow_mask, epoch, window=168, min_valid=135)

    with np.errstate(divide="ignore", invalid="ignore"):
        ofi_bar_24 = np.where(
            np.isfinite(tbqv_sum_24) & np.isfinite(qv_sum_24) & (qv_sum_24 > 0.0),
            np.clip(2.0 * tbqv_sum_24 / qv_sum_24 - 1.0, -1.0, 1.0),
            np.nan,
        )
        ofi_bar_168 = np.where(
            np.isfinite(tbqv_sum_168) & np.isfinite(qv_sum_168) & (qv_sum_168 > 0.0),
            np.clip(2.0 * tbqv_sum_168 / qv_sum_168 - 1.0, -1.0, 1.0),
            np.nan,
        )
        denom_24 = np.maximum(sigma_ofi_720 * math.sqrt(4.0 / 24.0), 0.01)
        denom_168 = np.maximum(sigma_ofi_720 * math.sqrt(4.0 / 168.0), 0.005)
        ofi_24h = np.where(
            active & np.isfinite(ofi_bar_24) & np.isfinite(sigma_ofi_720),
            ofi_bar_24 / denom_24,
            np.nan,
        )
        ofi_168h = np.where(
            active & np.isfinite(ofi_bar_168) & np.isfinite(sigma_ofi_720),
            ofi_bar_168 / denom_168,
            np.nan,
        )

    x_raw[:, :, 18] = np.clip(ofi_24h, -FEATURE_CLIP, FEATURE_CLIP)
    x_raw[:, :, 19] = np.clip(ofi_168h, -FEATURE_CLIP, FEATURE_CLIP)

    # 3b. Premium mask P & premium_mom_168h = (p_168 - p_720) / max(sigma_p_720, 1e-4)
    pc = np.asarray(premium_close, dtype=np.float64)
    fi = np.asarray(funding_interval_h, dtype=np.float64)
    prem_mask = active & np.isfinite(pc) & ((fi > 2.0) | (~np.isfinite(fi)))
    pc_clip = np.where(prem_mask, np.clip(pc, -0.05, 0.05), np.nan)
    p_mean_168, _ = _rolling_epoch_mean_std(pc_clip, prem_mask, epoch, window=168, min_valid=135)
    p_mean_720, p_std_720 = _rolling_epoch_mean_std(pc_clip, prem_mask, epoch, window=720, min_valid=576)
    with np.errstate(divide="ignore", invalid="ignore"):
        prem_mom_168 = np.where(
            active & np.isfinite(p_mean_168) & np.isfinite(p_mean_720) & np.isfinite(p_std_720),
            (p_mean_168 - p_mean_720) / np.maximum(p_std_720, 1e-4),
            np.nan,
        )
    x_raw[:, :, 20] = np.clip(prem_mom_168, -FEATURE_CLIP, FEATURE_CLIP)

    # 3c. Funding mask D & funding_delta_72h = (f_72 - f_336) / max(sigma_f_720, 5e-6)
    fph = np.asarray(panel.funding_per_h, dtype=np.float64)
    fund_mask = active & np.isfinite(fph) & np.isfinite(fi) & (fi > 2.0)
    f_mean_72, _ = _rolling_epoch_mean_std(fph, fund_mask, epoch, window=72, min_valid=58)
    f_mean_336, _ = _rolling_epoch_mean_std(fph, fund_mask, epoch, window=336, min_valid=269)
    _, f_std_720 = _rolling_epoch_mean_std(fph, fund_mask, epoch, window=720, min_valid=576)
    with np.errstate(divide="ignore", invalid="ignore"):
        fund_delta_72 = np.where(
            active & np.isfinite(f_mean_72) & np.isfinite(f_mean_336) & np.isfinite(f_std_720),
            (f_mean_72 - f_mean_336) / np.maximum(f_std_720, 5e-6),
            np.nan,
        )
    x_raw[:, :, 21] = np.clip(fund_delta_72, -FEATURE_CLIP, FEATURE_CLIP)

    # Count missing features at each query step BEFORE zero-imputation
    missing_count = np.sum(~np.isfinite(x_raw), axis=2).astype(np.int16)

    # 4. Zero-leak z-score standardization fit STRICTLY on Pre-training top30_pit valid rows
    if scaler_params is None:
        pre_s = int(panel.pretrain_start_idx)
        pre_e = int(panel.pretrain_end_idx)
        fit_mask = panel.in_top30[pre_s : pre_e + 1] & panel.present[pre_s : pre_e + 1] & (~panel.is_frozen[pre_s : pre_e + 1])
        x_fit = x_raw[pre_s : pre_e + 1]
        means = np.zeros(IN_DIM_P6, dtype=np.float64)
        stds = np.ones(IN_DIM_P6, dtype=np.float64)
        n_valid_rows: list[int] = []
        for j in range(IN_DIM_P6):
            vals = x_fit[:, :, j][fit_mask]
            vals = vals[np.isfinite(vals)]
            n_valid_rows.append(int(vals.size))
            if vals.size >= 2:
                means[j] = float(np.mean(vals))
                stds[j] = max(float(np.std(vals, ddof=1)), STD_FLOOR)
            else:
                means[j] = 0.0
                stds[j] = 1.0
        scaler = {
            "feature_names": list(FEATURES_22_NAMES),
            "mean": [float(v) for v in means],
            "std": [float(v) for v in stds],
            "std_floor": float(STD_FLOOR),
            "clip": float(FEATURE_CLIP),
            "n_valid_rows": n_valid_rows,
            "fit_slice": "pretrain_top30_pit",
            "fit_start_ms": int(panel.ts_ms[pre_s]),
            "fit_end_ms": int(panel.ts_ms[pre_e]),
        }
    else:
        means = np.asarray(scaler_params["mean"], dtype=np.float64)
        stds = np.maximum(np.asarray(scaler_params["std"], dtype=np.float64), STD_FLOOR)
        scaler = dict(scaler_params)

    # Apply standardization, clip [-5, 5], then replace remaining NaN with 0.0 ONLY after standardization
    with np.errstate(divide="ignore", invalid="ignore"):
        x_std_64 = (x_raw - means[None, None, :]) / stds[None, None, :]
    x_std_64 = np.clip(x_std_64, -FEATURE_CLIP, FEATURE_CLIP)
    x_std = np.where(np.isfinite(x_std_64), x_std_64, 0.0).astype(np.float32)

    return {
        "x_raw": x_raw,
        "x_std": x_std,
        "missing_count": missing_count,
        "sigma_1h": sigma_1h,
        "scaler": scaler,
    }
