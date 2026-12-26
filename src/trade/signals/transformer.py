"""Self-contained PyTorch CausalTradingTransformer and T4 residual signal loader."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from trade.config import DEFAULT_T4_CHECKPOINT, DEFAULT_T4_SCALER
from trade.signals.base import SignalOutput
from trade.signals.e6_tsmom import compute_e6_at

FEATURE_CLIP: float = 5.0
IN_DIM_22: int = 22
CONTEXT_LEN_64: int = 64


class SinusoidalPositionalEncoding(nn.Module):
    """Fixed sinusoidal positional encoding (max_len >= context length)."""

    def __init__(self, d_model: int, max_len: int = 256) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model, dtype=torch.float32)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1), :]


class CausalTradingTransformer(nn.Module):
    """Causal encoder-only Transformer (d_model=32, n_heads=4, n_layers=2, d_ff=128).

    Architecture matches locked Phase 6B checkpoints:
    - Backbone: ``26,208`` params (``input_proj=736``, ``encoder=25,408``, ``final_norm=64``)
    - Quantile head (``T1``): ``out_dim=21`` -> ``26,901`` total
    - Scalar head (``T2/T3/T4``): ``out_dim=1`` -> ``26,241`` total
    """

    def __init__(
        self,
        in_dim: int = IN_DIM_22,
        d_model: int = 32,
        n_heads: int = 4,
        n_layers: int = 2,
        d_ff: int = 128,
        dropout: float = 0.10,
        out_dim: int = 1,
        max_len: int = 256,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.d_model = int(d_model)
        self.out_dim = int(out_dim)
        self.input_proj = nn.Linear(in_dim, d_model)
        self.pos_enc = SinusoidalPositionalEncoding(d_model, max_len=max_len)
        self.drop = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers, enable_nested_tensor=False)
        self.final_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, out_dim)

    def init_zero_residual_head(self) -> None:
        """Zero-initialize output head so step-0 residual output is identically 0.0."""
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.size(1)
        h = self.drop(self.pos_enc(self.input_proj(x)))
        mask = nn.Transformer.generate_square_subsequent_mask(seq_len, device=x.device, dtype=h.dtype)
        h = self.encoder(h, mask=mask, is_causal=True)
        h = self.final_norm(h)
        return self.head(h[:, -1, :])


class T4ResidualSignal:
    """Zero-init E6-residual Causal Transformer signal backed by Phase 6B checkpoint."""

    name: str = "t4_xf_res"

    def __init__(
        self,
        checkpoint_path: Path = DEFAULT_T4_CHECKPOINT,
        scaler_path: Path = DEFAULT_T4_SCALER,
        device: str = "cpu",
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.scaler_path = Path(scaler_path)
        self.device = torch.device(device)
        torch.set_num_threads(min(6, torch.get_num_threads()))

        self.model = CausalTradingTransformer(out_dim=1).to(self.device)
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(f"T4 checkpoint not found: {self.checkpoint_path}")
        state = torch.load(self.checkpoint_path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(state)
        self.model.eval()

        if not self.scaler_path.exists():
            raise FileNotFoundError(f"T4 scaler not found: {self.scaler_path}")
        scaler = json.loads(self.scaler_path.read_text(encoding="utf-8"))
        self.mean = np.asarray(scaler["mean"], dtype=np.float32)
        self.std = np.maximum(np.asarray(scaler["std"], dtype=np.float32), 1e-6)
        self._feat_cache_key: tuple[int, tuple[int, ...], int, int] | None = None
        self._feats_z: np.ndarray | None = None

    def _ensure_features(self, panel: Any) -> np.ndarray:
        """Compute standardized 22-feature tensor strictly causally once per panel signature."""
        key = (id(panel), tuple(panel.close.shape), int(panel.ts_ms[0]), int(panel.ts_ms[-1]))
        if self._feat_cache_key == key and self._feats_z is not None:
            return self._feats_z
        from research.pipeline.transformer_model import build_features_22

        class _R2Shim:
            def __init__(self, r720: np.ndarray, v720: np.ndarray) -> None:
                self.r_720h = r720
                self.valid_720h = v720

        out = build_features_22(
            panel,
            _R2Shim(panel.r_720h, panel.valid_720h),
            panel.trades,
            panel.time_to_next_funding,
            panel.quote_volume,
            panel.taker_buy_quote_volume,
            panel.premium_close,
            panel.funding_interval_h,
            scaler_params={"mean": self.mean.tolist(), "std": self.std.tolist()},
        )
        z = out["x_std"].astype(np.float32) if isinstance(out, dict) else np.asarray(out, dtype=np.float32)
        z = np.where(np.isfinite(z), z, 0.0)
        self._feat_cache_key = key
        self._feats_z = z
        return z

    def attach_precomputed_signals(self, signal_matrix: np.ndarray) -> None:
        """Optional fast-path cache for verified (T, N) precomputed signals."""
        self._precomp: np.ndarray | None = np.asarray(signal_matrix, dtype=np.float64)

    def signal_at(self, panel: Any, t: int, u_idxs: np.ndarray, can_hold_all: np.ndarray) -> SignalOutput:
        base = compute_e6_at(panel, t, u_idxs, can_hold_all)
        if len(base.idxs) == 0:
            return base
        pre = getattr(self, "_precomp", None)
        if pre is not None:
            s_t = pre[t, base.idxs]
            ok = np.isfinite(s_t)
            return SignalOutput(base.idxs[ok], np.clip(s_t[ok], -1.0, 1.0), base.sigma_ann[ok])

        if t < CONTEXT_LEN_64 - 1:
            return base
        feats_z = self._ensure_features(panel)
        win = feats_z[t - CONTEXT_LEN_64 + 1 : t + 1, base.idxs, :]  # (L, M, 22)
        win = np.transpose(win, (1, 0, 2))  # (M, L, 22)
        with torch.no_grad():
            xt = torch.from_numpy(win).to(self.device)
            res = 0.50 * torch.tanh(self.model(xt).squeeze(-1)).cpu().numpy().astype(np.float64)
        s_out = np.clip(base.signals + res, -1.0, 1.0)
        return SignalOutput(base.idxs, s_out, base.sigma_ann)
