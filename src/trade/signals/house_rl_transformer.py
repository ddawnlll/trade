"""Phase 11 "The House" — Leverage-Aware & Asymmetric-Stop Models (`H1`–`H4`).

Families:
  - ``H1_house_rule``: Zero-ML ``C3_ortho_n4_carry`` + selective abstention (``|s| < 0.25 -> 0``).
  - ``H2_house_lgbm``: 3-seed bagged LightGBM predicting ``(E[R_long], E[R_short])`` with
    Val-calibrated ``ev_thresh`` abstention and leverage-tier conditioning.
  - ``H3_house_sft``: ~1.00M-param GPU Leverage-Conditioned Asymmetric-Stop Cross-Asset Transformer
    trained with asymmetric Huber loss (``lambda_asym=1.5`` on false-positive entries) + BCE win prob.
  - ``H4_house_ppo``: ~1.01M-param GPU RL policy initialized from ``H3_house_sft`` and post-trained
    via multi-leverage ``HousePPO`` (``beta_KL=0.005``, ``risk_mult in [0.25, 1.35]``, learned
    abstention gate) inside ``HouseCryptoPerpEnv`` with asymmetric stops, CPPI & net-beta cap.
"""

from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from trade.device import peak_memory_mb, reset_peak_memory, sync_device
from trade.engine.house_rl_env import HouseCryptoPerpEnv
from trade.signals.base import SignalOutput
from trade.signals.carry_ortho import CrossSectionalCarrySignal, OrthogonalTrendCarrySignal
from trade.signals.e6_tsmom import compute_e6_at
from trade.signals.house_features import NUM_HOUSE_FEATURES
from trade.signals.n4_btcspill import N4BTCSpilloverSignal

HOUSE_SEQ_LEN: int = 64
HOUSE_D_MODEL: int = 128
HOUSE_N_HEADS: int = 4
HOUSE_D_FF: int = 512
HOUSE_TEMPORAL_LAYERS: int = 3
HOUSE_CROSS_LAYERS: int = 2
HOUSE_DROPOUT: float = 0.25
HOUSE_STATE_DIM: int = 4
HOUSE_LEV_DIM: int = 3

INIT_ACTOR_LOG_STD: float = -1.2
RES_SCALE: float = 0.50
EV_SCALE: float = 0.50  # tanh(ev / 0.50) maps R-multiples smoothly to [-1, 1]

LEV_TIERS: tuple[dict[str, Any], ...] = (
    {"tier": "1x", "suffix": "s12", "sigma_target": 0.12, "g_max": 1.0, "net_cap": 1.0},
    {"tier": "2x", "suffix": "lev2x_s24", "sigma_target": 0.24, "g_max": 2.0, "net_cap": 1.0},
    {"tier": "3x", "suffix": "lev3x_s36", "sigma_target": 0.36, "g_max": 3.0, "net_cap": 1.5},
    {"tier": "5x", "suffix": "lev5x_s60", "sigma_target": 0.60, "g_max": 5.0, "net_cap": 1.5},
)


def encode_lev_cond(g_max: float, sigma_target: float, net_cap: float | None) -> tuple[float, float, float]:
    """Normalize leverage tier descriptor to ``O(1)`` conditioning vector."""
    nc = g_max if net_cap is None else float(net_cap)
    return (float(g_max) / 5.0, float(sigma_target) / 0.60, nc / 2.0)


def count_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def _sinusoidal_pe(seq_len: int, d_model: int) -> torch.Tensor:
    pos = torch.arange(seq_len, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10_000.0) / d_model))
    pe = torch.zeros(seq_len, d_model, dtype=torch.float32)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe.unsqueeze(0)


def ev_pair_to_signal(ev_long: np.ndarray, ev_short: np.ndarray, ev_thresh: float = 0.0) -> np.ndarray:
    """Convert predicted ``(E[R_long], E[R_short])`` into abstention-aware directional signal in ``[-1, 1]``."""
    el = np.where(np.isfinite(ev_long), ev_long, -1e9)
    es = np.where(np.isfinite(ev_short), ev_short, -1e9)
    best = np.maximum(el, es)
    go_long = (el >= es) & (best > ev_thresh)
    go_short = (es > el) & (best > ev_thresh)
    sig = np.zeros_like(el, dtype=np.float64)
    sig[go_long] = np.tanh(np.maximum(el[go_long], 0.0) / EV_SCALE)
    sig[go_short] = -np.tanh(np.maximum(es[go_short], 0.0) / EV_SCALE)
    return np.clip(sig, -1.0, 1.0)


def asymmetric_huber_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    *,
    delta: float = 1.0,
    lambda_asym: float = 1.5,
) -> torch.Tensor:
    """Huber loss penalizing false-positive entries (``pred > 0 & target < 0``) by ``lambda_asym``."""
    m = mask.to(dtype=pred.dtype)
    denom = m.sum()
    if float(denom.item()) <= 0.0:
        return pred.sum() * 0.0
    base = F.huber_loss(pred, target, reduction="none", delta=delta)
    fp_mask = (pred > 0.0) & (target < 0.0)
    w = torch.where(fp_mask, torch.full_like(base, float(lambda_asym)), torch.ones_like(base))
    return (base * w * m).sum() / denom


class HouseRuleSignal:
    """``H1_house_rule``: Zero-ML ``C3_ortho_n4_carry`` with selective abstention threshold."""

    def __init__(self, abstention_thresh: float = 0.25, name: str = "h1_house_rule") -> None:
        self.base = OrthogonalTrendCarrySignal(
            N4BTCSpilloverSignal(),
            CrossSectionalCarrySignal(window_h=168),
            name=name,
        )
        self.abstention_thresh = float(abstention_thresh)
        self.name = name

    def signal_at(self, panel: Any, t: int, u_idxs: np.ndarray, can_hold_all: np.ndarray) -> SignalOutput:
        so = self.base.signal_at(panel, t, u_idxs, can_hold_all)
        if len(so.idxs) == 0:
            return so
        sig = np.where(np.abs(so.signals) < self.abstention_thresh, 0.0, so.signals)
        return SignalOutput(so.idxs, sig, so.sigma_ann, risk_mult=so.risk_mult)


class HouseNPZSignal:
    """Causal lookup wrapper reading tier-conditioned ``(D, N)`` signals & ``(D,)`` ``risk_mult``."""

    def __init__(self, name: str, npz_path: str, sig_key: str, rm_key: str | None = None) -> None:
        self.name = name
        self.npz_path = npz_path
        self.sig_key = sig_key
        self.rm_key = rm_key
        data = np.load(npz_path, allow_pickle=False)
        self._ts_to_row = {int(ts): i for i, ts in enumerate(data["day_ts_ms"])}
        self._sig = np.asarray(data[sig_key], dtype=np.float64)
        self._rm = np.asarray(data[rm_key], dtype=np.float64) if (rm_key is not None and rm_key in data) else None
        self._sym_to_col = {str(s): i for i, s in enumerate(data["symbols"])} if "symbols" in data else None

    def signal_at(self, panel: Any, t: int, u_idxs: np.ndarray, can_hold_all: np.ndarray) -> SignalOutput:
        base = compute_e6_at(panel, t, u_idxs, can_hold_all)
        if len(base.idxs) == 0:
            return base
        row = self._ts_to_row.get(int(panel.ts_ms[t]))
        if row is None:
            return SignalOutput(base.idxs, np.zeros(len(base.idxs), dtype=np.float64), base.sigma_ann, risk_mult=1.0)
        sig_out = np.zeros(len(base.idxs), dtype=np.float64)
        for k, g in enumerate(base.idxs):
            col = int(g) if self._sym_to_col is None else self._sym_to_col.get(panel.symbols[int(g)], -1)
            if 0 <= col < self._sig.shape[1]:
                v = float(self._sig[row, col])
                if math.isfinite(v):
                    sig_out[k] = float(np.clip(v, -1.0, 1.0))
        rm = 1.0
        if self._rm is not None:
            rv = float(self._rm[row])
            if math.isfinite(rv):
                rm = float(np.clip(rv, 0.25, 1.35))
        return SignalOutput(base.idxs, sig_out, base.sigma_ann, risk_mult=rm)


def build_house_day_batch(
    x_std_16: np.ndarray,    # (D, N, 16) float32
    day_idxs: np.ndarray,    # (D,)
    active_mat: np.ndarray,  # (D, N) bool strictly causal
    d_idx: int,
    *,
    seq_len: int = HOUSE_SEQ_LEN,
    max_coins: int = 30,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pack causal ``[d_idx - seq_len + 1 .. d_idx]`` tensor ``(max_coins, seq_len, 16)`` + mask + global sym IDs."""
    n_sym = x_std_16.shape[1]
    u_syms = np.flatnonzero(active_mat[d_idx])[:max_coins]
    x_out = np.zeros((max_coins, seq_len, x_std_16.shape[2]), dtype=np.float32)
    mask_out = np.zeros((max_coins,), dtype=bool)
    sym_ids = np.full((max_coins,), -1, dtype=np.int64)
    if len(u_syms) == 0:
        return x_out, mask_out, sym_ids
    t_start = max(0, d_idx - seq_len + 1)
    win_len = d_idx - t_start + 1
    x_slice = x_std_16[t_start : d_idx + 1, u_syms, :]  # (win_len, K, F)
    x_out[: len(u_syms), seq_len - win_len :, :] = np.transpose(x_slice, (1, 0, 2))
    mask_out[: len(u_syms)] = True
    sym_ids[: len(u_syms)] = u_syms
    return x_out, mask_out, sym_ids


class HouseCrossAssetTransformer(nn.Module):
    """~1.01M-param leverage-conditioned asymmetric-stop temporal + cross-asset Transformer."""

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
        head_type: str = "rl_actor_critic",
    ) -> None:
        super().__init__()
        if head_type not in ("sft_asym", "rl_actor_critic"):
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
        self.lev_embed = nn.Linear(HOUSE_LEV_DIM, d_model)

        self.register_buffer(
            "causal_mask",
            nn.Transformer.generate_square_subsequent_mask(self.seq_len, dtype=torch.float32),
            persistent=False,
        )

        # Shared asymmetric-barrier prediction heads
        self.asym_ev_head = nn.Linear(d_model, 2)    # (E[R_long], E[R_short])
        self.win_prob_head = nn.Linear(d_model, 2)   # logits for (win_long, win_short)

        if head_type == "rl_actor_critic":
            self.state_proj = nn.Linear(HOUSE_STATE_DIM, d_model)
            self.actor_head = nn.Linear(d_model, 1)  # residual directional adjustment
            self.gate_head = nn.Linear(d_model, 1)   # learned abstention logit
            self.actor_log_std = nn.Parameter(torch.full((1,), INIT_ACTOR_LOG_STD, dtype=torch.float32))
            self.risk_mult_head = nn.Sequential(nn.Linear(d_model, 64), nn.GELU(), nn.Linear(64, 1))
            self.critic_head = nn.Sequential(nn.Linear(d_model, 64), nn.GELU(), nn.Linear(64, 1))

    def init_zero_rl_heads(self) -> None:
        """Zero-init RL residual & risk_mult heads; set gate bias positive so step-0 preserves SFT."""
        assert self.head_type == "rl_actor_critic"
        nn.init.zeros_(self.state_proj.weight)
        nn.init.zeros_(self.state_proj.bias)
        nn.init.zeros_(self.actor_head.weight)
        nn.init.zeros_(self.actor_head.bias)
        nn.init.zeros_(self.gate_head.weight)
        nn.init.constant_(self.gate_head.bias, 2.0)  # sigmoid(2.0) ~ 0.88 initially open
        final_rm = self.risk_mult_head[-1]
        assert isinstance(final_rm, nn.Linear)
        nn.init.zeros_(final_rm.weight)
        nn.init.zeros_(final_rm.bias)
        with torch.no_grad():
            self.actor_log_std.fill_(INIT_ACTOR_LOG_STD)

    def load_sft_from(self, sft: "HouseCrossAssetTransformer") -> None:
        self.input_proj.load_state_dict(sft.input_proj.state_dict())
        self.temporal_encoder.load_state_dict(sft.temporal_encoder.state_dict())
        self.temporal_norm.load_state_dict(sft.temporal_norm.state_dict())
        self.cross_encoder.load_state_dict(sft.cross_encoder.state_dict())
        self.final_norm.load_state_dict(sft.final_norm.state_dict())
        self.lev_embed.load_state_dict(sft.lev_embed.state_dict())
        self.asym_ev_head.load_state_dict(sft.asym_ev_head.state_dict())
        self.win_prob_head.load_state_dict(sft.win_prob_head.state_dict())

    def encode_backbone(
        self,
        x: torch.Tensor,            # (B, N, L, F)
        active_mask: torch.Tensor,  # (B, N)
        lev_cond: torch.Tensor,     # (B, 3)
    ) -> torch.Tensor:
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
        safe_pad = ~am
        if not bool(any_active.all()):
            safe_pad = safe_pad.clone()
            safe_pad[~any_active, 0] = False

        h_cross = self.cross_encoder(h_last, src_key_padding_mask=safe_pad)
        h_out = self.final_norm(h_cross)
        # Leverage conditioning injected into every coin representation
        le = self.lev_embed(lev_cond.to(dtype=h_out.dtype, device=h_out.device)).unsqueeze(1)
        return (h_out + le) * am_f

    def forward_sft(
        self,
        x: torch.Tensor,
        active_mask: torch.Tensor,
        lev_cond: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(ev_pred (B, N, 2), win_logits (B, N, 2))``."""
        h = self.encode_backbone(x, active_mask, lev_cond)
        return self.asym_ev_head(h), self.win_prob_head(h)

    def forward_rl(
        self,
        x: torch.Tensor,            # (B, N, L, F)
        active_mask: torch.Tensor,  # (B, N)
        lev_cond: torch.Tensor,     # (B, 3)
        state: torch.Tensor,        # (B, N, 4)
        ev_thresh: float = 0.0,
    ) -> dict[str, torch.Tensor]:
        """Return SFT-anchored + RL-adjusted directional mean, gate, risk_mult in ``[0.25, 1.35]``, value."""
        assert self.head_type == "rl_actor_critic"
        h = self.encode_backbone(x, active_mask, lev_cond)
        am_f = active_mask.to(dtype=h.dtype).unsqueeze(-1)
        ev_pred = self.asym_ev_head(h)  # (B, N, 2)
        el, es = ev_pred[:, :, 0], ev_pred[:, :, 1]
        best = torch.maximum(el, es)
        sft_dir = torch.where(
            best > ev_thresh,
            torch.where(el >= es, torch.tanh(torch.clamp(el, min=0.0) / EV_SCALE), -torch.tanh(torch.clamp(es, min=0.0) / EV_SCALE)),
            torch.zeros_like(el),
        )

        hs = h + self.state_proj(state.to(dtype=h.dtype))
        res_mu = RES_SCALE * torch.tanh(self.actor_head(hs).squeeze(-1))
        gate = torch.sigmoid(self.gate_head(hs).squeeze(-1))
        # Base mean direction anchored on SFT + RL residual * learned abstention gate
        mu = torch.clamp(sft_dir + res_mu, -1.0, 1.0) * gate * active_mask.to(dtype=h.dtype)

        # Portfolio-level pooled representation for risk_mult & critic
        denom = am_f.sum(dim=1).clamp(min=1.0)
        h_pool = (hs * am_f).sum(dim=1) / denom  # (B, D)
        # Map tanh -> [0.25, 1.35] centered at 1.0 when head output == 0 (bias-shifted linear: 0 -> 1.0!)
        rm_raw = self.risk_mult_head(h_pool).squeeze(-1)
        # Piecewise smooth around 1.0: rm = 1.0 + 0.35*tanh(rm_raw) if >=0 else 1.0 + 0.75*tanh(rm_raw)
        t_rm = torch.tanh(rm_raw)
        risk_mult = torch.where(t_rm >= 0.0, 1.0 + 0.35 * t_rm, 1.0 + 0.75 * t_rm)
        value = self.critic_head(h_pool).squeeze(-1)
        return {
            "mu": mu,
            "sft_dir": sft_dir * active_mask.to(dtype=h.dtype),
            "gate": gate,
            "res_mu": res_mu,
            "log_std": self.actor_log_std.expand_as(mu),
            "risk_mult": risk_mult,
            "value": value,
            "ev_pred": ev_pred,
        }


def _eval_daily_house_score(
    sig_mat: np.ndarray,         # (D, N) in [-1, 1]
    r_long_mat: np.ndarray,      # (D, N)
    r_short_mat: np.ndarray,     # (D, N)
    valid_mat: np.ndarray,       # (D, N) bool
    sigma_ann_mat: np.ndarray,   # (D, N)
    day_mask: np.ndarray,        # (D,) bool
    *,
    sigma_target: float = 0.24,
    g_max: float = 2.0,
    dd_pen_mult: float = 2.0,
) -> dict[str, float]:
    """Fast proxy House score strictly on internal ``Val`` slice: ``LogG - 2.0 * max(0, MaxDD - 0.15)``."""
    idxs = np.flatnonzero(day_mask)
    if len(idxs) == 0:
        return {"score": -9.0, "logg": -9.0, "max_dd": 1.0, "mean_abs_sig": 0.0}
    eq = 1.0
    peak = 1.0
    max_dd = 0.0
    s_d = sigma_target / math.sqrt(365.0)
    abs_sigs = []
    for di in idxs:
        ok = valid_mat[di] & np.isfinite(sigma_ann_mat[di]) & (sigma_ann_mat[di] > 0.0)
        if not np.any(ok):
            continue
        s = sig_mat[di, ok]
        abs_sigs.append(float(np.mean(np.abs(s))))
        sa = np.maximum(sigma_ann_mat[di, ok], 0.10)
        w = s / sa
        gross = float(np.sum(np.abs(w)))
        if gross < 1e-12:
            continue
        pvol = math.sqrt(float(np.sum((w * sa / math.sqrt(365.0)) ** 2)) + 1e-12)
        sc = min(s_d / pvol, g_max / gross)
        w = w * sc
        rl = np.where(np.isfinite(r_long_mat[di, ok]), r_long_mat[di, ok], 0.0)
        rs = np.where(np.isfinite(r_short_mat[di, ok]), r_short_mat[di, ok], 0.0)
        ret_vec = np.where(w > 0.0, rl, np.where(w < 0.0, rs, 0.0))
        r_day = float(np.sum(np.abs(w) * ret_vec))
        eq = max(eq * (1.0 + r_day), 1e-6)
        peak = max(peak, eq)
        max_dd = max(max_dd, 1.0 - eq / peak)
    yrs = max(len(idxs) / 365.0, 1e-6)
    logg = math.log(max(eq, 1e-6)) / yrs
    score = logg - dd_pen_mult * max(0.0, max_dd - 0.15)
    return {
        "score": float(score),
        "logg": float(logg),
        "max_dd": float(max_dd),
        "mean_abs_sig": float(np.mean(abs_sigs)) if abs_sigs else 0.0,
    }


def train_house_lgbm_seed(
    x_std_16: np.ndarray,
    active_mat: np.ndarray,
    labels: dict[str, np.ndarray],
    sigma_ann_mat: np.ndarray,
    train_days: np.ndarray,
    val_days: np.ndarray,
    *,
    seed: int = 20261101,
) -> dict[str, Any]:
    """Train 1 seed of leverage-conditioned LightGBM regressors on Pre-train Train/Val ONLY."""
    import lightgbm as lgb

    def _gather_rows(d_arr: np.ndarray, side: str) -> tuple[np.ndarray, np.ndarray]:
        xs, ys = [], []
        r_key = "r_mult_long" if side == "long" else "r_mult_short"
        v_key = "valid_long" if side == "long" else "valid_short"
        for ti_info in LEV_TIERS:
            lc = encode_lev_cond(ti_info["g_max"], ti_info["sigma_target"], ti_info["net_cap"])
            for di in d_arr:
                m = active_mat[di] & labels[v_key][di] & np.isfinite(labels[r_key][di])
                if not np.any(m):
                    continue
                feat = x_std_16[di, m]  # (K, 16)
                lcol = np.broadcast_to(np.asarray(lc, dtype=np.float32), (feat.shape[0], 3))
                xs.append(np.concatenate([feat, lcol], axis=1))
                ys.append(np.clip(labels[r_key][di, m], -4.0, 8.0))
        return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)

    params = {
        "n_estimators": 250,
        "learning_rate": 0.03,
        "num_leaves": 15,
        "max_depth": 4,
        "min_child_samples": 100,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 1.0,
        "reg_lambda": 5.0,
        "random_state": int(seed),
        "n_jobs": 4,
        "verbose": -1,
    }
    xl_tr, yl_tr = _gather_rows(train_days, "long")
    xl_va, yl_va = _gather_rows(val_days, "long")
    m_long = lgb.LGBMRegressor(**params)
    m_long.fit(xl_tr, yl_tr, eval_set=[(xl_va, yl_va)], callbacks=[lgb.early_stopping(30, verbose=False)])

    xs_tr, ys_tr = _gather_rows(train_days, "short")
    xs_va, ys_va = _gather_rows(val_days, "short")
    m_short = lgb.LGBMRegressor(**params)
    m_short.fit(xs_tr, ys_tr, eval_set=[(xs_va, ys_va)], callbacks=[lgb.early_stopping(30, verbose=False)])

    # Calibrate ev_thresh strictly on internal Val (2x reference tier)
    n_days, n_sym, _ = x_std_16.shape
    val_mask = np.zeros(n_days, dtype=bool)
    val_mask[val_days] = True
    lc_ref = encode_lev_cond(2.0, 0.24, 1.0)
    ev_l_val = np.full((n_days, n_sym), np.nan, dtype=np.float64)
    ev_s_val = np.full((n_days, n_sym), np.nan, dtype=np.float64)
    for di in val_days:
        m = active_mat[di]
        if not np.any(m):
            continue
        feat = x_std_16[di, m]
        lcol = np.broadcast_to(np.asarray(lc_ref, dtype=np.float32), (feat.shape[0], 3))
        x_in = np.concatenate([feat, lcol], axis=1)
        ev_l_val[di, m] = m_long.predict(x_in)
        ev_s_val[di, m] = m_short.predict(x_in)

    best_th, best_sc = 0.0, -1e9
    valid_both = labels["valid_long"] & labels["valid_short"]
    for th in (0.0, 0.05, 0.10, 0.15, 0.20):
        sig_v = ev_pair_to_signal(ev_l_val, ev_s_val, ev_thresh=th)
        st = _eval_daily_house_score(
            sig_v, labels["ret_24h_long_stopped"], labels["ret_24h_short_stopped"],
            valid_both, sigma_ann_mat, val_mask, sigma_target=0.24, g_max=2.0,
        )
        if st["score"] > best_sc and st["mean_abs_sig"] > 0.01:
            best_sc = st["score"]
            best_th = th

    return {"long": m_long, "short": m_short, "ev_thresh": float(best_th), "val_score": float(best_sc)}


def predict_house_lgbm_all_tiers(
    models: list[dict[str, Any]],
    x_std_16: np.ndarray,
    active_mat: np.ndarray,
) -> dict[str, np.ndarray]:
    """Predict bagged 3-seed ``H2_house_lgbm`` signals across all 4 leverage tiers."""
    n_days, n_sym, _ = x_std_16.shape
    out: dict[str, np.ndarray] = {}
    mean_th = float(np.mean([m["ev_thresh"] for m in models]))
    for ti in LEV_TIERS:
        lc = encode_lev_cond(ti["g_max"], ti["sigma_target"], ti["net_cap"])
        ev_l = np.full((n_days, n_sym), np.nan, dtype=np.float64)
        ev_s = np.full((n_days, n_sym), np.nan, dtype=np.float64)
        for di in range(n_days):
            m = active_mat[di]
            if not np.any(m):
                continue
            feat = x_std_16[di, m]
            lcol = np.broadcast_to(np.asarray(lc, dtype=np.float32), (feat.shape[0], 3))
            x_in = np.concatenate([feat, lcol], axis=1)
            ev_l[di, m] = np.mean([md["long"].predict(x_in) for md in models], axis=0)
            ev_s[di, m] = np.mean([md["short"].predict(x_in) for md in models], axis=0)
        out[f"sig_H2_{ti['tier']}"] = ev_pair_to_signal(ev_l, ev_s, ev_thresh=mean_th)
    return out


def _precompute_packed_days(
    x_std_16: np.ndarray,
    day_idxs: np.ndarray,
    active_mat: np.ndarray,
    max_coins: int = 30,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_days = len(day_idxs)
    xs = np.zeros((n_days, max_coins, HOUSE_SEQ_LEN, x_std_16.shape[2]), dtype=np.float32)
    ms = np.zeros((n_days, max_coins), dtype=bool)
    sids = np.full((n_days, max_coins), -1, dtype=np.int64)
    for di in range(n_days):
        x, m, s = build_house_day_batch(x_std_16, day_idxs, active_mat, di, seq_len=HOUSE_SEQ_LEN, max_coins=max_coins)
        xs[di], ms[di], sids[di] = x, m, s
    return xs, ms, sids


def train_house_sft_seed(
    xs_all: np.ndarray,       # (D, K, L, 16)
    ms_all: np.ndarray,       # (D, K) bool
    sids_all: np.ndarray,     # (D, K) int64
    labels: dict[str, np.ndarray],
    sigma_ann_mat: np.ndarray,
    train_days: np.ndarray,
    val_days: np.ndarray,
    *,
    device: torch.device,
    seed: int = 20261101,
    epochs: int = 12,
    batch_days: int = 16,
    lr: float = 3e-4,
    weight_decay: float = 1e-2,
    lambda_asym: float = 1.5,
) -> dict[str, Any]:
    """Train 1 seed of ``H3_house_sft`` (~1.00M params) on GPU strictly inside Pre-train."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    model = HouseCrossAssetTransformer(head_type="sft_asym").to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))

    n_days, n_sym = labels["r_mult_long"].shape
    max_k = xs_all.shape[1]

    # Build packed label tensors matching sids_all
    rl_p = np.zeros((n_days, max_k), dtype=np.float32)
    rs_p = np.zeros((n_days, max_k), dtype=np.float32)
    wl_p = np.zeros((n_days, max_k), dtype=np.float32)
    ws_p = np.zeros((n_days, max_k), dtype=np.float32)
    vl_p = np.zeros((n_days, max_k), dtype=bool)
    vs_p = np.zeros((n_days, max_k), dtype=bool)
    for di in range(n_days):
        ids = sids_all[di]
        ok = ids >= 0
        g_ok = ids[ok]
        rl_p[di, ok] = np.clip(np.nan_to_num(labels["r_mult_long"][di, g_ok], nan=0.0), -4.0, 8.0)
        rs_p[di, ok] = np.clip(np.nan_to_num(labels["r_mult_short"][di, g_ok], nan=0.0), -4.0, 8.0)
        wl_p[di, ok] = labels["win_long"][di, g_ok].astype(np.float32)
        ws_p[di, ok] = labels["win_short"][di, g_ok].astype(np.float32)
        vl_p[di, ok] = labels["valid_long"][di, g_ok] & ms_all[di, ok]
        vs_p[di, ok] = labels["valid_short"][di, g_ok] & ms_all[di, ok]

    best_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    best_ep = 0
    reset_peak_memory(device)

    for ep in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(train_days)
        for st in range(0, len(perm), batch_days):
            b_idx = perm[st : st + batch_days]
            xb = torch.from_numpy(xs_all[b_idx]).to(device)
            mb = torch.from_numpy(ms_all[b_idx]).to(device)
            # Sample leverage tier per day in batch so Transformer sees all 4 regimes
            ti_sel = [LEV_TIERS[int(i)] for i in rng.integers(0, len(LEV_TIERS), size=len(b_idx))]
            lc = torch.tensor([encode_lev_cond(t["g_max"], t["sigma_target"], t["net_cap"]) for t in ti_sel], dtype=torch.float32, device=device)

            ev_t = torch.from_numpy(np.stack([rl_p[b_idx], rs_p[b_idx]], axis=-1)).to(device)
            wn_t = torch.from_numpy(np.stack([wl_p[b_idx], ws_p[b_idx]], axis=-1)).to(device)
            mk_t = torch.from_numpy(np.stack([vl_p[b_idx], vs_p[b_idx]], axis=-1)).to(device)

            opt.zero_grad(set_to_none=True)
            ev_hat, w_logit = model.forward_sft(xb, mb, lc)
            l_hub = asymmetric_huber_loss(ev_hat, ev_t, mk_t, delta=1.0, lambda_asym=lambda_asym)
            m_f = mk_t.to(dtype=w_logit.dtype)
            denom = m_f.sum().clamp(min=1.0)
            l_bce = (F.binary_cross_entropy_with_logits(w_logit, wn_t, reduction="none") * m_f).sum() / denom
            loss = l_hub + 0.25 * l_bce
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        model.eval()
        val_losses = []
        lc_ref = torch.tensor([encode_lev_cond(2.0, 0.24, 1.0)], dtype=torch.float32, device=device)
        with torch.no_grad():
            for st in range(0, len(val_days), batch_days):
                b_idx = val_days[st : st + batch_days]
                xb = torch.from_numpy(xs_all[b_idx]).to(device)
                mb = torch.from_numpy(ms_all[b_idx]).to(device)
                lc = lc_ref.expand(len(b_idx), -1)
                ev_t = torch.from_numpy(np.stack([rl_p[b_idx], rs_p[b_idx]], axis=-1)).to(device)
                mk_t = torch.from_numpy(np.stack([vl_p[b_idx], vs_p[b_idx]], axis=-1)).to(device)
                ev_hat, _ = model.forward_sft(xb, mb, lc)
                val_losses.append(float(asymmetric_huber_loss(ev_hat, ev_t, mk_t, delta=1.0, lambda_asym=lambda_asym).item()))
        vloss = float(np.mean(val_losses))
        if vloss < best_loss:
            best_loss = vloss
            best_state = copy.deepcopy(model.state_dict())
            best_ep = ep

    model.load_state_dict(best_state)
    model.eval()

    # Calibrate ev_thresh strictly on internal Val (2x reference)
    ev_l_v = np.full((n_days, n_sym), np.nan, dtype=np.float64)
    ev_s_v = np.full((n_days, n_sym), np.nan, dtype=np.float64)
    lc_ref = torch.tensor([encode_lev_cond(2.0, 0.24, 1.0)], dtype=torch.float32, device=device)
    with torch.no_grad():
        for st in range(0, len(val_days), batch_days):
            b_idx = val_days[st : st + batch_days]
            xb = torch.from_numpy(xs_all[b_idx]).to(device)
            mb = torch.from_numpy(ms_all[b_idx]).to(device)
            ev_hat, _ = model.forward_sft(xb, mb, lc_ref.expand(len(b_idx), -1))
            ev_np = ev_hat.cpu().numpy()
            for loc_i, di in enumerate(b_idx):
                ids = sids_all[di]
                ok = ids >= 0
                ev_l_v[di, ids[ok]] = ev_np[loc_i, ok, 0]
                ev_s_v[di, ids[ok]] = ev_np[loc_i, ok, 1]

    val_mask = np.zeros(n_days, dtype=bool)
    val_mask[val_days] = True
    valid_both = labels["valid_long"] & labels["valid_short"]
    best_th, best_sc = 0.0, -1e9
    for th in (0.0, 0.05, 0.10, 0.15, 0.20):
        sv = ev_pair_to_signal(ev_l_v, ev_s_v, ev_thresh=th)
        st = _eval_daily_house_score(
            sv, labels["ret_24h_long_stopped"], labels["ret_24h_short_stopped"],
            valid_both, sigma_ann_mat, val_mask, sigma_target=0.24, g_max=2.0,
        )
        if st["score"] > best_sc and st["mean_abs_sig"] > 0.01:
            best_sc = st["score"]
            best_th = th

    sync_device(device)
    vram_mb = peak_memory_mb(device)
    return {
        "model": model,
        "best_epoch": int(best_ep),
        "best_val_loss": float(best_loss),
        "ev_thresh": float(best_th),
        "val_score": float(best_sc),
        "peak_vram_mb": float(vram_mb),
    }


def _build_env_tensors(
    sids_all: np.ndarray,
    ms_all: np.ndarray,
    labels: dict[str, np.ndarray],
    sigma_ann_mat: np.ndarray,
    cost_1w_mat: np.ndarray,
    mmr_global: np.ndarray,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    n_days, max_k = sids_all.shape
    sa_p = np.full((n_days, max_k), 0.50, dtype=np.float32)
    rl_p = np.zeros((n_days, max_k), dtype=np.float32)
    rs_p = np.zeros((n_days, max_k), dtype=np.float32)
    stl_p = np.zeros((n_days, max_k), dtype=bool)
    sts_p = np.zeros((n_days, max_k), dtype=bool)
    c_p = np.full((n_days, max_k), 0.00125, dtype=np.float32)
    lm_p = np.zeros((n_days, max_k), dtype=bool)

    for di in range(n_days):
        ids = sids_all[di]
        ok = ids >= 0
        g = ids[ok]
        sa_p[di, ok] = np.maximum(np.nan_to_num(sigma_ann_mat[di, g], nan=0.50), 0.10)
        rl_p[di, ok] = np.clip(np.nan_to_num(labels["ret_24h_long_stopped"][di, g], nan=0.0), -0.80, 2.0)
        rs_p[di, ok] = np.clip(np.nan_to_num(labels["ret_24h_short_stopped"][di, g], nan=0.0), -0.80, 2.0)
        stl_p[di, ok] = labels["stopped_long_24h"][di, g]
        sts_p[di, ok] = labels["stopped_short_24h"][di, g]
        c_p[di, ok] = np.nan_to_num(cost_1w_mat[di, g], nan=0.00125)
        lm_p[di, ok] = ms_all[di, ok] & labels["valid_long"][di, g] & labels["valid_short"][di, g]

    return {
        "sigma_ann": torch.from_numpy(sa_p).to(device),
        "ret_long_24h": torch.from_numpy(rl_p).to(device),
        "ret_short_24h": torch.from_numpy(rs_p).to(device),
        "stopped_long_24h": torch.from_numpy(stl_p).to(device),
        "stopped_short_24h": torch.from_numpy(sts_p).to(device),
        "cost_1w": torch.from_numpy(c_p).to(device),
        "obs_mask": torch.from_numpy(ms_all).to(device),
        "label_mask": torch.from_numpy(lm_p).to(device),
        "sym_ids": torch.from_numpy(sids_all).to(device),
        "mmr_vec": torch.from_numpy(mmr_global.astype(np.float32)).to(device),
    }


def rollout_rl_signals(
    model: HouseCrossAssetTransformer,
    xs_all: np.ndarray,
    env_t: dict[str, torch.Tensor],
    day_range: np.ndarray,
    tier: dict[str, Any],
    ev_thresh: float,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic causal evaluation rollout for one leverage tier across ``day_range``."""
    model.eval()
    n_days, max_k = env_t["obs_mask"].shape
    n_sym = env_t["mmr_vec"].shape[0]
    sig_out = np.zeros((n_days, n_sym), dtype=np.float64)
    rm_out = np.ones(n_days, dtype=np.float64)

    env = HouseCryptoPerpEnv(
        sigma_ann=env_t["sigma_ann"],
        ret_long_24h=env_t["ret_long_24h"],
        ret_short_24h=env_t["ret_short_24h"],
        stopped_long_24h=env_t["stopped_long_24h"],
        stopped_short_24h=env_t["stopped_short_24h"],
        cost_1w=env_t["cost_1w"],
        obs_mask=env_t["obs_mask"],
        label_mask=env_t["label_mask"],
        sym_ids=env_t["sym_ids"],
        n_global_syms=n_sym,
        mmr_vec=env_t["mmr_vec"],
    )
    lc = torch.tensor([encode_lev_cond(tier["g_max"], tier["sigma_target"], tier["net_cap"])], dtype=torch.float32, device=device)
    state = env.reset(
        batch_size=1,
        ann_sigma_targets=torch.tensor([tier["sigma_target"]], dtype=torch.float32, device=device),
        g_max_vec=torch.tensor([tier["g_max"]], dtype=torch.float32, device=device),
        net_cap_vec=torch.tensor([tier["net_cap"]], dtype=torch.float32, device=device),
    )
    # Initialize state strictly at day_range[0]
    sids_np = env_t["sym_ids"].cpu().numpy()
    with torch.no_grad():
        for di in day_range:
            d_i = int(di)
            xb = torch.from_numpy(xs_all[d_i : d_i + 1]).to(device)
            mb = env_t["obs_mask"][d_i : d_i + 1]
            state = env.get_state_features(t=d_i)
            out = model.forward_rl(xb, mb, lc, state, ev_thresh=ev_thresh)
            mu = out["mu"]
            rm = out["risk_mult"]
            res = env.step(d_i, mu, rm)
            ids = sids_np[d_i]
            ok = ids >= 0
            sig_out[d_i, ids[ok]] = mu[0].cpu().numpy()[ok]
            rm_out[d_i] = float(rm[0].item())
    return sig_out, rm_out


def train_house_ppo_seed(
    sft_model: HouseCrossAssetTransformer,
    ev_thresh: float,
    xs_all: np.ndarray,
    env_t: dict[str, torch.Tensor],
    labels: dict[str, np.ndarray],
    sigma_ann_mat: np.ndarray,
    train_days: np.ndarray,
    val_days: np.ndarray,
    *,
    device: torch.device,
    seed: int = 20261101,
    n_iters: int = 10,
    ppo_epochs: int = 2,
    lr: float = 5e-5,
    beta_kl: float = 0.005,
    clip_eps: float = 0.20,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    chunk_days: int = 64,
) -> dict[str, Any]:
    """Post-train ``H4_house_ppo`` (~1.01M params) from ``H3_house_sft`` across all 4 leverage tiers."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    model = HouseCrossAssetTransformer(head_type="rl_actor_critic").to(device)
    model.load_sft_from(sft_model)
    model.init_zero_rl_heads()

    ref_model = copy.deepcopy(model).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    n_days = len(sigma_ann_mat)
    n_sym = env_t["mmr_vec"].shape[0]
    val_mask = np.zeros(n_days, dtype=bool)
    val_mask[val_days] = True
    valid_both = labels["valid_long"] & labels["valid_short"]

    # G=4 parallel leverage trajectories: exact [1x, 2x, 3x, 5x]
    g_sz = len(LEV_TIERS)
    lc_g = torch.tensor([encode_lev_cond(t["g_max"], t["sigma_target"], t["net_cap"]) for t in LEV_TIERS], dtype=torch.float32, device=device)
    ast_g = torch.tensor([t["sigma_target"] for t in LEV_TIERS], dtype=torch.float32, device=device)
    gm_g = torch.tensor([t["g_max"] for t in LEV_TIERS], dtype=torch.float32, device=device)
    nc_g = torch.tensor([t["net_cap"] for t in LEV_TIERS], dtype=torch.float32, device=device)

    env = HouseCryptoPerpEnv(
        sigma_ann=env_t["sigma_ann"],
        ret_long_24h=env_t["ret_long_24h"],
        ret_short_24h=env_t["ret_short_24h"],
        stopped_long_24h=env_t["stopped_long_24h"],
        stopped_short_24h=env_t["stopped_short_24h"],
        cost_1w=env_t["cost_1w"],
        obs_mask=env_t["obs_mask"],
        label_mask=env_t["label_mask"],
        sym_ids=env_t["sym_ids"],
        n_global_syms=n_sym,
        mmr_vec=env_t["mmr_vec"],
    )

    best_score = -1e9
    best_state = copy.deepcopy(model.state_dict())
    best_iter = 0
    history = []

    for it in range(1, n_iters + 1):
        # Sample contiguous chunk inside train_days
        max_st = max(0, len(train_days) - chunk_days)
        st_off = int(rng.integers(0, max_st + 1)) if max_st > 0 else 0
        c_days = train_days[st_off : st_off + chunk_days]

        env.reset(batch_size=g_sz, ann_sigma_targets=ast_g, g_max_vec=gm_g, net_cap_vec=nc_g)
        model.eval()  # RT-P9-04: eval mode during rollout/old_logp/KL

        states_buf, actions_buf, rm_act_buf, logp_buf, val_buf, rew_buf = [], [], [], [], [], []
        rm_buf, done_buf = [], []
        rm_std = 0.10
        with torch.no_grad():
            for di in c_days:
                d_i = int(di)
                xb = torch.from_numpy(xs_all[d_i : d_i + 1]).to(device).expand(g_sz, -1, -1, -1)
                mb = env_t["obs_mask"][d_i : d_i + 1].expand(g_sz, -1)
                mf = mb.to(torch.float32)
                st_t = env.get_state_features(t=d_i)
                out = model.forward_rl(xb, mb, lc_g, st_t, ev_thresh=ev_thresh)
                std = torch.exp(torch.clamp(out["log_std"], -3.0, -0.3))
                eps = torch.randn_like(out["mu"])
                act = torch.clamp(out["mu"] + std * eps, -1.0, 1.0) * mf
                logp_coin = -0.5 * (((act - out["mu"]) / std) ** 2 + 2.0 * torch.log(std) + math.log(2.0 * math.pi))
                # Sample risk_mult so risk_mult_head receives genuine PPO policy gradient (RT-P11-01)
                rm_act = torch.clamp(out["risk_mult"] + rm_std * torch.randn_like(out["risk_mult"]), 0.25, 1.35)
                logp_rm = -0.5 * (((rm_act - out["risk_mult"]) / rm_std) ** 2 + 2.0 * math.log(rm_std) + math.log(2.0 * math.pi))
                logp = (logp_coin * mf).sum(dim=1) + logp_rm
                step_r = env.step(d_i, act, rm_act)

                states_buf.append(st_t)
                actions_buf.append(act)
                rm_act_buf.append(rm_act)
                logp_buf.append(logp)
                val_buf.append(out["value"])
                rew_buf.append(step_r["reward"])
                rm_buf.append(rm_act)
                done_buf.append(step_r["ruined"].to(torch.float32))

        # GAE advantages across trajectory
        t_len = len(c_days)
        advs = torch.zeros((t_len, g_sz), dtype=torch.float32, device=device)
        rets = torch.zeros((t_len, g_sz), dtype=torch.float32, device=device)
        gae = torch.zeros(g_sz, dtype=torch.float32, device=device)
        next_v = torch.zeros(g_sz, dtype=torch.float32, device=device)
        for k in range(t_len - 1, -1, -1):
            not_done = 1.0 - done_buf[k]
            delta = rew_buf[k] + gamma * next_v * not_done - val_buf[k]
            gae = delta + gamma * gae_lambda * not_done * gae
            advs[k] = gae
            rets[k] = gae + val_buf[k]
            next_v = val_buf[k]
        advs = (advs - advs.mean()) / advs.std().clamp(min=1e-6)

        # PPO update (keep eval mode for deterministic KL & ratio matching RT-P9-04)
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
                    out = model.forward_rl(xb, mb, lc_g, states_buf[j], ev_thresh=ev_thresh)
                    with torch.no_grad():
                        ref_o = ref_model.forward_rl(xb, mb, lc_g, states_buf[j], ev_thresh=ev_thresh)
                    std = torch.exp(torch.clamp(out["log_std"], -3.0, -0.3))
                    lp_coin = -0.5 * (((actions_buf[j] - out["mu"]) / std) ** 2 + 2.0 * torch.log(std) + math.log(2.0 * math.pi))
                    lp_rm = -0.5 * (((rm_act_buf[j] - out["risk_mult"]) / rm_std) ** 2 + 2.0 * math.log(rm_std) + math.log(2.0 * math.pi))
                    lp = (lp_coin * mf).sum(dim=1) + lp_rm
                    ratio = torch.exp(torch.clamp(lp - logp_buf[j], -5.0, 5.0))
                    a_j = advs[j]
                    s1 = ratio * a_j
                    s2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * a_j
                    pi_loss = -torch.minimum(s1, s2).mean()
                    v_loss = F.mse_loss(out["value"], rets[j])
                    kl = (((out["mu"] - ref_o["mu"]) ** 2) * mf).sum() / mf.sum().clamp(min=1.0)
                    kl_rm = ((out["risk_mult"] - ref_o["risk_mult"]) ** 2).mean()
                    loss_acc = loss_acc + pi_loss + 0.5 * v_loss + beta_kl * (kl + kl_rm)
                    cnt += 1
                (loss_acc / max(cnt, 1)).backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

        # Val House score strictly on internal Pre-train Val (2x reference tier)
        sig_v, rm_v = rollout_rl_signals(model, xs_all, env_t, val_days, LEV_TIERS[1], ev_thresh, device)
        st_v = _eval_daily_house_score(
            sig_v, labels["ret_24h_long_stopped"], labels["ret_24h_short_stopped"],
            valid_both, sigma_ann_mat, val_mask, sigma_target=0.24, g_max=2.0,
        )
        history.append({"iter": it, "val_score": st_v["score"], "val_logg": st_v["logg"], "val_dd": st_v["max_dd"], "rm_mean": float(np.mean(rm_v[val_days]))})
        if st_v["score"] > best_score and st_v["mean_abs_sig"] > 0.01:
            best_score = st_v["score"]
            best_state = copy.deepcopy(model.state_dict())
            best_iter = it

    model.load_state_dict(best_state)
    model.eval()
    return {"model": model, "best_iter": int(best_iter), "best_val_score": float(best_score), "history": history}
