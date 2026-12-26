"""Daily 00:00Z L=32d Momentum-Transformer (M6a pretrain, M6b zero-init M5-res, M6c continual)."""

from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from trade.signals.base import SignalOutput
from trade.signals.meta_linear import DAILY_VOL_TARGET_1X, volnorm_llog_loss

DAILY_IN_DIM: int = 12
DAILY_D_MODEL: int = 16
DAILY_N_HEADS: int = 2
DAILY_N_LAYERS: int = 2
DAILY_D_FF: int = 32
DAILY_DROPOUT: float = 0.15
DAILY_SEQ_LEN: int = 32
EXPECTED_M6_BACKBONE_PARAMS: int = 4_688
EXPECTED_M6A_PARAMS: int = 4_739
EXPECTED_M6BC_PARAMS: int = 4_705
MAX_MISSING_DAILY_FEATS: int = 3  # drop target bar if > 3 of 12 (>25%) missing
DAY_MS: int = 86_400_000


def _sinusoidal_pe(seq_len: int, d_model: int) -> torch.Tensor:
    pos = torch.arange(seq_len, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10_000.0) / d_model))
    pe = torch.zeros(seq_len, d_model, dtype=torch.float32)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe.unsqueeze(0)


class DailyMomentumTransformer(nn.Module):
    """Low-capacity causal daily Momentum-Transformer (no coin ID embedding)."""

    def __init__(
        self,
        in_dim: int = DAILY_IN_DIM,
        d_model: int = DAILY_D_MODEL,
        n_heads: int = DAILY_N_HEADS,
        n_layers: int = DAILY_N_LAYERS,
        d_ff: int = DAILY_D_FF,
        dropout: float = DAILY_DROPOUT,
        seq_len: int = DAILY_SEQ_LEN,
        head_type: str = "scalar",
    ) -> None:
        super().__init__()
        if head_type not in ("multi_horizon", "scalar"):
            raise ValueError(f"Unsupported head_type: {head_type!r}")
        self.seq_len = int(seq_len)
        self.head_type = head_type
        self.input_proj = nn.Linear(in_dim, d_model)
        self.register_buffer("pos_enc", _sinusoidal_pe(self.seq_len, d_model), persistent=False)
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
        out_dim = 3 if head_type == "multi_horizon" else 1
        self.head = nn.Linear(d_model, out_dim)
        self.register_buffer(
            "causal_mask",
            nn.Transformer.generate_square_subsequent_mask(self.seq_len, dtype=torch.float32),
            persistent=False,
        )

    def init_zero_residual_head(self) -> None:
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def load_backbone_from(self, other: "DailyMomentumTransformer") -> None:
        self.input_proj.load_state_dict(other.input_proj.state_dict())
        self.encoder.load_state_dict(other.encoder.state_dict())
        self.final_norm.load_state_dict(other.final_norm.state_dict())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_l = int(x.size(1))
        h = self.drop(self.input_proj(x) + self.pos_enc[:, :seq_l, :])
        h = self.encoder(h, mask=self.causal_mask[:seq_l, :seq_l], is_causal=True)
        h = self.final_norm(h)
        return self.head(h[:, -1, :])


class ContiguousChunkSampler:
    """Samples strictly contiguous daily chunks (100% 1d spacing, 0 duplicate days — fixes RT-P6-03!)."""

    def __init__(self, day_ts_ms: np.ndarray, chunk_len: int = 16, recent_days: int = 60) -> None:
        self.day_ts_ms = np.asarray(day_ts_ms, dtype=np.int64)
        self.chunk_len = int(chunk_len)
        self.recent_days = int(recent_days)

    def _assert_contiguous(self, idxs: np.ndarray) -> None:
        assert len(idxs) == self.chunk_len, f"Expected chunk len {self.chunk_len}, got {len(idxs)}"
        assert len(np.unique(idxs)) == self.chunk_len, "Duplicate days detected in contiguous chunk!"
        ts = self.day_ts_ms[idxs]
        assert np.all(np.diff(ts) == DAY_MS), "Non-contiguous day spacing detected in chunk!"

    def sample_pair(
        self,
        matured_end_d: int,
        min_start_d: int,
        rng: np.random.Generator,
    ) -> list[np.ndarray]:
        """Return [recent_chunk, prior_chunk] ending strictly <= matured_end_d."""
        max_start = matured_end_d - self.chunk_len + 1
        if max_start < min_start_d:
            return []
        recent_lo = max(min_start_d, matured_end_d - self.recent_days + 1)
        recent_max_s = max(min_start_d, max_start)
        s_recent_lo = min(recent_lo, recent_max_s)
        r_start = int(rng.integers(s_recent_lo, recent_max_s + 1))
        p_start = int(rng.integers(min_start_d, max_start + 1))
        c_recent = np.arange(r_start, r_start + self.chunk_len, dtype=np.int64)
        c_prior = np.arange(p_start, p_start + self.chunk_len, dtype=np.int64)
        self._assert_contiguous(c_recent)
        self._assert_contiguous(c_prior)
        return [c_recent, c_prior]


def build_daily_windows(x_std_daily: np.ndarray, day_idx: int, sym_idxs: np.ndarray, seq_len: int = DAILY_SEQ_LEN) -> np.ndarray:
    """Gather (M, seq_len, 12) causal window ending at ``day_idx`` (zero-pad left if early)."""
    m = len(sym_idxs)
    out = np.zeros((m, seq_len, x_std_daily.shape[2]), dtype=np.float32)
    s0 = max(0, day_idx - seq_len + 1)
    win = x_std_daily[s0 : day_idx + 1, sym_idxs, :]  # (w, M, 12)
    w = win.shape[0]
    out[:, seq_len - w :, :] = np.transpose(win, (1, 0, 2))
    return out


def compute_multihorizon_targets(panel: Any, day_idxs: np.ndarray, purge_end_ms: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute vol-normalized H={1,3,7}-day p_bar_5m log-return targets strictly respecting Purge Gap 1."""
    horizons = (24, 72, 168)
    d_len = len(day_idxs)
    n_sym = len(panel.symbols)
    t_len = len(panel.ts_ms)
    targets = np.full((d_len, n_sym, 3), np.nan, dtype=np.float32)
    masks = np.zeros((d_len, n_sym, 3), dtype=bool)
    sig_floor = 0.10 / math.sqrt(8_760.0)

    for di, t_np in enumerate(day_idxs):
        t = int(t_np)
        p0 = panel.p_fill[t]
        ep0 = panel.contract_epoch[t]
        s7 = np.maximum(np.where(np.isfinite(panel.sigma_720[t]), panel.sigma_720[t], sig_floor), sig_floor)
        for hi, h in enumerate(horizons):
            te = t + h
            if te >= t_len:
                continue
            # Per-horizon Purge Gap 1 guard: t + h + 1h <= 2022-10-10 23:00Z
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


def train_m6a_pretrain(
    x_std_daily: np.ndarray,
    missing_count_daily: np.ndarray,
    top30_daily: np.ndarray,
    targets: np.ndarray,
    target_masks: np.ndarray,
    pretrain_day_indices: np.ndarray,
    *,
    seed: int = 20260701,
    epochs: int = 15,
    batch_size: int = 256,
    lr: float = 1e-3,
    weight_decay: float = 2e-2,
) -> tuple[DailyMomentumTransformer, list[float], np.ndarray]:
    """Train one seed of M6a multi-horizon Huber pre-trained Daily MTF."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = DailyMomentumTransformer(head_type="multi_horizon")
    assert sum(p.numel() for p in model.parameters()) == EXPECTED_M6A_PARAMS

    # Collect valid (day_idx, sym_idx) training samples
    rows_d: list[int] = []
    rows_s: list[int] = []
    for d in pretrain_day_indices:
        di = int(d)
        ok = (
            top30_daily[di]
            & (missing_count_daily[di] <= MAX_MISSING_DAILY_FEATS)
            & np.any(target_masks[di], axis=1)
        )
        for s in np.flatnonzero(ok):
            rows_d.append(di)
            rows_s.append(int(s))
    arr_d = np.asarray(rows_d, dtype=np.int64)
    arr_s = np.asarray(rows_s, dtype=np.int64)
    n_samp = len(arr_d)

    # Cache all training windows in float32 RAM (~18k * 32 * 12 * 4B ~ 28 MB!)
    x_all = np.zeros((n_samp, DAILY_SEQ_LEN, DAILY_IN_DIM), dtype=np.float32)
    y_all = np.zeros((n_samp, 3), dtype=np.float32)
    m_all = np.zeros((n_samp, 3), dtype=bool)
    for i in range(n_samp):
        di, si = int(arr_d[i]), int(arr_s[i])
        s0 = max(0, di - DAILY_SEQ_LEN + 1)
        w = di - s0 + 1
        x_all[i, DAILY_SEQ_LEN - w :, :] = x_std_daily[s0 : di + 1, si, :]
        y_all[i] = targets[di, si]
        m_all[i] = target_masks[di, si]
    y_all = np.where(m_all, y_all, 0.0)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    huber = nn.HuberLoss(reduction="none", delta=1.0)
    loss_hist: list[float] = []

    model.train()
    for _ in range(epochs):
        perm = rng.permutation(n_samp)
        ep_loss = 0.0
        n_b = 0
        for st in range(0, n_samp, batch_size):
            b_idx = perm[st : st + batch_size]
            xb = torch.from_numpy(x_all[b_idx])
            yb = torch.from_numpy(y_all[b_idx])
            mb = torch.from_numpy(m_all[b_idx]).to(torch.float32)
            opt.zero_grad()
            pred = model(xb)
            l_mat = huber(pred, yb) * mb
            denom = torch.clamp(mb.sum(), min=1.0)
            loss = l_mat.sum() / denom
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_loss += float(loss.item())
            n_b += 1
        loss_hist.append(ep_loss / max(n_b, 1))

    # Predict frozen daily signal matrix: tanh(0.25*y_1d + 0.35*y_3d + 0.40*y_7d)
    sig_daily = predict_m6a_signals(model, x_std_daily, top30_daily, missing_count_daily)
    return model, loss_hist, sig_daily


def predict_m6a_signals(
    model: DailyMomentumTransformer,
    x_std_daily: np.ndarray,
    active_daily: np.ndarray,
    missing_count_daily: np.ndarray,
) -> np.ndarray:
    model.eval()
    d_len, n_sym, _ = x_std_daily.shape
    out = np.full((d_len, n_sym), np.nan, dtype=np.float64)
    w_h = np.array([0.25, 0.35, 0.40], dtype=np.float64)
    with torch.no_grad():
        for di in range(d_len):
            idxs = np.flatnonzero(active_daily[di] & (missing_count_daily[di] <= MAX_MISSING_DAILY_FEATS))
            if len(idxs) == 0:
                continue
            win = build_daily_windows(x_std_daily, di, idxs, DAILY_SEQ_LEN)
            pred = model(torch.from_numpy(win)).cpu().numpy().astype(np.float64)
            out[di, idxs] = np.tanh(pred @ w_h)
    return out


def predict_m6_residual_signals(
    model: DailyMomentumTransformer,
    x_std_daily: np.ndarray,
    s_m5_daily: np.ndarray,
    active_daily: np.ndarray,
    missing_count_daily: np.ndarray,
    *,
    day_range: np.ndarray | None = None,
) -> np.ndarray:
    model.eval()
    d_len, n_sym, _ = x_std_daily.shape
    out = np.full((d_len, n_sym), np.nan, dtype=np.float64)
    ds = range(d_len) if day_range is None else [int(x) for x in day_range]
    with torch.no_grad():
        for di in ds:
            idxs = np.flatnonzero(
                active_daily[di]
                & np.isfinite(s_m5_daily[di])
                & (missing_count_daily[di] <= MAX_MISSING_DAILY_FEATS)
            )
            if len(idxs) == 0:
                continue
            win = build_daily_windows(x_std_daily, di, idxs, DAILY_SEQ_LEN)
            raw = model(torch.from_numpy(win)).squeeze(-1).cpu().numpy().astype(np.float64)
            out[di, idxs] = np.clip(s_m5_daily[di, idxs] + 0.50 * np.tanh(raw), -1.0, 1.0)
    return out


def _eval_residual_chunk_loss(
    model: DailyMomentumTransformer,
    x_std_daily: np.ndarray,
    s_m5_daily: np.ndarray,
    sigma_ann_daily: np.ndarray,
    top30_daily: np.ndarray,
    missing_count_daily: np.ndarray,
    labels: dict[str, np.ndarray],
    chunk_days: np.ndarray,
    *,
    m_cost: float = 2.0,
    lambda_var: float = 0.5,
    beta_res: float = 0.05,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute VolNorm-aligned L_log + beta_res on a single contiguous daily chunk."""
    # Gather union of active coins across the chunk for consistent (T_chunk, M) matrix
    t_c = len(chunk_days)
    u_mask = np.any(top30_daily[chunk_days], axis=0)
    sym_idxs = np.flatnonzero(u_mask)
    m_sym = len(sym_idxs)
    if m_sym == 0 or t_c == 0:
        z = torch.tensor(0.0, requires_grad=True)
        return z, torch.tensor(0.0)

    # Batch all (t, sym) windows into one forward call: (t_c * m_sym, 32, 12)
    wins = np.zeros((t_c * m_sym, DAILY_SEQ_LEN, DAILY_IN_DIM), dtype=np.float32)
    for ti, di_np in enumerate(chunk_days):
        di = int(di_np)
        s0 = max(0, di - DAILY_SEQ_LEN + 1)
        w = di - s0 + 1
        seg = np.transpose(x_std_daily[s0 : di + 1, sym_idxs, :], (1, 0, 2))
        wins[ti * m_sym : (ti + 1) * m_sym, DAILY_SEQ_LEN - w :, :] = seg

    raw = model(torch.from_numpy(wins)).view(t_c, m_sym)
    res = 0.50 * torch.tanh(raw)

    sm5_np = s_m5_daily[chunk_days][:, sym_idxs]
    sa_np = sigma_ann_daily[chunk_days][:, sym_idxs]
    r24_np = labels["ret_24h"][chunk_days][:, sym_idxs]
    f24_np = labels["fund_24h"][chunk_days][:, sym_idxs]
    c1w_np = labels["cost_1w"][chunk_days][:, sym_idxs]
    v_np = (
        top30_daily[chunk_days][:, sym_idxs]
        & (missing_count_daily[chunk_days][:, sym_idxs] <= MAX_MISSING_DAILY_FEATS)
        & np.isfinite(sm5_np)
        & np.isfinite(sa_np) & (sa_np > 0.0)
        & np.isfinite(r24_np) & np.isfinite(f24_np)
    )

    sm5_t = torch.from_numpy(np.where(v_np, sm5_np, 0.0).astype(np.float32))
    sa_t = torch.from_numpy(np.where(v_np, sa_np, 1.0).astype(np.float32))
    r24_t = torch.from_numpy(np.where(v_np, r24_np, 0.0).astype(np.float32))
    f24_t = torch.from_numpy(np.where(v_np, f24_np, 0.0).astype(np.float32))
    c1w_t = torch.from_numpy(np.where(np.isfinite(c1w_np), c1w_np, 0.00125).astype(np.float32))
    v_t = torch.from_numpy(v_np)

    sig = torch.clamp(sm5_t + res, -1.0, 1.0)
    loss_obj, mean_log_r = volnorm_llog_loss(
        sig, sa_t, r24_t, f24_t, c1w_t, v_t,
        daily_sigma_target=DAILY_VOL_TARGET_1X, g_max=1.0,
        m_cost=m_cost, eps_c=1e-4, lambda_var=lambda_var,
    )
    vm = v_t.to(res.dtype)
    res_pen = beta_res * (torch.sum((res * vm) ** 2) / torch.clamp(vm.sum(), min=1.0))
    return loss_obj + res_pen, mean_log_r


def train_m6b_posttrain(
    m6a_model: DailyMomentumTransformer,
    x_std_daily: np.ndarray,
    s_m5_daily: np.ndarray,
    sigma_ann_daily: np.ndarray,
    top30_daily: np.ndarray,
    missing_count_daily: np.ndarray,
    labels: dict[str, np.ndarray],
    pretrain_day_indices: np.ndarray,
    *,
    seed: int = 20260701,
    epochs: int = 12,
    chunk_len: int = 32,
    lr: float = 5e-4,
    weight_decay: float = 2e-2,
) -> tuple[DailyMomentumTransformer, list[float], np.ndarray, float]:
    """Post-train zero-init M5-residual Daily MTF on chronological 32-day Pre-train chunks."""
    torch.manual_seed(seed)
    model = DailyMomentumTransformer(head_type="scalar")
    model.load_backbone_from(m6a_model)
    model.init_zero_residual_head()
    assert sum(p.numel() for p in model.parameters()) == EXPECTED_M6BC_PARAMS

    # Verify exact step-0 parity with M5_lin8
    s0 = predict_m6_residual_signals(model, x_std_daily, s_m5_daily, top30_daily, missing_count_daily)
    ok0 = np.isfinite(s0) & np.isfinite(s_m5_daily)
    step0_err = float(np.max(np.abs(s0[ok0] - np.clip(s_m5_daily[ok0], -1.0, 1.0)))) if np.any(ok0) else 0.0
    assert step0_err == 0.0, f"M6b step-0 parity violated: {step0_err}"

    # Build contiguous 32-day chronological chunks covering Pre-training
    chunks: list[np.ndarray] = []
    for st in range(0, len(pretrain_day_indices), chunk_len):
        ch = pretrain_day_indices[st : st + chunk_len]
        if len(ch) >= 2:
            assert np.all(np.diff(ch) == 1)
            chunks.append(ch)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_hist: list[float] = []
    model.train()
    for _ in range(epochs):
        ep_loss = 0.0
        for ch in chunks:
            opt.zero_grad()
            loss, _ = _eval_residual_chunk_loss(
                model, x_std_daily, s_m5_daily, sigma_ann_daily, top30_daily, missing_count_daily, labels, ch
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_loss += float(loss.item())
        loss_hist.append(ep_loss / max(len(chunks), 1))

    sig_daily = predict_m6_residual_signals(model, x_std_daily, s_m5_daily, top30_daily, missing_count_daily)
    return model, loss_hist, sig_daily, step0_err


def run_m6c_continual(
    m6b_model: DailyMomentumTransformer,
    x_std_daily: np.ndarray,
    s_m5_daily: np.ndarray,
    sigma_ann_daily: np.ndarray,
    top30_daily: np.ndarray,
    missing_count_daily: np.ndarray,
    labels: dict[str, np.ndarray],
    day_ts_ms: np.ndarray,
    is_mon_daily: np.ndarray,
    sel_start_d: int,
    sel_end_d: int,
    pretrain_start_d: int,
    *,
    seed: int = 20260701,
    steps_per_week: int = 4,
    chunk_len: int = 16,
    sbs_val_days: int = 28,
    alpha_w: float = 0.25,
    lr: float = 1e-4,
    weight_decay: float = 2e-2,
    l2_anchor: float = 2e-3,
) -> tuple[DailyMomentumTransformer, np.ndarray, dict[str, Any]]:
    """Weekly Mon 00:00Z contiguous-chunk continual post-training with SBS gate (RT-P6-03 fix)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 10_000)
    inc = copy.deepcopy(m6b_model)
    sampler = ContiguousChunkSampler(day_ts_ms, chunk_len=chunk_len, recent_days=60)
    label_end_ms = labels["label_end_ms"]

    sig_daily = predict_m6_residual_signals(
        inc, x_std_daily, s_m5_daily, top30_daily, missing_count_daily
    )

    n_weeks = 0
    n_swaps = 0
    max_target_minus_cutoff_ms = -10**15
    mon_days = [d for d in range(sel_start_d, sel_end_d + 1) if is_mon_daily[d]]
    # Track weekly boundaries to apply active incumbent model strictly causally on [mon_d .. next_mon_d - 1]
    boundaries = mon_days + [sel_end_d + 1]

    for wi, mon_d in enumerate(mon_days):
        t_ms = int(day_ts_ms[mon_d])
        cutoff_ms = t_ms - 26 * 3_600_000
        # Strict matured-label index ceiling: label_end_ms <= cutoff_ms
        matured = np.flatnonzero((label_end_ms > 0) & (label_end_ms <= cutoff_ms))
        if len(matured) < max(chunk_len, sbs_val_days):
            continue
        matured_end_d = int(matured[-1])
        # Assert strictly contiguous matured tail for SBS validation, disjoint from training pool (RT-P7-04)
        val_days = np.arange(matured_end_d - sbs_val_days + 1, matured_end_d + 1, dtype=np.int64)
        assert np.all(np.diff(day_ts_ms[val_days]) == DAY_MS), "SBS val window not contiguous!"
        train_end_d = int(val_days[0]) - 1
        if train_end_d - pretrain_start_d + 1 < chunk_len:
            continue
        assert len(np.intersect1d(np.arange(pretrain_start_d, train_end_d + 1, dtype=np.int64), val_days)) == 0, (
            "SBS val window must be strictly disjoint from training replay pool!"
        )
        max_gap = int(np.max(label_end_ms[val_days]) - cutoff_ms)
        assert max_gap <= 0, f"Maturity leak detected: {max_gap} ms > 0"
        max_target_minus_cutoff_ms = max(max_target_minus_cutoff_ms, max_gap)

        # Clone incumbent & record anchor params
        challenger = copy.deepcopy(inc)
        anchor_params = [p.detach().clone() for p in inc.parameters()]
        opt = torch.optim.AdamW(challenger.parameters(), lr=lr, weight_decay=weight_decay)
        challenger.train()
        for _ in range(steps_per_week):
            pair = sampler.sample_pair(train_end_d, pretrain_start_d, rng)
            if not pair:
                continue
            for ch in pair:
                assert int(np.max(ch)) < int(val_days[0]), "Continual training chunk overlapped SBS val window!"
            for ch in pair:
                max_target_minus_cutoff_ms = max(
                    max_target_minus_cutoff_ms, int(np.max(label_end_ms[ch]) - cutoff_ms)
                )
                assert int(np.max(label_end_ms[ch])) <= cutoff_ms
            opt.zero_grad()
            l0, _ = _eval_residual_chunk_loss(
                challenger, x_std_daily, s_m5_daily, sigma_ann_daily, top30_daily, missing_count_daily, labels, pair[0]
            )
            l1, _ = _eval_residual_chunk_loss(
                challenger, x_std_daily, s_m5_daily, sigma_ann_daily, top30_daily, missing_count_daily, labels, pair[1]
            )
            anchor_pen = sum(torch.sum((p - p0) ** 2) for p, p0 in zip(challenger.parameters(), anchor_params))
            loss = 0.5 * (l0 + l1) + l2_anchor * anchor_pen
            loss.backward()
            torch.nn.utils.clip_grad_norm_(challenger.parameters(), 1.0)
            opt.step()

        # Slow EMA candidate copy
        cand = copy.deepcopy(inc)
        with torch.no_grad():
            for pc, pi, pn in zip(cand.parameters(), inc.parameters(), challenger.parameters()):
                pc.copy_((1.0 - alpha_w) * pi + alpha_w * pn)

        # Shadow-Before-Swap (SBS) gate on trailing 28d contiguous matured window
        inc.eval()
        cand.eval()
        with torch.no_grad():
            loss_inc, _ = _eval_residual_chunk_loss(
                inc, x_std_daily, s_m5_daily, sigma_ann_daily, top30_daily, missing_count_daily, labels, val_days
            )
            loss_cand, _ = _eval_residual_chunk_loss(
                cand, x_std_daily, s_m5_daily, sigma_ann_daily, top30_daily, missing_count_daily, labels, val_days
            )
        n_weeks += 1
        if float(loss_cand.item()) < float(loss_inc.item()):
            inc = cand
            n_swaps += 1

        # Predict strictly forward for [mon_d .. next_mon_d - 1]
        next_d = boundaries[wi + 1]
        fwd_range = np.arange(mon_d, next_d, dtype=np.int64)
        fwd_sig = predict_m6_residual_signals(
            inc, x_std_daily, s_m5_daily, top30_daily, missing_count_daily, day_range=fwd_range
        )
        sig_daily[fwd_range] = fwd_sig[fwd_range]

    stats = {
        "n_weeks": int(n_weeks),
        "n_swaps": int(n_swaps),
        "sbs_swap_rate": float(n_swaps / n_weeks) if n_weeks > 0 else 0.0,
        "max_target_minus_cutoff_ms": int(max_target_minus_cutoff_ms),
    }
    return inc, sig_daily, stats


class DailyMTFSignal:
    """SignalModel wrapper for precomputed/ensemble Daily Momentum-Transformer signals."""

    def __init__(
        self,
        name: str = "m6b_dmtf",
        precomputed_daily: np.ndarray | None = None,
        day_ts_ms: np.ndarray | None = None,
        npz_path: str | None = None,
        npz_key: str | None = None,
        risk_mult_daily: np.ndarray | None = None,
        rm_key: str | None = None,
    ) -> None:
        self.name = name
        self._precomp = np.asarray(precomputed_daily, dtype=np.float64) if precomputed_daily is not None else None
        self._rm_daily = np.asarray(risk_mult_daily, dtype=np.float64) if risk_mult_daily is not None else None
        self._ts_to_d = {int(ts): i for i, ts in enumerate(day_ts_ms)} if day_ts_ms is not None else None
        if npz_path is not None and (self._precomp is None or (rm_key is not None and self._rm_daily is None)):
            data = np.load(npz_path)
            if self._precomp is None and npz_key is not None:
                self._precomp = np.asarray(data[npz_key], dtype=np.float64)
            if self._rm_daily is None and rm_key is not None and rm_key in data:
                self._rm_daily = np.asarray(data[rm_key], dtype=np.float64)
            if self._ts_to_d is None:
                self._ts_to_d = {int(ts): i for i, ts in enumerate(data["day_ts_ms"])}

    def signal_at(self, panel: Any, t: int, u_idxs: np.ndarray, can_hold_all: np.ndarray) -> SignalOutput:
        if self._precomp is None or self._ts_to_d is None:
            raise RuntimeError(f"DailyMTFSignal({self.name!r}) has no loaded signal matrix.")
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
        rm = 1.0
        if self._rm_daily is not None:
            rv = float(self._rm_daily[d])
            if math.isfinite(rv):
                rm = float(np.clip(rv, 0.50, 1.50))
        return SignalOutput(u_idxs[ok], np.clip(s_row[ok], -1.0, 1.0), sig_ann[ok], risk_mult=rm)
