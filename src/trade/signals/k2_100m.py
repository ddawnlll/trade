"""Phase 18 K2-100M model code: one causal hierarchical transformer for the 6M / 25M / 100M
bodies plus the <200k-parameter decision layer that adjusts frozen K1 v2 target weights.

Design reference: ``research/phase18/DESIGN.md`` section 5 ("Model").  This module only defines
the model: no training loop, no data access, no sealed data, no live orders.

Axes (strictly causal where time advances; permutation-equivariant across coins)
-----------------------------------------------------------------------------------
    1-min bars -> 15-min chunks -> TIME stack (8 blocks, 14-day window) -> daily summary
    daily summary + funding + OI -> DAY stack (2 blocks, 128-day window)
    news / on-chain / macro ----> EVENT stack (1 block, same 128-day grid) -> event context
    per-day coin vectors --(+ event context)--> CROSS-COIN stack (3 blocks, all coins active
        that day, no positional or coin-identity embedding) -> representation z (d=768)

No coin identity is ever supplied: the only coin-axis operation is the permutation-equivariant
cross-coin self-attention (self-attention over the coins active that day, no slot order).
Missing inputs are never zero-filled silently: a raw feature that is NaN/inf zeroes an explicit
"observed" channel so the input projection sees a missing marker, and an absent chunk / day /
event is replaced by a learned "absent" token (the "yok" marker of the design).

Locked parameter counts (body = the transformer blocks; input/output are additional)
---------------------------------------------------------------------------------------
    one block = 4d^2 + 4d (qkv + out + biases) + (d*ff + ff) + (ff*d + d) + 4d (2 LayerNorms)
    d=768, 12 heads, ff=3072 ->   7,087,872 per block
        100m: 8 time + 2 day + 3 cross + 1 event = 14 blocks -> 99,230,208
              (time 56,702,976 | day 14,175,744 | cross 21,263,616 | event 7,087,872)
    d=512,  8 heads, ff=2048 ->   3,152,384 per block -> 8 blocks = 25,219,072 (design ~25.2M)
    d=256,  4 heads, ff=1024 ->     789,760 per block -> 8 blocks =  6,318,080 (design ~6.3M)
    100m input encoders 59,904 | output heads 37,681 | decision layer 55,618 (< 200,000)
    100m model total 99,383,411

Decision layer (DESIGN.md section 5.2-5.4)
------------------------------------------
    coin_mult_i = 2 * sigmoid(coin_head([z_i, w_i]))    in (0, 2)
    port_mult   = clamp(1 + port_head(pool(z)), 0, 1)   in [0, 1]
    w'_i        = w_i * coin_mult_i * port_mult, rescaled if sum|w'| > gross_cap
The default ``gross_cap`` is the K1 v2 gross exposure itself, so the decision layer can never
increase total leverage (only reallocate within 0-2x per coin and de-risk to cash via port_mult).
With zero-initialised output heads an untrained decision layer returns the frozen K1 v2 target
weights unchanged (measured max |delta| <= 2.5e-7, acceptance <= 1e-6).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

# --------------------------------------------------------------------------- #
# Locked geometry (research/phase18/DESIGN.md section 5)
# --------------------------------------------------------------------------- #
SIZE_NAMES: tuple[str, ...] = ("6m", "25m", "100m")

TIME_DAYS: int = 14             # time-stack window: 14 days of 15-min chunks
MINUTES_PER_CHUNK: int = 15     # 1-min bars -> 15-min chunks
CHUNKS_PER_DAY: int = 96        # 1,440 minutes / 15
DAY_LEN: int = 128              # day-stack (and event-stack) window: 128 days
EVENT_LEN: int = DAY_LEN        # event tokens sit on the same daily grid

PRETRAIN_HORIZONS: tuple[str, ...] = ("15m", "1h", "4h", "1d", "3d", "7d")
PRETRAIN_TARGETS: tuple[str, ...] = ("ret", "vol", "volume", "funding")
PRETRAIN_DIST_PARAMS: int = 2   # (mean, log_scale) per horizon x target

# Input feature conventions (the data pipeline fills these; NaN = missing value).
CHUNK_FEATURE_NAMES: tuple[str, ...] = (
    "log_ret", "rv_1m", "log_volume", "log_quote_volume", "taker_buy_ratio", "log_trades",
    "log_open_interest", "oi_change", "funding_per_h", "premium_close", "high_low_range",
    "close_open_range", "minute_ret_max", "minute_ret_min", "vwap_dev", "buy_sell_imbalance",
)
DAY_FEATURE_NAMES: tuple[str, ...] = (
    "funding_sum", "funding_abs_mean", "funding_last", "premium_mean", "premium_last",
    "log_open_interest", "oi_change_1d", "ret_1d", "rv_1d", "log_volume_1d",
    "taker_buy_ratio_1d", "turnover_1d",
)
EVENT_FEATURE_NAMES: tuple[str, ...] = (
    "news_count", "news_tone_mean", "news_tone_std", "news_dispersion", "onchain_flow",
    "stablecoin_supply_change", "macro_surprise", "attention",
)

DECISION_HIDDEN: int = 64
DECISION_PARAM_BUDGET: int = 200_000


@dataclass(frozen=True)
class K2Config:
    """Architecture hyper-parameters of one K2 body size.

    ``n_time + n_day + n_cross + n_event`` transformer blocks share one block shape
    (``d_model``, ``n_heads``, ``d_ff``); only the axis they run over differs.  All three
    published sizes (6m / 25m / 100m) are built from this one dataclass and ``K2Model``.
    """

    size: str
    d_model: int
    n_heads: int
    d_ff: int
    n_time: int
    n_day: int
    n_cross: int
    n_event: int
    chunk_features: int = len(CHUNK_FEATURE_NAMES)
    day_features: int = len(DAY_FEATURE_NAMES)
    event_features: int = len(EVENT_FEATURE_NAMES)
    dropout: float = 0.0

    def __post_init__(self) -> None:
        if self.size not in SIZE_NAMES:
            raise ValueError(f"Unknown K2 size {self.size!r}; expected one of {SIZE_NAMES}")
        if self.d_model <= 0 or self.n_heads <= 0 or self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model={self.d_model} must be divisible by n_heads={self.n_heads}")
        if min(self.n_time, self.n_day, self.n_cross, self.n_event) < 1:
            raise ValueError("every axis needs at least one transformer block")
        if self.d_ff <= 0 or not (0.0 <= self.dropout < 1.0):
            raise ValueError("invalid d_ff / dropout")

    @property
    def n_layers(self) -> int:
        return int(self.n_time + self.n_day + self.n_cross + self.n_event)

    @property
    def axis_layers(self) -> dict[str, int]:
        return {"time": self.n_time, "day": self.n_day, "cross": self.n_cross, "event": self.n_event}

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# 100m: d=768, 12 heads (head_dim 64), ff=3072, 8+2+3+1 = 14 blocks (DESIGN.md table).
# 6m / 25m: head_dim 64, ff = 4d, 4+1+2+1 = 8 blocks (DESIGN.md: d=256 / d=512, 8 layers).
SIZE_CONFIGS: dict[str, K2Config] = {
    "6m": K2Config("6m", d_model=256, n_heads=4, d_ff=1024, n_time=4, n_day=1, n_cross=2, n_event=1),
    "25m": K2Config("25m", d_model=512, n_heads=8, d_ff=2048, n_time=4, n_day=1, n_cross=2, n_event=1),
    "100m": K2Config("100m", d_model=768, n_heads=12, d_ff=3072, n_time=8, n_day=2, n_cross=3, n_event=1),
}

# Locked parameter facts (asserted in tests/test_phase18_k2_model.py).
EXPECTED_BLOCK_PARAMS: dict[str, int] = {"6m": 789_760, "25m": 3_152_384, "100m": 7_087_872}
EXPECTED_BODY_PARAMS: dict[str, int] = {"6m": 6_318_080, "25m": 25_219_072, "100m": 99_230_208}
EXPECTED_BODY_BY_AXIS_100M: dict[str, int] = {
    "time": 56_702_976,
    "day": 14_175_744,
    "cross": 21_263_616,
    "event": 7_087_872,
}
EXPECTED_INPUT_PARAMS: dict[str, int] = {"6m": 19_968, "25m": 39_936, "100m": 59_904}
EXPECTED_OUTPUT_PARAMS: dict[str, int] = {"6m": 12_593, "25m": 25_137, "100m": 37_681}
EXPECTED_DECISION_PARAMS: dict[str, int] = {"6m": 22_850, "25m": 39_234, "100m": 55_618}
EXPECTED_TOTAL_PARAMS: dict[str, int] = {
    "6m": 6_318_080 + 19_968 + 12_593 + 22_850,
    "25m": 25_219_072 + 39_936 + 25_137 + 39_234,
    "100m": 99_230_208 + 59_904 + 37_681 + 55_618,
}


def count_parameters(module: nn.Module) -> int:
    """Number of scalar parameters in ``module`` (buffers are not counted)."""
    return int(sum(p.numel() for p in module.parameters()))


# --------------------------------------------------------------------------- #
# Building blocks
# --------------------------------------------------------------------------- #
def _sinusoidal_pe(seq_len: int, d_model: int, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Fixed sinusoidal position encoding ``(1, seq_len, d_model)``; no learnable parameters."""
    pos = torch.arange(seq_len, dtype=torch.float32, device=device).unsqueeze(1)
    div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32, device=device) * (-math.log(10_000.0) / d_model))
    pe = torch.zeros(seq_len, d_model, dtype=torch.float32, device=device)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div[: d_model // 2])
    return pe.unsqueeze(0).to(dtype=dtype)


def _causal_mask(seq_len: int, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Additive causal mask ``(seq_len, seq_len)``: 0 on and below the diagonal, -inf above."""
    mask = torch.full((seq_len, seq_len), float("-inf"), dtype=dtype, device=device)
    return torch.triu(mask, diagonal=1)


def _masked_features(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Split raw features into ``(values, observed_mask)``.

    Missing values (NaN / +-inf) are never silently read as zero measurements: the value slot is
    zeroed *and* the companion float mask channel is set to 0, so the input projection receives
    an explicit "missing here" marker alongside the value.
    """
    obs = torch.isfinite(x)
    vals = torch.where(obs, x, torch.zeros_like(x))
    return vals, obs.to(x.dtype)


class K2Block(nn.Module):
    """Pre-LN Transformer block: MultiheadAttention + GELU FFN.

    The parameter layout matches ``torch.nn.TransformerEncoderLayer(norm_first=True)`` exactly:
    ``4 d^2 + 4 d`` (qkv + out arrays and biases) + ``(d*ff + ff)`` + ``(ff*d + d)`` +
    ``4 d`` (two LayerNorms).
    """

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(
            d_model, n_heads, dropout=float(dropout), bias=True, batch_first=True
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = float(dropout)

    def forward(
        self,
        x: torch.Tensor,
        *,
        attn_mask: torch.Tensor | None = None,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h = self.norm1(x)
        a, _ = self.self_attn(h, h, h, attn_mask=attn_mask, key_padding_mask=key_padding_mask, need_weights=False)
        x = x + F.dropout(a, p=self.dropout, training=self.training)
        h2 = self.norm2(x)
        f = self.linear2(F.gelu(self.linear1(h2)))
        return x + F.dropout(f, p=self.dropout, training=self.training)


class K2Body(nn.Module):
    """Frozen 100M-class body: time (8) + day (2) + cross-coin (3) + event (1) stacks.

    One leading dimension ``B`` = a batch of decision days; ``N`` = coin slots (a padded list of
    the day's active coins, no coin identity).  All inputs carry raw values with NaN meaning
    "missing value" and explicit boolean presence masks for whole chunks / coin-days / event days.

    Shapes
    ------
    chunk_x   ``(B, N, T, K, F_chunk)``   15-min chunk features (``T`` days x ``K`` chunks/day)
    chunk_obs ``(B, N, T, K)``  bool      chunk present (False -> learned absent token)
    day_x     ``(B, N, D, F_day)``        daily features: funding + OI + daily aggregates
    day_obs   ``(B, N, D)``  bool         coin-day present/active; also the cross-coin universe
    event_x   ``(B, D, F_event)``         daily event features (news / on-chain / macro)
    event_obs ``(B, D)``  bool            event data available for that day
    """

    def __init__(self, config: K2Config) -> None:
        super().__init__()
        self.config = config
        d = config.d_model

        # -- input encoders (counted as "input", outside the 14-block body) -------------- #
        self.chunk_in = nn.Linear(2 * config.chunk_features, d)
        self.chunk_absent = nn.Parameter(torch.empty(d))
        self.day_in = nn.Linear(2 * config.day_features, d)
        self.day_absent = nn.Parameter(torch.empty(d))
        self.event_in = nn.Linear(2 * config.event_features, d)
        self.event_absent = nn.Parameter(torch.empty(d))
        for tok in (self.chunk_absent, self.day_absent, self.event_absent):
            nn.init.normal_(tok, mean=0.0, std=0.02)

        def _stack(n_layers: int) -> nn.ModuleList:
            return nn.ModuleList(
                K2Block(d, config.n_heads, config.d_ff, config.dropout) for _ in range(n_layers)
            )

        # -- the 14-block body: 8 time + 2 day + 3 cross + 1 event (for the 100m size) ---- #
        self.time_layers = _stack(config.n_time)
        self.day_layers = _stack(config.n_day)
        self.cross_layers = _stack(config.n_cross)
        self.event_layers = _stack(config.n_event)

    # -- input parameter group (for the parameter report) ------------------------------- #
    def input_encoders(self) -> list[nn.Module]:
        return [self.chunk_in, self.day_in, self.event_in]

    def absent_tokens(self) -> list[nn.Parameter]:
        return [self.chunk_absent, self.day_absent, self.event_absent]

    # -- time stack ---------------------------------------------------------------------- #
    def encode_time(
        self, chunk_x: torch.Tensor, chunk_obs: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Time stack over 15-min chunks.

        Flattens ``(T days x K chunks)`` into one causal sequence per coin, so every chunk token
        attends only to chunks at or before its position (within the 14-day window).
        Returns ``(day_summaries (B,N,T,d), token_states (B,N,T*K,d))``; a day summary is the
        mean of that day's observed-chunk output tokens (zeros if no chunk of that day exists).
        """
        if chunk_x.dim() != 5:
            raise ValueError(f"chunk_x must be (B,N,T,K,F), got {tuple(chunk_x.shape)}")
        B, N, T, K, _F = chunk_x.shape
        if tuple(chunk_obs.shape) != (B, N, T, K):
            raise ValueError(f"chunk_obs must be {(B, N, T, K)}, got {tuple(chunk_obs.shape)}")
        d = self.config.d_model
        vals, fmask = _masked_features(chunk_x)
        h = self.chunk_in(torch.cat([vals, fmask], dim=-1))  # (B,N,T,K,d)
        obs = chunk_obs.to(torch.bool)
        h = torch.where(obs.unsqueeze(-1), h, self.chunk_absent.view(1, 1, 1, 1, d).expand_as(h))
        L = T * K
        h = h.reshape(B * N, L, d)
        h = h + _sinusoidal_pe(L, d, device=h.device, dtype=h.dtype)
        cmask = _causal_mask(L, device=h.device, dtype=h.dtype)
        for blk in self.time_layers:
            h = blk(h, attn_mask=cmask)
        tokens = h.reshape(B, N, T, K, d)
        w = obs.to(dtype=h.dtype).unsqueeze(-1)  # (B,N,T,K,1)
        denom = w.sum(dim=-2)  # (B,N,T,1)
        summed = (tokens * w).sum(dim=-2)  # (B,N,T,d)
        day_summaries = torch.where(denom > 0.0, summed / denom.clamp(min=1.0), torch.zeros_like(summed))
        return day_summaries, h.reshape(B, N, L, d)

    # -- day stack ------------------------------------------------------------------------ #
    def encode_day(
        self, day_x: torch.Tensor, day_obs: torch.Tensor, time_summaries: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Causal day stack over the 128-day window.

        ``time_summaries`` (``(B,N,T,d)``) from :meth:`encode_time` are added to the last ``T``
        day slots (the most recent days); older day slots use daily features only.  Absent
        coin-days are replaced by a learned absent token.  Returns ``(B,N,D,d)``.
        """
        if day_x.dim() != 4:
            raise ValueError(f"day_x must be (B,N,D,F), got {tuple(day_x.shape)}")
        B, N, D, _F = day_x.shape
        d = self.config.d_model
        if tuple(day_obs.shape) != (B, N, D):
            raise ValueError(f"day_obs must be {(B, N, D)}, got {tuple(day_obs.shape)}")
        vals, fmask = _masked_features(day_x)
        h = self.day_in(torch.cat([vals, fmask], dim=-1))  # (B,N,D,d)
        if time_summaries is not None:
            if time_summaries.dim() != 4 or tuple(time_summaries.shape[:2]) != (B, N):
                raise ValueError(f"time_summaries must be (B,N,T,d); got {tuple(time_summaries.shape)}")
            Td = time_summaries.shape[-2]
            if Td > D or time_summaries.shape[-1] != d:
                raise ValueError(f"time_summaries T={Td} must be <= D={D} and its width must equal d={d}")
            pad = h.new_zeros(B, N, D - Td, d)
            h = h + torch.cat([pad, time_summaries], dim=2)
        obs = day_obs.to(torch.bool)
        h = torch.where(obs.unsqueeze(-1), h, self.day_absent.view(1, 1, 1, d).expand_as(h))
        h = h + _sinusoidal_pe(D, d, device=h.device, dtype=h.dtype)
        cmask = _causal_mask(D, device=h.device, dtype=h.dtype)
        h = h.reshape(B * N, D, d)  # each coin-day sequence is an independent batch row
        for blk in self.day_layers:
            h = blk(h, attn_mask=cmask)
        return h.reshape(B, N, D, d)

    # -- event stack ---------------------------------------------------------------------- #
    def encode_event(self, event_x: torch.Tensor, event_obs: torch.Tensor) -> torch.Tensor:
        """Causal event stack on the same daily grid as the day stack; returns ``(B,D,d)``."""
        if event_x.dim() != 3:
            raise ValueError(f"event_x must be (B,D,F), got {tuple(event_x.shape)}")
        B, De, _F = event_x.shape
        d = self.config.d_model
        if tuple(event_obs.shape) != (B, De):
            raise ValueError(f"event_obs must be {(B, De)}, got {tuple(event_obs.shape)}")
        vals, fmask = _masked_features(event_x)
        h = self.event_in(torch.cat([vals, fmask], dim=-1))
        obs = event_obs.to(torch.bool)
        h = torch.where(obs.unsqueeze(-1), h, self.event_absent.view(1, 1, d).expand_as(h))
        h = h + _sinusoidal_pe(De, d, device=h.device, dtype=h.dtype)
        cmask = _causal_mask(De, device=h.device, dtype=h.dtype)
        for blk in self.event_layers:
            h = blk(h, attn_mask=cmask)
        return h

    # -- cross-coin stack ----------------------------------------------------------------- #
    def encode_cross_coin(self, coin_x: torch.Tensor, active: torch.Tensor) -> torch.Tensor:
        """Permutation-equivariant self-attention over the coins active on each day.

        ``coin_x`` ``(M, N, d)``, ``active`` ``(M, N)`` bool.  There is no positional or
        coin-identity embedding: permuting the ``N`` slots permutes the outputs; inactive slots
        are masked as keys and returned as exact zeros (finite even for an all-inactive row).
        """
        if coin_x.dim() != 3:
            raise ValueError(f"coin_x must be (M,N,d), got {tuple(coin_x.shape)}")
        mask = active.to(torch.bool)
        if tuple(mask.shape) != tuple(coin_x.shape[:2]):
            raise ValueError(f"active must be {tuple(coin_x.shape[:2])}, got {tuple(mask.shape)}")
        x = torch.where(mask.unsqueeze(-1), coin_x, torch.zeros_like(coin_x))
        any_active = mask.any(dim=1)
        safe = mask.clone()
        if not bool(any_active.all()):
            # A dummy key keeps softmax finite on all-inactive rows; the row is zeroed below.
            safe[~any_active, 0] = True
        kpm = ~safe
        for blk in self.cross_layers:
            x = blk(x, key_padding_mask=kpm)
        return torch.where(mask.unsqueeze(-1), x, torch.zeros_like(x))

    # -- full body ------------------------------------------------------------------------ #
    def forward(
        self,
        chunk_x: torch.Tensor,
        chunk_obs: torch.Tensor,
        day_x: torch.Tensor,
        day_obs: torch.Tensor,
        event_x: torch.Tensor,
        event_obs: torch.Tensor,
        *,
        return_states: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Body forward.

        Returns ``z_day (B,D,N,d)``: the cross-coin representation of every coin on every day of
        the day window (the last day is the decision day), ``z (B,N,d) = z_day[:, -1]``, plus
        ``day_states (B,N,D,d)``, ``day_summaries (B,N,T,d)`` and ``event_states (B,D,d)``.
        """
        day_summaries, time_tokens = self.encode_time(chunk_x, chunk_obs)
        day_states = self.encode_day(day_x, day_obs, day_summaries)
        event_states = self.encode_event(event_x, event_obs)
        B, N, D, d = day_states.shape
        if event_states.shape[1] != D:
            raise ValueError(
                f"event grid must align with the day grid: event D={event_states.shape[1]} vs day D={D}"
            )
        coin_in = day_states + event_states[:, None, :, :]  # (B,N,D,d): event context per day
        x = coin_in.permute(0, 2, 1, 3).reshape(B * D, N, d)  # (B*D,N,d)
        active = day_obs.to(torch.bool).permute(0, 2, 1).reshape(B * D, N)
        z_day = self.encode_cross_coin(x, active).reshape(B, D, N, d)
        out: dict[str, torch.Tensor] = {
            "z_day": z_day,
            "z": z_day[:, -1],
            "day_states": day_states,
            "day_summaries": day_summaries,
            "event_states": event_states,
        }
        if return_states:
            out["time_tokens"] = time_tokens
        return out


class K2DecisionLayer(nn.Module):
    """Small (<200k parameter) learned adjustment on top of frozen K1 v2 target weights.

    For each active coin ``i`` with frozen body representation ``z_i`` and K1 v2 target weight
    ``w_i``::

        coin_mult_i = 2 * sigmoid(coin_head([z_i, w_i]))          in (0, 2)
        port_mult   = clamp(1 + port_head(pool_active(coin_h)), 0, 1)   in [0, 1]
        w'_i        = w_i * coin_mult_i * port_mult, rescaled if sum|w'| > gross_cap

    Output contract (DESIGN.md section 5.3): per-coin weight between 0 and 2x its K1 v2 weight
    (sign preserved), portfolio multiplier in 0-1 (can stay in cash), gross cap equal to K1 v2.
    ``gross_cap=None`` uses the K1 v2 gross exposure itself, so total leverage can never exceed
    K1 v2; a positive scalar / per-row tensor (e.g. the preset's ``g_max=2.0``) may be passed as
    an explicit ceiling instead.

    Zero-initialised output heads: an untrained layer has ``coin_mult = 1`` exactly and
    ``port_mult = 1 - 1e-7`` (the tiny offset keeps the clamp inside its linear branch so
    gradients flow), i.e. it returns the K1 v2 target weights within 2.5e-7 (acceptance 1e-6).
    """

    PORT_INIT_OFFSET: float = -1.0e-7

    def __init__(self, d_model: int, hidden: int = DECISION_HIDDEN, dropout: float = 0.0) -> None:
        super().__init__()
        if hidden < 1:
            raise ValueError("hidden must be >= 1")
        self.d_model = int(d_model)
        self.hidden = int(hidden)
        self.coin_fc1 = nn.Linear(self.d_model + 1, hidden)  # [frozen z, K1 v2 target weight]
        self.coin_fc2 = nn.Linear(hidden, hidden)
        self.coin_out = nn.Linear(hidden, 1)
        self.port_fc1 = nn.Linear(hidden, max(1, hidden // 2))
        self.port_out = nn.Linear(max(1, hidden // 2), 1)
        self.dropout = float(dropout)
        # Identity at initialisation: coin logits 0 -> 2*sigmoid(0) = 1; portfolio logit 0 ->
        # clamp(1 + 0, 0, 1) = 1 (the -1e-7 offset keeps the clamp gradient equal to 1).
        nn.init.zeros_(self.coin_out.weight)
        nn.init.zeros_(self.coin_out.bias)
        nn.init.zeros_(self.port_out.weight)
        nn.init.constant_(self.port_out.bias, self.PORT_INIT_OFFSET)

    def forward(
        self,
        z: torch.Tensor,
        k1_weights: torch.Tensor,
        *,
        coin_mask: torch.Tensor | None = None,
        gross_cap: float | torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Adjust K1 v2 target weights.

        ``z`` ``(B, N, d)`` frozen body representation; ``k1_weights`` ``(B, N)`` K1 v2 target
        weights; ``coin_mask`` ``(B, N)`` active coins (default all active); ``gross_cap``
        optional ceiling (default: the K1 v2 gross exposure per row).
        """
        if z.dim() != 3 or z.shape[-1] != self.d_model:
            raise ValueError(f"z must be (B,N,{self.d_model}), got {tuple(z.shape)}")
        B, N, _d = z.shape
        if tuple(k1_weights.shape) != (B, N):
            raise ValueError(f"k1_weights must be {(B, N)}, got {tuple(k1_weights.shape)}")
        w_dtype = z.dtype
        w_k1 = k1_weights.to(w_dtype)
        mask = torch.ones((B, N), dtype=torch.bool, device=z.device) if coin_mask is None else coin_mask.to(torch.bool)
        if tuple(mask.shape) != (B, N):
            raise ValueError(f"coin_mask must be {(B, N)}, got {tuple(mask.shape)}")
        w_k1 = torch.where(mask, w_k1, torch.zeros_like(w_k1))
        z_in = torch.where(mask.unsqueeze(-1), z, torch.zeros_like(z))

        x = torch.cat([z_in, w_k1.unsqueeze(-1)], dim=-1)
        h = F.gelu(self.coin_fc1(x))
        h = F.dropout(h, p=self.dropout, training=self.training)
        h = F.gelu(self.coin_fc2(h))
        h = F.dropout(h, p=self.dropout, training=self.training)
        coin_logit = self.coin_out(h).squeeze(-1)  # (B,N)
        coin_mult = 2.0 * torch.sigmoid(coin_logit)  # (0,2), exactly 1 at logit 0

        m_f = mask.to(h.dtype).unsqueeze(-1)
        pooled = (h * m_f).sum(dim=1) / m_f.sum(dim=1).clamp(min=1.0)  # (B,hidden)
        port_hidden = F.gelu(self.port_fc1(pooled))
        port_logit = self.port_out(port_hidden).squeeze(-1)  # (B,)
        port_mult = torch.clamp(1.0 + port_logit, 0.0, 1.0)  # [0,1], 1 - 1e-7 at init

        raw = w_k1 * coin_mult * port_mult.unsqueeze(-1)
        if gross_cap is None:
            cap = torch.abs(w_k1).sum(dim=1)  # K1 v2 gross = the gross cap of K1 v2
        else:
            cap = torch.as_tensor(gross_cap, dtype=w_dtype, device=z.device)
            if cap.dim() == 0:
                cap = cap.expand(B)
            elif tuple(cap.shape) != (B,):
                raise ValueError(f"gross_cap must be a scalar or {(B,)}, got {tuple(cap.shape)}")
            cap = cap.clamp(min=0.0)
        gross_pre = torch.abs(raw).sum(dim=1)
        scale = torch.where(gross_pre > cap, cap / gross_pre.clamp(min=1e-30), torch.ones_like(gross_pre))
        weights = raw * scale.unsqueeze(-1)
        weights = torch.where(mask, weights, torch.zeros_like(weights))
        return {
            "weights": weights,
            "coin_mult": coin_mult,
            "port_mult": port_mult,
            "coin_logit": coin_logit,
            "port_logit": port_logit,
            "gross": torch.abs(weights).sum(dim=1),
            "gross_cap": cap,
        }


class K2Model(nn.Module):
    """K2 model: frozen body + pretraining heads + decision layer.

    ``forward`` returns a dict with
      - ``z`` / ``z_day``: body representation (decision day / every day)
      - ``pretrain`` ``(B, D, N, 6, 4, 2)``: distribution parameters per horizon
        (``PRETRAIN_HORIZONS`` x ``PRETRAIN_TARGETS`` x (mean, log_scale))
      - ``rank`` ``(B, D, N)``: cross-sectional score for the relative coin-order target
      - ``decision`` (only when ``k1_weights`` is passed): :class:`K2DecisionLayer` output
    """

    def __init__(
        self,
        config: K2Config,
        *,
        decision_hidden: int = DECISION_HIDDEN,
        decision_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.config = config
        self.body = K2Body(config)
        d = config.d_model
        self.n_pretrain_out = len(PRETRAIN_HORIZONS) * len(PRETRAIN_TARGETS) * PRETRAIN_DIST_PARAMS
        self.pretrain_head = nn.Linear(d, self.n_pretrain_out)
        self.rank_head = nn.Linear(d, 1)
        self.decision = K2DecisionLayer(d, hidden=decision_hidden, dropout=decision_dropout)

    # -- parameter groups ---------------------------------------------------------------- #
    def output_heads(self) -> list[nn.Module]:
        return [self.pretrain_head, self.rank_head]

    def freeze_body(self, freeze: bool = True) -> None:
        """Freeze (or unfreeze) the whole body; the decision layer stays trainable."""
        for p in self.body.parameters():
            p.requires_grad_(not freeze)

    def assert_expected_params(self) -> None:
        """Fail if the body block count differs from the locked DESIGN.md table."""
        rep = parameter_report(self)
        exp = EXPECTED_BODY_PARAMS[self.config.size]
        if rep["body"] != exp:
            raise AssertionError(f"K2-{self.config.size} body params {rep['body']} != locked {exp}")

    # -- forward ------------------------------------------------------------------------- #
    def forward(
        self,
        chunk_x: torch.Tensor,
        chunk_obs: torch.Tensor,
        day_x: torch.Tensor,
        day_obs: torch.Tensor,
        event_x: torch.Tensor,
        event_obs: torch.Tensor,
        *,
        k1_weights: torch.Tensor | None = None,
        gross_cap: float | torch.Tensor | None = None,
        return_states: bool = False,
    ) -> dict[str, Any]:
        body_out = self.body(
            chunk_x, chunk_obs, day_x, day_obs, event_x, event_obs, return_states=return_states
        )
        z_day = body_out["z_day"]  # (B,D,N,d)
        B, D, N, _d = z_day.shape
        out: dict[str, Any] = dict(body_out)
        out["pretrain"] = self.pretrain_head(z_day).view(
            B, D, N, len(PRETRAIN_HORIZONS), len(PRETRAIN_TARGETS), PRETRAIN_DIST_PARAMS
        )
        out["rank"] = self.rank_head(z_day).squeeze(-1)  # (B,D,N)
        if k1_weights is not None:
            active_last = day_obs.to(torch.bool)[:, :, -1]  # (B,N) coins active on the decision day
            out["decision"] = self.decision(
                body_out["z"], k1_weights, coin_mask=active_last, gross_cap=gross_cap
            )
        return out


# --------------------------------------------------------------------------- #
# Construction / parameter reporting helpers
# --------------------------------------------------------------------------- #
def build_k2_model(
    size: str = "100m",
    *,
    decision_hidden: int = DECISION_HIDDEN,
    dropout: float | None = None,
    decision_dropout: float = 0.0,
) -> K2Model:
    """Build one K2 model (``size`` in {"6m", "25m", "100m"}) from the single model code."""
    key = str(size).strip().lower()
    if key not in SIZE_CONFIGS:
        raise KeyError(f"Unknown K2 size {size!r}; expected one of {SIZE_NAMES}")
    cfg = SIZE_CONFIGS[key]
    if dropout is not None:
        cfg = replace(cfg, dropout=float(dropout))
    return K2Model(cfg, decision_hidden=decision_hidden, decision_dropout=decision_dropout)


def parameter_report(model: K2Model) -> dict[str, Any]:
    """Parameter accounting: body (by axis) vs input encoders vs output heads vs decision layer."""
    body = model.body
    by_axis = {
        "time": sum(count_parameters(b) for b in body.time_layers),
        "day": sum(count_parameters(b) for b in body.day_layers),
        "cross": sum(count_parameters(b) for b in body.cross_layers),
        "event": sum(count_parameters(b) for b in body.event_layers),
    }
    blocks = int(sum(by_axis.values()))
    inputs = int(
        sum(count_parameters(m) for m in body.input_encoders())
        + sum(tok.numel() for tok in body.absent_tokens())
    )
    outputs = int(sum(count_parameters(m) for m in model.output_heads()))
    decision = int(count_parameters(model.decision))
    return {
        "size": model.config.size,
        "body": blocks,
        "body_by_axis": by_axis,
        "input": inputs,
        "output": outputs,
        "decision": decision,
        "total": int(count_parameters(model)),
    }


__all__ = [
    "CHUNKS_PER_DAY",
    "CHUNK_FEATURE_NAMES",
    "DAY_FEATURE_NAMES",
    "DAY_LEN",
    "DECISION_HIDDEN",
    "DECISION_PARAM_BUDGET",
    "EVENT_FEATURE_NAMES",
    "EVENT_LEN",
    "EXPECTED_BLOCK_PARAMS",
    "EXPECTED_BODY_BY_AXIS_100M",
    "EXPECTED_BODY_PARAMS",
    "EXPECTED_DECISION_PARAMS",
    "EXPECTED_INPUT_PARAMS",
    "EXPECTED_OUTPUT_PARAMS",
    "EXPECTED_TOTAL_PARAMS",
    "K2Block",
    "K2Body",
    "K2Config",
    "K2DecisionLayer",
    "K2Model",
    "MINUTES_PER_CHUNK",
    "PRETRAIN_DIST_PARAMS",
    "PRETRAIN_HORIZONS",
    "PRETRAIN_TARGETS",
    "SIZE_CONFIGS",
    "SIZE_NAMES",
    "TIME_DAYS",
    "build_k2_model",
    "count_parameters",
    "parameter_report",
]
