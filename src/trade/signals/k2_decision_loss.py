"""Phase 18 issue #13: cost-aware decision-layer loss (train on after-cost growth).

DESIGN.md section 5.2: with the 100M body frozen, the decision layer is trained on

    loss = -(mean daily log growth after costs)
           + downside penalty + turnover penalty

where commission, spread, slippage and funding are *inside* the simulated PnL, not
accounted afterwards.  The simulated episode below replays, day by day and bar by bar,
exactly the execution chain of :class:`~trade.engine.backtest.BacktestEngine` for the
frozen K1 v2 preset (``k1v2_adaptive_carry_2x``), including its fixed risk layer:

    K1 target weights (signal -> abstention -> vol-norm -> net-beta cap)
      -> decision multipliers (coin 0-2x, portfolio 0-1x, gross cap = K1 v2 gross)
      -> engine no-trade buffer (``compute_no_trade_buffer``, cost_mult=1 buffer costs,
         scaled by the signal's ``band_mult``)
      -> 50% execution slice for non-forced deltas (``apply_exec_slice``)
      -> lot/min-notional rounding under the gross cap (``round_portfolio_gmax``)
      -> per bar, in engine order: intrabar adverse-mark liquidation check,
         catastrophe stop / take-profit exits at the stop level (stressed slippage,
         cooldown), Chandelier/breakeven trailing-stop updates, mark-to-market on the
         engine's ``last_fill_px`` marks + funding settlement, close-mark liquidation
         check, UTC daily-loss breaker (stressed full close, flat for the rest of the
         day), forced structural exits, then the daily rebalance itself.  Stop state
         is (re)initialised on sign changes exactly as the engine does, and the
         cooldown masks next-day targets.

Costs use the engine's own model (:func:`trade.risk.costs.compute_exit_cost_components`,
one-way taker: fee + half-spread + base/vol slippage, scaled by ``cost_mult``; stressed
2x slippage on stop/breaker exits), with the engine's last-valid ticker fallbacks.

Parity: with identity (untrained) decision weights the simulator's PnL agrees with the
*real, stop-enabled* K1 v2 engine to well under 1% on the measured window (see
``tests/test_phase18_k2_decision_loss.py``).  Equity in the episode is a detached forward
scalar (compounding is exact in value); gradients flow through the continuous weights via
a straight-through estimator on the lot rounding, which is non-differentiable by
construction.  Stop-hit / breaker / liquidation events are discrete engine state: their
masks are detached (a stopped coin keeps gradient through its stop-fill price PnL up to
the exit bar, none afterwards), exactly as the fixed risk layer sits outside the learned
decision layer (DESIGN section 5).  Previous-day holdings enter each day as detached
constants, as in the engine's state.

No training loop / GPU run lives here (that is issue #11, owner-gated); this module is the
loss + episode builder + parity harness pieces.  Research only: no orders, no keys, and
the episode builder refuses any day timestamp >= 2025-01-01 (sealed).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import torch

from trade.config import CostConfig, RiskConfig, get_strategy_preset
from trade.data.splits import V3_SEALED_CUTOFF_MS
from trade.portfolio.covariance import estimate_shrunk_covariance_ann
from trade.portfolio.rounding import SymbolSpec, round_portfolio_gmax
from trade.portfolio.sizing import apply_exec_slice, compute_no_trade_buffer, vol_norm_weights
from trade.risk.costs import K_VOL_SLIP_DEFAULT, VIP0_TAKER_FEE
from trade.risk.margin import symbol_mmr
from trade.risk.stops import StopConfig, compute_atr_same_epoch, compute_cppi_mult, enforce_net_beta_cap

SEALED_CUTOFF_MS: int = V3_SEALED_CUTOFF_MS  # 2025-01-01 00:00:00Z -- never read at/after

HOURS_PER_DAY: int = 24
_MS_PER_HOUR: int = 3_600_000
_MS_PER_UTC_DAY: int = 86_400_000


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class DecisionLossConfig:
    """Knobs of the cost-after-growth decision loss.

    ``downside_lambda`` weights a daily semi-deviation penalty
    ``sqrt(mean(min(R_d, 0)^2))`` (same units as a return) and ``turnover_lambda``
    an extra linear penalty per unit of daily executed turnover (fraction of equity),
    on top of the real trading costs already inside PnL.  Both defaults are starting
    points to be selected on the inner-validation window (issue #11), not preregistered
    constants; the structure (log growth minus downside minus turnover) is the locked part.

    The fixed risk layer (catastrophe stops, daily-loss breaker, cross-margin
    liquidation) is replayed from the episode batch: ``stop_config=None`` means "use the
    batch's preset stop config" (pass a batch with ``stop_config=None`` to replay the
    stop-free path), and ``daily_loss_breaker_frac=None`` disables the breaker.
    """

    cost_mult: float = 1.0
    downside_lambda: float = 0.5
    turnover_lambda: float = 2e-4
    kappa_b: float = 12.0          # K1 v2 preset no-trade-buffer multiplier
    exec_slice_frac: float = 0.5   # K1 v2 preset execution slice
    g_max: float = 2.0             # K1 v2 2x preset gross ceiling
    taker_fee: float = VIP0_TAKER_FEE
    k_vol_slip: float = K_VOL_SLIP_DEFAULT
    stop_config: StopConfig | None = None
    daily_loss_breaker_frac: float | None = None
    liq_clearance_fee: float = 0.005
    mmr_btc_eth: float = 0.005
    mmr_alt: float = 0.010

    def __post_init__(self) -> None:
        if not (self.cost_mult > 0.0):
            raise ValueError(f"cost_mult must be > 0, got {self.cost_mult}")
        if self.downside_lambda < 0.0 or self.turnover_lambda < 0.0:
            raise ValueError("downside_lambda / turnover_lambda must be >= 0")
        if not (0.0 < self.exec_slice_frac <= 1.0):
            raise ValueError(f"exec_slice_frac must be in (0, 1], got {self.exec_slice_frac}")
        if not (0.0 < self.g_max <= 10.0):
            raise ValueError(f"g_max must be in (0, 10], got {self.g_max}")
        if self.kappa_b < 0.0 or self.taker_fee < 0.0 or self.k_vol_slip < 0.0:
            raise ValueError("kappa_b / taker_fee / k_vol_slip must be >= 0")
        if self.daily_loss_breaker_frac is not None and not (0.0 < self.daily_loss_breaker_frac < 1.0):
            raise ValueError("daily_loss_breaker_frac must be in (0, 1) or None")
        if not (0.0 <= self.liq_clearance_fee < 1.0):
            raise ValueError("liq_clearance_fee must be in [0, 1)")
        if not (0.0 <= self.mmr_btc_eth < 1.0 and 0.0 <= self.mmr_alt < 1.0):
            raise ValueError("mmr_btc_eth / mmr_alt must be in [0, 1)")

    @classmethod
    def from_preset(cls, preset_name: str = "k1v2_adaptive_carry_2x", **overrides: Any) -> "DecisionLossConfig":
        """Loss config inheriting the execution/risk knobs of a strategy preset."""
        strat = get_strategy_preset(preset_name)
        risk = RiskConfig()
        cfg = cls(
            kappa_b=float(strat.kappa_b),
            exec_slice_frac=float(strat.exec_slice_frac),
            g_max=float(strat.g_max),
            stop_config=strat.stop_config,
            daily_loss_breaker_frac=float(risk.daily_loss_breaker_frac),
            liq_clearance_fee=float(risk.liq_clearance_fee),
            mmr_btc_eth=float(risk.mmr_btc_eth),
            mmr_alt=float(risk.mmr_alt),
        )
        return replace(cfg, **overrides) if overrides else cfg


def cost_components_numpy(
    half_spread_bps: np.ndarray,
    base_slip_bps: np.ndarray,
    sigma_720: np.ndarray,
    *,
    cost_mult: float = 1.0,
    taker_fee: float = VIP0_TAKER_FEE,
    k_vol_slip: float = K_VOL_SLIP_DEFAULT,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorised replica of ``compute_exit_cost_components`` (unstressed, size_coef=0).

    Returns ``(total, fee, half_spread, slippage)`` one-way cost fractions with the same
    NaN/inf fallbacks as the scalar engine function (hs->1.5bp, bs->2.0bp, sigma->0).
    """
    hs = np.asarray(half_spread_bps, dtype=np.float64)
    bs = np.asarray(base_slip_bps, dtype=np.float64)
    sig = np.asarray(sigma_720, dtype=np.float64)
    hs = np.where(np.isfinite(hs), np.maximum(hs, 0.0), 1.5)
    bs = np.where(np.isfinite(bs), np.maximum(bs, 0.0), 2.0)
    sig = np.where(np.isfinite(sig) & (sig > 0.0), sig, 0.0)
    fee = np.full(np.broadcast_shapes(hs.shape, bs.shape, sig.shape), float(taker_fee) * float(cost_mult))
    spr = (hs * 1e-4) * float(cost_mult)
    slp = (bs * 1e-4 + float(k_vol_slip) * sig) * float(cost_mult)
    return fee + spr + slp, fee, spr, slp


# --------------------------------------------------------------------------- #
# Episode batch built from the panel
# --------------------------------------------------------------------------- #
@dataclass
class DecisionEpisodeBatch:
    """One training episode: daily K1 v2 targets + the hourly paths the loss replays.

    All arrays are numpy float64 (the simulator casts to torch).  ``px_path[:, h]`` is the
    effective fill price ``h`` hours after the decision bar (h=0 is the decision bar;
    engine fallback chain p_fill -> ohlc4 -> forward-fill).  Costs are stored at
    ``cost_mult=1`` base components; the loss config scales them.

    The optional stop-path arrays (present when the preset carries a ``StopConfig``) are
    indexed the same way: ``*_path[d, h]`` is panel bar ``day_idx[d] + h`` (h=0 is the
    decision bar), and ``band_mult_day`` / ``sl_mult_day`` are the per-day signal outputs
    the engine clips and applies to that day's buffer / stop distance.
    """

    symbols: list[str]
    specs: list[SymbolSpec]
    day_idx: np.ndarray            # (D,) panel bars of the daily 00:00Z decisions
    ts_ms_day: np.ndarray          # (D,) decision timestamps, all < sealed cutoff
    k1_weights: np.ndarray         # (D, N) frozen K1 v2 target weights (0 off-universe)
    eligible_mask: np.ndarray      # (D, N) bool: coins in the day's signal output
    gross_cap_day: np.ndarray      # (D,) sum|k1_weights| -- the K1 v2 gross ceiling
    sigma_tgt_eff_day: np.ndarray  # (D,) engine sigma_target after risk/CPPI multipliers
    ref_px_day: np.ndarray         # (D, N) effective price at the decision bar
    px_path: np.ndarray            # (D, 25, N) engine ``last_fill_px`` marks: hour h is the
                                   # price the engine would mark at decision+ h (h=0 decision
                                   # bar).  The engine marks a fill at the *end* of each bar,
                                   # so the last hour of a holding day is the previous bar's
                                   # fill, not that bar's -- replicate, do not "fix".
    funding_rate: np.ndarray       # (D, 24, N) event rate, 0 when not settling/invalid
    funding_ref_px: np.ndarray     # (D, 24, N) mark close (fallback px that hour)
    funding_settles: np.ndarray    # (D, 24, N) bool
    can_hold_hourly: np.ndarray    # (D, 24, N) bool
    fee_day: np.ndarray            # (D, N) base cost components at the decision bar
    spr_day: np.ndarray
    slp_day: np.ndarray
    fee_h: np.ndarray              # (D, 24, N) base cost components per holding hour
    spr_h: np.ndarray
    slp_h: np.ndarray
    equity0: float = 10_000.0
    n_hours_day: np.ndarray = field(default_factory=lambda: np.full(0, HOURS_PER_DAY, dtype=np.int64))
    px_now_path: np.ndarray | None = None  # (D, 25, N) engine px_now (fill price at that bar)
    # --- fixed-risk-layer replay (preset StopConfig present) ---
    stop_config: StopConfig | None = None
    open_path: np.ndarray | None = None        # (D, 25, N) bar open at day+h
    high_path: np.ndarray | None = None        # (D, 25, N)
    low_path: np.ndarray | None = None         # (D, 25, N)
    contig_path: np.ndarray | None = None      # (D, 25, N) bool: next_bar_contiguous_same_epoch[bar-1]
    atr_path: np.ndarray | None = None         # (D, 25, N) same-epoch ATR24 at day+h
    hs_fb_path: np.ndarray | None = None       # (D, 25, N) half-spread bps, last-valid forward-filled
    bs_fb_path: np.ndarray | None = None       # (D, 25, N) base-slip bps, forward-filled
    s720_fb_path: np.ndarray | None = None     # (D, 25, N) sigma_720, forward-filled
    fund_rate_bar: np.ndarray | None = None    # (D, 25, N) raw funding_event_rate at day+h
    fund_mc_bar: np.ndarray | None = None      # (D, 25, N) raw mark_close at day+h
    fund_settle_bar: np.ndarray | None = None  # (D, 25, N) bool funding_settles at day+h
    can_hold_decision: np.ndarray | None = None  # (D, N) bool can_hold at the decision bar
    band_mult_day: np.ndarray | None = None    # (D,) engine-clipped band multiplier per day
    sl_mult_day: np.ndarray | None = None      # (D,) engine-clipped stop ATR multiple per day
    signal_day: np.ndarray | None = None       # (D, N) raw signal per coin (0 off-universe)
    sigma_ann_day: np.ndarray | None = None    # (D, N) per-coin ann. vol used by vol-norm
    cov_day: list[np.ndarray] | None = None    # per-day shrunk cov on eligible subset (E,E)

    def __post_init__(self) -> None:
        d = len(self.day_idx)
        n = len(self.symbols)
        self.day_idx = np.asarray(self.day_idx, dtype=np.int64)
        self.ts_ms_day = np.asarray(self.ts_ms_day, dtype=np.int64)
        if d == 0:
            raise ValueError("DecisionEpisodeBatch needs at least one decision day")
        if self.k1_weights.shape != (d, n):
            raise ValueError(f"k1_weights must be {(d, n)}, got {self.k1_weights.shape}")
        if self.n_hours_day.size != d:
            self.n_hours_day = np.full(d, HOURS_PER_DAY, dtype=np.int64)
        if self.stop_config is not None:
            for name in ("open_path", "high_path", "low_path", "atr_path",
                         "hs_fb_path", "bs_fb_path", "s720_fb_path",
                         "fund_rate_bar", "fund_mc_bar"):
                arr = getattr(self, name)
                if arr is None or np.asarray(arr).shape != (d, HOURS_PER_DAY + 1, n):
                    raise ValueError(f"{name} must be {(d, HOURS_PER_DAY + 1, n)} when stop_config is set")
            for name in ("contig_path", "fund_settle_bar"):
                arr = getattr(self, name)
                if arr is None or np.asarray(arr).shape != (d, HOURS_PER_DAY + 1, n):
                    raise ValueError(f"{name} must be {(d, HOURS_PER_DAY + 1, n)} when stop_config is set")
        assert_batch_before_seal(self)

    @property
    def n_days(self) -> int:
        return int(len(self.day_idx))

    @property
    def n_coins(self) -> int:
        return int(len(self.symbols))

    def with_zero_edge(self) -> "DecisionEpisodeBatch":
        """Copy with all price/funding movement removed (a signal with no edge).

        Prices are frozen at each day's decision-bar price and funding is zeroed, so any
        PnL in the loss comes only from trading costs: a random (edgeless) decision can
        only lose to the identity by trading more.  Used by the random-signal test.
        """
        b = replace(self)
        b.px_path = np.repeat(self.ref_px_day[:, None, :], HOURS_PER_DAY + 1, axis=1).copy()
        if self.px_now_path is not None:
            b.px_now_path = np.repeat(self.ref_px_day[:, None, :], HOURS_PER_DAY + 1, axis=1).copy()
        b.funding_rate = np.zeros_like(self.funding_rate)
        b.funding_settles = np.zeros_like(self.funding_settles)
        if self.open_path is not None:
            frozen = np.repeat(self.ref_px_day[:, None, :], HOURS_PER_DAY + 1, axis=1)
            b.open_path = frozen.copy()
            b.high_path = frozen.copy()
            b.low_path = frozen.copy()
        if self.fund_rate_bar is not None:
            b.fund_rate_bar = np.zeros_like(self.fund_rate_bar)
            b.fund_settle_bar = np.zeros_like(self.fund_settle_bar)
        return b

    def with_shuffled_day_returns(self, seed: int = 13) -> "DecisionEpisodeBatch":
        """Copy whose per-day price increments / funding are permuted across days.

        Day ``d`` keeps its own starting prices but receives another day's hourly log
        increments, so the alignment between any input signal and its payoff is destroyed
        (the payoff is still realistic in distribution).  Used by the shuffled-signal
        training test.
        """
        b = replace(self)
        d = self.n_days
        if d < 3:
            raise ValueError("shuffling needs at least 3 days")
        rng = np.random.default_rng(seed)
        perm = rng.permutation(d)
        while np.any(perm == np.arange(d)):  # derangement: no day keeps its own payoff
            perm = rng.permutation(d)
        px = self.px_path
        with np.errstate(divide="ignore", invalid="ignore"):
            log_inc = np.where((px[:, :-1] > 0) & (px[:, 1:] > 0), np.log(px[:, 1:] / px[:, :-1]), 0.0)
        new_px = np.empty_like(px)
        new_px[:, 0] = px[:, 0]
        new_px[:, 1:] = px[:, 0][:, None, :] * np.exp(np.cumsum(log_inc[perm], axis=1))
        b.px_path = new_px
        ratio = np.where(px > 0, new_px / np.where(px > 0, px, 1.0), 1.0)
        if self.px_now_path is not None:
            # Exit costs use px_now; shuffle its increments the same way so a forced
            # exit sees the donor day's price level relative to the same start.
            pxn = self.px_now_path
            with np.errstate(divide="ignore", invalid="ignore"):
                log_inc_n = np.where((pxn[:, :-1] > 0) & (pxn[:, 1:] > 0),
                                     np.log(pxn[:, 1:] / pxn[:, :-1]), 0.0)
            new_pxn = np.empty_like(pxn)
            new_pxn[:, 0] = pxn[:, 0]
            new_pxn[:, 1:] = pxn[:, 0][:, None, :] * np.exp(np.cumsum(log_inc_n[perm], axis=1))
            b.px_now_path = new_pxn
            ratio_now = np.where(pxn > 0, new_pxn / np.where(pxn > 0, pxn, 1.0), 1.0)
        else:
            ratio_now = ratio
        if self.open_path is not None:
            # Keep the stop replay consistent with the shuffled closes: scale each
            # bar's OHLC by the same donor-day price ratio.
            b.open_path = self.open_path * ratio_now
            b.high_path = self.high_path * ratio_now
            b.low_path = self.low_path * ratio_now
        b.funding_rate = self.funding_rate[perm].copy()
        b.funding_ref_px = self.funding_ref_px[perm].copy()
        b.funding_settles = self.funding_settles[perm].copy()
        if self.fund_rate_bar is not None:
            b.fund_rate_bar = self.fund_rate_bar[perm].copy()
            b.fund_mc_bar = self.fund_mc_bar[perm].copy() * ratio
            b.fund_settle_bar = self.fund_settle_bar[perm].copy()
        return b


def assert_batch_before_seal(batch: DecisionEpisodeBatch) -> None:
    """Fail closed if any decision timestamp is >= 2025-01-01 (sealed Final slice)."""
    if batch.ts_ms_day.size and int(batch.ts_ms_day.max()) >= SEALED_CUTOFF_MS:
        raise RuntimeError(
            f"Sealed data reached in decision episode: max ts {int(batch.ts_ms_day.max())} "
            f">= {SEALED_CUTOFF_MS} (2025-01-01T00:00:00Z)."
        )


def _engine_mtm_path(panel: Any, eff_px: np.ndarray) -> np.ndarray:
    """Engine ``last_fill_px`` marks for every bar, as the engine would hold them.

    The engine seeds ``last_fill_px = 0`` and updates it at the *end* of each bar for
    held coins only, from that bar's ``p_fill`` (no ohlc4 fallback).  A coin's mark at
    bar ``t`` (used for the MTM arriving at ``t``) is therefore the last ``p_fill`` at
    bars ``< t`` while it was held; while unheld the mark freezes.  The builder cannot
    know held-ness in advance (it depends on the decision weights), so this path
    assumes a coin is held from its first decision-bar appearance onward -- exactly
    the K1 v2 identity path the parity test checks, and a superset for trained
    weights (a coin the layer zeroes keeps marking, but with qty 0 it contributes
    nothing).  ``mtm_path[t]`` is the mark entering bar ``t``; ``mtm_path[0]`` is the
    effective price.
    """
    p_fill = np.asarray(panel.p_fill, dtype=np.float64)
    valid = np.isfinite(p_fill) & (p_fill > 0.0)
    # last valid fill strictly before each bar (forward-filled, NaN before first valid)
    rows = np.arange(p_fill.shape[0])[:, None]
    last_idx = np.maximum.accumulate(np.where(valid, rows, -1), axis=0)
    # mark entering bar t uses fills at bars < t: shift by one
    prev_idx = np.vstack([np.full((1, p_fill.shape[1]), -1, dtype=np.int64), last_idx[:-1]])
    gathered = np.take_along_axis(p_fill, np.maximum(prev_idx, 0), axis=0)
    mtm = np.where(prev_idx >= 0, gathered, eff_px)
    mtm[0] = eff_px[0]
    return mtm


def _effective_price(panel: Any) -> np.ndarray:
    """Engine fill-price fallback chain, forward-filled: p_fill -> ohlc4 -> last valid."""
    p_fill = np.asarray(panel.p_fill, dtype=np.float64)
    ohlc4 = np.asarray(panel.ohlc4, dtype=np.float64)
    eff = np.where(np.isfinite(p_fill) & (p_fill > 0.0), p_fill, np.nan)
    eff = np.where(np.isfinite(eff), eff, np.where(np.isfinite(ohlc4) & (ohlc4 > 0.0), ohlc4, np.nan))
    # forward fill per coin (engine last_fill_px behaviour for held coins)
    rows = np.arange(eff.shape[0])[:, None]
    idx = np.maximum.accumulate(np.where(np.isfinite(eff), rows, 0), axis=0)
    filled = np.take_along_axis(eff, idx, axis=0)
    out = np.where(np.isfinite(eff), eff, filled)
    # Coins never seen yet stay NaN after forward-fill; the engine holds them at qty 0,
    # so a finite placeholder (weight 0) contributes exactly nothing downstream.
    return np.where(np.isfinite(out), out, 1.0)


def _ffill_last_valid(arr: np.ndarray) -> np.ndarray:
    """Forward-fill finite values down rows; leading NaNs become 0 (engine seeds last_* = 0)."""
    a = np.asarray(arr, dtype=np.float64)
    rows = np.arange(a.shape[0])[:, None]
    idx = np.maximum.accumulate(np.where(np.isfinite(a), rows, 0), axis=0)
    filled = np.take_along_axis(a, idx, axis=0)
    # Before the first valid value take_along_axis reads row 0 (possibly NaN) -> engine seed 0.
    return np.where(np.isfinite(filled), filled, 0.0)


def build_decision_episode(
    panel: Any,
    *,
    start_idx: int,
    end_idx: int,
    preset_name: str = "k1v2_adaptive_carry_2x",
    universe: str = "top30_pit",
    equity0: float = 10_000.0,
    cost: CostConfig | None = None,
) -> DecisionEpisodeBatch:
    """Build one episode exactly along the engine's daily sizing chain.

    Replicates, per daily 00:00Z bar ``t`` in ``[start_idx, end_idx]``: universe mask,
    the preset's signal model, the stop layer's abstention zeroing, shrunk-covariance
    vol-norm sizing at the preset's ``sigma_target`` (with the engine's risk-mult clip
    and CPPI multiplier; the K1 v2 preset's CPPI floor is 1.0 so its multiplier is
    identically 1), and the net-beta cap.  The result is the frozen K1 v2 target the
    decision layer adjusts.  Cooldown zeroing depends on stop events (episode dynamics)
    and is applied inside the simulator, mirroring the engine's fixed risk layer.
    """
    from trade.engine.backtest import build_signal_model  # deferred: avoids import cycle

    cost = cost or CostConfig()
    strat = get_strategy_preset(preset_name)
    sig_model = build_signal_model(strat)
    stop_cfg: StopConfig | None = strat.stop_config

    if universe == "top30_pit":
        univ_mask_all = panel.in_top30
        can_hold_all = panel.can_hold_next_top30
    elif universe == "alt5_pit_nosurv":
        univ_mask_all = panel.in_alt5
        can_hold_all = panel.can_hold_next_alt5
    else:
        raise ValueError(f"Unsupported universe {universe!r}")

    n_sym = len(panel.symbols)
    days = [t for t in range(int(start_idx), int(end_idx) + 1) if bool(panel.is_day_00[t])]
    if not days:
        raise ValueError(f"No daily decision bars in [{start_idx}, {end_idx}]")
    ts_day = np.array([int(panel.ts_ms[t]) for t in days], dtype=np.int64)
    if int(ts_day.max()) >= SEALED_CUTOFF_MS:
        raise RuntimeError("Decision episode would read sealed data (>= 2025-01-01).")

    eff_px = _effective_price(panel)
    mtm_px = _engine_mtm_path(panel, eff_px)
    cov_cache: dict[tuple[int, tuple[int, ...]], np.ndarray] = {}
    d_n = len(days)
    k1_w = np.zeros((d_n, n_sym), dtype=np.float64)
    elig = np.zeros((d_n, n_sym), dtype=bool)
    sigma_eff = np.ones(d_n, dtype=np.float64)
    band_day = np.ones(d_n, dtype=np.float64)
    sl_day = np.full(d_n, float(stop_cfg.sl_atr_mult) if stop_cfg is not None else 10.0)
    signal_d = np.zeros((d_n, n_sym), dtype=np.float64)
    sigma_ann_d = np.zeros((d_n, n_sym), dtype=np.float64)
    cov_list: list[np.ndarray] = []
    for di, t in enumerate(days):
        u_mask = univ_mask_all[t] & panel.present[t] & np.isfinite(panel.p_fill[t]) & (panel.p_fill[t] > 0.0)
        u_idxs = np.flatnonzero(u_mask)
        sig_out = sig_model.signal_at(panel, t, u_idxs, can_hold_all)
        e_idxs = np.asarray(sig_out.idxs, dtype=np.int64)
        if e_idxs.size == 0:
            cov_list.append(np.zeros((0, 0), dtype=np.float64))
            continue
        key = (t, tuple(int(x) for x in e_idxs))
        cov_ann = cov_cache.get(key)
        if cov_ann is None:
            w0 = max(0, t - 719)
            cov_ann = estimate_shrunk_covariance_ann(
                panel.r_1h[w0 : t + 1, e_idxs],
                lambda_cov=float(strat.lambda_cov),
                sigma_ann_floor=float(strat.sigma_ann_floor),
            )
            cov_cache[key] = cov_ann
        rm_raw = float(getattr(sig_out, "risk_mult", 1.0))
        rm_bound = (0.25, 1.45) if stop_cfg is not None else (0.50, 1.50)
        rm_eff = float(np.clip(rm_raw, rm_bound[0], rm_bound[1])) if math.isfinite(rm_raw) else 1.0
        bm_raw = float(getattr(sig_out, "band_mult", 1.0))
        band_day[di] = float(np.clip(bm_raw, 0.50, 2.00)) if math.isfinite(bm_raw) else 1.0
        sl_raw = getattr(sig_out, "sl_atr_mult", None)
        if stop_cfg is not None and sl_raw is not None and math.isfinite(float(sl_raw)):
            sl_day[di] = float(np.clip(float(sl_raw), 6.0, 14.0))
        sig_vec = np.asarray(sig_out.signals, dtype=np.float64).copy()
        if stop_cfg is not None and stop_cfg.abstention_thresh > 0.0:
            # Engine abstention: sub-threshold signals are zeroed before vol-norm sizing.
            sig_vec[np.abs(sig_vec) < stop_cfg.abstention_thresh] = 0.0
        cppi_m = 1.0
        if stop_cfg is not None:
            # The builder has no running equity/peak; the K1 v2 preset (cppi_floor=1.0)
            # makes compute_cppi_mult identically 1.0 for any equity path.  Assert that
            # here so a future preset with a real cushion fails loudly instead of silently.
            probe = compute_cppi_mult(0.5, 1.0, stop_cfg.cppi_dd_limit, stop_cfg.cppi_floor,
                                      dd_start=stop_cfg.cppi_dd_start)
            probe2 = compute_cppi_mult(1.0, 1.0, stop_cfg.cppi_dd_limit, stop_cfg.cppi_floor,
                                       dd_start=stop_cfg.cppi_dd_start)
            if not (probe == 1.0 and probe2 == 1.0):
                raise ValueError(
                    "build_decision_episode assumes a CPPI multiplier of 1.0 "
                    f"(preset {preset_name!r} stop_config would move weights); got {probe}, {probe2}"
                )
        sig_eff = float(strat.sigma_target) * rm_eff * cppi_m
        sigma_eff[di] = sig_eff
        w = vol_norm_weights(
            sig_vec, sig_out.sigma_ann, cov_ann,
            sig_eff, float(strat.g_max),
        )
        if stop_cfg is not None and stop_cfg.net_cap is not None:
            w = enforce_net_beta_cap(w, float(stop_cfg.net_cap) * cppi_m, float(strat.g_max))
        k1_w[di, e_idxs] = np.asarray(w, dtype=np.float64)
        elig[di, e_idxs] = True
        signal_d[di, e_idxs] = np.asarray(sig_out.signals, dtype=np.float64)
        sigma_ann_d[di, e_idxs] = np.asarray(sig_out.sigma_ann, dtype=np.float64)
        cov_list.append(np.asarray(cov_ann, dtype=np.float64))

    # Hourly holding paths and costs (base cost_mult=1 components).
    hs = np.asarray(panel.tier_half_spread_bps, dtype=np.float64)
    bs = np.asarray(panel.tier_base_slip_bps, dtype=np.float64)
    s720 = np.asarray(panel.sigma_720, dtype=np.float64)
    _tot_d, fee_d, spr_d, slp_d = cost_components_numpy(
        hs[days], bs[days], s720[days], cost_mult=1.0,
        taker_fee=float(cost.taker_fee), k_vol_slip=float(cost.k_vol_slip),
    )
    t_max = eff_px.shape[0]
    px_path = np.empty((d_n, HOURS_PER_DAY + 1, n_sym), dtype=np.float64)
    fund_rate = np.zeros((d_n, HOURS_PER_DAY, n_sym), dtype=np.float64)
    fund_ref = np.zeros((d_n, HOURS_PER_DAY, n_sym), dtype=np.float64)
    fund_set = np.zeros((d_n, HOURS_PER_DAY, n_sym), dtype=bool)
    can_h = np.ones((d_n, HOURS_PER_DAY, n_sym), dtype=bool)
    fee_h = np.zeros((d_n, HOURS_PER_DAY, n_sym), dtype=np.float64)
    px_now_path = np.zeros((d_n, HOURS_PER_DAY + 1, n_sym), dtype=np.float64)
    spr_h = np.zeros((d_n, HOURS_PER_DAY, n_sym), dtype=np.float64)
    slp_h = np.zeros((d_n, HOURS_PER_DAY, n_sym), dtype=np.float64)
    n_hours = np.empty(d_n, dtype=np.int64)
    mark_close = np.asarray(panel.mark_close, dtype=np.float64)
    ts_ms_arr = np.asarray(panel.ts_ms, dtype=np.int64)
    can_hold_dec = np.ones((d_n, n_sym), dtype=bool)
    for di, t in enumerate(days):
        can_hold_dec[di] = np.asarray(can_hold_all[t], dtype=bool)
    # Fixed-risk-layer paths (only when the preset carries a stop config).
    if stop_cfg is not None:
        atr24 = compute_atr_same_epoch(panel, stop_cfg.atr_window, stop_cfg.atr_min_valid)
        hs_fb = _ffill_last_valid(hs)
        bs_fb = _ffill_last_valid(bs)
        s720_fb = _ffill_last_valid(s720)
        open_all = np.asarray(panel.open_, dtype=np.float64)
        high_all = np.asarray(panel.high, dtype=np.float64)
        low_all = np.asarray(panel.low, dtype=np.float64)
        contig_all = np.asarray(panel.next_bar_contiguous_same_epoch, dtype=bool)
        frate_all = np.asarray(panel.funding_event_rate, dtype=np.float64)
        fset_all = np.asarray(panel.funding_settles, dtype=bool)
        open_path = np.empty((d_n, HOURS_PER_DAY + 1, n_sym), dtype=np.float64)
        high_path = np.empty_like(open_path)
        low_path = np.empty_like(open_path)
        contig_path = np.ones((d_n, HOURS_PER_DAY + 1, n_sym), dtype=bool)
        atr_path = np.empty_like(open_path)
        hs_fb_path = np.empty_like(open_path)
        bs_fb_path = np.empty_like(open_path)
        s720_fb_path = np.empty_like(open_path)
        fund_rate_bar = np.empty_like(open_path)
        fund_mc_bar = np.empty_like(open_path)
        fund_settle_bar = np.zeros((d_n, HOURS_PER_DAY + 1, n_sym), dtype=bool)
    else:
        open_path = high_path = low_path = contig_path = atr_path = None
        hs_fb_path = bs_fb_path = s720_fb_path = None
        fund_rate_bar = fund_mc_bar = fund_settle_bar = None
    for di, t in enumerate(days):
        # The holding path of day t needs prices through t+24 even when the episode
        # window ends at t+23; never read at/after the sealed cutoff.
        last = min(t + HOURS_PER_DAY, t_max - 1)
        while last > t and int(ts_ms_arr[last]) >= SEALED_CUTOFF_MS:
            last -= 1
        nh = int(last - t)
        n_hours[di] = nh
        # Hour 0 is the decision bar itself: the engine accrues that bar's MTM on the
        # *previous* day's positions before rebalancing.  Set px_path[d,0] to the
        # decision bar's px_now so the boundary increment (px_path[d,0] minus the
        # previous day's last mark) is exactly that pre-rebalance MTM.  Day 0 has no
        # prior positions (step-0 skip), so it starts at the effective price.
        px_path[di, 0] = eff_px[t]
        px_now_path[di, 0] = eff_px[t]
        if nh > 0:
            # Engine MTM arriving at bar t+h marks against last_fill_px entering that
            # bar (the fill at t+h-1); day 0 of the holding period has no MTM before
            # the first rebalance fill, matching the engine's step-0 skip.
            px_path[di, 1 : nh + 1] = mtm_px[t + 1 : last + 1]
            px_path[di, nh + 1 :] = mtm_px[last]
            px_now_path[di, 1 : nh + 1] = eff_px[t + 1 : last + 1]
            px_now_path[di, nh + 1 :] = eff_px[last]
            hrs = slice(t + 1, last + 1)
            settles = np.asarray(panel.funding_settles[hrs], dtype=bool)
            rate = np.asarray(panel.funding_event_rate[hrs], dtype=np.float64)
            mc = mark_close[hrs]
            ref = np.where(np.isfinite(mc) & (mc > 0.0), mc, eff_px[hrs])
            ok = settles & np.isfinite(rate) & np.isfinite(ref) & (ref > 0.0)
            fund_rate[di, :nh] = np.where(ok, rate, 0.0)
            fund_ref[di, :nh] = np.where(ok, ref, 0.0)
            fund_set[di, :nh] = ok
            can_h[di, :nh] = np.asarray(can_hold_all[hrs], dtype=bool)
            _t, fh, sph, slh = cost_components_numpy(
                hs[hrs], bs[hrs], s720[hrs], cost_mult=1.0,
                taker_fee=float(cost.taker_fee), k_vol_slip=float(cost.k_vol_slip),
            )
            fee_h[di, :nh], spr_h[di, :nh], slp_h[di, :nh] = fh, sph, slh
            if stop_cfg is not None:
                bars = slice(t, last + 1)
                nb = nh + 1
                open_path[di, :nb] = open_all[bars]
                high_path[di, :nb] = high_all[bars]
                low_path[di, :nb] = low_all[bars]
                atr_path[di, :nb] = atr24[bars]
                hs_fb_path[di, :nb] = hs_fb[bars]
                bs_fb_path[di, :nb] = bs_fb[bars]
                s720_fb_path[di, :nb] = s720_fb[bars]
                fund_rate_bar[di, :nb] = frate_all[bars]
                fund_mc_bar[di, :nb] = mark_close[bars]
                fund_settle_bar[di, :nb] = fset_all[bars]
                # contig for bar u is next_bar_contiguous_same_epoch[u-1]
                if t > 0:
                    contig_path[di, :nb] = contig_all[t - 1 : last]
                else:
                    contig_path[di, 0] = False
                    contig_path[di, 1:nb] = contig_all[0 : last]
                for arr in (open_path, high_path, low_path, atr_path, hs_fb_path,
                            bs_fb_path, s720_fb_path, fund_rate_bar, fund_mc_bar):
                    arr[di, nb:] = arr[di, last - t]
                fund_settle_bar[di, nb:] = False
                contig_path[di, nb:] = False
        if nh < HOURS_PER_DAY:
            px_path[di, nh + 1 :] = mtm_px[last]
            if stop_cfg is not None and nh == 0:
                bars0 = slice(t, last + 1)
                open_path[di, :1] = open_all[bars0]
                high_path[di, :1] = high_all[bars0]
                low_path[di, :1] = low_all[bars0]
                atr_path[di, :1] = atr24[bars0]
                hs_fb_path[di, :1] = hs_fb[bars0]
                bs_fb_path[di, :1] = bs_fb[bars0]
                s720_fb_path[di, :1] = s720_fb[bars0]
                fund_rate_bar[di, :1] = frate_all[bars0]
                fund_mc_bar[di, :1] = mark_close[bars0]
                fund_settle_bar[di, :1] = fset_all[bars0]
                if t > 0:
                    contig_path[di, 0] = contig_all[t - 1]
                else:
                    contig_path[di, 0] = False
                for arr in (open_path, high_path, low_path, atr_path, hs_fb_path,
                            bs_fb_path, s720_fb_path, fund_rate_bar, fund_mc_bar):
                    arr[di, 1:] = arr[di, 0]
                fund_settle_bar[di, 1:] = False
                contig_path[di, 1:] = False

    return DecisionEpisodeBatch(
        symbols=list(panel.symbols),
        specs=list(panel.specs),
        day_idx=np.array(days, dtype=np.int64),
        ts_ms_day=ts_day,
        k1_weights=k1_w,
        eligible_mask=elig,
        gross_cap_day=np.abs(k1_w).sum(axis=1),
        sigma_tgt_eff_day=sigma_eff,
        ref_px_day=eff_px[days].copy(),
        px_path=px_path,
        funding_rate=fund_rate,
        funding_ref_px=fund_ref,
        funding_settles=fund_set,
        can_hold_hourly=can_h,
        fee_day=fee_d, spr_day=spr_d, slp_day=slp_d,
        px_now_path=px_now_path,
        fee_h=fee_h, spr_h=spr_h, slp_h=slp_h,
        equity0=float(equity0),
        n_hours_day=n_hours,
        stop_config=stop_cfg,
        open_path=open_path, high_path=high_path, low_path=low_path,
        contig_path=contig_path, atr_path=atr_path,
        hs_fb_path=hs_fb_path, bs_fb_path=bs_fb_path, s720_fb_path=s720_fb_path,
        fund_rate_bar=fund_rate_bar, fund_mc_bar=fund_mc_bar,
        fund_settle_bar=fund_settle_bar,
        can_hold_decision=can_hold_dec,
        band_mult_day=band_day,
        sl_mult_day=sl_day,
        signal_day=signal_d,
        sigma_ann_day=sigma_ann_d,
        cov_day=cov_list,
    )


# --------------------------------------------------------------------------- #
# Differentiable episode replay + loss
# --------------------------------------------------------------------------- #
@dataclass
class DecisionLossOutput:
    loss: torch.Tensor
    log_growth_mean: torch.Tensor   # mean daily log1p(R_d) after all costs/funding
    downside_penalty: torch.Tensor  # downside_lambda * semi-deviation of daily R_d
    turnover_penalty: torch.Tensor  # turnover_lambda * mean daily executed turnover
    daily_net_r: torch.Tensor       # (D,) after-cost daily returns (fraction of day equity)
    turnover_d: torch.Tensor        # (D,) executed turnover that day (fraction of equity)
    gross_exec_d: torch.Tensor      # (D,) executed gross after rounding (fraction)
    sim_total_return: float         # prod(1+R_d) - 1 at forward values (detached)
    equity_end: float               # detached forward equity at episode end (USDT)
    price_pnl_usdt: float           # detached forward components, equity-weighted
    funding_income_usdt: float
    fees_usdt: float
    spread_usdt: float
    slippage_usdt: float
    stop_exits: int = 0             # catastrophe-stop exits replayed (engine metric parity)
    breaker_trips: int = 0
    liquidations: int = 0


def simulate_decision_episode(
    weights: torch.Tensor,
    batch: DecisionEpisodeBatch,
    config: DecisionLossConfig | None = None,
) -> DecisionLossOutput:
    """Replay one episode at the given daily target weights and form the loss.

    ``weights`` (D, N) are the decision layer's post-multiplier weights (fractions of
    equity).  The replay mirrors the engine bar by bar: intrabar liquidation check,
    stop exits and trailing updates, MTM/funding accrual, close-mark liquidation check,
    daily-loss breaker, forced structural exits, then (at decision bars) the no-trade
    buffer, execution slice and lot rounding.  Forward values use the rounded executed
    quantities; gradients flow through the pre-rounding weights (straight-through) and
    through stop-fill price PnL up to each exit.
    """
    cfg = config or DecisionLossConfig.from_preset()
    if weights.dim() != 2 or tuple(weights.shape) != (batch.n_days, batch.n_coins):
        raise ValueError(
            f"weights must be {(batch.n_days, batch.n_coins)}, got {tuple(weights.shape)}"
        )
    if not bool(torch.isfinite(weights).all()):
        raise ValueError("weights contain non-finite values")
    dtype = weights.dtype
    device = weights.device
    D, N = batch.n_days, batch.n_coins
    frac = float(cfg.exec_slice_frac)
    stop_cfg = cfg.stop_config if cfg.stop_config is not None else batch.stop_config
    has_stop_path = (
        stop_cfg is not None
        and batch.open_path is not None
        and batch.atr_path is not None
        and batch.contig_path is not None
    )
    breaker_frac = cfg.daily_loss_breaker_frac
    mmr_np = np.array([symbol_mmr(s, cfg.mmr_btc_eth, cfg.mmr_alt) for s in batch.symbols],
                      dtype=np.float64)

    def tt(arr: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(np.asarray(arr), dtype=dtype, device=device)

    def tb(arr: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(np.asarray(arr), dtype=torch.bool, device=device)

    ref_px = tt(batch.ref_px_day)                                            # (D,N)
    px_path = tt(batch.px_path)                                              # (D,25,N)
    px_now_path = tt(batch.px_now_path) if batch.px_now_path is not None else px_path
    fund_coeff = tt(np.where(batch.funding_settles,
                             batch.funding_rate * batch.funding_ref_px, 0.0))  # (D,24,N)
    fee_d = tt(batch.fee_day) * cfg.cost_mult
    spr_d = tt(batch.spr_day) * cfg.cost_mult
    slp_d = tt(batch.slp_day) * cfg.cost_mult
    fee_h = tt(batch.fee_h) * cfg.cost_mult
    spr_h = tt(batch.spr_h) * cfg.cost_mult
    slp_h = tt(batch.slp_h) * cfg.cost_mult
    if has_stop_path:
        spr_fb_t = tt(batch.hs_fb_path) * (1e-4 * float(cfg.cost_mult))     # (D,25,N)
        slp_fb_t = tt(batch.bs_fb_path * 1e-4 + float(cfg.k_vol_slip) * batch.s720_fb_path) * float(cfg.cost_mult)
        fee_scalar = float(cfg.taker_fee) * float(cfg.cost_mult)
    px_mtm_np = np.asarray(batch.px_path, dtype=np.float64)
    px_now_np = np.asarray(batch.px_now_path, dtype=np.float64) if batch.px_now_path is not None else px_mtm_np

    # --- fixed risk-layer state (detached, exactly as the engine carries it) ---
    stop_px = np.zeros(N, dtype=np.float64)
    entry_px = np.zeros(N, dtype=np.float64)
    r_dist = np.zeros(N, dtype=np.float64)
    peak_fav = np.zeros(N, dtype=np.float64)
    cooldown_until = np.full(N, -1, dtype=np.int64)  # panel-bar index, engine semantics
    br_day_start: float | None = None
    br_halted = False
    br_day_id: int | None = None
    n_stop_exits = 0
    n_breaker_trips = 0
    n_liquidations = 0
    ruin = False

    def breaker_update(ts_ms: int, eq: float) -> bool:
        """Clone of DailyLossBreaker.update (manual_reset_required=False)."""
        nonlocal br_day_start, br_halted, br_day_id
        if breaker_frac is None:
            return False
        day_id = int(ts_ms) // _MS_PER_UTC_DAY
        eqf = float(eq)
        tripped_rollover = False
        if br_day_start is not None and math.isfinite(eqf):
            if not br_halted and eqf <= br_day_start * (1.0 - float(breaker_frac)):
                br_halted = True
                if br_day_id is not None and day_id != br_day_id:
                    tripped_rollover = True
        elif not math.isfinite(eqf):
            br_halted = True
        if br_day_id is None or day_id != br_day_id:
            br_day_id = day_id
            br_day_start = eqf
            if not tripped_rollover:
                br_halted = False
        return br_halted

    def apply_stop_bar(d: int, h: int, qty_np: np.ndarray, active_t: torch.Tensor,
                       mark_np: np.ndarray, ref_safe_t: torch.Tensor,
                       fund_day: int, fund_idx: int, panel_bar: int):
        """Engine step 1b at bar (day d, hour h): stop/TP exits then trailing updates.

        Returns ``(price_add, fund_adj, fee, spr, slp, turnover, active_t, hit_mask)``
        torch fractions of day equity plus the post-exit active weights.  ``fund_day`` /
        ``fund_idx`` address the funding arrays whose normal-ref drag was already booked
        for this bar (previous day's last index at the boundary, ``h-1`` within the day
        in the hour loop); the returned adjustment swaps in the stop-fill reference.
        """
        nonlocal stop_px, entry_px, r_dist, peak_fav, cooldown_until, n_stop_exits
        zero = torch.zeros((), dtype=dtype, device=device)
        held = qty_np != 0.0
        if not (has_stop_path and bool(held.any())):
            return zero, zero, zero, zero, zero, zero, active_t, np.zeros(N, dtype=bool)
        op = np.asarray(batch.open_path[d, h], dtype=np.float64)
        hi = np.asarray(batch.high_path[d, h], dtype=np.float64)
        lo = np.asarray(batch.low_path[d, h], dtype=np.float64)
        contig = np.asarray(batch.contig_path[d, h], dtype=bool)
        finite_ohlc = np.isfinite(op) & np.isfinite(hi) & np.isfinite(lo)
        side = np.sign(qty_np)
        sp = stop_px.copy()
        hit_sl = held & contig & finite_ohlc & (sp > 0.0) & np.where(side > 0.0, lo <= sp, hi >= sp)
        tp_hit = np.zeros(N, dtype=bool)
        if stop_cfg.tp_r_mult is not None:
            tp_px = entry_px + side * float(stop_cfg.tp_r_mult) * r_dist
            tp_hit = (held & contig & finite_ohlc & (~hit_sl) & (r_dist > 0.0)
                      & np.where(side > 0.0, hi >= tp_px, lo <= tp_px))
        hit = hit_sl | tp_hit
        price_add = fund_adj = fee_c = spr_c = slp_c = turn_c = zero
        if bool(hit.any()):
            if stop_cfg.tp_r_mult is not None:
                tp_fill = entry_px + side * float(stop_cfg.tp_r_mult) * r_dist
            else:
                tp_fill = np.zeros(N, dtype=np.float64)
            fill = np.where(hit_sl,
                            np.where(side > 0.0, np.minimum(op, sp), np.maximum(op, sp)),
                            tp_fill)
            fill_t = tt(fill)
            hit_t = tb(hit)
            price_add = torch.where(hit_t, active_t * (fill_t - tt(mark_np)) / ref_safe_t,
                                    torch.zeros_like(active_t)).sum()
            not_frac = torch.abs(active_t) * (fill_t / ref_safe_t)
            fee_c = torch.where(hit_t, not_frac * fee_scalar, torch.zeros_like(not_frac)).sum()
            spr_c = torch.where(hit_t, not_frac * spr_fb_t[d, h], torch.zeros_like(not_frac)).sum()
            slp_sel = torch.where(tb(hit_sl), slp_fb_t[d, h] * 2.0, slp_fb_t[d, h])
            slp_c = torch.where(hit_t, not_frac * slp_sel, torch.zeros_like(not_frac)).sum()
            turn_c = torch.where(hit_t, not_frac, torch.zeros_like(not_frac)).sum()
            # Funding reference swap for stopped coins (engine uses mark_close else fill).
            if 0 <= fund_day < D and 0 <= fund_idx < batch.funding_rate.shape[1]:
                rate_prev = np.asarray(batch.funding_rate[fund_day, fund_idx], dtype=np.float64)
                ref_sim = np.asarray(batch.funding_ref_px[fund_day, fund_idx], dtype=np.float64)
                settles_prev = np.asarray(batch.funding_settles[fund_day, fund_idx], dtype=bool)
                mc = np.asarray(batch.fund_mc_bar[d, h], dtype=np.float64)
                rate_bar = np.asarray(batch.fund_rate_bar[d, h], dtype=np.float64)
                set_bar = np.asarray(batch.fund_settle_bar[d, h], dtype=bool)
                ref_corr = np.where(np.isfinite(mc) & (mc > 0.0), mc, fill)
                okf = (hit & settles_prev & set_bar & np.isfinite(rate_bar)
                       & np.isfinite(ref_corr) & (ref_corr > 0.0))
                if bool(okf.any()):
                    fund_adj = torch.where(
                        tb(okf),
                        active_t * tt(rate_bar * ref_corr - rate_prev * ref_sim) / ref_safe_t,
                        torch.zeros_like(active_t)).sum()
            n_stop_exits += int(hit_sl.sum())

            cooldown_until = np.where(hit_sl, int(panel_bar) + int(stop_cfg.cooldown_h), cooldown_until)
            stop_px = np.where(hit, 0.0, stop_px)
            r_dist = np.where(hit, 0.0, r_dist)
            entry_px = np.where(hit, 0.0, entry_px)
            peak_fav = np.where(hit, 0.0, peak_fav)
            active_t = torch.where(hit_t, torch.zeros_like(active_t), active_t)
        # Trailing / breakeven update AFTER the stop check (zero look-ahead), engine-exact.
        upd = held & contig & finite_ohlc & (~hit)
        if bool(upd.any()):
            atr_h = np.asarray(batch.atr_path[d, h], dtype=np.float64)
            atr_ok = np.isfinite(atr_h) & (atr_h > 0.0)
            long_u = upd & (side > 0.0)
            short_u = upd & (side < 0.0)
            peak_fav = np.where(long_u, np.maximum(peak_fav, hi), peak_fav)
            peak_fav = np.where(short_u & ((peak_fav == 0.0) | (lo < peak_fav)), lo, peak_fav)
            be_long = long_u & (r_dist > 0.0) & ((peak_fav - entry_px) >= float(stop_cfg.breakeven_r) * r_dist)
            if bool(be_long.any()):
                new_sp = np.maximum(stop_px, entry_px + float(stop_cfg.breakeven_offset_r) * r_dist)
                new_sp = np.where(atr_ok, np.maximum(new_sp, peak_fav - float(stop_cfg.trail_atr_mult) * atr_h), new_sp)
                stop_px = np.where(be_long, new_sp, stop_px)
            be_short = short_u & (r_dist > 0.0) & ((entry_px - peak_fav) >= float(stop_cfg.breakeven_r) * r_dist)
            if bool(be_short.any()):
                be_px = entry_px - float(stop_cfg.breakeven_offset_r) * r_dist
                new_sp = np.where(stop_px > 0.0, np.minimum(stop_px, be_px), be_px)
                new_sp = np.where(atr_ok, np.minimum(new_sp, peak_fav + float(stop_cfg.trail_atr_mult) * atr_h), new_sp)
                stop_px = np.where(be_short, new_sp, stop_px)
        return price_add, fund_adj, fee_c, spr_c, slp_c, turn_c, active_t, hit

    def intrabar_liq(d: int, h: int, qty_np: np.ndarray, eq_cur: float):
        """Engine step 1 at bar (d, h): adverse-mark liquidation check.

        Returns ``(is_liq, eq_adv, liq_fee_usdt)``; on liquidation the whole book is
        closed at the adverse/last-fill marks.
        """
        if not has_stop_path or not bool((qty_np != 0.0).any()):
            return False, eq_cur, 0.0
        held = qty_np != 0.0
        contig = np.asarray(batch.contig_path[d, h], dtype=bool)
        adv = np.where(qty_np > 0.0,
                       np.asarray(batch.low_path[d, h], dtype=np.float64),
                       np.asarray(batch.high_path[d, h], dtype=np.float64))
        chk = held & contig & np.isfinite(adv) & (adv > 0.0)
        if not bool(chk.any()):
            return False, eq_cur, 0.0
        mark = px_mtm_np[d, h]
        eq_adv = float(eq_cur + np.sum(qty_np[chk] * (adv[chk] - mark[chk])))
        mm = float(np.sum(np.abs(qty_np[chk]) * adv[chk] * mmr_np[chk]))
        if mm > 0.0 and eq_adv <= mm:
            full_adv = mark.copy()
            full_adv[chk] = adv[chk]
            gross = float(np.sum(np.abs(qty_np[held]) * full_adv[held]))
            return True, eq_adv, gross * float(cfg.liq_clearance_fee)
        return False, eq_adv, 0.0

    def close_liq(d: int, h: int, qty_np: np.ndarray, eq_cur: float):
        """Engine step 3: close-mark liquidation check. Returns ``(is_liq, liq_fee_usdt)``."""
        if not has_stop_path or not bool((qty_np != 0.0).any()):
            return False, 0.0
        held = qty_np != 0.0
        fm = px_now_np[d, h]
        ok = held & np.isfinite(fm) & (fm > 0.0)
        if not bool(ok.any()):
            return False, 0.0
        mm = float(np.sum(np.abs(qty_np[ok]) * fm[ok] * mmr_np[ok]))
        if mm > 0.0 and float(eq_cur) <= mm:
            gross = float(np.sum(np.abs(qty_np[ok]) * fm[ok]))
            return True, gross * float(cfg.liq_clearance_fee)
        return False, 0.0

    # Detached forward state (quantities / equity), exactly as the engine carries them.
    qty = np.zeros(N, dtype=np.float64)
    equity = float(batch.equity0)
    daily_r: list[torch.Tensor] = []
    turnover_list: list[torch.Tensor] = []
    gross_list: list[torch.Tensor] = []
    comp_price = comp_fund = comp_fee = comp_spr = comp_slp = 0.0

    for d in range(D):
        if ruin:
            daily_r.append(torch.zeros((), dtype=dtype, device=device))
            turnover_list.append(torch.zeros((), dtype=dtype, device=device))
            gross_list.append(torch.zeros((), dtype=dtype, device=device))
            continue
        eq_day_start = float(equity)
        ts_day_d = int(batch.ts_ms_day[d])
        t_panel = int(batch.day_idx[d])
        t_ref = batch.ref_px_day[d]                                            # (N,)
        ref_ok = np.isfinite(t_ref) & (t_ref > 0.0)
        safe_ref = np.where(ref_ok, t_ref, 1.0)
        ref_safe_t = torch.where(tb(ref_ok), tt(t_ref), torch.ones(N, dtype=dtype, device=device))

        price_frac = torch.zeros((), dtype=dtype, device=device)
        fund_frac = torch.zeros((), dtype=dtype, device=device)
        exit_fee = torch.zeros((), dtype=dtype, device=device)
        exit_spr = torch.zeros((), dtype=dtype, device=device)
        exit_slp = torch.zeros((), dtype=dtype, device=device)
        exit_turnover = torch.zeros((), dtype=dtype, device=device)
        turnover = torch.zeros((), dtype=dtype, device=device)
        fee_cost = spr_cost = slp_cost = torch.zeros((), dtype=dtype, device=device)
        eq_cur = eq_day_start
        halted_today = False
        qty_state = qty.copy()

        # --- boundary bar t_d on entering positions (engine steps 1, 1b, 2, 3, 4, 5) ---
        w_prev = tt(np.where(ref_ok, qty * t_ref / max(eq_day_start, 1e-12), 0.0))
        if d > 0:
            nh_prev = int(batch.n_hours_day[d - 1])
            mark0_np = px_mtm_np[d - 1, nh_prev] if nh_prev >= 0 else px_mtm_np[d, 0]
            # 1. Intrabar adverse-mark liquidation check at the decision bar.
            is_liq, eq_adv, liq_fee = intrabar_liq(d, 0, qty_state, eq_cur)
            if is_liq:
                price_frac = price_frac + (eq_adv - eq_cur) / max(eq_day_start, 1e-12)
                exit_slp = exit_slp + liq_fee / max(eq_day_start, 1e-12)
                n_liquidations += 1
                ruin = True
                qty_state = np.zeros(N, dtype=np.float64)
            else:
                # 1b. Stop exits at the decision bar (on previous day's positions).
                active_b = w_prev
                stopped_np = np.zeros(N, dtype=bool)
                if has_stop_path and bool((qty_state != 0.0).any()):
                    pa, fa, ef, es, el, et, active_b, stopped_np = apply_stop_bar(
                        d, 0, qty_state, active_b, mark0_np, ref_safe_t,
                        d - 1, nh_prev - 1, t_panel)
                    price_frac = price_frac + pa
                    fund_frac = fund_frac + fa
                    exit_fee = exit_fee + ef
                    exit_spr = exit_spr + es
                    exit_slp = exit_slp + el
                    exit_turnover = exit_turnover + et
                    qty_state = np.where(stopped_np, 0.0, qty_state)
                # 2. Boundary MTM + funding on the entering positions (stopped coins
                #    already booked their fill-based PnL above).
                prev_path = tt(batch.px_path[d - 1])
                dpx0 = (px_path[d, 0] - prev_path[nh_prev]) / ref_safe_t
                w_mtm = torch.where(tb(stopped_np), torch.zeros_like(w_prev), w_prev)
                price_frac = price_frac + (w_mtm * dpx0).sum()
                fund_frac = fund_frac + (w_mtm * (fund_coeff[d, 0] / ref_safe_t)).sum()
                eq_cur = eq_day_start * (1.0 + float((price_frac - fund_frac - exit_fee - exit_spr - exit_slp).detach().cpu()))
                # 3. Close-mark liquidation check.
                is_liq_c, liq_fee_c = close_liq(d, 0, qty_state, eq_cur)
                if is_liq_c:
                    exit_slp = exit_slp + liq_fee_c / max(eq_day_start, 1e-12)
                    n_liquidations += 1
                    ruin = True
                    qty_state = np.zeros(N, dtype=np.float64)
                    eq_cur = eq_day_start * (1.0 + float((price_frac - fund_frac - exit_fee - exit_spr - exit_slp).detach().cpu()))
                else:
                    # 4. UTC daily-loss breaker at the decision bar.
                    halted_today = breaker_update(ts_day_d, eq_cur)
                    if halted_today and bool((qty_state != 0.0).any()):
                        n_breaker_trips += 1
                        px_now0 = px_now_path[d, 0]
                        not_frac = torch.abs(active_b) * (px_now0 / ref_safe_t)
                        held_t = tb(qty_state != 0.0)
                        exit_fee = exit_fee + torch.where(held_t, not_frac * fee_scalar, torch.zeros_like(not_frac)).sum() \
                            if has_stop_path else exit_fee
                        if has_stop_path:
                            exit_spr = exit_spr + torch.where(held_t, not_frac * spr_fb_t[d, 0], torch.zeros_like(not_frac)).sum()
                            exit_slp = exit_slp + torch.where(held_t, not_frac * slp_fb_t[d, 0] * 2.0, torch.zeros_like(not_frac)).sum()
                            exit_turnover = exit_turnover + torch.where(held_t, not_frac, torch.zeros_like(not_frac)).sum()
                            stop_px = np.zeros(N); r_dist = np.zeros(N); entry_px = np.zeros(N); peak_fav = np.zeros(N)
                        qty_state = np.zeros(N, dtype=np.float64)
                    elif not halted_today and batch.can_hold_decision is not None \
                            and bool((qty_state != 0.0).any()):
                        # 5. Forced structural closes at the decision bar (normal cost).
                        ch = np.asarray(batch.can_hold_decision[d], dtype=bool)
                        close_np = (qty_state != 0.0) & (~ch)
                        if bool(close_np.any()):
                            px_now0 = px_now_path[d, 0]
                            not_frac = torch.abs(active_b) * (px_now0 / ref_safe_t)
                            cm_t = tb(close_np)
                            # normal one-way components at the decision bar (fee/spr/slp_day)
                            exit_fee = exit_fee + torch.where(cm_t, not_frac * fee_d[d], torch.zeros_like(not_frac)).sum()
                            exit_spr = exit_spr + torch.where(cm_t, not_frac * spr_d[d], torch.zeros_like(not_frac)).sum()
                            exit_slp = exit_slp + torch.where(cm_t, not_frac * slp_d[d], torch.zeros_like(not_frac)).sum()
                            exit_turnover = exit_turnover + torch.where(cm_t, not_frac, torch.zeros_like(not_frac)).sum()
                            qty_state = np.where(close_np, 0.0, qty_state)
                            if has_stop_path:
                                stop_px = np.where(close_np, 0.0, stop_px)
                                r_dist = np.where(close_np, 0.0, r_dist)
                                entry_px = np.where(close_np, 0.0, entry_px)
                                peak_fav = np.where(close_np, 0.0, peak_fav)
        else:
            # Day 0: engine step-0 skip -- no MTM/stop/breaker action before first fill;
            # breaker anchors day_start at the first bar.
            if breaker_frac is not None:
                br_day_id = ts_day_d // _MS_PER_UTC_DAY
                br_day_start = eq_cur
                br_halted = False

        if ruin:
            # Finalize the liquidation day and stop the episode (engine ruin=True).
            total_cost_frac = exit_fee + exit_spr + exit_slp
            r_d = price_frac - fund_frac - total_cost_frac
            daily_r.append(r_d)
            turnover_list.append(turnover + exit_turnover)
            gross_list.append(torch.abs(w_prev).sum())
            with torch.no_grad():
                comp_price += float(price_frac.detach().cpu()) * eq_day_start
                comp_fund += -float(fund_frac.detach().cpu()) * eq_day_start
                comp_fee += float(exit_fee.detach().cpu()) * eq_day_start
                comp_spr += float(exit_spr.detach().cpu()) * eq_day_start
                comp_slp += float(exit_slp.detach().cpu()) * eq_day_start
                equity = eq_day_start * (1.0 + float(r_d.detach().cpu()))
                if equity <= 0.0:
                    equity = 0.0
                qty = np.zeros(N, dtype=np.float64)
            continue

        # --- daily rebalance at the decision bar (skipped when breaker-halted) ---
        if halted_today:
            active = tt(np.where(ref_ok, qty_state * t_ref / max(eq_day_start, 1e-12), 0.0))
            w_exec_np = np.where(ref_ok, qty_state * safe_ref / max(eq_day_start, 1e-12), 0.0)
            gross_list.append(torch.as_tensor(float(np.abs(w_exec_np).sum()), dtype=dtype, device=device))
            # Flat for the rest of the day: no hourly accrual, no trades.
            total_cost_frac = exit_fee + exit_spr + exit_slp
            r_d = price_frac - fund_frac - total_cost_frac
            daily_r.append(r_d)
            turnover_list.append(exit_turnover)
            with torch.no_grad():
                comp_price += float(price_frac.detach().cpu()) * eq_day_start
                comp_fund += -float(fund_frac.detach().cpu()) * eq_day_start
                comp_fee += float(exit_fee.detach().cpu()) * eq_day_start
                comp_spr += float(exit_spr.detach().cpu()) * eq_day_start
                comp_slp += float(exit_slp.detach().cpu()) * eq_day_start
                equity = eq_day_start * (1.0 + float(r_d.detach().cpu()))
                if equity <= 0.0:
                    equity = 0.0
                    qty = np.zeros(N, dtype=np.float64)
                else:
                    qty = qty_state
            continue

        w_prev_np = np.where(ref_ok, qty_state * t_ref / max(eq_day_start, 1e-12), 0.0)
        w_prev = tt(w_prev_np)                    # detached state constant for this day
        w_tgt = weights[d]
        w_tgt_np = w_tgt.detach().cpu().numpy()
        elig_np = batch.eligible_mask[d]
        held_np = qty_state != 0.0

        # --- cooldown renormalisation (engine signal-level zeroing) ---
        # The engine zeroes cooldown coins' *signals* before vol-norm sizing, so the
        # remaining coins renormalise.  Rebuild that target here and carry the decision
        # layer's per-coin multipliers onto it, exactly as the engine carries its
        # signal multipliers.  With no cooldown coin this is the identity.
        in_cooldown_np = cooldown_until > t_panel
        if has_stop_path and bool(in_cooldown_np.any()) and batch.cov_day is not None \
                and batch.signal_day is not None and batch.sigma_ann_day is not None:
            e_list = np.flatnonzero(elig_np)
            if e_list.size and batch.cov_day[d].shape == (e_list.size, e_list.size):
                sig_cd = np.asarray(batch.signal_day[d, e_list], dtype=np.float64).copy()
                sig_cd[in_cooldown_np[e_list]] = 0.0
                w_cd_e = vol_norm_weights(
                    sig_cd, np.asarray(batch.sigma_ann_day[d, e_list], dtype=np.float64),
                    np.asarray(batch.cov_day[d], dtype=np.float64),
                    float(batch.sigma_tgt_eff_day[d]), float(cfg.g_max),
                )
                if stop_cfg is not None and stop_cfg.net_cap is not None:
                    w_cd_e = enforce_net_beta_cap(w_cd_e, float(stop_cfg.net_cap), float(cfg.g_max))
                w_cd = np.zeros(N, dtype=np.float64)
                w_cd[e_list] = w_cd_e
                k1_row = np.asarray(batch.k1_weights[d], dtype=np.float64)
                mult_np = np.where(np.abs(k1_row) > 1e-15, w_tgt_np / np.where(np.abs(k1_row) > 1e-15, k1_row, 1.0), 0.0)
                w_tgt_np = w_cd * mult_np
                w_tgt = torch.where(tb(in_cooldown_np), torch.zeros_like(w_tgt),
                                    tt(w_tgt_np) + (w_tgt - w_tgt.detach()))

        # --- engine no-trade buffer + execution slice (masks are detached) ---
        # The engine computes the buffer on the eligible subset only: its
        # ``avg_slot`` divides the target gross by the number of *eligible*
        # coins (~30), not by the full panel width.  Replicate that exactly.
        e_idx_list = np.flatnonzero(elig_np)
        delta = np.zeros(N, dtype=np.float64)
        if e_idx_list.size:
            kappa_eff = float(cfg.kappa_b) * (float(batch.band_mult_day[d])
                                              if batch.band_mult_day is not None else 1.0)
            delta_e = compute_no_trade_buffer(
                w_tgt_np[e_idx_list],
                2.0 * (batch.fee_day[d] + batch.spr_day[d] + batch.slp_day[d])[e_idx_list],
                float(batch.sigma_tgt_eff_day[d]), kappa_b=kappa_eff,
            )
            delta[e_idx_list] = delta_e
        flip_np = (w_tgt_np * w_prev_np) < 0.0
        exec_e_np = elig_np & (
            (np.abs(w_tgt_np - w_prev_np) > delta)
            | (w_tgt_np == 0.0)
            | (flip_np & (np.abs(w_tgt_np) > delta))
        )
        forced_zero_np = held_np & (~elig_np)
        # Stop cooldown coins already carry a zeroed, renormalised target above.
        w_eff_np = np.where(forced_zero_np | in_cooldown_np, 0.0, w_tgt_np)
        traded_np = exec_e_np | forced_zero_np | (in_cooldown_np & held_np)
        forced_np = traded_np & ((w_eff_np == 0.0) | (flip_np & elig_np & (~in_cooldown_np)))
        sliced_np = apply_exec_slice(w_prev_np, w_eff_np, frac, exec_e_np & ~forced_np)
        w_pre_np = np.where(traded_np, np.where(exec_e_np & ~forced_np, sliced_np, w_eff_np), w_prev_np)

        w_eff_t = torch.where(tb(forced_zero_np | in_cooldown_np), torch.zeros_like(w_tgt), w_tgt)
        slice_t = tb(exec_e_np & ~forced_np)
        traded_t = tb(traded_np)
        w_pre = torch.where(
            slice_t, w_prev + frac * (w_eff_t - w_prev),
            torch.where(traded_t, w_eff_t, w_prev),
        )

        # --- lot rounding under the gross cap (forward), STE for gradients ---
        new_qty = qty_state.copy()
        cands = [int(i) for i in np.flatnonzero(traded_np) if w_pre_np[i] != 0.0]
        kept = [int(i) for i in np.flatnonzero(held_np & (~traded_np))]
        kept_gross = float(sum(abs(qty_state[i]) * safe_ref[i] for i in kept))
        avail = max(float(cfg.g_max) * eq_day_start - kept_gross, 0.0)
        if cands:
            if avail <= 0.0:
                for i in cands:
                    new_qty[i] = 0.0
            else:
                tgt_nots = np.array([w_pre_np[i] * eq_day_start for i in cands], dtype=np.float64)
                q_res = round_portfolio_gmax(
                    tgt_nots, avail, 1.0,
                    [float(safe_ref[i]) for i in cands],
                    [batch.specs[i] for i in cands],
                )
                for k, i in enumerate(cands):
                    new_qty[i] = float(q_res["qtys"][k])
        for i in np.flatnonzero(traded_np):
            if w_pre_np[i] == 0.0:
                new_qty[i] = 0.0
        w_round_np = np.where(ref_ok, new_qty * safe_ref / max(eq_day_start, 1e-12), 0.0)
        w_exec = torch.where(
            traded_t,
            tt(w_round_np) + (w_pre - w_pre.detach()),
            w_prev,
        )

        # Stop-state (re)initialisation on changed fills, engine-exact: clear on flat,
        # (re)arm entry/stop/peak only when the fill sign differs from the pre-trade sign.
        if has_stop_path:
            changed_all = traded_np & (new_qty != qty_state)
            for i in np.flatnonzero(changed_all):
                i = int(i)
                old_s = int(np.sign(qty_state[i]))
                new_s = int(np.sign(new_qty[i]))
                if new_s == 0:
                    stop_px[i] = 0.0; r_dist[i] = 0.0; entry_px[i] = 0.0; peak_fav[i] = 0.0
                elif old_s != new_s:
                    px_i = float(safe_ref[i])
                    atr_i = float(batch.atr_path[d, 0, i])
                    sl_m = float(batch.sl_mult_day[d]) if batch.sl_mult_day is not None else float(stop_cfg.sl_atr_mult)
                    rd = sl_m * atr_i if (math.isfinite(atr_i) and atr_i > 0.0) else 0.05 * px_i
                    entry_px[i] = px_i
                    r_dist[i] = rd
                    stop_px[i] = px_i - new_s * rd
                    peak_fav[i] = px_i

        # --- entry/exit trade costs on the actually changed quantities ---
        changed_np = traded_np & (new_qty != qty_state)
        changed_t = tb(changed_np)
        dq_frac = torch.abs(w_exec - w_prev)
        turnover = torch.where(changed_t, dq_frac, torch.zeros_like(dq_frac)).sum()
        fee_cost = torch.where(changed_t, dq_frac * fee_d[d], torch.zeros_like(dq_frac)).sum()
        spr_cost = torch.where(changed_t, dq_frac * spr_d[d], torch.zeros_like(dq_frac)).sum()
        slp_cost = torch.where(changed_t, dq_frac * slp_d[d], torch.zeros_like(dq_frac)).sum()

        # --- hourly accrual: stops, MTM + funding, forced structural exits ---
        active = w_exec
        qty_state = new_qty.copy()
        held_fwd = qty_state != 0.0
        nh = int(batch.n_hours_day[d])
        for h in range(1, nh):
            u_panel = t_panel + h
            # 1. Intrabar adverse-mark liquidation check (before stops/MTM at this bar).
            is_liq_h, eq_adv_h, liq_fee_h = intrabar_liq(d, h, qty_state, eq_cur)
            if is_liq_h:
                price_frac = price_frac + (eq_adv_h - eq_cur) / max(eq_day_start, 1e-12)
                exit_slp = exit_slp + liq_fee_h / max(eq_day_start, 1e-12)
                n_liquidations += 1
                ruin = True
                qty_state = np.zeros(N, dtype=np.float64)
                held_fwd = qty_state != 0.0
                active = torch.zeros_like(active)
                break
            # 1b. Stop exits, then MTM/funding on the survivors (h indexes bar t+h;
            #     the increment px_path[h+1]-px_path[h] is that bar's engine MTM).
            if has_stop_path and bool(held_fwd.any()):
                mark_h = px_mtm_np[d, h]
                pa, fa, ef, es, el, et, active, hit_h = apply_stop_bar(
                    d, h, qty_state, active, mark_h, ref_safe_t, d, h - 1, u_panel)
                price_frac = price_frac + pa
                fund_frac = fund_frac + fa
                exit_fee = exit_fee + ef
                exit_spr = exit_spr + es
                exit_slp = exit_slp + el
                exit_turnover = exit_turnover + et
                if bool(hit_h.any()):
                    qty_state = np.where(hit_h, 0.0, qty_state)
                    held_fwd = qty_state != 0.0
            dpx = (px_path[d, h + 1] - px_path[d, h]) / ref_safe_t
            price_frac = price_frac + (active * dpx).sum()
            fund_frac = fund_frac + (active * (fund_coeff[d, h] / ref_safe_t)).sum()
            eq_cur = eq_day_start * (1.0 + float((price_frac - fund_frac - fee_cost - spr_cost - slp_cost
                                                  - exit_fee - exit_spr - exit_slp).detach().cpu()))
            # 3. Close-mark liquidation check.
            is_liq_c, liq_fee_c = close_liq(d, h, qty_state, eq_cur)
            if is_liq_c:
                exit_slp = exit_slp + liq_fee_c / max(eq_day_start, 1e-12)
                n_liquidations += 1
                ruin = True
                qty_state = np.zeros(N, dtype=np.float64)
                held_fwd = qty_state != 0.0
                active = torch.zeros_like(active)
                break
            # 4. UTC daily-loss breaker.
            if breaker_frac is not None and breaker_update(ts_day_d + h * _MS_PER_HOUR, eq_cur) \
                    and bool(held_fwd.any()):
                n_breaker_trips += 1
                px_now_h = px_now_path[d, h]
                not_frac = torch.abs(active) * (px_now_h / ref_safe_t)
                held_t = tb(held_fwd)
                if has_stop_path:
                    # Stressed breaker close at this bar's prices (engine _exec_close).
                    exit_fee = exit_fee + torch.where(held_t, not_frac * fee_scalar, torch.zeros_like(not_frac)).sum()
                    exit_spr = exit_spr + torch.where(held_t, not_frac * spr_fb_t[d, h], torch.zeros_like(not_frac)).sum()
                    exit_slp = exit_slp + torch.where(held_t, not_frac * slp_fb_t[d, h] * 2.0, torch.zeros_like(not_frac)).sum()
                else:
                    exit_fee = exit_fee + torch.where(held_t, not_frac * fee_h[d, h - 1], torch.zeros_like(not_frac)).sum()
                    exit_spr = exit_spr + torch.where(held_t, not_frac * spr_h[d, h - 1], torch.zeros_like(not_frac)).sum()
                    exit_slp = exit_slp + torch.where(held_t, not_frac * slp_h[d, h - 1], torch.zeros_like(not_frac)).sum()
                exit_turnover = exit_turnover + torch.where(held_t, not_frac, torch.zeros_like(not_frac)).sum()
                if has_stop_path:
                    stop_px = np.zeros(N); r_dist = np.zeros(N); entry_px = np.zeros(N); peak_fav = np.zeros(N)
                qty_state = np.zeros(N, dtype=np.float64)
                held_fwd = qty_state != 0.0
                active = torch.zeros_like(active)
                break
            # 5. Forced structural exits (delisting / halt / epoch / universe exit).
            exit_mask_np = held_fwd & (~batch.can_hold_hourly[d, h])
            if bool(exit_mask_np.any()):
                # engine closes at this bar's px_now after MTM/funding accrued
                px_ratio = px_now_path[d, h + 1] / ref_safe_t
                not_frac = torch.abs(active) * px_ratio
                em_t = tb(exit_mask_np)
                exit_fee = exit_fee + torch.where(em_t, not_frac * fee_h[d, h], torch.zeros_like(not_frac)).sum()
                exit_spr = exit_spr + torch.where(em_t, not_frac * spr_h[d, h], torch.zeros_like(not_frac)).sum()
                exit_slp = exit_slp + torch.where(em_t, not_frac * slp_h[d, h], torch.zeros_like(not_frac)).sum()
                exit_turnover = exit_turnover + torch.where(em_t, not_frac, torch.zeros_like(not_frac)).sum()
                active = torch.where(em_t, torch.zeros_like(active), active)
                qty_state = np.where(exit_mask_np, 0.0, qty_state)
                held_fwd = qty_state != 0.0
                if has_stop_path:
                    stop_px = np.where(exit_mask_np, 0.0, stop_px)
                    r_dist = np.where(exit_mask_np, 0.0, r_dist)
                    entry_px = np.where(exit_mask_np, 0.0, entry_px)
                    peak_fav = np.where(exit_mask_np, 0.0, peak_fav)

        total_cost_frac = fee_cost + spr_cost + slp_cost + exit_fee + exit_spr + exit_slp
        r_d = price_frac - fund_frac - total_cost_frac
        daily_r.append(r_d)
        turnover_list.append(turnover + exit_turnover)
        gross_list.append(torch.abs(w_exec).sum())
        with torch.no_grad():
            comp_price += float(price_frac.detach().cpu()) * eq_day_start
            comp_fund += -float(fund_frac.detach().cpu()) * eq_day_start
            comp_fee += float((fee_cost + exit_fee).detach().cpu()) * eq_day_start
            comp_spr += float((spr_cost + exit_spr).detach().cpu()) * eq_day_start
            comp_slp += float((slp_cost + exit_slp).detach().cpu()) * eq_day_start
            equity = eq_day_start * (1.0 + float(r_d.detach().cpu()))
            if equity <= 0.0:
                equity = 0.0
                qty = np.zeros(N, dtype=np.float64)
            else:
                qty = qty_state
        if ruin:
            for _ in range(d + 1, D):
                daily_r.append(torch.zeros((), dtype=dtype, device=device))
                turnover_list.append(torch.zeros((), dtype=dtype, device=device))
                gross_list.append(torch.zeros((), dtype=dtype, device=device))
            break

    daily = torch.stack(daily_r)
    turnover_t = torch.stack(turnover_list)
    gross_t = torch.stack(gross_list)
    log_growth = torch.log1p(daily.clamp(min=-0.999999)).mean()
    downside = torch.sqrt(torch.mean(torch.clamp(-daily, min=0.0) ** 2))
    downside_pen = float(cfg.downside_lambda) * downside
    turnover_pen = float(cfg.turnover_lambda) * turnover_t.mean()
    loss = -log_growth + downside_pen + turnover_pen
    with torch.no_grad():
        total_ret = float(torch.prod(1.0 + daily.detach()).cpu()) - 1.0
    return DecisionLossOutput(
        loss=loss,
        log_growth_mean=log_growth,
        downside_penalty=downside_pen,
        turnover_penalty=turnover_pen,
        daily_net_r=daily,
        turnover_d=turnover_t,
        gross_exec_d=gross_t,
        sim_total_return=total_ret,
        equity_end=float(equity),
        price_pnl_usdt=float(comp_price),
        funding_income_usdt=float(comp_fund),
        fees_usdt=float(comp_fee),
        spread_usdt=float(comp_spr),
        slippage_usdt=float(comp_slp),
        stop_exits=int(n_stop_exits),
        breaker_trips=int(n_breaker_trips),
        liquidations=int(n_liquidations),
    )


def decision_weights_from_layer(
    decision_module: Any, z: torch.Tensor, batch: DecisionEpisodeBatch
) -> dict[str, torch.Tensor]:
    """Apply a K2 decision layer to frozen body representations ``z`` (D, N, d).

    Uses the episode's eligible mask and per-day K1 v2 gross caps, so the output obeys
    coin 0-2x / portfolio 0-1x / gross <= K1 v2 gross by construction.
    """
    if z.dim() != 3 or z.shape[0] != batch.n_days or z.shape[1] != batch.n_coins:
        raise ValueError(f"z must be {(batch.n_days, batch.n_coins, 'd')}, got {tuple(z.shape)}")
    k1 = torch.as_tensor(batch.k1_weights, dtype=z.dtype, device=z.device)
    mask = torch.as_tensor(batch.eligible_mask, device=z.device)
    cap = torch.as_tensor(batch.gross_cap_day, dtype=z.dtype, device=z.device)
    return decision_module(z, k1, coin_mask=mask, gross_cap=cap)


def apply_decision_multipliers(
    weights: torch.Tensor,
    coin_mult: torch.Tensor,
    port_mult: torch.Tensor,
    *,
    gross_cap: float | torch.Tensor | None = None,
) -> torch.Tensor:
    """``w * coin_mult * port_mult`` with the K1 v2 gross ceiling enforced by rescale.

    Mirrors :class:`trade.signals.k2_100m.K2DecisionLayer`'s output contract so the
    loss/tests can apply multipliers directly: coin in [0, 2], portfolio in [0, 1],
    total gross never above ``gross_cap`` (default: the input gross itself).
    """
    raw = weights * coin_mult * port_mult.reshape(-1, 1)
    if gross_cap is None:
        cap = weights.abs().sum(dim=1)
    else:
        cap = torch.as_tensor(gross_cap, dtype=weights.dtype, device=weights.device)
        if cap.dim() == 0:
            cap = cap.expand(weights.shape[0])
        cap = cap.clamp(min=0.0)
    gross_pre = raw.abs().sum(dim=1)
    scale = torch.where(gross_pre > cap, cap / gross_pre.clamp(min=1e-30), torch.ones_like(gross_pre))
    return raw * scale.unsqueeze(-1)


def compute_decision_loss(
    decision_module: Any,
    z: torch.Tensor,
    batch: DecisionEpisodeBatch,
    config: DecisionLossConfig | None = None,
) -> tuple[DecisionLossOutput, dict[str, torch.Tensor]]:
    """Full path: frozen representations -> decision weights -> cost-aware loss."""
    dec = decision_weights_from_layer(decision_module, z, batch)
    out = simulate_decision_episode(dec["weights"], batch, config)
    return out, dec


__all__ = [
    "SEALED_CUTOFF_MS",
    "DecisionEpisodeBatch",
    "DecisionLossConfig",
    "DecisionLossOutput",
    "apply_decision_multipliers",
    "assert_batch_before_seal",
    "build_decision_episode",
    "compute_decision_loss",
    "cost_components_numpy",
    "decision_weights_from_layer",
    "simulate_decision_episode",
]
