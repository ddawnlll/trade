"""Strictly causal orthogonal Cross-Sectional Funding Carry + Basis Harvesting signals (Phase 10).

Zero ML parameters for ``C1_carry72_cs``, ``C2_carry168_cs``, and ``C3_ortho_n4_carry``.
``C4_ortho_m10b_carry`` blends ``0.50 * M10b_1m_ppo + 0.50 * C2_carry168_cs``.

Economic mechanism (who loses & why):
  Leveraged speculative longs chasing crowded perpetual rallies systematically overpay
  funding rates and basis premiums relative to less-crowded coins. Cross-sectionally
  demeaned carry harvests that transfer while staying nearly market-neutral and orthogonal
  to time-series trend (Pre-train hourly return correlation with E6: ~+0.29).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from trade.signals.base import SignalModel, SignalOutput
from trade.signals.e6_tsmom import compute_e6_at
from trade.signals.factors import _rolling_epoch_mean_std

PREMIUM_CLIP: float = 0.05
MIN_VALID_FRAC: float = 1.0 / 3.0


class CrossSectionalCarrySignal:
    """Strictly causal cross-sectional funding-rate + basis-premium carry with squeeze veto."""

    def __init__(
        self,
        window_h: int = 168,
        *,
        funding_weight: float = 0.65,
        premium_weight: float = 0.35,
        scale_k: float = 0.80,
        squeeze_z_thresh: float = 1.50,
        squeeze_mult: float = 0.25,
        name: str | None = None,
    ) -> None:
        if window_h < 24:
            raise ValueError(f"window_h must be >= 24, got {window_h}")
        self.window_h = int(window_h)
        self.min_valid = max(24, int(math.ceil(self.window_h * MIN_VALID_FRAC)))
        self.funding_weight = float(funding_weight)
        self.premium_weight = float(premium_weight)
        self.scale_k = float(scale_k)
        self.squeeze_z_thresh = float(squeeze_z_thresh)
        self.squeeze_mult = float(squeeze_mult)
        self.name = name if name is not None else f"carry{self.window_h}_cs"

        self._cache_key: tuple[Any, ...] | None = None
        self._f_roll: np.ndarray | None = None
        self._p_roll: np.ndarray | None = None

    @staticmethod
    def _panel_fingerprint(panel: Any) -> tuple[Any, ...]:
        f_sub = np.asarray(panel.funding_per_h, dtype=np.float64)
        p_sub = np.asarray(panel.premium_close, dtype=np.float64)
        # Include sampled content sum (not just id()) so in-place mutations invalidate cache.
        f_sum = float(np.nansum(f_sub[:: max(1, f_sub.shape[0] // 32)]))
        p_sum = float(np.nansum(p_sub[:: max(1, p_sub.shape[0] // 32)]))
        return (
            id(panel),
            tuple(panel.close.shape),
            int(panel.ts_ms[0]),
            int(panel.ts_ms[-1]),
            round(f_sum, 12),
            round(p_sum, 12),
        )

    def _ensure_rolling(self, panel: Any) -> tuple[np.ndarray, np.ndarray]:
        key = self._panel_fingerprint(panel)
        if self._cache_key == key and self._f_roll is not None and self._p_roll is not None:
            return self._f_roll, self._p_roll

        epoch = np.asarray(panel.contract_epoch, dtype=np.int32)
        close = np.asarray(panel.close, dtype=np.float64)
        active_nf = (
            panel.present & (~panel.is_frozen) & (epoch >= 0) & np.isfinite(close) & (close > 0.0)
        )
        fph = np.asarray(panel.funding_per_h, dtype=np.float64)
        f_mask = active_nf & np.isfinite(fph)
        f_roll, _ = _rolling_epoch_mean_std(fph, f_mask, epoch, self.window_h, self.min_valid)

        pc = np.asarray(panel.premium_close, dtype=np.float64)
        p_mask = active_nf & np.isfinite(pc)
        pc_clip = np.where(p_mask, np.clip(pc, -PREMIUM_CLIP, PREMIUM_CLIP), np.nan)
        p_roll, _ = _rolling_epoch_mean_std(pc_clip, p_mask, epoch, self.window_h, self.min_valid)

        self._cache_key = key
        self._f_roll = f_roll
        self._p_roll = p_roll
        return f_roll, p_roll

    def invalidate_cache(self) -> None:
        self._cache_key = None
        self._f_roll = None
        self._p_roll = None

    def signal_at(self, panel: Any, t: int, u_idxs: np.ndarray, can_hold_all: np.ndarray) -> SignalOutput:
        base = compute_e6_at(panel, t, u_idxs, can_hold_all)
        if len(base.idxs) < 2:
            return SignalOutput(np.array([], dtype=np.int64), np.array([], dtype=np.float64), np.array([], dtype=np.float64))

        f_roll, p_roll = self._ensure_rolling(panel)
        idx = base.idxs
        fv = f_roll[t, idx]
        pv = p_roll[t, idx]
        ok = np.isfinite(fv) & np.isfinite(pv)
        if int(np.sum(ok)) < 2:
            return SignalOutput(np.array([], dtype=np.int64), np.array([], dtype=np.float64), np.array([], dtype=np.float64))

        idx = idx[ok]
        fv = fv[ok]
        pv = pv[ok]
        sa = base.sigma_ann[ok]

        zf = -(fv - float(np.mean(fv))) / max(float(np.std(fv)), 1e-6)
        zp = -(pv - float(np.mean(pv))) / max(float(np.std(pv)), 1e-5)
        raw = self.funding_weight * zf + self.premium_weight * zp
        sig = np.tanh(self.scale_k * raw)

        # Short-squeeze veto: cut short carry exposure when coin is surging upward > 1.5 sigma over 72h
        r72 = panel.r_72h[t, idx]
        s7 = panel.sigma_720[t, idx]
        with np.errstate(divide="ignore", invalid="ignore"):
            z72 = np.where(
                np.isfinite(r72) & np.isfinite(s7) & (s7 > 0.0),
                r72 / (s7 * math.sqrt(72.0)),
                0.0,
            )
        sig = np.where((sig < 0.0) & (z72 > self.squeeze_z_thresh), sig * self.squeeze_mult, sig)
        return SignalOutput(idx, np.clip(sig, -1.0, 1.0), sa)


class OrthogonalTrendCarrySignal:
    """Blend of orthogonal Trend + Cross-Sectional Carry with small-account Top-K conviction."""

    def __init__(
        self,
        trend_model: SignalModel,
        carry_model: CrossSectionalCarrySignal,
        *,
        w_trend: float = 0.50,
        w_carry: float = 0.50,
        top_k_small: int | None = 3,
        small_univ_threshold: int = 5,
        name: str = "ortho_trend_carry",
    ) -> None:
        self.trend_model = trend_model
        self.carry_model = carry_model
        self.w_trend = float(w_trend)
        self.w_carry = float(w_carry)
        self.top_k_small = top_k_small
        self.small_univ_threshold = int(small_univ_threshold)
        self.name = name

    def signal_at(self, panel: Any, t: int, u_idxs: np.ndarray, can_hold_all: np.ndarray) -> SignalOutput:
        st = self.trend_model.signal_at(panel, t, u_idxs, can_hold_all)
        if len(st.idxs) == 0:
            return st
        sc = self.carry_model.signal_at(panel, t, u_idxs, can_hold_all)
        c_map = {int(g): float(v) for g, v in zip(sc.idxs, sc.signals)}

        out = np.empty(len(st.idxs), dtype=np.float64)
        for k, g in enumerate(st.idxs):
            vt = float(st.signals[k])
            vc = c_map.get(int(g), 0.0)
            out[k] = float(np.clip(self.w_trend * vt + self.w_carry * vc, -1.0, 1.0))

        # Causal small-account conviction concentration (cuts $100 min_notional dust rejections)
        if (
            self.top_k_small is not None
            and len(u_idxs) <= self.small_univ_threshold
            and len(out) > self.top_k_small
        ):
            order = np.argsort(-np.abs(out), kind="stable")
            keep = np.zeros(len(out), dtype=bool)
            keep[order[: self.top_k_small]] = True
            out = np.where(keep, out, 0.0)

        rm_raw = float(getattr(st, "risk_mult", 1.0))
        rm = rm_raw if math.isfinite(rm_raw) else 1.0
        return SignalOutput(st.idxs, out, st.sigma_ann, risk_mult=rm)


class AdaptiveCarryTrendSignal:
    """Phase 15 Step 4: funding-magnitude-adaptive Trend+Carry blend (single locked rule).

    Daily carry weight is ``boosted_w_carry`` when the causal 168h funding magnitude
    (mean |rolling-mean funding_per_h| x 24 across the universe) is at or above
    ``fund_threshold_daily``; otherwise ``base_w_carry``. Direction/magnitude of the
    underlying trend/carry signals are untouched — only the blend weight switches.
    """

    def __init__(
        self,
        trend_model: SignalModel,
        carry_model: CrossSectionalCarrySignal,
        *,
        fund_threshold_daily: float,
        base_w_carry: float = 0.50,
        boosted_w_carry: float = 0.75,
        window_h: int = 168,
        top_k_small: int | None = 3,
        small_univ_threshold: int = 5,
        name: str = "adaptive_carry_trend",
    ) -> None:
        self.trend_model = trend_model
        self.carry_model = carry_model
        self.fund_threshold_daily = float(fund_threshold_daily)
        self.base_w_carry = float(base_w_carry)
        self.boosted_w_carry = float(boosted_w_carry)
        self.window_h = int(window_h)
        self.top_k_small = top_k_small
        self.small_univ_threshold = int(small_univ_threshold)
        self.name = name

    def _carry_weight(self, panel: Any, t: int, u_idxs: np.ndarray) -> float:
        lo = max(0, int(t) - self.window_h + 1)
        seg = np.asarray(panel.funding_per_h[lo: int(t) + 1][:, u_idxs], dtype=np.float64)
        if seg.size == 0 or int(np.isfinite(seg).sum()) < 24:
            return self.base_w_carry
        valid_cols = np.isfinite(seg).sum(axis=0) > 0
        if not valid_cols.any():
            return self.base_w_carry
        with np.errstate(all="ignore"):
            roll = np.nanmean(seg[:, valid_cols], axis=0)
            mag = float(np.nanmean(np.abs(roll)) * 24.0)
        if not math.isfinite(mag):
            return self.base_w_carry
        return self.boosted_w_carry if mag >= self.fund_threshold_daily else self.base_w_carry

    def signal_at(self, panel: Any, t: int, u_idxs: np.ndarray, can_hold_all: np.ndarray) -> SignalOutput:
        st = self.trend_model.signal_at(panel, t, u_idxs, can_hold_all)
        if len(st.idxs) == 0:
            return st
        sc = self.carry_model.signal_at(panel, t, u_idxs, can_hold_all)
        c_map = {int(g): float(v) for g, v in zip(sc.idxs, sc.signals)}
        w_carry = self._carry_weight(panel, int(t), u_idxs)
        out = np.empty(len(st.idxs), dtype=np.float64)
        for k, g in enumerate(st.idxs):
            vt = float(st.signals[k])
            vc = c_map.get(int(g), 0.0)
            out[k] = float(np.clip((1.0 - w_carry) * vt + w_carry * vc, -1.0, 1.0))
        if (
            self.top_k_small is not None
            and len(u_idxs) <= self.small_univ_threshold
            and len(out) > self.top_k_small
        ):
            order = np.argsort(-np.abs(out), kind="stable")
            keep = np.zeros(len(out), dtype=bool)
            keep[order[: self.top_k_small]] = True
            out = np.where(keep, out, 0.0)
        rm_raw = float(getattr(st, "risk_mult", 1.0))
        rm = rm_raw if math.isfinite(rm_raw) else 1.0
        return SignalOutput(st.idxs, out, st.sigma_ann, risk_mult=rm)
