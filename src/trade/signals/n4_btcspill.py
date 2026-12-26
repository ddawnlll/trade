"""BTC->altcoin spillover (N4) and simple E6+BTC blend (S1) signals."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from trade.signals.base import SignalOutput
from trade.signals.e6_tsmom import compute_e6_at


class S1E6BTCBlendSignal:
    """Simple 2-term blend: ``0.65 * s_E6 + 0.35 * s_BTC_E6`` (BTC uses own ``s_E6``)."""

    name: str = "s1_e6_btc"

    def signal_at(self, panel: Any, t: int, u_idxs: np.ndarray, can_hold_all: np.ndarray) -> SignalOutput:
        base = compute_e6_at(panel, t, u_idxs, can_hold_all)
        if len(base.idxs) == 0:
            return base
        bi = panel.btc_idx
        btc_ok = (
            panel.present[t, bi]
            & (~panel.is_frozen[t, bi])
            & np.isfinite(panel.sigma_720[t, bi])
            & (panel.sigma_720[t, bi] > 0.0)
            & panel.valid_72h[t, bi]
            & panel.valid_168h[t, bi]
            & panel.valid_336h[t, bi]
            & panel.valid_720h[t, bi]
        )
        if not btc_ok:
            return base
        sig_b = float(panel.sigma_720[t, bi])
        s_btc = 0.25 * (
            math.tanh(float(panel.r_72h[t, bi]) / (sig_b * math.sqrt(72.0)))
            + math.tanh(float(panel.r_168h[t, bi]) / (sig_b * math.sqrt(168.0)))
            + math.tanh(float(panel.r_336h[t, bi]) / (sig_b * math.sqrt(336.0)))
            + math.tanh(float(panel.r_720h[t, bi]) / (sig_b * math.sqrt(720.0)))
        )
        out = np.where(base.idxs == bi, base.signals, 0.65 * base.signals + 0.35 * s_btc)
        return SignalOutput(base.idxs, np.clip(out, -1.0, 1.0), base.sigma_ann)


class N4BTCSpilloverSignal:
    """Exact Phase 6A N4_btcspill causal signal with downside correlation haircut."""

    name: str = "n4_btcspill"

    def __init__(self, min_overlap: int = 168) -> None:
        self.min_overlap: int = int(min_overlap)

    def signal_at(self, panel: Any, t: int, u_idxs: np.ndarray, can_hold_all: np.ndarray) -> SignalOutput:
        base = compute_e6_at(panel, t, u_idxs, can_hold_all)
        if len(base.idxs) == 0:
            return base
        bi = panel.btc_idx
        btc_ok = (
            panel.present[t, bi]
            & (~panel.is_frozen[t, bi])
            & np.isfinite(panel.sigma_720[t, bi])
            & (panel.sigma_720[t, bi] > 0.0)
            & panel.valid_72h[t, bi]
            & panel.valid_168h[t, bi]
            & panel.valid_336h[t, bi]
            & panel.valid_720h[t, bi]
        )
        if not btc_ok:
            empty_i = np.array([], dtype=np.int64)
            empty_f = np.array([], dtype=np.float64)
            return SignalOutput(empty_i, empty_f, empty_f)

        sig_b = float(panel.sigma_720[t, bi])
        r72_b = float(panel.r_72h[t, bi])
        s_btc = 0.25 * (
            math.tanh(r72_b / (sig_b * math.sqrt(72.0)))
            + math.tanh(float(panel.r_168h[t, bi]) / (sig_b * math.sqrt(168.0)))
            + math.tanh(float(panel.r_336h[t, bi]) / (sig_b * math.sqrt(336.0)))
            + math.tanh(float(panel.r_720h[t, bi]) / (sig_b * math.sqrt(720.0)))
        )

        w0 = max(0, t - 719)
        rb_win = panel.r_1h[w0 : t + 1, bi]
        rb_fin = np.isfinite(rb_win)

        keep_idxs: list[int] = []
        keep_sigs: list[float] = []
        keep_vol: list[float] = []

        for loc_k, g_np in enumerate(base.idxs):
            g = int(g_np)
            s_own = float(base.signals[loc_k])
            sig_a = float(base.sigma_ann[loc_k])
            if g == bi:
                keep_idxs.append(g)
                keep_sigs.append(s_own)
                keep_vol.append(sig_a)
                continue

            ri_win = panel.r_1h[w0 : t + 1, g]
            both = rb_fin & np.isfinite(ri_win)
            if int(np.sum(both)) < self.min_overlap:
                continue

            x = rb_win[both]
            y = ri_win[both]
            xm = x - float(np.mean(x))
            ym = y - float(np.mean(y))
            denom = max(float(np.var(x, ddof=1)), 1e-8)
            cov_xy = float(np.sum(xm * ym) / max(len(x) - 1, 1))
            beta_hat = float(np.clip(cov_xy / denom, 0.0, 2.5))
            sig_i = float(panel.sigma_720[t, g])
            rho_plus = float(np.clip(beta_hat * sig_b / max(sig_i, 1e-8), 0.0, 1.0))

            r72_i = float(panel.r_72h[t, g])
            g72 = math.tanh((beta_hat * r72_b - r72_i) / (sig_i * math.sqrt(72.0)))
            s_raw = 0.55 * s_own + 0.30 * rho_plus * s_btc + 0.15 * g72

            k_corr = 1.0
            if s_raw > 0.0 and s_btc < 0.0 and rho_plus > 0.75:
                k_corr = 1.0 - 0.50 * (rho_plus - 0.75) / 0.25
            s_out = float(np.clip(k_corr * s_raw, -1.0, 1.0))
            keep_idxs.append(g)
            keep_sigs.append(s_out)
            keep_vol.append(sig_a)

        return SignalOutput(
            np.array(keep_idxs, dtype=np.int64),
            np.array(keep_sigs, dtype=np.float64),
            np.array(keep_vol, dtype=np.float64),
        )
