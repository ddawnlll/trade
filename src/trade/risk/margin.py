"""External cross-margin Tier 1 maintenance margin & liquidation check."""

from __future__ import annotations

import numpy as np


def symbol_mmr(symbol: str, mmr_btc_eth: float = 0.005, mmr_alt: float = 0.010) -> float:
    """Return conservative Binance Tier 1 MMR (0.50% BTC/ETH, 1.00% alts)."""
    return float(mmr_btc_eth) if symbol.upper() in ("BTCUSDT", "ETHUSDT") else float(mmr_alt)


def check_cross_margin_liquidation(
    qtys: np.ndarray,
    ref_px: np.ndarray,
    mark_px: np.ndarray,
    eq_before: float,
    mmr_arr: np.ndarray,
) -> tuple[bool, float, float, float]:
    """Evaluate cross-margin equity vs maintenance margin (Maint Amt = 0 conservative bound).

    Returns ``(is_liquidated, equity_marked, maint_margin, gross_notional_marked)``.
    """
    active = qtys != 0.0
    if not np.any(active):
        return False, float(eq_before), 0.0, 0.0
    q = qtys[active]
    rp = ref_px[active]
    mp = mark_px[active]
    valid = np.isfinite(rp) & np.isfinite(mp) & (rp > 0.0) & (mp > 0.0)
    if not np.any(valid):
        return False, float(eq_before), 0.0, 0.0
    unreal = float(np.sum(q[valid] * (mp[valid] - rp[valid])))
    eq_mark = float(eq_before) + unreal
    notional = np.abs(q[valid]) * mp[valid]
    gross_mark = float(np.sum(notional))
    mm = float(np.sum(notional * mmr_arr[active][valid]))
    is_liq = bool(eq_mark <= mm and mm > 0.0)
    return is_liq, eq_mark, mm, gross_mark
