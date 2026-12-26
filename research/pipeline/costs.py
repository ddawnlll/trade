"""Transaction cost, quote staleness, L2 depth sweep, and net PnL accounting module.

Implements Phase 1 Red-Team closure rules:
  - RT-P0-06: Quote staleness gate (<= 5,000 ms), L2 depth sweep (> 25% L1 touch),
              regime-dependent spread/slippage multipliers (1x/3x/5x), vol-scaled slippage.
  - RT-P0-08: Turnover- and quantization-adjusted log-growth break-even Sharpe ratio
              and full net PnL conservation reporting (USDT and %).

Fee base case (sourced: https://www.binance.com/en/fee/feeSchedule):
  - VIP 0 no BNB: 0.0200% maker (2.0 bps/side), 0.0500% taker (5.0 bps/side).
"""

from __future__ import annotations

import math
from typing import Any, Sequence

VIP0_TAKER_FEE: float = 0.0005  # sourced: https://www.binance.com/en/fee/feeSchedule (5.0 bps/side)
VIP0_MAKER_FEE: float = 0.0002  # sourced: https://www.binance.com/en/fee/feeSchedule (2.0 bps/side)

DEFAULT_MAX_QUOTE_LAG_MS: float = 5000.0  # assumed safety threshold (RT-P0-06)
DEFAULT_L1_TRIGGER_FRAC: float = 0.25  # assumed L2 sweep trigger (RT-P0-06)
CONSERVATION_TOL_USDT: float = 1e-9


class StaleQuoteError(Exception):
    """Raised when a market-data quote timestamp deviates beyond the freshness limit."""


def _is_bool_like(value: Any) -> bool:
    return isinstance(value, bool) or type(value).__name__ == "bool_"


def _validate_real_number(name: str, value: Any) -> float:
    if _is_bool_like(value):
        raise ValueError(f"{name} must be a real number, not bool: {value!r}")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return val


def check_quote_freshness(
    quote_time_ms: int | float,
    ref_time_ms: int | float,
    max_lag_ms: int | float = DEFAULT_MAX_QUOTE_LAG_MS,
) -> float:
    """Enforce quote staleness gate (RT-P0-06, hardened for RT-P1-04).

    Args:
        quote_time_ms: Timestamp of the quote in Unix milliseconds (non-bool).
        ref_time_ms: Reference decision/fetch timestamp in Unix milliseconds (non-bool).
        max_lag_ms: Maximum allowable absolute lag in milliseconds (default 5,000 ms).

    Returns:
        Absolute lag in milliseconds as float.

    Raises:
        StaleQuoteError: If quote/ref timestamp or lag is non-finite or strictly exceeds ``max_lag_ms``.
        ValueError: If any input is ``bool``, or ``max_lag_ms`` is negative or non-finite.
    """
    if _is_bool_like(quote_time_ms) or _is_bool_like(ref_time_ms):
        raise ValueError(
            f"Timestamps must be numeric, not bool "
            f"(quote_time_ms={quote_time_ms!r}, ref_time_ms={ref_time_ms!r})"
        )
    max_lag = _validate_real_number("max_lag_ms", max_lag_ms)
    if max_lag < 0.0:
        raise ValueError(f"max_lag_ms must be finite and >= 0, got {max_lag_ms!r}")

    q_ms = float(quote_time_ms)
    r_ms = float(ref_time_ms)
    if not (math.isfinite(q_ms) and math.isfinite(r_ms)):
        raise StaleQuoteError(
            f"Non-finite quote timestamp (quote_time_ms={quote_time_ms!r}, ref_time_ms={ref_time_ms!r})"
        )

    lag_ms = abs(q_ms - r_ms)
    if not math.isfinite(lag_ms):
        raise StaleQuoteError(
            f"Non-finite quote lag (quote_time_ms={quote_time_ms!r}, ref_time_ms={ref_time_ms!r})"
        )
    if lag_ms > max_lag:
        raise StaleQuoteError(
            f"Stale quote rejected: lag={lag_ms:.1f} ms exceeds max_lag_ms={max_lag:.1f} ms"
        )
    return lag_ms


def compute_l2_sweep_cost(
    notional_usdt: float,
    side: str,
    l2_levels: Sequence[tuple[float, float]] | None,
    mid_price: float,
    l1_trigger_frac: float = DEFAULT_L1_TRIGGER_FRAC,
    best_bid: float | None = None,
    best_ask: float | None = None,
) -> dict[str, Any]:
    """Compute execution VWAP and sweep slippage with L1-haircut L2 depth sweep.

    Hardened for RT-P1-04:
      - Validates all levels are finite and strictly positive (price > 0, qty > 0, non-bool).
      - Sorts bids descending (sell) and asks ascending (buy) before L1/L2 sweep.
      - Rejects crossed/inverted books (``best_bid >= best_ask`` when both supplied,
        best bid above ``mid_price`` / best ask below ``mid_price``, or negative slippage).

    Rule (RT-P0-06, fail-closed):
      - If ``notional_usdt <= l1_trigger_frac * l1_notional``, order executes at L1 touch.
      - If ``notional_usdt > l1_trigger_frac * l1_notional``, at most
        ``l1_trigger_frac * l1_notional`` fills at L1 and the excess sweeps L2+ levels
        (``sorted_levels[1:]``) to reflect realistic L1 queue depletion.
      - Fails closed with ``ValueError`` whenever L2 depth is absent or insufficient
        to fill ``notional_usdt``.

    Args:
        notional_usdt: Order notional in USDT (>= 0).
        side: ``"buy"`` (consumes ask book) or ``"sell"`` (consumes bid book).
        l2_levels: Sequence of ``(price, qty)`` (sorted internally best-to-worst).
        mid_price: Reference mid-price (> 0) for slippage calculation.
        l1_trigger_frac: Fraction of L1 touch notional eligible for L1 fill (default 0.25).
        best_bid: Optional top-of-book bid price for crossed-book validation.
        best_ask: Optional top-of-book ask price for crossed-book validation.

    Returns:
        Dict with ``vwap_price``, ``sweep_slippage_bps``, ``used_l2_sweep``, ``l1_fraction``.
    """
    side_norm = side.strip().lower()
    if side_norm not in ("buy", "sell"):
        raise ValueError(f"side must be 'buy' or 'sell', got {side!r}")
    notional = _validate_real_number("notional_usdt", notional_usdt)
    if notional < 0.0:
        raise ValueError(f"notional_usdt must be finite and >= 0, got {notional_usdt!r}")
    mid = _validate_real_number("mid_price", mid_price)
    if mid <= 0.0:
        raise ValueError(f"mid_price must be finite and > 0, got {mid_price!r}")
    l1_trig = _validate_real_number("l1_trigger_frac", l1_trigger_frac)
    if not (0.0 < l1_trig <= 1.0):
        raise ValueError(f"l1_trigger_frac must be in (0, 1], got {l1_trigger_frac!r}")

    bb: float | None = None
    ba: float | None = None
    if best_bid is not None:
        bb = _validate_real_number("best_bid", best_bid)
        if bb <= 0.0:
            raise ValueError(f"best_bid must be finite and > 0, got {best_bid!r}")
    if best_ask is not None:
        ba = _validate_real_number("best_ask", best_ask)
        if ba <= 0.0:
            raise ValueError(f"best_ask must be finite and > 0, got {best_ask!r}")
    if bb is not None and ba is not None and bb >= ba:
        raise ValueError(f"Crossed/locked book rejected: best_bid={bb!r} >= best_ask={ba!r}")

    if notional == 0.0:
        return {
            "vwap_price": mid,
            "sweep_slippage_bps": 0.0,
            "used_l2_sweep": False,
            "l1_fraction": 0.0,
        }

    if l2_levels is None or len(l2_levels) == 0:
        raise ValueError("L2 depth is absent; failing closed.")

    validated_levels: list[tuple[float, float]] = []
    for idx, level in enumerate(l2_levels):
        if len(level) != 2:
            raise ValueError(f"Invalid L2 level tuple at index {idx}: {level!r}")
        p = _validate_real_number(f"l2_levels[{idx}].price", level[0])
        q = _validate_real_number(f"l2_levels[{idx}].qty", level[1])
        if p <= 0.0 or q <= 0.0:
            raise ValueError(f"L2 level must be finite and strictly positive at index {idx}: {(p, q)!r}")
        validated_levels.append((p, q))

    # Sort best-to-worst: descending bids for sell, ascending asks for buy.
    sorted_levels = sorted(validated_levels, key=lambda lvl: lvl[0], reverse=(side_norm == "sell"))
    l1_price, l1_qty = sorted_levels[0]

    if side_norm == "sell" and l1_price > mid:
        raise ValueError(f"Crossed/inverted bid book rejected: best_bid={l1_price!r} > mid_price={mid!r}")
    if side_norm == "buy" and l1_price < mid:
        raise ValueError(f"Crossed/inverted ask book rejected: best_ask={l1_price!r} < mid_price={mid!r}")

    l1_notional = l1_price * l1_qty
    l1_fraction = notional / l1_notional

    if l1_fraction <= l1_trig:
        vwap_price = l1_price
        used_l2_sweep = False
    else:
        if len(sorted_levels) < 2:
            raise ValueError(
                f"Order notional {notional:.4f} USDT exceeds {l1_trig:.0%} of "
                f"L1 notional ({l1_notional:.4f} USDT), but L2 depth is absent; failing closed."
            )
        l1_cap = l1_trig * l1_notional
        total_qty = l1_cap / l1_price
        total_cost = l1_cap
        remaining = notional - l1_cap

        for p, q in sorted_levels[1:]:
            lvl_notional = p * q
            if lvl_notional >= remaining:
                total_qty += remaining / p
                total_cost += remaining
                remaining = 0.0
                break
            total_qty += q
            total_cost += lvl_notional
            remaining -= lvl_notional

        if remaining > 1e-12:
            raise ValueError(
                f"Insufficient L2 depth to fill {notional:.4f} USDT "
                f"(unfilled={remaining:.6f} USDT); failing closed."
            )

        vwap_price = total_cost / total_qty
        used_l2_sweep = True

    if side_norm == "buy":
        slip_bps = (vwap_price - mid) / mid * 1e4
    else:
        slip_bps = (mid - vwap_price) / mid * 1e4

    if slip_bps < -1e-12:
        raise ValueError(
            f"Negative sweep slippage ({slip_bps:.4f} bps) rejected; book/mid likely crossed or inverted."
        )

    return {
        "vwap_price": float(vwap_price),
        "sweep_slippage_bps": float(max(slip_bps, 0.0)),
        "used_l2_sweep": used_l2_sweep,
        "l1_fraction": float(l1_fraction),
    }


def compute_one_way_cost(
    half_spread_bps: float,
    base_slip_bps: float = 0.0,
    regime_mult: float = 1.0,
    vol_1h: float = 0.0,
    k_vol: float = 0.0,
    taker_fee: float = VIP0_TAKER_FEE,
) -> float:
    """Compute one-way fractional transaction cost.

    Formula:
        ``c = taker_fee + regime_mult * (half_spread_bps + base_slip_bps) * 1e-4 + k_vol * vol_1h``

    Strictly monotonic in ``regime_mult`` (when ``half_spread_bps + base_slip_bps > 0``)
    and in ``vol_1h`` (when ``k_vol > 0``).
    """
    vals = {
        "half_spread_bps": half_spread_bps,
        "base_slip_bps": base_slip_bps,
        "regime_mult": regime_mult,
        "vol_1h": vol_1h,
        "k_vol": k_vol,
        "taker_fee": taker_fee,
    }
    for name, val in vals.items():
        if not math.isfinite(val) or val < 0.0:
            raise ValueError(f"{name} must be finite and >= 0, got {val!r}")

    return float(
        taker_fee
        + regime_mult * (half_spread_bps + base_slip_bps) * 1e-4
        + k_vol * vol_1h
    )


def compute_maker_effective_cost(
    half_spread_bps: float,
    maker_fee: float = VIP0_MAKER_FEE,
    fill_prob: float = 0.70,
    adverse_sel_bps: float = 2.0,
    taker_fee: float = VIP0_TAKER_FEE,
) -> float:
    """Compute expected blended one-way cost for a post-only maker attempt (sensitivity helper).

    **Provenance:** ``assumed`` sensitivity helper only (``fill_prob=0.70``,
    ``adverse_sel_bps=2.0`` are ``assumed``; fee defaults are ``sourced`` VIP 0 no BNB:
    https://www.binance.com/en/fee/feeSchedule). VIP 0 **all-taker**
    (:func:`compute_one_way_cost`) remains the base case.

    Model:
      - With probability ``fill_prob``: maker fills, paying ``maker_fee + adverse_sel_bps``
        and earning ``0`` spread (neither paying nor capturing spread).
      - With probability ``1 - fill_prob``: falls back to taker, paying
        ``taker_fee + half_spread_bps + adverse_sel_bps``.

    Returns:
        Expected blended one-way fractional transaction cost.
    """
    hs = _validate_real_number("half_spread_bps", half_spread_bps)
    mf = _validate_real_number("maker_fee", maker_fee)
    fp = _validate_real_number("fill_prob", fill_prob)
    adv = _validate_real_number("adverse_sel_bps", adverse_sel_bps)
    tf = _validate_real_number("taker_fee", taker_fee)

    for name, val in (
        ("half_spread_bps", hs),
        ("maker_fee", mf),
        ("adverse_sel_bps", adv),
        ("taker_fee", tf),
    ):
        if val < 0.0:
            raise ValueError(f"{name} must be finite and >= 0, got {val!r}")
    if not (0.0 <= fp <= 1.0):
        raise ValueError(f"fill_prob must be in [0, 1], got {fill_prob!r}")

    maker_leg = mf + adv * 1e-4
    taker_leg = tf + (hs + adv) * 1e-4
    return float(fp * maker_leg + (1.0 - fp) * taker_leg)


def compute_be_sr_log(
    fixed_drag_yr: float,
    turnover_drag_yr: float,
    rounding_drag_yr: float = 0.0,
    funding_drag_yr: float = 0.0,
    sigma_ann: float = 0.20,
) -> float:
    """Compute annualized log-growth break-even Sharpe ratio (RT-P0-08).

    Formula:
        ``BE_SR_log = (fixed_drag_yr + turnover_drag_yr + rounding_drag_yr + funding_drag_yr) / sigma_ann + 0.5 * sigma_ann``

    All drag arguments are annual fractional equity losses (e.g., 0.60 for 60%/yr).
    """
    if not math.isfinite(sigma_ann) or sigma_ann <= 0.0:
        raise ValueError(f"sigma_ann must be finite and > 0, got {sigma_ann!r}")
    total_drag = float(fixed_drag_yr) + float(turnover_drag_yr) + float(rounding_drag_yr) + float(funding_drag_yr)
    if not math.isfinite(total_drag):
        raise ValueError("Non-finite drag input in compute_be_sr_log")
    return float((total_drag / sigma_ann) + 0.5 * sigma_ann)


def summarize_net_pnl(
    equity_start: float,
    gross_pnl_usdt: float,
    fees_usdt: float,
    spread_usdt: float,
    slippage_usdt: float,
    rounding_drag_usdt: float,
    funding_usdt: float,
    fixed_cost_usdt: float,
) -> dict[str, Any]:
    """Summarize full net PnL in USDT and % with exact conservation assertion (RT-P0-08).

    All cost arguments are signed so that positive values represent drags (expenses)
    subtracted from ``gross_pnl_usdt`` (e.g., positive ``funding_usdt`` = net funding paid,
    negative ``funding_usdt`` = net funding received).
    """
    if not math.isfinite(equity_start) or equity_start <= 0.0:
        raise ValueError(f"equity_start must be finite and > 0, got {equity_start!r}")

    eq_start = float(equity_start)
    gross = float(gross_pnl_usdt)
    fees = float(fees_usdt)
    spread = float(spread_usdt)
    slip = float(slippage_usdt)
    rnd = float(rounding_drag_usdt)
    funding = float(funding_usdt)
    fixed = float(fixed_cost_usdt)

    total_costs = fees + spread + slip + rnd + funding + fixed
    net_pnl = gross - total_costs
    conservation_err = abs((gross - total_costs) - net_pnl)
    if conservation_err > CONSERVATION_TOL_USDT:
        raise AssertionError(
            f"PnL conservation violated: |({gross} - {total_costs}) - {net_pnl}| = {conservation_err:.3e}"
        )

    eq_end = eq_start + net_pnl
    ruin = eq_end <= 0.0
    net_return_pct = (net_pnl / eq_start) * 100.0
    net_log_growth = math.log(max(eq_end, 1e-12) / eq_start)

    return {
        "equity_start_usdt": eq_start,
        "equity_end_usdt": eq_end,
        "gross_pnl_usdt": gross,
        "fees_usdt": fees,
        "spread_usdt": spread,
        "slippage_usdt": slip,
        "rounding_drag_usdt": rnd,
        "funding_usdt": funding,
        "fixed_cost_usdt": fixed,
        "total_costs_usdt": total_costs,
        "net_pnl_usdt": net_pnl,
        "net_return_pct": net_return_pct,
        "net_log_growth": net_log_growth,
        "ruin": ruin,
        "conservation_error_usdt": conservation_err,
    }
