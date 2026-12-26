"""Exact Decimal ROUND_FLOOR order quantization enforcing Binance filters & G_max cap."""

from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, ROUND_CEILING, ROUND_FLOOR
from typing import Any, Mapping, Sequence

import numpy as np


def _to_decimal(value: Decimal | int | float | str) -> Decimal:
    if isinstance(value, Decimal):
        d = value
    elif isinstance(value, (bool,)):
        raise ValueError(f"Boolean value is not valid for Decimal conversion: {value!r}")
    elif isinstance(value, (float, np.floating)):
        fv = float(value)
        if not math.isfinite(fv):
            raise ValueError(f"Non-finite value passed to rounding: {value!r}")
        d = Decimal(str(fv))
    else:
        try:
            d = Decimal(str(value))
        except InvalidOperation as exc:
            raise ValueError(f"Invalid numeric value passed to rounding: {value!r}") from exc
    if not d.is_finite():
        raise ValueError(f"Non-finite Decimal passed to rounding: {value!r}")
    return d


@dataclass(frozen=True)
class SymbolSpec:
    """Binance USDT-M perpetual filter specification for exact lot/notional rounding."""

    symbol: str
    min_notional: float = 5.0
    lot_step: float = 0.001
    mkt_lot_step: float = 0.001
    lot_min_qty: float = 0.001
    mkt_lot_min_qty: float = 0.001

    def to_mapping(self) -> dict[str, float]:
        return {
            "min_notional": self.min_notional,
            "lot_step": self.lot_step,
            "mkt_lot_step": self.mkt_lot_step,
            "lot_min_qty": self.lot_min_qty,
            "mkt_lot_min_qty": self.mkt_lot_min_qty,
        }


def _effective_step(lot_step: Decimal, mkt_lot_step: Decimal) -> Decimal:
    a = lot_step if lot_step > 0 else mkt_lot_step
    b = mkt_lot_step if mkt_lot_step > 0 else lot_step
    if a <= 0:
        raise ValueError("Lot step size must be > 0.")
    return max(a, b)


def _round_up_to_step(val: Decimal, step: Decimal) -> Decimal:
    if val <= 0:
        return Decimal("0")
    return (val / step).to_integral_value(rounding=ROUND_CEILING) * step


def round_order_decimal(
    target_notional_usdt: Decimal | float,
    price: Decimal | float,
    min_notional: Decimal | float,
    lot_step: Decimal | float,
    mkt_lot_step: Decimal | float | None = None,
    lot_min_qty: Decimal | float = 0.0,
    mkt_lot_min_qty: Decimal | float | None = None,
) -> dict[str, Any]:
    """Quantize a single order notional using exact ``Decimal`` ``ROUND_FLOOR``."""
    t_not = _to_decimal(target_notional_usdt)
    px = _to_decimal(price)
    if px <= 0:
        raise ValueError(f"price must be > 0, got {price!r}")
    min_n = _to_decimal(min_notional)
    l_step = _to_decimal(lot_step)
    m_step = _to_decimal(mkt_lot_step) if mkt_lot_step is not None else l_step
    eff_step = _effective_step(l_step, m_step)
    l_min = _to_decimal(lot_min_qty)
    m_min = _to_decimal(mkt_lot_min_qty) if mkt_lot_min_qty is not None else l_min
    eff_min_qty = max(l_min, m_min, eff_step)

    if t_not == 0:
        return {
            "qty_exec": Decimal("0"),
            "notional_exec": 0.0,
            "rejected": False,
            "floor_error_pct": 0.0,
            "effective_step": eff_step,
            "effective_min_qty": eff_min_qty,
        }

    sign = -1 if t_not < 0 else 1
    abs_target = abs(t_not)
    raw_qty = abs_target / px
    q_floor = (raw_qty / eff_step).to_integral_value(rounding=ROUND_FLOOR) * eff_step

    if q_floor <= 0 or q_floor < eff_min_qty or (q_floor * px) < min_n:
        return {
            "qty_exec": Decimal("0"),
            "notional_exec": 0.0,
            "rejected": True,
            "floor_error_pct": 100.0,
            "effective_step": eff_step,
            "effective_min_qty": eff_min_qty,
        }

    exec_notional = q_floor * px
    err_pct = float(((abs_target - exec_notional) / abs_target) * Decimal("100"))
    return {
        "qty_exec": -q_floor if sign < 0 else q_floor,
        "notional_exec": float(-exec_notional if sign < 0 else exec_notional),
        "rejected": False,
        "floor_error_pct": err_pct,
        "effective_step": eff_step,
        "effective_min_qty": eff_min_qty,
    }


def min_valid_order_usdt(price: float, spec: SymbolSpec | Mapping[str, Any]) -> float:
    """Compute exact quantized minimum valid Binance USDT-M order notional."""
    sp = spec.to_mapping() if isinstance(spec, SymbolSpec) else spec
    px = _to_decimal(price)
    eff_step = _effective_step(_to_decimal(sp["lot_step"]), _to_decimal(sp.get("mkt_lot_step", sp["lot_step"])))
    eff_min_qty = max(_to_decimal(sp["lot_min_qty"]), _to_decimal(sp.get("mkt_lot_min_qty", sp["lot_min_qty"])), eff_step)
    q_not = _round_up_to_step(_to_decimal(sp["min_notional"]) / px, eff_step)
    return float(max(eff_min_qty, q_not) * px)


def round_portfolio_gmax(
    target_notionals_usdt: np.ndarray,
    equity_usdt: float,
    g_max: float,
    prices: Sequence[float],
    specs: Sequence[SymbolSpec | Mapping[str, Any]],
) -> dict[str, Any]:
    """Quantize portfolio notionals enforcing strict ``gross <= g_max * equity``."""
    n = len(target_notionals_usdt)
    if n == 0:
        return {"orders": [], "qtys": [], "gross_notional_usdt": 0.0, "gross_ratio": 0.0, "num_rejected": 0}
    d_eq = _to_decimal(equity_usdt)
    d_cap = _to_decimal(g_max) * d_eq

    orders: list[dict[str, Any]] = []
    d_prices: list[Decimal] = []
    spec_dicts: list[dict[str, Any]] = []
    abs_targets: list[Decimal] = []
    for i in range(n):
        p = _to_decimal(prices[i])
        d_prices.append(p)
        sp = specs[i].to_mapping() if isinstance(specs[i], SymbolSpec) else dict(specs[i])
        spec_dicts.append(sp)
        t_not = _to_decimal(float(target_notionals_usdt[i]))
        abs_targets.append(abs(t_not))
        orders.append(
            round_order_decimal(
                target_notional_usdt=t_not,
                price=p,
                min_notional=sp["min_notional"],
                lot_step=sp["lot_step"],
                mkt_lot_step=sp.get("mkt_lot_step", sp["lot_step"]),
                lot_min_qty=sp["lot_min_qty"],
                mkt_lot_min_qty=sp.get("mkt_lot_min_qty", sp["lot_min_qty"]),
            )
        )

    def _gross_dec() -> Decimal:
        return sum((abs(o["qty_exec"]) * p for o, p in zip(orders, d_prices)), Decimal("0"))

    gross = _gross_dec()
    while gross > d_cap:
        active = [i for i, o in enumerate(orders) if o["qty_exec"] != 0]
        if not active:
            break
        idx = max(active, key=lambda i: abs(orders[i]["qty_exec"]) * d_prices[i])
        o = orders[idx]
        step = o["effective_step"]
        min_qty = o["effective_min_qty"]
        min_not = _to_decimal(spec_dicts[idx]["min_notional"])
        px = d_prices[idx]
        sign = -1 if o["qty_exec"] < 0 else 1
        excess = gross - d_cap
        unit = step * px
        if unit <= 0:
            raise ValueError(f"Non-positive step notional unit at index {idx}: {unit}")
        # Fast exact-equivalent jump toward the second-largest active notional (RT-SRC-13)
        n_needed = (excess / unit).to_integral_value(rounding=ROUND_CEILING)
        if n_needed < 1:
            n_needed = Decimal("1")
        max_not = abs(o["qty_exec"]) * px
        others = [abs(orders[i]["qty_exec"]) * d_prices[i] for i in active if i != idx]
        if others:
            second_not = max(others)
            if max_not > second_not:
                n_to_tie = ((max_not - second_not) / unit).to_integral_value(rounding=ROUND_FLOOR) + Decimal("1")
                n_drop = min(n_needed, n_to_tie)
            else:
                n_drop = Decimal("1")
        else:
            n_drop = n_needed
        new_abs = abs(o["qty_exec"]) - n_drop * step
        if new_abs <= 0 or new_abs < min_qty or new_abs * px < min_not:
            o["qty_exec"] = Decimal("0")
            o["notional_exec"] = 0.0
            o["rejected"] = True
            o["floor_error_pct"] = 100.0
        else:
            o["qty_exec"] = -new_abs if sign < 0 else new_abs
            new_not = new_abs * px
            o["notional_exec"] = float(o["qty_exec"] * px)
            o["floor_error_pct"] = (
                float(((abs_targets[idx] - new_not) / abs_targets[idx]) * Decimal("100"))
                if abs_targets[idx] > 0
                else 0.0
            )
        gross = _gross_dec()

    gross_f = float(gross)
    return {
        "orders": orders,
        "qtys": [o["qty_exec"] for o in orders],
        "gross_notional_usdt": gross_f,
        "gross_ratio": gross_f / float(equity_usdt) if equity_usdt > 0.0 else 0.0,
        "num_rejected": sum(1 for o in orders if o["rejected"]),
    }
