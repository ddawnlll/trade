"""Portfolio construction, exact Decimal rounding, and external risk-breaker module.

Implements:
  - Monograph Sec 5.2 steps 1-3: quantile non-crossing, expected net edge (e_t),
    dispersion risk (s_t), target (a_tilde), no-trade band (b_t), clipped band step (a_t).
  - Monograph Sec 5.3: causal shrinkage covariance Sigma_t and minimal m_t >= 1 solver
    enforcing (1/N) * sqrt(a_t(m)^T Sigma_t a_t(m)) <= sigma_target.
  - RT-P0-07: Exact decimal.Decimal ROUND_FLOOR quantization respecting MIN_NOTIONAL,
    effective stepSize, effective minQty, and hard post-rounding <= 1.0x gross exposure.
  - Invariant 4.8: External DailyLossBreaker (25% UTC intraday equity drawdown halt)
    strictly outside any model.
"""

from __future__ import annotations

import math
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
from typing import Any, Mapping, Sequence

import numpy as np

OMEGA: np.ndarray = np.array([0.06, 0.115, 0.20, 0.25, 0.20, 0.115, 0.06], dtype=np.float64)
MS_PER_UTC_DAY: int = 86_400_000


def _to_decimal(value: Decimal | int | float | str) -> Decimal:
    if isinstance(value, Decimal):
        return value
    return Decimal(str(value))


def enforce_non_crossing(quantiles: np.ndarray) -> np.ndarray:
    """Enforce monotonic non-decreasing quantiles q_02 <= q_10 <= ... <= q_98.

    Args:
        quantiles: Array of shape ``(..., 7)``.

    Returns:
        Float64 array of identical shape with non-decreasing last axis.
    """
    arr = np.asarray(quantiles, dtype=np.float64)
    if arr.ndim < 1 or arr.shape[-1] != 7:
        raise ValueError(f"Expected quantiles last axis == 7, got shape {arr.shape}")
    return np.sort(arr, axis=-1)


def compute_expected_return_and_risk(
    quantiles: np.ndarray,
    sigma_1h: np.ndarray | float,
    expected_funding: np.ndarray,
    horizons: Sequence[float] = (1, 4, 24),
    w_h: Sequence[float] = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-coin expected hourly net edge ``e_t`` and risk ``s_t`` (Monograph Sec 5.2).

    Args:
        quantiles: Array of shape ``(N, H_count, 7)``.
        sigma_1h: Array of shape ``(N,)`` (or scalar) of hourly volatilities.
        expected_funding: Array of shape ``(N, H_count)`` of total expected funding ``F_{t,h}``.
        horizons: Sequence of forecast horizons in hours (default ``(1, 4, 24)``).
        w_h: Non-negative horizon weights summing to 1.

    Returns:
        Tuple ``(e_t, s_t)`` each of shape ``(N,)``.
    """
    q = enforce_non_crossing(quantiles)
    if q.ndim != 3:
        raise ValueError(f"quantiles must have shape (N, len(horizons), 7), got {q.shape}")
    n_assets, n_horizons, _ = q.shape

    h = np.asarray(horizons, dtype=np.float64)
    w = np.asarray(w_h, dtype=np.float64)
    if h.shape != (n_horizons,) or np.any(h <= 0.0):
        raise ValueError(f"horizons must be positive length {n_horizons}, got {horizons!r}")
    if w.shape != (n_horizons,) or np.any(w < 0.0) or not np.isclose(w.sum(), 1.0, atol=1e-6):
        raise ValueError(f"w_h must be non-negative length {n_horizons} summing to 1, got {w_h!r}")

    sigma = np.broadcast_to(np.asarray(sigma_1h, dtype=np.float64), (n_assets,)).copy()
    funding = np.asarray(expected_funding, dtype=np.float64)
    if funding.shape != (n_assets, n_horizons):
        raise ValueError(f"expected_funding must have shape {(n_assets, n_horizons)}, got {funding.shape}")

    # Step 1: mu_{t,h} = sigma_t * sqrt(h) * sum_k omega_k * q_{t,h}^{tau_k}
    q_mean = np.einsum("ijk,k->ij", q, OMEGA)  # (N, H)
    mu = sigma[:, None] * np.sqrt(h)[None, :] * q_mean  # (N, H)

    # Step 2: e_t and s_t
    e_t = np.sum(w[None, :] * ((mu - funding) / h[None, :]), axis=1)
    # tau index 5 = 0.90, index 1 = 0.10
    iqr_80 = (q[:, :, 5] - q[:, :, 1]) / 2.56
    s_t = sigma * np.sum(w[None, :] * iqr_80, axis=1)
    return e_t, s_t


def shrinkage_cov(
    returns_window: np.ndarray,
    shrink: float = 0.5,
    eps: float = 1e-10,
) -> np.ndarray:
    """Compute causal diagonal-shrinkage covariance matrix guaranteed PD.

    Args:
        returns_window: 2D array of shape ``(W, N)`` with ``W >= 2``.
        shrink: Shrinkage intensity toward sample diagonal in ``[0, 1]``.
        eps: Minimum eigenvalue floor for strict positive definiteness.

    Returns:
        Symmetric strictly positive-definite matrix of shape ``(N, N)``.
    """
    r = np.asarray(returns_window, dtype=np.float64)
    if r.ndim != 2 or r.shape[0] < 2 or r.shape[1] < 1:
        raise ValueError(f"returns_window must have shape (W>=2, N>=1), got {r.shape}")
    if not (0.0 <= shrink <= 1.0):
        raise ValueError(f"shrink must be in [0, 1], got {shrink!r}")
    if not np.all(np.isfinite(r)):
        raise ValueError("returns_window contains non-finite values")
    if eps <= 0.0:
        raise ValueError(f"eps must be > 0, got {eps!r}")

    sample_cov = np.cov(r, rowvar=False, ddof=1)
    sample_cov = np.atleast_2d(sample_cov).astype(np.float64, copy=False)
    diag_target = np.diag(np.diag(sample_cov))
    cov = (1.0 - shrink) * sample_cov + shrink * diag_target
    cov = 0.5 * (cov + cov.T)

    min_eig = float(np.linalg.eigvalsh(cov)[0])
    if min_eig < eps:
        cov = cov + (eps - min_eig) * np.eye(cov.shape[0], dtype=np.float64)
    return cov


def solve_portfolio_positions(
    e_t: np.ndarray,
    s_t: np.ndarray,
    a_prev: np.ndarray,
    c_t: np.ndarray | float,
    cov_t: np.ndarray,
    sigma_target: float,
    gamma: float,
    H: float,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Solve Monograph Sec 5.2 step 3 + Sec 5.3 minimal ``m_t >= 1`` risk-capped rule.

    Coins with ``s_t <= 0`` (or non-finite ``s_t`` / ``e_t``) safely receive target ``0``
    and position ``0`` with no division by zero.

    Args:
        e_t: Expected hourly net edge per coin, shape ``(N,)``.
        s_t: Risk dispersion per coin, shape ``(N,)``.
        a_prev: Previous positions in ``[-1, 1]``, shape ``(N,)``.
        c_t: One-way cost fraction per coin, shape ``(N,)`` or scalar.
        cov_t: Strictly positive-definite covariance matrix, shape ``(N, N)``.
        sigma_target: Target portfolio volatility per bar (same time unit as ``cov_t``).
        gamma: Risk-aversion parameter (> 0).
        H: Effective holding period (> 0).

    Returns:
        Tuple ``(a_t, m_t, a_tilde_m)`` where ``a_t`` and ``a_tilde_m`` have shape ``(N,)``
        and ``m_t >= 1.0``.
    """
    e = np.asarray(e_t, dtype=np.float64)
    s = np.asarray(s_t, dtype=np.float64)
    ap = np.asarray(a_prev, dtype=np.float64)
    if e.ndim != 1 or s.shape != e.shape or ap.shape != e.shape:
        raise ValueError(f"Incompatible shapes: e={e.shape}, s={s.shape}, a_prev={ap.shape}")
    n_assets = e.shape[0]
    if n_assets == 0:
        raise ValueError("Empty asset vector")

    c = np.broadcast_to(np.asarray(c_t, dtype=np.float64), (n_assets,)).copy()
    cov = np.asarray(cov_t, dtype=np.float64)
    if cov.shape != (n_assets, n_assets):
        raise ValueError(f"cov_t must have shape {(n_assets, n_assets)}, got {cov.shape}")
    if not math.isfinite(sigma_target) or sigma_target <= 0.0:
        raise ValueError(f"sigma_target must be finite and > 0, got {sigma_target!r}")
    if not math.isfinite(gamma) or gamma <= 0.0:
        raise ValueError(f"gamma must be finite and > 0, got {gamma!r}")
    if not math.isfinite(H) or H <= 0.0:
        raise ValueError(f"H must be finite and > 0, got {H!r}")

    valid = np.isfinite(s) & (s > 0.0) & np.isfinite(e) & np.isfinite(c) & (c >= 0.0)
    s_sq = np.where(valid, s * s, 1.0)

    def _eval(m: float) -> tuple[np.ndarray, np.ndarray, float]:
        denom = m * gamma * s_sq
        a_tilde = np.zeros(n_assets, dtype=np.float64)
        b = np.zeros(n_assets, dtype=np.float64)
        a_out = np.zeros(n_assets, dtype=np.float64)

        if np.any(valid):
            at_v = e[valid] / denom[valid]
            b_v = c[valid] / (denom[valid] * H)
            diff = at_v - ap[valid]
            step = np.sign(diff) * np.maximum(np.abs(diff) - b_v, 0.0)
            a_v = np.clip(ap[valid] + step, -1.0, 1.0)

            a_tilde[valid] = at_v
            b[valid] = b_v
            a_out[valid] = a_v

        var_port = float(a_out @ cov @ a_out)
        vol_port = math.sqrt(max(var_port, 0.0)) / n_assets
        return a_out, a_tilde, vol_port

    a1, at1, vol1 = _eval(1.0)
    if vol1 <= sigma_target + 1e-9:
        return a1, 1.0, at1

    # Bracket minimal feasible m >= 1.0 via doubling
    lo = 1.0
    hi = 2.0
    max_m = 1e16
    a_hi, at_hi, vol_hi = _eval(hi)
    while vol_hi > sigma_target + 1e-9 and hi < max_m:
        lo = hi
        hi *= 2.0
        a_hi, at_hi, vol_hi = _eval(hi)

    if vol_hi > sigma_target + 1e-9:
        # Infeasible within max_m (degenerate inputs) — return most shrunk solution.
        return a_hi, hi, at_hi

    # Log-space bisection to locate minimal m >= 1.0 satisfying risk cap
    for _ in range(80):
        mid = math.sqrt(lo * hi)
        a_mid, at_mid, vol_mid = _eval(mid)
        if vol_mid <= sigma_target + 1e-9:
            hi = mid
            a_hi, at_hi, vol_hi = a_mid, at_mid, vol_mid
        else:
            lo = mid
        if (hi - lo) <= 1e-12 * max(1.0, hi):
            break

    return a_hi, float(hi), at_hi


def round_order_decimal(
    target_notional_usdt: Decimal | float | str,
    price: Decimal | float | str,
    min_notional: Decimal | float | str,
    lot_step: Decimal | float | str,
    mkt_lot_step: Decimal | float | str,
    lot_min_qty: Decimal | float | str,
    mkt_lot_min_qty: Decimal | float | str,
) -> dict[str, Any]:
    """Quantize a target notional order using exact ``decimal.Decimal`` ``ROUND_FLOOR``.

    Enforces:
      - ``effective_step = max(lot_step, mkt_lot_step)``
      - ``effective_min_qty = max(lot_min_qty, mkt_lot_min_qty)``
      - ``smallest_valid_order_usdt = max(effective_min_qty, ceil(min_notional / (effective_step * price)) * effective_step) * price``
        (with ``effective_min_qty`` also ceiled to ``effective_step`` grid)
      - Rejection (``qty_exec = Decimal('0')``) whenever quantized notional ``< min_notional``
        or quantized qty ``< effective_min_qty``.
    """
    d_target = _to_decimal(target_notional_usdt)
    d_price = _to_decimal(price)
    d_min_notional = _to_decimal(min_notional)
    d_lot_step = _to_decimal(lot_step)
    d_mkt_lot_step = _to_decimal(mkt_lot_step)
    d_lot_min_qty = _to_decimal(lot_min_qty)
    d_mkt_lot_min_qty = _to_decimal(mkt_lot_min_qty)

    if d_price <= 0:
        raise ValueError(f"price must be > 0, got {d_price}")
    effective_step = max(d_lot_step, d_mkt_lot_step)
    effective_min_qty = max(d_lot_min_qty, d_mkt_lot_min_qty)
    if effective_step <= 0:
        raise ValueError(f"effective_step must be > 0, got {effective_step}")
    if d_min_notional < 0 or effective_min_qty < 0:
        raise ValueError("min_notional and min_qty must be >= 0")

    step_notional = effective_step * d_price
    steps_for_min_notional = (d_min_notional / step_notional).to_integral_value(rounding=ROUND_CEILING)
    qty_for_min_notional = steps_for_min_notional * effective_step

    steps_for_min_qty = (effective_min_qty / effective_step).to_integral_value(rounding=ROUND_CEILING)
    qty_for_min_qty = steps_for_min_qty * effective_step

    smallest_valid_qty = max(qty_for_min_notional, qty_for_min_qty)
    smallest_valid_order_dec = smallest_valid_qty * d_price

    if d_target == 0:
        return {
            "qty_exec": Decimal("0"),
            "notional_exec": 0.0,
            "rejected": False,
            "smallest_valid_order_usdt": float(smallest_valid_order_dec),
            "floor_error_pct": 0.0,
            "effective_step": effective_step,
            "effective_min_qty": effective_min_qty,
        }

    sign = -1 if d_target < 0 else 1
    abs_target = abs(d_target)
    raw_steps = (abs_target / step_notional).to_integral_value(rounding=ROUND_FLOOR)
    qty_abs = raw_steps * effective_step
    notional_abs = qty_abs * d_price

    if qty_abs <= 0 or qty_abs < effective_min_qty or notional_abs < d_min_notional:
        return {
            "qty_exec": Decimal("0"),
            "notional_exec": 0.0,
            "rejected": True,
            "smallest_valid_order_usdt": float(smallest_valid_order_dec),
            "floor_error_pct": 100.0,
            "effective_step": effective_step,
            "effective_min_qty": effective_min_qty,
        }

    qty_exec = -qty_abs if sign < 0 else qty_abs
    notional_signed = qty_exec * d_price
    floor_err_pct = float(((abs_target - notional_abs) / abs_target) * Decimal("100"))

    return {
        "qty_exec": qty_exec,
        "notional_exec": float(notional_signed),
        "rejected": False,
        "smallest_valid_order_usdt": float(smallest_valid_order_dec),
        "floor_error_pct": floor_err_pct,
        "effective_step": effective_step,
        "effective_min_qty": effective_min_qty,
    }


def round_portfolio_no_leverage(
    a_t: np.ndarray,
    equity_usdt: float,
    prices: Sequence[Decimal | float | str],
    specs: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Convert target positions ``a_t`` to exact ``Decimal`` orders with ``<= 1.0x`` leverage.

    Each coin ``i`` targets ``a_t[i] * (equity_usdt / N)`` USDT. After exact ``ROUND_FLOOR``
    quantization, enforces total gross exposure ``sum(|qty_i| * price_i) / equity_usdt <= 1.0 + 1e-12``.
    """
    a = np.asarray(a_t, dtype=np.float64)
    n_assets = len(a)
    if n_assets == 0 or len(prices) != n_assets or len(specs) != n_assets:
        raise ValueError("a_t, prices, and specs must have identical non-zero length")
    if not math.isfinite(equity_usdt) or equity_usdt <= 0.0:
        raise ValueError(f"equity_usdt must be finite and > 0, got {equity_usdt!r}")

    d_equity = _to_decimal(equity_usdt)
    slot_dec = d_equity / Decimal(n_assets)

    orders: list[dict[str, Any]] = []
    d_prices: list[Decimal] = []
    abs_targets: list[Decimal] = []

    for i in range(n_assets):
        p = _to_decimal(prices[i])
        d_prices.append(p)
        sp = specs[i]
        lot_step = sp["lot_step"]
        mkt_lot_step = sp.get("mkt_lot_step", lot_step)
        lot_min_qty = sp["lot_min_qty"]
        mkt_lot_min_qty = sp.get("mkt_lot_min_qty", lot_min_qty)
        target_dec = _to_decimal(float(a[i])) * slot_dec
        abs_targets.append(abs(target_dec))

        res = round_order_decimal(
            target_notional_usdt=target_dec,
            price=p,
            min_notional=sp["min_notional"],
            lot_step=lot_step,
            mkt_lot_step=mkt_lot_step,
            lot_min_qty=lot_min_qty,
            mkt_lot_min_qty=mkt_lot_min_qty,
        )
        orders.append(res)

    # Defense-in-depth exact Decimal no-leverage cap (handles unclipped inputs)
    def _gross_dec() -> Decimal:
        return sum((abs(o["qty_exec"]) * p for o, p in zip(orders, d_prices)), Decimal("0"))

    gross = _gross_dec()
    while gross > d_equity:
        # Trim the largest active notional position by one effective step
        active_indices = [i for i, o in enumerate(orders) if o["qty_exec"] != 0]
        if not active_indices:
            break
        idx = max(active_indices, key=lambda i: abs(orders[i]["qty_exec"]) * d_prices[i])
        o = orders[idx]
        step = o["effective_step"]
        min_qty = o["effective_min_qty"]
        min_not = _to_decimal(specs[idx]["min_notional"])
        sign = -1 if o["qty_exec"] < 0 else 1
        new_abs = abs(o["qty_exec"]) - step
        if new_abs <= 0 or new_abs < min_qty or new_abs * d_prices[idx] < min_not:
            o["qty_exec"] = Decimal("0")
            o["notional_exec"] = 0.0
            o["rejected"] = True
            o["floor_error_pct"] = 100.0
        else:
            o["qty_exec"] = -new_abs if sign < 0 else new_abs
            new_notional_abs = new_abs * d_prices[idx]
            o["notional_exec"] = float(o["qty_exec"] * d_prices[idx])
            abs_t = abs_targets[idx]
            if abs_t > 0:
                o["floor_error_pct"] = float(((abs_t - new_notional_abs) / abs_t) * Decimal("100"))
            else:
                o["floor_error_pct"] = 0.0
        gross = _gross_dec()

    qtys = [o["qty_exec"] for o in orders]
    notionals = np.array([o["notional_exec"] for o in orders], dtype=np.float64)
    gross_float = float(gross)
    gross_ratio = gross_float / float(equity_usdt)

    return {
        "orders": orders,
        "qtys": qtys,
        "notionals": notionals,
        "gross_notional_usdt": gross_float,
        "gross_exposure_ratio": gross_ratio,
        "num_active": sum(1 for q in qtys if q != 0),
        "num_rejected": sum(1 for o in orders if o["rejected"]),
    }


class DailyLossBreaker:
    """External UTC daily-loss circuit breaker strictly outside any model (Invariant 4.8).

    Tracks UTC calendar day (``ts_ms // 86_400_000``) starting equity. Once intraday
    equity reaches ``<= day_start_equity * (1 - limit_frac)``, immediately halts trading
    (forcing zero exposure on all coins) for the remainder of the UTC day regardless of
    model signals.
    """

    def __init__(self, limit_frac: float = 0.25, manual_reset_required: bool = False) -> None:
        if not math.isfinite(limit_frac) or not (0.0 < limit_frac < 1.0):
            raise ValueError(f"limit_frac must be in (0, 1), got {limit_frac!r}")
        self.limit_frac: float = float(limit_frac)
        self.manual_reset_required: bool = bool(manual_reset_required)
        self.current_day_id: int | None = None
        self.day_start_equity: float | None = None
        self.halted_today: bool = False
        self.trip_events: list[dict[str, Any]] = []

    def reset_manual(self, new_equity: float | None = None) -> None:
        """Manually clear a halted state (used when ``manual_reset_required=True``)."""
        self.halted_today = False
        if new_equity is not None:
            if not math.isfinite(new_equity) or new_equity <= 0.0:
                raise ValueError(f"new_equity must be finite and > 0, got {new_equity!r}")
            self.day_start_equity = float(new_equity)

    def update(self, ts_ms: int, equity_usdt: float) -> bool:
        """Update breaker state with timestamp (ms) and current equity (USDT).

        Returns:
            ``True`` if trading is currently halted, ``False`` otherwise.
        """
        day_id = int(ts_ms) // MS_PER_UTC_DAY
        eq = float(equity_usdt)
        if not math.isfinite(eq):
            self.halted_today = True
            return True

        if self.current_day_id is None or day_id != self.current_day_id:
            self.current_day_id = day_id
            self.day_start_equity = eq
            if not self.manual_reset_required:
                self.halted_today = False

        if not self.halted_today and self.day_start_equity is not None:
            threshold = self.day_start_equity * (1.0 - self.limit_frac)
            if eq <= threshold:
                self.halted_today = True
                drawdown_frac = (self.day_start_equity - eq) / self.day_start_equity if self.day_start_equity > 0 else 1.0
                self.trip_events.append(
                    {
                        "day_id": day_id,
                        "ts_ms": int(ts_ms),
                        "day_start_equity": self.day_start_equity,
                        "trip_equity": eq,
                        "drawdown_frac": drawdown_frac,
                    }
                )
        return self.halted_today

    def apply(self, ts_ms: int, equity_usdt: float, proposed_positions: np.ndarray) -> np.ndarray:
        """Gate proposed positions through the external daily-loss circuit breaker."""
        halted = self.update(ts_ms, equity_usdt)
        pos = np.asarray(proposed_positions, dtype=np.float64)
        if halted:
            return np.zeros_like(pos, dtype=np.float64)
        return pos.copy()
