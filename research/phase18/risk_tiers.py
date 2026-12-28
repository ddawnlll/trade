"""Issue #17 risk tiers: volatility levels from the frozen K1 v2 daily returns.

Research only (no orders, no keys, nothing dated >= 2025-01-01).  No live or
paper setting is read or changed by this module: it studies the frozen
K1 v2 2x *research* series on panel_v3 and reports, for each target annual
volatility (24/36/48/72%), what median return / max drawdown / P(50% fall) /
P(ruin) a block-bootstrap future implies - including a margin, liquidation
and gross-cap model - plus a lower-Sharpe stress.

Two layers, kept strictly apart:

1. **Bootstrap layer (report only).**  The frozen K1 v2 hourly net returns
   (cost 1x) for 2022-2024 are aggregated to daily log returns, resampled
   with a 14-day circular block bootstrap, and scaled to each target vol.
   This answers "if the future looks like the past, what does this vol
   level cost?"  A *Sharpe haircut* scenario (estimated Sharpe 25% lower,
   drift of the daily log series re-centred, vol unchanged) answers
   "what if the edge is weaker than the backtest says?".

2. **Engine layer (one deterministic pass per tier).**  The same vol
   targets are run through the real backtest engine with a research-only
   preset (sigma_target scaled, g_max scaled so the gross cap never binds,
   daily-loss breaker off - the breaker is a paper/live control and would
   quietly truncate the very tail this report must show; this is disclosed
   in the JSON).  The engine then applies its own cross-margin MMR
   liquidation check, forced exits and rounding, so liquidation counts in
   these runs are measured, not assumed.  The engine's ``max_gross_hourly``
   is recorded as the *achieved* gross; the *cap* is the preset's ``g_max``.

Scaling convention for layer 1 (documented, no hidden knobs):

- ``lam = target / base_daily_vol * sqrt(365)``-equivalent: the daily log
  series is multiplied by ``target / realised_annual_vol(daily)`` where
  ``realised_annual_vol`` uses sqrt(365) on the daily series itself, so the
  scaling is internally consistent at daily frequency.
- Costs scale with lam as well: the bootstrapped daily *net* series already
  embeds 1x costs at lam=1; at lam>1 turnover and funding scale with the
  position size, so the log series is scaled whole (cost drag included).
  The 2x-cost series is reported alongside as a sensitivity (``cost2x``).
- Liquidation in layer 1: the engine's cross-margin rule is
  ``eq_mark <= maint, maint = sum(|notional_i| * mmr_i)`` (see
  ``check_cross_margin_liquidation``).  With the book held at gross
  ``G = notional/equity`` and blended mmr ``m``, ``maint = m*G*eq`` so
  liquidation needs ``eq_mark <= m*G*eq`` - impossible while ``m*G < 1``
  *at the same equity*.  The binding event is an adverse move *against a
  held book*: from the running peak, a uniform adverse move ``x`` (against
  the net direction, the conservative single-number bound) marks equity to
  ``eq_peak*(1 - G*x)`` with maintenance ``m*G*eq_peak`` (initial notional),
  so liquidation triggers at ``x >= (1 - m*G)/G``; the corresponding equity
  drawdown from peak is ``G*x = 1 - m*G``.  The layer-1 pathwise rule is
  therefore: liquidated if the pathwise drawdown from the running peak
  reaches ``1 - m*G`` (with ``G`` = the tier's *achieved peak* gross from
  the engine layer, falling back to the tier cap).  ``eq <= 0`` by
  compounding is total ruin and is counted too.
- The -25% daily-loss breaker and CPPI are *not* re-modelled in layer 1
  (they are engine/paper controls, disclosed); layer 2 measures the engine
  with the breaker disabled and the preset's own stops/CPPI as locked.

Definitions (12-month horizon, paths start at 1.0):

- ``median_return_pct``: median terminal return over bootstrap paths.
- ``median_max_dd_pct`` / ``p95_max_dd_pct``: median / 95th pct of the
  pathwise max drawdown.
- ``p_dd50_pct``: P(max drawdown >= 50%).
- ``p_ruin_liq_pct``: P(liquidation by the ``1 - mmr*G`` drawdown rule).
- ``p_ruin_total_pct``: P(equity <= 0 at any point, or liquidation).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

#: Blended Tier-1 maintenance margin (0.50% BTC/ETH, 1.00% alts) - we use the
#: conservative alt rate for the whole book in the bootstrap layer; the engine
#: layer uses the real per-symbol MMR.
MMR_BLEND: float = 0.010
HOURS_PER_DAY: int = 24
DAYS_PER_YEAR: float = 365.0
BOOT_BLOCK_DAYS: int = 14
BOOT_N_PATHS: int = 10_000
BOOT_SEED: int = 20261228
TIER_VOLS: tuple[float, ...] = (0.24, 0.36, 0.48, 0.72)
SHARPE_STRESS_FRAC: float = 0.75  # "Sharpe 25% below estimate" scenario
HORIZON_DAYS: int = 365


def daily_log_returns(hourly_r: np.ndarray) -> np.ndarray:
    """Aggregate hourly net returns to daily log returns (24h blocks)."""
    r = np.asarray(hourly_r, dtype=np.float64)
    if r.ndim != 1 or r.size < HOURS_PER_DAY or not np.all(np.isfinite(r)):
        raise ValueError("daily_log_returns: need a finite 1-D hourly series")
    if np.any(r <= -1.0):
        raise ValueError("daily_log_returns: hourly return <= -1 (equity would go non-positive)")
    n_days = r.size // HOURS_PER_DAY
    log_h = np.log1p(r[: n_days * HOURS_PER_DAY]).reshape(n_days, HOURS_PER_DAY)
    return log_h.sum(axis=1)


def realised_annual_vol_daily(daily_log: np.ndarray) -> float:
    """Annualised vol (sqrt(365)) of a daily log-return series."""
    d = np.asarray(daily_log, dtype=np.float64)
    if d.ndim != 1 or d.size < 2 or not np.all(np.isfinite(d)):
        raise ValueError("realised_annual_vol_daily: need a finite 1-D series with >= 2 points")
    sd = float(np.std(d, ddof=1))
    if sd <= 1e-15:
        raise ValueError("realised_annual_vol_daily: degenerate series (zero vol)")
    return sd * math.sqrt(DAYS_PER_YEAR)


def annualised_sharpe_daily(daily_log: np.ndarray) -> float:
    """Annualised Sharpe (sqrt(365)) of daily log returns, fail-closed on NaN."""
    d = np.asarray(daily_log, dtype=np.float64)
    if d.ndim != 1 or d.size < 2 or not np.all(np.isfinite(d)):
        return float("nan")
    sd = float(np.std(d, ddof=1))
    if sd <= 1e-15:
        return float("nan")
    return float(np.mean(d) / sd * math.sqrt(DAYS_PER_YEAR))


def _block_indices(rng: np.random.Generator, n: int, block: int, horizon: int) -> np.ndarray:
    """Circular block-bootstrap indices of length ``horizon`` from a length-n series."""
    n_blocks = int(math.ceil(horizon / block))
    starts = rng.integers(0, n, size=n_blocks)
    idx = (starts[:, None] + np.arange(block)[None, :]) % n
    return idx.ravel()[:horizon]


def _path_stats(paths_log: np.ndarray, *, mmr: float, gross: float) -> dict[str, float]:
    """Per-path terminal return, max DD, P(DD>=50%), ruin probabilities.

    ``paths_log`` is (n_paths, horizon) of daily log returns already scaled.
    Liquidation rule (see module docstring): liquidated if the pathwise
    drawdown from the running peak reaches ``1 - mmr * gross`` - i.e. the
    adverse move that marks equity down to the maintenance margin on the
    initial notional.  ``gross * mmr >= 1`` is immediate-liquidation
    territory (threshold <= 0: every path counts as liquidated).
    Total ruin also counts ``eq_t <= 0`` by compounding.
    """
    eq = np.exp(np.cumsum(paths_log, axis=1))
    eq = np.concatenate([np.ones((eq.shape[0], 1)), eq], axis=1)
    peak = np.maximum.accumulate(eq, axis=1)
    dd = 1.0 - eq / np.maximum(peak, 1e-300)
    max_dd = np.max(dd, axis=1)
    terminal = eq[:, -1] - 1.0
    # Liquidation: drawdown from running peak reaches 1 - mmr*gross.
    thr_dd = 1.0 - float(mmr) * float(gross)
    if thr_dd <= 0.0:
        liq = np.ones(eq.shape[0], dtype=bool)
    else:
        liq = max_dd >= thr_dd
    wiped = np.any(eq <= 0.0, axis=1)
    return {
        "median_return_pct": float(np.median(terminal) * 100.0),
        "p10_return_pct": float(np.percentile(terminal, 10) * 100.0),
        "p90_return_pct": float(np.percentile(terminal, 90) * 100.0),
        "median_max_dd_pct": float(np.median(max_dd) * 100.0),
        "p95_max_dd_pct": float(np.percentile(max_dd, 95) * 100.0),
        "p_dd50_pct": float(np.mean(max_dd >= 0.50) * 100.0),
        "p_ruin_liq_pct": float(np.mean(liq) * 100.0),
        "p_ruin_total_pct": float(np.mean(liq | wiped) * 100.0),
    }


@dataclass(frozen=True)
class TierSpec:
    vol_target: float
    g_max: float
    sigma_target: float


def tier_specs(base_vol: float, *, base_gmax: float = 2.0, base_sigma: float = 0.24) -> list[TierSpec]:
    """Map target vols to (g_max, sigma_target) by linear scaling from the base preset.

    The frozen preset is sigma_target=0.24, g_max=2.0.  A tier at vol ``v``
    scales both by ``v / 0.24`` so the gross cap scales with vol (and the
    engine's ``min(sigma/port_vol, g_max/gross)`` bind is unchanged in kind).
    """
    lam_ref = base_sigma
    out: list[TierSpec] = []
    for v in TIER_VOLS:
        k = v / lam_ref
        out.append(TierSpec(vol_target=float(v), g_max=float(base_gmax * k), sigma_target=float(base_sigma * k)))
    return out


def bootstrap_tier(
    daily_log: np.ndarray,
    *,
    vol_target: float,
    gross: float,
    n_paths: int = BOOT_N_PATHS,
    seed: int = BOOT_SEED,
    block_days: int = BOOT_BLOCK_DAYS,
    horizon_days: int = HORIZON_DAYS,
    sharpe_frac: float = 1.0,
    mmr: float = MMR_BLEND,
) -> dict[str, Any]:
    """Bootstrap one tier: scale daily log returns to ``vol_target`` and resample.

    ``sharpe_frac < 1`` is the stress scenario: the daily mean is re-centred
    so the annualised Sharpe becomes ``sharpe_frac * (realised Sharpe)`` at
    unchanged vol.  Implementation: ``mu' = sharpe_frac*mu`` on the centred
    series (vol unchanged), then scale to target.
    """
    d = np.asarray(daily_log, dtype=np.float64)
    if d.ndim != 1 or d.size < 30 or not np.all(np.isfinite(d)):
        raise ValueError("bootstrap_tier: need >= 30 finite daily log returns")
    base_vol = realised_annual_vol_daily(d)
    sd_d = float(np.std(d, ddof=1))
    mu_d = float(np.mean(d))
    if not (0.0 < sharpe_frac <= 1.0):
        raise ValueError("bootstrap_tier: sharpe_frac must be in (0, 1]")
    centred = d - mu_d
    stressed = centred + mu_d * float(sharpe_frac)
    lam = float(vol_target) / base_vol
    scaled = stressed * lam

    rng = np.random.default_rng(seed)
    # Draw all index paths first (same draws for every tier/stress if the
    # caller fixes seed and n - indices depend only on n/block/horizon/n_paths,
    # so tiers are paired).
    n = d.size
    n_blocks = int(math.ceil(horizon_days / block_days))
    starts = rng.integers(0, n, size=(n_paths, n_blocks))
    offs = np.arange(block_days)[None, None, :]
    idx_all = ((starts[:, :, None] + offs) % n).reshape(n_paths, n_blocks * block_days)[:, :horizon_days]
    paths = scaled[idx_all]
    stats = _path_stats(paths, mmr=mmr, gross=gross)
    sr_obs = annualised_sharpe_daily(scaled)
    return {
        "vol_target": float(vol_target),
        "vol_achieved_bootstrap_pct": float(np.std(paths, ddof=1) * math.sqrt(DAYS_PER_YEAR) * 100.0),
        "lam": float(lam),
        "gross_used": float(gross),
        "mmr_blend": float(mmr),
        "sharpe_frac": float(sharpe_frac),
        "sharpe_scaled_obs": float(sr_obs),
        **stats,
    }


def sharpe_stress_table(
    daily_log: np.ndarray,
    *,
    gross_by_tier: dict[float, float],
    n_paths: int = BOOT_N_PATHS,
    seed: int = BOOT_SEED,
) -> list[dict[str, Any]]:
    """For each tier, the base case and the Sharpe-25%-lower stress case."""
    rows: list[dict[str, Any]] = []
    for v in TIER_VOLS:
        g = gross_by_tier[float(v)]
        base = bootstrap_tier(daily_log, vol_target=v, gross=g, n_paths=n_paths, seed=seed, sharpe_frac=1.0)
        stress = bootstrap_tier(
            daily_log, vol_target=v, gross=g, n_paths=n_paths, seed=seed, sharpe_frac=SHARPE_STRESS_FRAC
        )
        rows.append({"vol_target": float(v), "gross_used": float(g), "base": base, "sharpe_minus25pct": stress})
    return rows


# ---------------------------------------------------------------------------
# Engine layer: deterministic per-tier runs on panel_v3 (research only)
# ---------------------------------------------------------------------------


def tier_strategy(spec: TierSpec) -> Any:
    """Research-only K1 v2 preset clone at this tier's (sigma_target, g_max).

    Only ``sigma_target`` and ``g_max`` change; signal family, stops, kappa_b
    and exec slice are the frozen preset's.  The name carries the vol target
    so results are never confused with a live/paper preset.
    """
    from trade.config import get_strategy_preset

    base = get_strategy_preset("k1v2_adaptive_carry_2x")
    return replace(
        base,
        name=f"risk_tier_{int(round(spec.vol_target * 100))}",
        sigma_target=float(spec.sigma_target),
        g_max=float(spec.g_max),
        description=(
            f"Issue #17 research-only risk tier at {spec.vol_target:.0%} vol "
            f"(sigma_target={spec.sigma_target:.2f}, g_max={spec.g_max:.1f}); "
            "not a paper/live preset."
        ),
    )


def run_engine_tiers(
    panel: Any,
    specs: list[TierSpec],
    *,
    years: tuple[int, ...] = (2022, 2023, 2024),
    disable_breaker: bool = True,
) -> dict[str, Any]:
    """Run each tier through the real engine per test year (fresh cash each year).

    The daily-loss breaker is disabled by default (``daily_loss_breaker_frac``
    set to 0.99, i.e. effectively never trips): the breaker is a paper/live
    tail-truncation control and would hide exactly the drawdown/liquidation
    behaviour this report must expose.  This is disclosed in the output JSON.
    Cross-margin MMR liquidation, forced exits and rounding stay fully on.
    """
    from trade.config import AccountConfig, BacktestConfig, CostConfig, RiskConfig
    from trade.data.splits import HOUR_MS, to_utc_ms
    from trade.engine.backtest import BacktestEngine

    def year_idx(year: int) -> tuple[int, int]:
        s_ms = to_utc_ms(f"{year}-01-01 00:00:00Z")
        e_ms = to_utc_ms(f"{year}-12-31 23:00:00Z")
        ts0 = int(panel.ts_ms[0])
        return (s_ms - ts0) // HOUR_MS, (e_ms - ts0) // HOUR_MS

    cutoff = to_utc_ms("2025-01-01 00:00:00Z")
    if int(np.asarray(panel.ts_ms).max()) >= cutoff:
        raise RuntimeError("run_engine_tiers: sealed data (>= 2025-01-01) reached in panel")

    engine = BacktestEngine(panel=panel)
    tiers: dict[str, Any] = {}
    for spec in specs:
        strat = tier_strategy(spec)
        risk = RiskConfig(daily_loss_breaker_frac=0.99) if disable_breaker else RiskConfig()
        per_year: dict[str, Any] = {}
        liq_total = 0
        ruin_any = False
        max_gross = 0.0
        avg_gross_weighted = 0.0
        hours_total = 0
        for year in years:
            s_idx, e_idx = year_idx(year)
            cfg = BacktestConfig(
                strategy=strat,
                account=AccountConfig(10_000.0, "top30_pit"),  # type: ignore[arg-type]
                slice_name="selection",
                risk=risk,
                cost=CostConfig(cost_mult=1.0),
                skip_mc=True,
            )
            res = engine.run(cfg, start_idx_override=int(s_idx), end_idx_override=int(e_idx))
            m = res.metrics
            per_year[str(year)] = {
                "net_sharpe": float(m["net_sharpe"]),
                "monthly_comp_return_pct": float(m["monthly_comp_return_pct"]),
                "max_drawdown_pct": float(m["max_drawdown_pct"]),
                "liquidations": int(m["liquidations"]),
                "ruin": bool(m["ruin"]),
                "breaker_trips": int(m["breaker_trips"]),
                "max_gross_hourly": float(m["max_gross_hourly"]),
                "max_gross_trade_time": float(m["max_gross_trade_time"]),
                "avg_gross_exposure": float(m["avg_gross_exposure"]),
                "min_margin_ratio_eq_over_mm": (
                    float(m["min_margin_ratio_eq_over_mm"])
                    if m.get("min_margin_ratio_eq_over_mm") is not None
                    else None
                ),
                "n_hours": int(len(res.hourly_net_r)),
                "equity_end_usdt": float(m["equity_end_usdt"]),
                "turnover_rt_per_yr": float(m["turnover_rt_per_yr"]),
            }
            liq_total += int(m["liquidations"])
            ruin_any = ruin_any or bool(m["ruin"])
            max_gross = max(max_gross, float(m["max_gross_hourly"]))
            nh = int(len(res.hourly_net_r))
            avg_gross_weighted += float(m["avg_gross_exposure"]) * nh
            hours_total += nh
        tiers[f"{spec.vol_target:.2f}"] = {
            "vol_target": float(spec.vol_target),
            "sigma_target": float(spec.sigma_target),
            "g_max_cap": float(spec.g_max),
            "per_year": per_year,
            "liquidations_total": int(liq_total),
            "ruin_any_year": bool(ruin_any),
            "max_gross_hourly_achieved": float(max_gross),
            "avg_gross_exposure": float(avg_gross_weighted / hours_total) if hours_total else 0.0,
            "breaker_disabled": bool(disable_breaker),
        }
    return {"preset_base": "k1v2_adaptive_carry_2x", "account_usdt": 10_000.0, "universe": "top30_pit", "tiers": tiers}

