"""Issue #17 risk-tier tests: scaling, bootstrap tails, ruin rule, table pins.

Synthetic: exact Sharpe/vol rescaling, monotonicity, fail-closed inputs,
liquidation-threshold arithmetic, and "no live/paper preset touched".
Real (panel + raw17 present): the committed 2022-2024 table's key measured
numbers (median return / max DD / P(DD>=50%) / ruin per tier) and the
engine-layer invariants (24% tier reproduces the frozen K1 v2 per-year
Sharpe; caps never exceeded in achieved gross; 0 liquidations on history).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from trade.config import LIVE_ORDERS_DISABLED, get_strategy_preset

from research.phase18 import risk_tiers as rt

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "research/phase18/risk_tiers_2022_2024.json"
RAW17 = REPO / "research/phase17/walkforward_raw_results.json"


def _daily_series(days: int = 1096, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    # Blocky synthetic daily log returns with a positive drift (drawn, then
    # pinned to the stated mean/sd so the series is guaranteed positive-Sharpe
    # regardless of the RNG stream).
    raw = rng.normal(0.0, 1.0, size=days)
    raw = (raw - raw.mean()) / raw.std(ddof=1)
    return 0.0009 + 0.0123 * raw


# ---------------------------------------------------------------------------
# Pure helpers (no panel)
# ---------------------------------------------------------------------------


def test_daily_log_returns_aggregates_24h_blocks() -> None:
    hourly = np.full(48, 0.01)
    d = rt.daily_log_returns(hourly)
    assert len(d) == 2
    assert d == pytest.approx([math.log1p(0.01) * 24] * 2)
    # Trailing partial day is dropped, never padded.
    assert len(rt.daily_log_returns(np.full(49, 0.01))) == 2
    with pytest.raises(ValueError):
        rt.daily_log_returns(np.array([np.nan] * 48))
    with pytest.raises(ValueError):
        rt.daily_log_returns(np.full(48, -1.0))


def test_realised_vol_and_sharpe_definitions() -> None:
    d = _daily_series()
    assert rt.realised_annual_vol_daily(d) == pytest.approx(float(np.std(d, ddof=1)) * math.sqrt(365.0))
    exp_sr = float(np.mean(d) / np.std(d, ddof=1) * math.sqrt(365.0))
    assert rt.annualised_sharpe_daily(d) == pytest.approx(exp_sr)
    assert math.isnan(rt.annualised_sharpe_daily(np.full(100, np.nan)))
    with pytest.raises(ValueError):
        rt.realised_annual_vol_daily(np.zeros(10))


def test_tier_specs_scale_sigma_and_gmax_from_frozen_preset() -> None:
    specs = rt.tier_specs(0.2356)
    assert [s.vol_target for s in specs] == [0.24, 0.36, 0.48, 0.72]
    assert [s.g_max for s in specs] == [2.0, 3.0, 4.0, 6.0]
    assert [s.sigma_target for s in specs] == [0.24, 0.36, 0.48, 0.72]
    # The 24% tier is exactly the frozen K1 v2 2x preset (sigma/g_max).
    frozen = get_strategy_preset("k1v2_adaptive_carry_2x")
    assert specs[0].sigma_target == frozen.sigma_target
    assert specs[0].g_max == frozen.g_max


def test_bootstrap_scales_vol_and_preserves_sharpe() -> None:
    d = _daily_series()
    out = rt.bootstrap_tier(d, vol_target=0.48, gross=4.0, n_paths=2000, seed=rt.BOOT_SEED)
    assert out["vol_achieved_bootstrap_pct"] == pytest.approx(48.0, abs=1.5)
    assert out["sharpe_scaled_obs"] == pytest.approx(rt.annualised_sharpe_daily(d), abs=1e-9)
    assert out["lam"] == pytest.approx(0.48 / rt.realised_annual_vol_daily(d))


def test_bootstrap_is_deterministic_and_paired() -> None:
    d = _daily_series()
    a = rt.bootstrap_tier(d, vol_target=0.36, gross=3.0, n_paths=500, seed=123)
    b = rt.bootstrap_tier(d, vol_target=0.36, gross=3.0, n_paths=500, seed=123)
    assert a == b
    # Higher vol -> higher median max DD (monotone in this construction).
    lo = rt.bootstrap_tier(d, vol_target=0.24, gross=2.0, n_paths=2000, seed=rt.BOOT_SEED)
    hi = rt.bootstrap_tier(d, vol_target=0.72, gross=6.0, n_paths=2000, seed=rt.BOOT_SEED)
    assert hi["median_max_dd_pct"] > lo["median_max_dd_pct"]
    assert hi["p_dd50_pct"] >= lo["p_dd50_pct"]


def test_sharpe_stress_lowers_drift_not_vol() -> None:
    d = _daily_series()
    base = rt.bootstrap_tier(d, vol_target=0.36, gross=3.0, n_paths=2000, seed=rt.BOOT_SEED, sharpe_frac=1.0)
    stress = rt.bootstrap_tier(d, vol_target=0.36, gross=3.0, n_paths=2000, seed=rt.BOOT_SEED, sharpe_frac=0.75)
    assert stress["sharpe_scaled_obs"] == pytest.approx(0.75 * base["sharpe_scaled_obs"], abs=1e-9)
    assert stress["vol_achieved_bootstrap_pct"] == pytest.approx(base["vol_achieved_bootstrap_pct"], abs=1e-9)
    assert stress["median_return_pct"] < base["median_return_pct"]


def test_liquidation_threshold_arithmetic() -> None:
    # Drawdown reaching 1 - mmr*gross liquidates; gross*mmr >= 1 liquidates at once.
    # Path A: -2%/day x 10d -> DD ~18%.  Path B: -20%/day x 30d -> DD ~99.8%.
    paths = np.array([[-0.02] * 10 + [0.0] * 20, [-0.20] * 30], dtype=np.float64)
    small = rt._path_stats(paths, mmr=0.01, gross=2.0)  # threshold DD = 98%
    mid = rt._path_stats(paths, mmr=0.01, gross=6.0)    # threshold DD = 94%
    assert small["p_ruin_liq_pct"] == pytest.approx(50.0)  # only path B liquidates
    assert mid["p_ruin_liq_pct"] == pytest.approx(50.0)
    assert small["p_ruin_total_pct"] >= small["p_ruin_liq_pct"]
    # A shallower path-B variant separates the thresholds: DD ~95%.
    shallow = np.array([[math.log(0.05) / 30.0] * 30], dtype=np.float64)
    assert rt._path_stats(shallow, mmr=0.01, gross=2.0)["p_ruin_liq_pct"] == 0.0
    assert rt._path_stats(shallow, mmr=0.01, gross=6.0)["p_ruin_liq_pct"] == 100.0
    # Immediate-liquidation territory: every path counts.
    insane = rt._path_stats(paths, mmr=0.01, gross=150.0)
    assert insane["p_ruin_liq_pct"] == 100.0
    assert insane["p_ruin_total_pct"] == 100.0


def test_bootstrap_fails_closed_on_bad_input() -> None:
    with pytest.raises(ValueError):
        rt.bootstrap_tier(np.full(100, np.nan), vol_target=0.24, gross=2.0, n_paths=10)
    with pytest.raises(ValueError):
        rt.bootstrap_tier(_daily_series(10), vol_target=0.24, gross=2.0, n_paths=10)
    with pytest.raises(ValueError):
        rt.bootstrap_tier(_daily_series(), vol_target=0.24, gross=2.0, n_paths=10, sharpe_frac=1.5)


def test_tier_strategy_is_research_only_clone() -> None:
    spec = rt.TierSpec(vol_target=0.72, g_max=6.0, sigma_target=0.72)
    strat = rt.tier_strategy(spec)
    frozen = get_strategy_preset("k1v2_adaptive_carry_2x")
    assert strat.name == "risk_tier_72"
    assert strat.sigma_target == 0.72 and strat.g_max == 6.0
    assert strat.signal_family == frozen.signal_family
    assert strat.kappa_b == frozen.kappa_b
    assert strat.exec_slice_frac == frozen.exec_slice_frac
    assert strat.stop_config == frozen.stop_config
    # Report-only invariant: live/paper presets in config are untouched.
    assert LIVE_ORDERS_DISABLED is True
    assert get_strategy_preset("k1v2_adaptive_carry_2x").sigma_target == 0.24


# ---------------------------------------------------------------------------
# Committed measured table (2022-2024, panel_v3 + Phase 17 raw series)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def results() -> dict:
    assert RESULTS.exists(), "risk_tiers_2022_2024.json missing - run run_risk_tiers.py first"
    return json.loads(RESULTS.read_text(encoding="utf-8"))


def test_committed_table_shape_and_protocol(results: dict) -> None:
    assert results["report_only"] is True
    assert results["preset_base"] == "k1v2_adaptive_carry_2x"
    assert results["bootstrap_protocol"]["block_days"] == 14
    assert results["bootstrap_protocol"]["n_paths"] == 10_000
    assert results["bootstrap_protocol"]["seed"] == rt.BOOT_SEED
    assert [r["vol_target"] for r in results["cost1x"]] == [0.24, 0.36, 0.48, 0.72]
    assert results["base_series"]["n_hours"] == 26304
    assert results["base_series"]["n_days"] == 1096
    assert results["base_series"]["daily_sharpe_sqrt365"] == pytest.approx(1.4365, abs=0.001)
    assert results["base_series"]["daily_sharpe_sqrt365_cost2x"] == pytest.approx(1.1012, abs=0.001)


def test_committed_table_key_numbers(results: dict) -> None:
    """Pins from the measured full run (10k paths). Tolerance: MC noise ~0.3pp."""
    expect = {
        # vol: (median_return%, median_maxdd%, p_dd50%, p_ruin_total%)
        0.24: (39.51, 13.76, 0.0, 0.0),
        0.36: (64.77, 19.91, 0.10, 0.0),
        0.48: (94.62, 25.62, 1.16, 0.0),
        0.72: (171.51, 35.86, 11.75, 0.0),
    }
    for row in results["cost1x"]:
        med, mdd, p50, pruin = expect[row["vol_target"]]
        b = row["base"]
        assert b["median_return_pct"] == pytest.approx(med, abs=1.0)
        assert b["median_max_dd_pct"] == pytest.approx(mdd, abs=0.6)
        assert b["p_dd50_pct"] == pytest.approx(p50, abs=0.3)
        assert b["p_ruin_total_pct"] == pytest.approx(pruin, abs=1e-9)
        assert b["vol_achieved_bootstrap_pct"] == pytest.approx(row["vol_target"] * 100, abs=0.5)
        # Stress must be worse than base on every tier.
        s = row["sharpe_minus25pct"]
        assert s["median_return_pct"] < b["median_return_pct"]
        assert s["p_dd50_pct"] >= b["p_dd50_pct"]
        assert s["sharpe_scaled_obs"] == pytest.approx(0.75 * b["sharpe_scaled_obs"], abs=1e-6)


def test_engine_layer_invariants(results: dict) -> None:
    eng = results["engine_layer"]
    assert eng is not None
    tiers = eng["tiers"]
    # 24% tier reproduces frozen K1 v2 per-year Sharpe exactly (same preset).
    y24 = tiers["0.24"]["per_year"]
    assert y24["2022"]["net_sharpe"] == pytest.approx(0.8261, abs=0.001)
    assert y24["2023"]["net_sharpe"] == pytest.approx(2.1003, abs=0.001)
    assert y24["2024"]["net_sharpe"] == pytest.approx(1.4899, abs=0.001)
    # No liquidation / ruin on history at any tier; caps never exceeded.
    for key, tier in tiers.items():
        assert tier["liquidations_total"] == 0, key
        assert tier["ruin_any_year"] is False, key
        assert tier["max_gross_hourly_achieved"] <= tier["g_max_cap"] + 1e-9, key
        assert tier["breaker_disabled"] is True
        for yr, py in tier["per_year"].items():
            assert py["liquidations"] == 0 and py["breaker_trips"] == 0, (key, yr)
    # Achieved gross grows with the tier (the cap is not the binding story).
    assert tiers["0.72"]["max_gross_hourly_achieved"] > tiers["0.24"]["max_gross_hourly_achieved"]


def test_raw17_series_matches_committed_base(results: dict) -> None:
    """The bootstrap base series is the frozen Phase 17 hourly series."""
    if not RAW17.exists():
        pytest.skip("phase17 raw results not in checkout")
    from research.phase18.exam import baseline_from_phase17_raw, stitched

    base = baseline_from_phase17_raw(RAW17)
    hourly = stitched(base.yearly_1x)
    daily = rt.daily_log_returns(hourly)
    assert len(hourly) == results["base_series"]["n_hours"]
    assert rt.realised_annual_vol_daily(daily) == pytest.approx(
        results["base_series"]["daily_ann_vol_sqrt365"], abs=1e-9
    )
    assert rt.annualised_sharpe_daily(daily) == pytest.approx(
        results["base_series"]["daily_sharpe_sqrt365"], abs=1e-9
    )


def test_engine_24pct_tier_equals_frozen_preset_on_panel() -> None:
    panel_dir = REPO / "data" / "panel_v3" / "hourly_panel.parquet"
    if not panel_dir.exists():
        pytest.skip("panel_v3 not in checkout (Modal-only run)")
    from trade.data.panel import load_unsealed_panel

    panel = load_unsealed_panel(REPO / "data" / "panel_v3", split_version="v3")
    assert int(panel.ts_ms.max()) < 1735689600000  # sealed cutoff 2025-01-01
    out = rt.run_engine_tiers(panel, [rt.TierSpec(0.24, 2.0, 0.24)], years=(2022,))
    tier = out["tiers"]["0.24"]
    assert tier["per_year"]["2022"]["net_sharpe"] == pytest.approx(0.8261, abs=0.001)
    assert tier["liquidations_total"] == 0
