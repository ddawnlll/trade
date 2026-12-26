"""Automated Phase 1 Red-Team execution/cost tests & Test 4 invariants.

Covers:
  - RT-P0-06: Dec 24 snapshot staleness rejection, 5,000 ms gate, ZEC $57 L1 bid
              L2-sweep counterexample, fail-closed depth check, 1x<3x<5x & vol monotonicity.
  - RT-P0-07: BTCUSDT min valid quantized order ($99.3107), ZECUSDT @ $7.60 (7.84%),
              HYPEUSDT @ $7.60 (8.55%), 0/5 tradable on 100 USDT at sigma=100%, rho=0.70,
              Decimal step/min_qty/min_notional compliance, PD shrinkage_cov, <= 1.0x gross.
  - RT-P0-08: Exact BE_SR_log values (52x/104x/260x/yr, $0/$5/mo, +1.20 SR electricity),
              full net PnL conservation (<= 1e-9 USDT) across 100/1,000/10,000 USDT & VPS tiers.
  - Test 4:   SEED_POSRULE = 20260104, 10,000 random states + deterministic crash/vol-spike/
              rounding stress verifying 100.0% pass rate on ALL 8 invariants (4.1-4.8).

Zero historical sealed-slice data accessed.
Run: .venv\\Scripts\\python.exe -m pytest research/phase1/test_rt_execution.py -v
"""

from __future__ import annotations

import csv
import json
import math
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from research.pipeline.costs import (
    VIP0_MAKER_FEE,
    VIP0_TAKER_FEE,
    StaleQuoteError,
    check_quote_freshness,
    compute_be_sr_log,
    compute_l2_sweep_cost,
    compute_maker_effective_cost,
    compute_one_way_cost,
    summarize_net_pnl,
)
from research.pipeline.execution import (
    MS_PER_UTC_DAY,
    OMEGA,
    DailyLossBreaker,
    compute_expected_return_and_risk,
    enforce_non_crossing,
    round_order_decimal,
    round_portfolio_no_leverage,
    shrinkage_cov,
    solve_portfolio_positions,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
PHASE0_DIR = REPO_ROOT / "research" / "phase0"
SEED_POSRULE = 20260104


def _iso_to_ms(iso_str: str) -> float:
    dt = datetime.fromisoformat(iso_str.replace("Z", "+00:00"))
    return dt.timestamp() * 1000.0


def _load_phase0_snapshots() -> tuple[dict, dict, dict]:
    with (PHASE0_DIR / "exchange_info.json").open("r", encoding="utf-8") as f:
        ei = json.load(f)
    with (PHASE0_DIR / "ticker_prices.json").open("r", encoding="utf-8") as f:
        tp = json.load(f)
    with (PHASE0_DIR / "book_tickers.json").open("r", encoding="utf-8") as f:
        bt = json.load(f)
    return ei, tp, bt


def _extract_symbol_spec(ei: dict, symbol: str) -> dict[str, str]:
    sym_obj = next(s for s in ei["symbols"] if s["symbol"] == symbol)
    fmap = {fl["filterType"]: fl for fl in sym_obj["filters"]}
    if "MIN_NOTIONAL" in fmap:
        min_notional = fmap["MIN_NOTIONAL"]["notional"]
    else:
        min_notional = fmap["NOTIONAL"]["minNotional"]
    ls = fmap["LOT_SIZE"]
    mls = fmap.get("MARKET_LOT_SIZE", ls)
    return {
        "symbol": symbol,
        "min_notional": str(min_notional),
        "lot_step": str(ls["stepSize"]),
        "mkt_lot_step": str(mls["stepSize"]),
        "lot_min_qty": str(ls["minQty"]),
        "mkt_lot_min_qty": str(mls["minQty"]),
    }


def _extract_book_mid_and_bid(bt: dict, symbol: str) -> tuple[float, float, float, float]:
    row = next(r for r in bt["data"] if r["symbol"] == symbol)
    bid = float(row["bidPrice"])
    bid_qty = float(row["bidQty"])
    ask = float(row["askPrice"])
    mid = 0.5 * (bid + ask)
    return bid, bid_qty, ask, mid


# =============================================================================
# RT-P0-06 — Quote Staleness, L2 Depth Sweep & Regime-Dependent Cost Model
# =============================================================================


class TestRTP006:
    def test_dec24_snapshot_staleness_all_three_rejected(self) -> None:
        ei, tp, bt = _load_phase0_snapshots()

        # 1. exchangeInfo (~8.30h lag)
        ei_ref_ms = _iso_to_ms(ei["_fetched_utc"])
        ei_quote_ms = float(ei["serverTime"])
        ei_lag_h = (ei_ref_ms - ei_quote_ms) / 3_600_000.0
        assert ei_lag_h == pytest.approx(8.30, abs=0.02)
        with pytest.raises(StaleQuoteError):
            check_quote_freshness(ei_quote_ms, ei_ref_ms)

        # 2. ticker_prices oldest quote (~71.4m lag)
        tp_ref_ms = _iso_to_ms(tp["_fetched_utc"])
        tp_oldest_ms = float(min(r["time"] for r in tp["data"] if "time" in r))
        tp_lag_min = (tp_ref_ms - tp_oldest_ms) / 60_000.0
        assert tp_lag_min == pytest.approx(71.39, abs=0.10)
        with pytest.raises(StaleQuoteError):
            check_quote_freshness(tp_oldest_ms, tp_ref_ms)

        # 3. book_tickers oldest quote (~12.44m lag)
        bt_ref_ms = _iso_to_ms(bt["_fetched_utc"])
        bt_oldest_ms = float(min(r["time"] for r in bt["data"] if "time" in r))
        bt_lag_min = (bt_ref_ms - bt_oldest_ms) / 60_000.0
        assert bt_lag_min == pytest.approx(12.44, abs=0.10)
        with pytest.raises(StaleQuoteError):
            check_quote_freshness(bt_oldest_ms, bt_ref_ms)

    def test_staleness_boundary_5000ms(self) -> None:
        ref = 1_798_133_409_000
        assert check_quote_freshness(ref - 5000, ref) == 5000.0
        assert check_quote_freshness(ref + 5000, ref) == 5000.0
        assert check_quote_freshness(ref, ref) == 0.0
        with pytest.raises(StaleQuoteError):
            check_quote_freshness(ref - 5001, ref)
        with pytest.raises(StaleQuoteError):
            check_quote_freshness(ref + 5001, ref)
        with pytest.raises(StaleQuoteError):
            check_quote_freshness(float("nan"), ref)

    def test_zec_57_l1_bid_sweep_counterexample(self) -> None:
        _, _, bt = _load_phase0_snapshots()
        zec_bid, zec_bid_qty, _, zec_mid = _extract_book_mid_and_bid(bt, "ZECUSDT")
        zec_l1_notional = zec_bid * zec_bid_qty
        assert zec_l1_notional == pytest.approx(56.81, abs=0.50)

        # Build realistic descending bid book anchored at Phase 0 ZECUSDT L1 touch
        bid_levels_snapshot = [
            (zec_bid, zec_bid_qty),
            (zec_bid - 0.15, 0.050),
            (zec_bid - 0.40, 0.500),
        ]

        # $20 sell (~35.20% > 25%) triggers L2 sweep with strictly worse fill
        res_20 = compute_l2_sweep_cost(20.0, "sell", bid_levels_snapshot, zec_mid)
        assert res_20["used_l2_sweep"] is True
        assert res_20["l1_fraction"] > 0.25
        assert res_20["vwap_price"] < zec_bid
        assert res_20["sweep_slippage_bps"] > (zec_mid - zec_bid) / zec_mid * 1e4

        # $10 sell (~17.60% <= 25%) stays at L1
        res_10 = compute_l2_sweep_cost(10.0, "sell", bid_levels_snapshot, zec_mid)
        assert res_10["used_l2_sweep"] is False
        assert res_10["l1_fraction"] <= 0.25
        assert res_10["vwap_price"] == pytest.approx(zec_bid, rel=0, abs=1e-12)

        # Exact $57 L1 bid counterexample (35.09% vs 17.54%)
        exact_57_levels = [(57.0, 1.0), (56.5, 2.0)]
        r20_exact = compute_l2_sweep_cost(20.0, "sell", exact_57_levels, 57.01)
        assert r20_exact["l1_fraction"] == pytest.approx(20.0 / 57.0, abs=1e-6)
        assert r20_exact["used_l2_sweep"] is True
        assert r20_exact["vwap_price"] < 57.0

        r10_exact = compute_l2_sweep_cost(10.0, "sell", exact_57_levels, 57.01)
        assert r10_exact["l1_fraction"] == pytest.approx(10.0 / 57.0, abs=1e-6)
        assert r10_exact["used_l2_sweep"] is False
        assert r10_exact["vwap_price"] == pytest.approx(57.0, abs=1e-12)

        # Buy side sweep yields strictly higher VWAP than L1 ask
        ask_levels = [(100.0, 0.5), (100.5, 1.0)]
        rbuy = compute_l2_sweep_cost(20.0, "buy", ask_levels, 99.99)
        assert rbuy["used_l2_sweep"] is True
        assert rbuy["vwap_price"] > 100.0
        assert rbuy["sweep_slippage_bps"] > (100.0 - 99.99) / 99.99 * 1e4

    def test_l2_sweep_fails_closed_when_absent_or_insufficient(self) -> None:
        with pytest.raises(ValueError):
            compute_l2_sweep_cost(20.0, "sell", None, 100.0)
        with pytest.raises(ValueError):
            compute_l2_sweep_cost(20.0, "sell", [], 100.0)
        # Only L1 present when order > 25% of L1 -> fail closed
        with pytest.raises(ValueError):
            compute_l2_sweep_cost(20.0, "sell", [(57.0, 1.0)], 57.01)
        # L2 present but insufficient notional to fill excess ($20 - $14.25 = $5.75 > $2.825)
        with pytest.raises(ValueError):
            compute_l2_sweep_cost(20.0, "sell", [(57.0, 1.0), (56.5, 0.05)], 57.01)

    def test_cost_model_monotonicity_and_constants(self) -> None:
        assert VIP0_TAKER_FEE == pytest.approx(0.0005, abs=1e-12)
        assert VIP0_MAKER_FEE == pytest.approx(0.0002, abs=1e-12)

        c1 = compute_one_way_cost(half_spread_bps=0.65, base_slip_bps=2.0, regime_mult=1.0)
        c3 = compute_one_way_cost(half_spread_bps=0.65, base_slip_bps=2.0, regime_mult=3.0)
        c5 = compute_one_way_cost(half_spread_bps=0.65, base_slip_bps=2.0, regime_mult=5.0)
        assert c1 < c3 < c5
        assert c1 == pytest.approx(0.0005 + 2.65e-4, abs=1e-12)

        cv0 = compute_one_way_cost(0.65, 2.0, regime_mult=1.0, vol_1h=0.005, k_vol=0.05)
        cv1 = compute_one_way_cost(0.65, 2.0, regime_mult=1.0, vol_1h=0.020, k_vol=0.05)
        cv2 = compute_one_way_cost(0.65, 2.0, regime_mult=1.0, vol_1h=0.050, k_vol=0.05)
        assert c1 < cv0 < cv1 < cv2

    def test_rt_p1_04_l2_sorting_crossed_book_and_bool_timestamp(self) -> None:
        # Unsorted bids must sort descending and match the sorted $57 L1 sweep
        sorted_bids = [(57.0, 1.0), (56.5, 2.0)]
        unsorted_bids = [(56.5, 2.0), (57.0, 1.0)]
        r_sorted = compute_l2_sweep_cost(20.0, "sell", sorted_bids, 57.01)
        r_unsorted = compute_l2_sweep_cost(20.0, "sell", unsorted_bids, 57.01)
        assert r_unsorted == pytest.approx(r_sorted)
        assert r_unsorted["used_l2_sweep"] is True
        assert r_unsorted["sweep_slippage_bps"] == pytest.approx(27.13, abs=0.02)

        # Unsorted asks must sort ascending and match the sorted ask sweep
        sorted_asks = [(100.0, 0.5), (100.5, 1.0)]
        unsorted_asks = [(100.5, 1.0), (100.0, 0.5)]
        assert compute_l2_sweep_cost(20.0, "buy", unsorted_asks, 99.99) == pytest.approx(
            compute_l2_sweep_cost(20.0, "buy", sorted_asks, 99.99)
        )

        # Inverted / crossed books and negative slippage rejected
        with pytest.raises(ValueError):
            compute_l2_sweep_cost(20.0, "sell", [(57.0, 1.0), (57.5, 2.0)], 57.01)
        with pytest.raises(ValueError):
            compute_l2_sweep_cost(20.0, "sell", [(58.0, 1.0), (57.5, 2.0)], 57.01)
        with pytest.raises(ValueError):
            compute_l2_sweep_cost(20.0, "buy", [(99.0, 1.0), (100.0, 2.0)], 99.99)
        with pytest.raises(ValueError):
            compute_l2_sweep_cost(
                20.0, "sell", sorted_bids, 57.01, best_bid=57.02, best_ask=57.02
            )
        with pytest.raises(ValueError):
            compute_l2_sweep_cost(
                20.0, "sell", sorted_bids, 57.01, best_bid=57.05, best_ask=57.01
            )

        # Non-positive / non-finite / bool level values rejected
        with pytest.raises(ValueError):
            compute_l2_sweep_cost(10.0, "sell", [(57.0, 0.0), (56.5, 2.0)], 57.01)
        with pytest.raises(ValueError):
            compute_l2_sweep_cost(10.0, "sell", [(57.0, float("nan")), (56.5, 2.0)], 57.01)
        with pytest.raises(ValueError):
            compute_l2_sweep_cost(10.0, "sell", [(True, 1.0), (56.5, 2.0)], 57.01)

        # bool / NaN / inf rejected in check_quote_freshness
        with pytest.raises(ValueError):
            check_quote_freshness(True, 1000)
        with pytest.raises(ValueError):
            check_quote_freshness(1000, False)
        with pytest.raises(ValueError):
            check_quote_freshness(1000, 1000, max_lag_ms=True)
        with pytest.raises(StaleQuoteError):
            check_quote_freshness(float("inf"), 1000)
        with pytest.raises(StaleQuoteError):
            check_quote_freshness(1000, float("-inf"))

    def test_compute_maker_effective_cost_helper(self) -> None:
        # Default assumed sensitivity: 0.70*(2+2 bp) + 0.30*(5+1+2 bp) = 5.2 bp
        c_blend = compute_maker_effective_cost(half_spread_bps=1.0)
        assert c_blend == pytest.approx(0.00052, abs=1e-12)
        assert compute_maker_effective_cost(1.0, fill_prob=1.0) == pytest.approx(0.0004, abs=1e-12)
        assert compute_maker_effective_cost(1.0, fill_prob=0.0) == pytest.approx(0.0008, abs=1e-12)
        # Strictly lower than all-taker fallback when maker fee + no spread < taker + half-spread
        assert compute_maker_effective_cost(1.0, fill_prob=0.70) < compute_maker_effective_cost(
            1.0, fill_prob=0.0
        )
        with pytest.raises(ValueError):
            compute_maker_effective_cost(1.0, fill_prob=1.1)
        with pytest.raises(ValueError):
            compute_maker_effective_cost(1.0, fill_prob=-0.1)
        with pytest.raises(ValueError):
            compute_maker_effective_cost(True)


# =============================================================================
# RT-P0-07 — Exact Decimal Floor Rounding & Rolling Shrinkage Covariance
# =============================================================================


class TestRTP007:
    def test_phase0_btc_zec_hype_exact_rounding(self) -> None:
        ei, _, bt = _load_phase0_snapshots()

        # BTCUSDT smallest valid quantized order = $99.3107 (2 steps * 0.001 * 49655.35)
        btc_spec = _extract_symbol_spec(ei, "BTCUSDT")
        _, _, _, btc_mid = _extract_book_mid_and_bid(bt, "BTCUSDT")
        btc_res = round_order_decimal(
            target_notional_usdt=20.0,
            price=btc_mid,
            min_notional=btc_spec["min_notional"],
            lot_step=btc_spec["lot_step"],
            mkt_lot_step=btc_spec["mkt_lot_step"],
            lot_min_qty=btc_spec["lot_min_qty"],
            mkt_lot_min_qty=btc_spec["mkt_lot_min_qty"],
        )
        assert btc_res["rejected"] is True
        assert btc_res["qty_exec"] == Decimal("0")
        assert btc_res["smallest_valid_order_usdt"] == pytest.approx(99.3107, abs=1e-4)

        # Cross-check directly against symbol_feasibility.parquet
        sf_btc = pd.read_parquet(PHASE0_DIR / "symbol_feasibility.parquet")
        csv_btc = sf_btc.loc[sf_btc["symbol"] == "BTCUSDT"].iloc[0]
        assert btc_res["smallest_valid_order_usdt"] == pytest.approx(
            float(csv_btc["smallest_valid_order_usdt"]), abs=1e-4
        )

        # ZECUSDT @ $7.60 exact floor error = 7.84% (+/- 0.02%)
        zec_spec = _extract_symbol_spec(ei, "ZECUSDT")
        _, _, _, zec_mid = _extract_book_mid_and_bid(bt, "ZECUSDT")
        zec_res = round_order_decimal(
            target_notional_usdt=7.60,
            price=zec_mid,
            min_notional=zec_spec["min_notional"],
            lot_step=zec_spec["lot_step"],
            mkt_lot_step=zec_spec["mkt_lot_step"],
            lot_min_qty=zec_spec["lot_min_qty"],
            mkt_lot_min_qty=zec_spec["mkt_lot_min_qty"],
        )
        assert zec_res["rejected"] is False
        assert zec_res["qty_exec"] == Decimal("0.009")
        assert zec_res["floor_error_pct"] == pytest.approx(7.84, abs=0.02)

        # HYPEUSDT @ $7.60 exact floor error = 8.55% (+/- 0.02%)
        hype_spec = _extract_symbol_spec(ei, "HYPEUSDT")
        _, _, _, hype_mid = _extract_book_mid_and_bid(bt, "HYPEUSDT")
        hype_res = round_order_decimal(
            target_notional_usdt=7.60,
            price=hype_mid,
            min_notional=hype_spec["min_notional"],
            lot_step=hype_spec["lot_step"],
            mkt_lot_step=hype_spec["mkt_lot_step"],
            lot_min_qty=hype_spec["lot_min_qty"],
            mkt_lot_min_qty=hype_spec["mkt_lot_min_qty"],
        )
        assert hype_res["rejected"] is False
        assert hype_res["qty_exec"] == Decimal("0.10")
        assert hype_res["floor_error_pct"] == pytest.approx(8.55, abs=0.02)

    def test_zero_of_five_tradable_at_100pct_vol_rho_070(self) -> None:
        ei, _, bt = _load_phase0_snapshots()
        n = 5
        sigma_i = 1.00
        rho = 0.70
        corr = np.full((n, n), rho, dtype=np.float64)
        np.fill_diagonal(corr, 1.0)
        cov_ann = (sigma_i ** 2) * corr

        # Strong symmetric signal pushing unconstrained target well past 1.0 so m_t binds
        e_t = np.full(n, 10.0)
        s_t = np.full(n, 1.0)
        a_prev = np.zeros(n)
        c_t = np.full(n, 0.0005)
        a_t, m_t, _ = solve_portfolio_positions(
            e_t=e_t,
            s_t=s_t,
            a_prev=a_prev,
            c_t=c_t,
            cov_t=cov_ann,
            sigma_target=0.20,
            gamma=1.0,
            H=24.0,
        )
        assert m_t >= 1.0
        assert np.allclose(np.abs(a_t), 0.22941573, atol=1e-3)
        slot_target_usdt = abs(a_t[0]) * (100.0 / n)
        assert slot_target_usdt == pytest.approx(4.59, abs=0.02)

        syms = ["ZECUSDT", "HYPEUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT"]
        specs = [_extract_symbol_spec(ei, s) for s in syms]
        prices = [_extract_book_mid_and_bid(bt, s)[3] for s in syms]
        res = round_portfolio_no_leverage(a_t, 100.0, prices, specs)
        assert res["num_active"] == 0
        assert res["num_rejected"] == 5
        assert res["gross_exposure_ratio"] == 0.0

    def test_market_lot_size_stricter_and_shrinkage_cov_pd(self) -> None:
        # mkt_lot_step stricter than lot_step and mkt_lot_min_qty stricter than lot_min_qty
        res = round_order_decimal(
            target_notional_usdt=12.75,
            price="10.0",
            min_notional="5",
            lot_step="0.01",
            mkt_lot_step="0.5",
            lot_min_qty="0.1",
            mkt_lot_min_qty="1.0",
        )
        assert res["rejected"] is False
        assert res["effective_step"] == Decimal("0.5")
        assert res["effective_min_qty"] == Decimal("1.0")
        assert res["qty_exec"] == Decimal("1.0")
        assert res["qty_exec"] % Decimal("0.5") == Decimal("0")

        # Negative (short) rounding preserves direction and floor-to-step
        res_short = round_order_decimal(-12.75, "10.0", "5", "0.01", "0.5", "0.1", "1.0")
        assert res_short["rejected"] is False
        assert res_short["qty_exec"] == Decimal("-1.0")

        # Shrinkage covariance strictly PD even on rank-deficient / collinear data
        rng = np.random.default_rng(SEED_POSRULE)
        base = rng.normal(0.0, 0.01, size=(120, 1))
        collinear = np.hstack([base, base, np.zeros((120, 1))])
        cov = shrinkage_cov(collinear, shrink=0.5)
        assert cov.shape == (3, 3)
        assert np.allclose(cov, cov.T, atol=1e-15)
        assert float(np.linalg.eigvalsh(cov)[0]) > 0.0

        # Defense-in-depth no-leverage cap even if caller passes unclipped a_t
        specs = [
            {"min_notional": "5", "lot_step": "0.1", "lot_min_qty": "0.1"}
            for _ in range(3)
        ]
        out = round_portfolio_no_leverage(np.array([1.5, 1.5, 1.5]), 100.0, [10.0, 10.0, 10.0], specs)
        assert out["gross_exposure_ratio"] <= 1.0 + 1e-12

    def test_rt_p1_07_floor_error_pct_consistent_after_post_cap_trim(self) -> None:
        specs = [
            {"min_notional": "5", "lot_step": "0.1", "lot_min_qty": "0.1"}
            for _ in range(3)
        ]
        a_t = np.array([1.5, -1.5, 1.5])
        equity = 100.0
        prices = [10.0, 10.0, 10.0]
        out = round_portfolio_no_leverage(a_t, equity, prices, specs)
        assert out["gross_exposure_ratio"] <= 1.0 + 1e-12
        assert out["num_active"] == 3

        slot = Decimal(str(equity)) / Decimal(len(a_t))
        for i, order in enumerate(out["orders"]):
            abs_target = abs(Decimal(str(float(a_t[i]))) * slot)
            abs_exec = abs(order["qty_exec"]) * Decimal(str(prices[i]))
            expected_err = float(((abs_target - abs_exec) / abs_target) * Decimal("100"))
            assert order["floor_error_pct"] == pytest.approx(expected_err, abs=1e-9)
            # Every order was trimmed well below its 50 USDT unclipped target
            assert order["floor_error_pct"] > 20.0


# =============================================================================
# RT-P0-08 — Break-Even SR Arithmetic & Net PnL Conservation
# =============================================================================


class TestRTP008:
    @pytest.mark.parametrize(
        "rt_per_yr,be_lo_0,be_hi_0,be_vps5",
        [
            (52.0, 0.39, 0.75, 3.50),
            (104.0, 0.69, 1.40, 3.90),
            (260.0, 1.57, 3.35, 5.09),
        ],
    )
    def test_rt_p0_08_exact_breakeven_sr(
        self, rt_per_yr: float, be_lo_0: float, be_hi_0: float, be_vps5: float
    ) -> None:
        sigma_ann = 0.20
        drag_lo = rt_per_yr * 0.00113  # 11.3 bp RT
        drag_hi = rt_per_yr * 0.00250  # 25.0 bp RT
        drag_mid = rt_per_yr * 0.00153  # 15.3 bp RT
        fixed_vps5 = (5.0 * 12.0) / 100.0  # 0.60 / yr on $100

        assert compute_be_sr_log(0.0, drag_lo, sigma_ann=sigma_ann) == pytest.approx(be_lo_0, abs=0.01)
        assert compute_be_sr_log(0.0, drag_hi, sigma_ann=sigma_ann) == pytest.approx(be_hi_0, abs=0.01)
        assert compute_be_sr_log(fixed_vps5, drag_mid, sigma_ann=sigma_ann) == pytest.approx(be_vps5, abs=0.01)

    def test_pc_electricity_2_per_mo_adds_120_sr(self) -> None:
        fixed_elec = (2.0 * 12.0) / 100.0  # 24%/yr on $100
        sr_base = compute_be_sr_log(0.0, 0.10, sigma_ann=0.20)
        sr_elec = compute_be_sr_log(fixed_elec, 0.10, sigma_ann=0.20)
        assert (sr_elec - sr_base) == pytest.approx(1.20, abs=1e-12)

    @pytest.mark.parametrize("equity_start", [100.0, 1_000.0, 10_000.0])
    @pytest.mark.parametrize("vps_mo", [0.0, 5.0, 10.0, 20.0])
    def test_net_pnl_conservation_across_accounts_and_vps(
        self, equity_start: float, vps_mo: float
    ) -> None:
        fixed_yr = vps_mo * 12.0
        gross = equity_start * 0.18
        fees = equity_start * 0.052
        spread = equity_start * 0.008
        slip = equity_start * 0.021
        rnd_drag = equity_start * 0.012
        funding = -equity_start * 0.005  # net funding received

        summary = summarize_net_pnl(
            equity_start=equity_start,
            gross_pnl_usdt=gross,
            fees_usdt=fees,
            spread_usdt=spread,
            slippage_usdt=slip,
            rounding_drag_usdt=rnd_drag,
            funding_usdt=funding,
            fixed_cost_usdt=fixed_yr,
        )
        expected_costs = fees + spread + slip + rnd_drag + funding + fixed_yr
        expected_net = gross - expected_costs
        assert abs((gross - expected_costs) - summary["net_pnl_usdt"]) <= 1e-9
        assert summary["conservation_error_usdt"] <= 1e-9
        assert summary["net_return_pct"] == pytest.approx(expected_net / equity_start * 100.0, abs=1e-12)
        expected_ruin = (equity_start + expected_net) <= 0.0
        assert summary["ruin"] is expected_ruin
        assert math.isfinite(summary["net_log_growth"])


# =============================================================================
# Test 4 — 10,000-State Position-Rule & Risk-Breaker Invariants (SEED_POSRULE)
# =============================================================================


class TestPositionRuleInvariants:
    def test_10000_random_states_all_8_invariants(self) -> None:
        assert math.isclose(float(OMEGA.sum()), 1.0, abs_tol=1e-12)
        ss = np.random.SeedSequence(SEED_POSRULE)
        rng = np.random.default_rng(ss)

        ei, _, bt = _load_phase0_snapshots()
        syms = ["ZECUSDT", "HYPEUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT"]
        specs = [_extract_symbol_spec(ei, s) for s in syms]
        base_prices = np.array([_extract_book_mid_and_bid(bt, s)[3] for s in syms], dtype=np.float64)
        n_assets = len(syms)
        horizons = (1, 4, 24)
        accounts = (100.0, 1_000.0, 10_000.0)

        n_states = 10_000
        states_tested = 0
        violations = {f"4.{k}": 0 for k in range(1, 9)}

        base_day_ms = 1_700_000_000_000 // MS_PER_UTC_DAY * MS_PER_UTC_DAY

        for t in range(n_states):
            states_tested += 1

            # Generate intentionally unsorted/crossed quantiles to test 4.6
            raw_q = rng.normal(loc=0.0, scale=1.5, size=(n_assets, 3, 7))
            q_sorted = enforce_non_crossing(raw_q)
            if not np.all(np.diff(q_sorted, axis=-1) >= 0.0):
                violations["4.6"] += 1

            sigma_1h = rng.uniform(0.001, 0.08, size=n_assets)
            # Inject occasional zero volatility to verify safe s_t == 0 handling
            if t % 200 == 0:
                sigma_1h[int(rng.integers(0, n_assets))] = 0.0
            funding = rng.normal(0.0, 0.0005, size=(n_assets, 3))
            raw_w = rng.uniform(0.05, 1.0, size=3)
            w_h = raw_w / raw_w.sum()

            e_t, s_t = compute_expected_return_and_risk(q_sorted, sigma_1h, funding, horizons=horizons, w_h=w_h)

            # Mix flat, partially filled, and saturated prior positions
            mode = t % 4
            if mode == 0:
                a_prev = np.zeros(n_assets, dtype=np.float64)
            elif mode == 1:
                a_prev = rng.uniform(-1.0, 1.0, size=n_assets)
                a_prev[rng.random(n_assets) < 0.4] = 0.0
            else:
                a_prev = rng.uniform(-1.0, 1.0, size=n_assets)

            c_t = rng.uniform(0.0005, 0.006, size=n_assets)
            # Construct random strictly PD covariance matrix
            z = rng.normal(0.0, 0.015, size=(n_assets, n_assets))
            cov_t = (z @ z.T) / n_assets + np.eye(n_assets) * rng.uniform(1e-5, 5e-4)
            sigma_target = float(10.0 ** rng.uniform(-3.0, -1.3))
            gamma = float(10.0 ** rng.uniform(-0.5, 2.0))
            H = float(rng.choice([1.0, 4.0, 12.0, 24.0, 48.0]))

            a_t, m_t, a_tilde_m = solve_portfolio_positions(
                e_t=e_t,
                s_t=s_t,
                a_prev=a_prev,
                c_t=c_t,
                cov_t=cov_t,
                sigma_target=sigma_target,
                gamma=gamma,
                H=H,
            )

            assert m_t >= 1.0
            assert np.all(np.isfinite(a_t))

            # Invariant 4.1: flat entry gate
            # Invariant 4.2: flat sign discipline
            # Invariant 4.3: monotonic band movement toward a_tilde_m (pre-rounding)
            for i in range(n_assets):
                if s_t[i] <= 0.0 or not math.isfinite(s_t[i]):
                    continue
                if a_prev[i] == 0.0:
                    if abs(e_t[i]) * H <= c_t[i] and a_t[i] != 0.0:
                        violations["4.1"] += 1
                    if a_t[i] != 0.0 and np.sign(a_t[i]) != np.sign(e_t[i]):
                        violations["4.2"] += 1

                target_clipped = float(np.clip(a_tilde_m[i], -1.0, 1.0))
                ap_i = float(a_prev[i])
                at_i = float(a_t[i])
                lo_b = min(ap_i, target_clipped) - 1e-12
                hi_b = max(ap_i, target_clipped) + 1e-12
                if not (lo_b <= at_i <= hi_b):
                    violations["4.3"] += 1

            # Invariant 4.4: portfolio risk cap (whenever feasible)
            port_vol = math.sqrt(max(float(a_t @ cov_t @ a_t), 0.0)) / n_assets
            if port_vol > sigma_target + 1e-9:
                violations["4.4"] += 1

            # Invariant 4.5 (bounds) & 4.7 (Decimal compliance across 100/1000/10000)
            if np.any(np.abs(a_t) > 1.0 + 1e-15):
                violations["4.5"] += 1

            # Check rounding on 100/1,000/10,000 USDT (all 3 on every 10th state, rotated otherwise for speed + full coverage)
            eq_list = accounts if (t % 10 == 0) else (accounts[t % 3],)
            price_jitter = rng.uniform(0.5, 2.0, size=n_assets)
            prices = base_prices * price_jitter
            for eq in eq_list:
                pf = round_portfolio_no_leverage(a_t, eq, prices, specs)
                if pf["gross_exposure_ratio"] > 1.0 + 1e-12:
                    violations["4.5"] += 1
                for i, order in enumerate(pf["orders"]):
                    q_dec = order["qty_exec"]
                    if q_dec != 0:
                        step = order["effective_step"]
                        min_qty = order["effective_min_qty"]
                        min_not = Decimal(specs[i]["min_notional"])
                        p_dec = Decimal(str(prices[i]))
                        not_dec = abs(q_dec) * p_dec
                        if (q_dec % step) != Decimal("0"):
                            violations["4.7"] += 1
                        if abs(q_dec) < min_qty:
                            violations["4.7"] += 1
                        if not_dec < min_not:
                            violations["4.7"] += 1
                        if float(not_dec) + 1e-12 < order["smallest_valid_order_usdt"]:
                            violations["4.7"] += 1

            # Invariant 4.8: spot-check breaker under extreme signals inside fuzz loop
            if t % 250 == 0:
                breaker = DailyLossBreaker(limit_frac=0.25)
                breaker.apply(base_day_ms + 3_600_000, 1000.0, np.zeros(n_assets))
                extreme = np.full(n_assets, 1.0 if (t % 500 == 0) else -1.0)
                gated = breaker.apply(base_day_ms + 7_200_000, 750.0, extreme)
                if np.any(gated != 0.0):
                    violations["4.8"] += 1

        assert states_tested == 10_000
        assert all(v == 0 for v in violations.values()), f"Invariant violations: {violations}"

    def test_deterministic_crash_vol_spike_and_daily_loss_breaker(self) -> None:
        # 1. Deterministic flash-crash + vol spike + s_t == 0 handling
        n = 5
        e_t = np.array([100.0, -100.0, 100.0, -100.0, 50.0])
        s_t = np.array([0.05, 0.05, 0.0, 0.05, 0.05])
        a_prev = np.array([0.5, -0.5, 0.8, 0.2, 0.0])
        c_t = np.full(n, 0.001)
        corr = np.full((n, n), 0.90)
        np.fill_diagonal(corr, 1.0)
        cov_spike = (0.50 ** 2) * corr
        a_t, m_t, _ = solve_portfolio_positions(e_t, s_t, a_prev, c_t, cov_spike, sigma_target=0.05, gamma=1.0, H=24.0)
        assert a_t[2] == 0.0  # s_t == 0 safely forced to 0
        assert m_t >= 1.0
        assert np.all(np.abs(a_t) <= 1.0)
        assert math.sqrt(max(float(a_t @ cov_spike @ a_t), 0.0)) / n <= 0.05 + 1e-9

        # 2. Deterministic exact -25.0% daily-loss breaker overriding e_t = +-100
        day0 = 1_700_000_000_000 // MS_PER_UTC_DAY * MS_PER_UTC_DAY
        breaker = DailyLossBreaker(limit_frac=0.25, manual_reset_required=False)

        # Start of UTC day: equity 100.0 -> allowed
        p_ok = breaker.apply(day0 + 1_000, 100.0, np.ones(n))
        assert np.all(p_ok == 1.0)
        assert breaker.halted_today is False

        # -24.99% drawdown -> still NOT tripped
        p_warn = breaker.apply(day0 + 60_000, 75.01, np.ones(n))
        assert np.all(p_warn == 1.0)
        assert breaker.halted_today is False

        # Exact -25.00% drawdown -> TRIPPED, immediate 0 exposure
        p_trip = breaker.apply(day0 + 120_000, 75.00, np.ones(n))
        assert np.all(p_trip == 0.0)
        assert breaker.halted_today is True
        assert len(breaker.trip_events) == 1

        # Even after intraday equity bounces to 120.0 with extreme model signals (e_t = +-100), stay blocked!
        e_extreme_pos = np.full(n, 100.0)
        e_extreme_neg = np.full(n, -100.0)
        cov_calm = np.eye(n) * 1e-4
        a_ext_pos, _, _ = solve_portfolio_positions(e_extreme_pos, np.full(n, 0.02), np.zeros(n), 0.0005, cov_calm, 0.5, 1.0, 24.0)
        a_ext_neg, _, _ = solve_portfolio_positions(e_extreme_neg, np.full(n, 0.02), np.zeros(n), 0.0005, cov_calm, 0.5, 1.0, 24.0)
        assert np.all(a_ext_pos > 0.0)
        assert np.all(a_ext_neg < 0.0)

        assert np.all(breaker.apply(day0 + MS_PER_UTC_DAY - 1, 120.0, a_ext_pos) == 0.0)
        assert np.all(breaker.apply(day0 + MS_PER_UTC_DAY - 1, 50.0, a_ext_neg) == 0.0)

        # Next UTC day resets automatically when manual_reset_required=False
        p_next = breaker.apply(day0 + MS_PER_UTC_DAY, 120.0, a_ext_pos)
        assert breaker.halted_today is False
        assert np.allclose(p_next, a_ext_pos)

        # With manual_reset_required=True, stays halted across UTC day rollover until reset_manual()
        breaker_manual = DailyLossBreaker(limit_frac=0.25, manual_reset_required=True)
        breaker_manual.apply(day0, 1000.0, np.ones(n))
        assert np.all(breaker_manual.apply(day0 + 10_000, 700.0, np.ones(n)) == 0.0)
        assert np.all(breaker_manual.apply(day0 + MS_PER_UTC_DAY, 1000.0, np.ones(n)) == 0.0)
        breaker_manual.reset_manual(new_equity=1000.0)
        assert np.all(breaker_manual.apply(day0 + MS_PER_UTC_DAY + 1_000, 1000.0, np.ones(n)) == 1.0)
