"""Phase 0 Account Feasibility Analysis (100 / 1,000 / 10,000 USDT, <= 1x gross equity).

Reads ONLY the four pre-fetched live Binance USDT-M Futures public REST JSON snapshots:
  - exchange_info.json
  - ticker_prices.json
  - book_tickers.json
  - ticker_24hr.json

Outputs:
  - symbol_feasibility.parquet
  - account_comparison.parquet

No network calls. No historical sealed-slice data accessed.
Reproducible via: .venv\\Scripts\\python.exe research/phase0/run_feasibility.py
"""

from __future__ import annotations

import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PHASE0_DIR = Path(__file__).resolve().parent


def _round_like_csv(df: pd.DataFrame, digits: int) -> pd.DataFrame:
    """Round float columns to ``%.{digits}g`` precision (mirrors the historical CSV output)."""
    out = df.copy()
    for col in out.columns:
        if pd.api.types.is_float_dtype(out[col]):
            out[col] = out[col].map(
                lambda v: float(f"{v:.{digits}g}") if pd.notna(v) else v
            )
    return out

# Fee & cost parameters (preregistration Sec 5)
VIP0_MAKER_BPS_SIDE = 2.0  # sourced: https://www.binance.com/en/fee/feeSchedule
VIP0_TAKER_BPS_SIDE = 5.0  # sourced: https://www.binance.com/en/fee/feeSchedule
ASSUMED_SLIPPAGE_BPS_RT = 4.0  # assumed conservative RT stress (2.0 bps/side)

# Account sizes & fixed cost scenarios (preregistration Sec 5.4)
ACCOUNT_SIZES = [100.0, 1_000.0, 10_000.0]
VPS_SCENARIOS = [
    ("local_pc_0", 0.0, "assumed zero cash host fee; power/ISP/uptime/sleep risks"),
    ("vps_entry_5", 5.0, "assumed low-tier cloud VPS"),
    ("vps_standard_10", 10.0, "assumed standard single-region VPS"),
    ("vps_higher_20", 20.0, "assumed higher-uptime / low-latency VPS"),
]

# Exclusion lists for pure-crypto spot-analogous classification (diagnostic)
KNOWN_STABLECOINS = {
    "USDCUSDT",
    "USDEUSDT",
    "FDUSDUSDT",
    "TUSDUSDT",
    "DAIUSDT",
    "USDTUSDT",
    "USDPUSDT",
    "PYUSDUSDT",
    "BUSDUSDT",
    "USDSUSDT",
    "USD1USDT",
    "EURUSDT",
}
KNOWN_COMMODITY_RWA = {"PAXGUSDT", "XAUTUSDT"}

# Scaling levels for target allocation & partial rebalance feasibility (preregistration Sec 5.2)
SCALES = {
    "full_100": 1.00,
    "vol20_38": 0.38,  # assumed 20% vol target @ 60% crypto vol, rho=0.70
    "vol15_29": 0.29,  # assumed 15% vol target @ 60% crypto vol, rho=0.70
    "rebal_25": 0.25,
    "rebal_10": 0.10,
}

# Pre-registered 100 USDT feasibility rule thresholds (preregistration Sec 5.3, amended RT-P0-03)
PREREG_ORIG_MAX_MIN_ORDER_USDT = 5.00  # original |a| >= 0.25 at $20 slot (unquantized; 0/517 pass quantized)
PREREG_SENS_MAX_MIN_ORDER_USDT = 5.60  # sensitivity check |a| >= 0.28 at $20 slot (quantized)
PREREG_MAX_MIN_ORDER_USDT = 6.00       # amended RT-P0-03 quantized rule: |a| >= 0.30 at $20 slot
PREREG_MAX_STEP_USDT = 1.00
PREREG_STRICT_STEP_USDT = 0.15
MIN_AGE_DAYS = 60.0
MAX_STEP_PCT_OF_ORDER = 0.05  # 5% of target order (preregistration Sec 5.5)


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def parse_filters(sym_obj: dict[str, Any]) -> dict[str, Any]:
    """Parse MIN_NOTIONAL/NOTIONAL, LOT_SIZE, MARKET_LOT_SIZE, PRICE_FILTER strictly."""
    sym = sym_obj["symbol"]
    fmap = {fl["filterType"]: fl for fl in sym_obj.get("filters", [])}

    # Notional filter: Futures exchangeInfo uses MIN_NOTIONAL -> 'notional'; fallback NOTIONAL -> 'minNotional'
    if "MIN_NOTIONAL" in fmap:
        nf = fmap["MIN_NOTIONAL"]
        notional_filter_type = "MIN_NOTIONAL"
        min_notional = float(nf.get("notional", nf.get("minNotional")))
    elif "NOTIONAL" in fmap:
        nf = fmap["NOTIONAL"]
        notional_filter_type = "NOTIONAL"
        min_notional = float(nf.get("minNotional", nf.get("notional")))
    else:
        raise ValueError(f"Symbol {sym} missing both MIN_NOTIONAL and NOTIONAL filters")

    if "LOT_SIZE" not in fmap:
        raise ValueError(f"Symbol {sym} missing LOT_SIZE filter")
    ls = fmap["LOT_SIZE"]
    lot_step = float(ls["stepSize"])
    lot_min_qty = float(ls["minQty"])
    lot_max_qty = float(ls["maxQty"])

    if "MARKET_LOT_SIZE" in fmap:
        mls = fmap["MARKET_LOT_SIZE"]
        mkt_lot_missing = False
        mkt_lot_step = float(mls["stepSize"])
        mkt_lot_min_qty = float(mls["minQty"])
        mkt_lot_max_qty = float(mls["maxQty"])
    else:
        mkt_lot_missing = True
        mkt_lot_step = lot_step
        mkt_lot_min_qty = lot_min_qty
        mkt_lot_max_qty = lot_max_qty

    if "PRICE_FILTER" not in fmap:
        raise ValueError(f"Symbol {sym} missing PRICE_FILTER")
    pf = fmap["PRICE_FILTER"]
    tick_size = float(pf["tickSize"])
    min_price = float(pf["minPrice"])
    max_price = float(pf["maxPrice"])

    # Stricter constraint for market/taker orders
    eff_step_size = max(lot_step, mkt_lot_step)
    eff_min_qty = max(lot_min_qty, mkt_lot_min_qty)
    eff_max_qty = min(lot_max_qty, mkt_lot_max_qty)

    return {
        "notional_filter_type": notional_filter_type,
        "min_notional_usdt": min_notional,
        "lot_step_size": lot_step,
        "lot_min_qty": lot_min_qty,
        "lot_max_qty": lot_max_qty,
        "mkt_lot_missing": mkt_lot_missing,
        "mkt_lot_step_size": mkt_lot_step,
        "mkt_lot_min_qty": mkt_lot_min_qty,
        "mkt_lot_max_qty": mkt_lot_max_qty,
        "effective_step_size": eff_step_size,
        "effective_min_qty": eff_min_qty,
        "effective_max_qty": eff_max_qty,
        "tick_size": tick_size,
        "min_price": min_price,
        "max_price": max_price,
    }


def floor_to_step(qty: float, step: float) -> float:
    if step <= 0:
        return qty
    return math.floor((qty + 1e-12 * step) / step) * step


def min_equity_for_basket(
    sub: pd.DataFrame,
    n_slots: int,
    scale: float,
    include_step_cap: bool,
    step_cap_pct: float = MAX_STEP_PCT_OF_ORDER,
    use_quantized_min: bool = True,
) -> float:
    """Smallest account equity E so EVERY coin in sub satisfies target order constraints at <= 1x."""
    if len(sub) == 0:
        return math.nan
    col = "smallest_valid_order_usdt" if use_quantized_min else "effective_min_order_usdt"
    req_order_order = sub[col].max()
    if include_step_cap:
        req_order_step = sub["lot_step_usdt"].max() / step_cap_pct
        req_order = max(req_order_order, req_order_step)
    else:
        req_order = req_order_order
    return (req_order / scale) * n_slots


def main() -> None:
    ex_raw = load_json(PHASE0_DIR / "exchange_info.json")
    tp_raw = load_json(PHASE0_DIR / "ticker_prices.json")
    bt_raw = load_json(PHASE0_DIR / "book_tickers.json")
    t24_raw = load_json(PHASE0_DIR / "ticker_24hr.json")

    ref_utc_str = ex_raw.get("_fetched_utc", tp_raw.get("_fetched_utc"))
    ref_dt = datetime.fromisoformat(ref_utc_str)

    tp_map = {x["symbol"]: float(x["price"]) for x in tp_raw["data"]}
    bt_map = {x["symbol"]: x for x in bt_raw["data"]}
    t24_map = {x["symbol"]: x for x in t24_raw["data"]}

    # Audit full exchangeInfo universe counts before filtering
    all_symbols = ex_raw["symbols"]
    tradifi_top = []
    for s in all_symbols:
        if (
            s.get("contractType") == "TRADIFI_PERPETUAL"
            and s.get("status") == "TRADING"
            and s.get("quoteAsset") == "USDT"
            and s.get("marginAsset") == "USDT"
        ):
            qv = float(t24_map.get(s["symbol"], {}).get("quoteVolume", 0.0))
            tradifi_top.append((s["symbol"], s.get("underlyingType"), qv))
    tradifi_top.sort(key=lambda x: -x[2])

    rows: list[dict[str, Any]] = []
    for s in all_symbols:
        sym = s["symbol"]
        if (
            s.get("contractType") != "PERPETUAL"
            or s.get("status") != "TRADING"
            or s.get("quoteAsset") != "USDT"
            or s.get("marginAsset") != "USDT"
        ):
            continue
        if not sym.endswith("USDT") or re.search(r"_[0-9]{6}$", sym):
            continue

        parsed = parse_filters(s)
        last_price = tp_map.get(sym, math.nan)
        bt = bt_map.get(sym)
        if bt is not None:
            bid_price = float(bt["bidPrice"])
            ask_price = float(bt["askPrice"])
            bid_qty = float(bt["bidQty"])
            ask_qty = float(bt["askQty"])
        else:
            bid_price = ask_price = bid_qty = ask_qty = math.nan

        if bid_price > 0 and ask_price >= bid_price:
            mid_price = 0.5 * (bid_price + ask_price)
            spread_bps = (ask_price - bid_price) / mid_price * 1e4
            price_source = "book_mid"
        else:
            mid_price = last_price
            spread_bps = math.nan
            price_source = "last_price_fallback"

        t24 = t24_map.get(sym, {})
        quote_volume_24h = float(t24.get("quoteVolume", 0.0))
        base_volume_24h = float(t24.get("volume", 0.0))
        trades_24h = int(t24.get("count", 0))

        onboard_ms = int(s["onboardDate"])
        onboard_dt = datetime.fromtimestamp(onboard_ms / 1000.0, tz=timezone.utc)
        age_days = (ref_dt - onboard_dt).total_seconds() / 86400.0

        underlying_type = s.get("underlyingType", "")
        underlying_subtypes = s.get("underlyingSubType", []) or []
        subtypes_str = "|".join(underlying_subtypes)

        # RT-P0-11 fix: require explicit "Crypto" subtype; do not let non-empty subtype bypass filter
        is_crypto_coin = (underlying_type == "COIN") and ("Crypto" in underlying_subtypes)
        is_index = underlying_type == "INDEX"
        is_stablecoin = sym in KNOWN_STABLECOINS
        is_commodity_rwa = sym in KNOWN_COMMODITY_RWA
        is_pure_crypto_eligible = is_crypto_coin and not is_index and not is_stablecoin and not is_commodity_rwa

        lot_step_usdt = parsed["effective_step_size"] * mid_price
        lot_min_qty_usdt = parsed["effective_min_qty"] * mid_price
        eff_min_order_usdt = max(parsed["min_notional_usdt"], lot_step_usdt, lot_min_qty_usdt)
        # Exact quantized smallest valid order notional (must be integer multiple of effective_step_size
        # and satisfy both min_notional and effective_min_qty)
        if lot_step_usdt > 0:
            min_valid_steps = max(
                1,
                math.ceil((parsed["min_notional_usdt"] - 1e-12) / lot_step_usdt),
                math.ceil((parsed["effective_min_qty"] - 1e-12 * parsed["effective_step_size"]) / parsed["effective_step_size"]),
            )
            smallest_valid_order_usdt = min_valid_steps * lot_step_usdt
        else:
            min_valid_steps = 0
            smallest_valid_order_usdt = eff_min_order_usdt
        tick_bps = (parsed["tick_size"] / mid_price * 1e4) if mid_price > 0 else math.nan

        # RT-P0-03 fix: distinguish MIN_NOTIONAL+STEP_SIZE when integer-step rounding jumps past min_notional
        if lot_step_usdt >= parsed["min_notional_usdt"] and lot_step_usdt >= lot_min_qty_usdt:
            binding_constraint = "LOT_STEP"
        elif lot_min_qty_usdt > parsed["min_notional_usdt"] and lot_min_qty_usdt > lot_step_usdt:
            binding_constraint = "MIN_QTY"
        elif smallest_valid_order_usdt > parsed["min_notional_usdt"] + 1e-9:
            binding_constraint = "MIN_NOTIONAL+STEP_SIZE"
        else:
            binding_constraint = "MIN_NOTIONAL"

        # Live cost floor (VIP 0 no BNB + half-spread + assumed slippage stress)
        half_spread_bps = 0.5 * spread_bps if not math.isnan(spread_bps) else math.nan
        cost_floor_bps_side = VIP0_TAKER_BPS_SIDE + half_spread_bps
        cost_floor_bps_rt = 2.0 * VIP0_TAKER_BPS_SIDE + spread_bps
        all_in_bps_rt_stress = cost_floor_bps_rt + ASSUMED_SLIPPAGE_BPS_RT

        row: dict[str, Any] = {
            "symbol": sym,
            "base_asset": s["baseAsset"],
            "underlying_type": underlying_type,
            "underlying_subtypes": subtypes_str,
            "onboard_date_utc": onboard_dt.strftime("%Y-%m-%d"),
            "age_days": round(age_days, 1),
            "quote_volume_24h_usdt": quote_volume_24h,
            "base_volume_24h": base_volume_24h,
            "trades_24h": trades_24h,
            "last_price": last_price,
            "bid_price": bid_price,
            "ask_price": ask_price,
            "mid_price": mid_price,
            "price_source": price_source,
            "bid_qty": bid_qty,
            "ask_qty": ask_qty,
            "spread_bps": spread_bps,
            "tick_size": parsed["tick_size"],
            "tick_bps": tick_bps,
            "notional_filter_type": parsed["notional_filter_type"],
            "min_notional_usdt": parsed["min_notional_usdt"],
            "lot_step_size": parsed["lot_step_size"],
            "mkt_lot_step_size": parsed["mkt_lot_step_size"],
            "effective_step_size": parsed["effective_step_size"],
            "lot_min_qty": parsed["lot_min_qty"],
            "mkt_lot_min_qty": parsed["mkt_lot_min_qty"],
            "effective_min_qty": parsed["effective_min_qty"],
            "lot_max_qty": parsed["lot_max_qty"],
            "mkt_lot_max_qty": parsed["mkt_lot_max_qty"],
            "mkt_lot_missing": parsed["mkt_lot_missing"],
            "lot_step_usdt": lot_step_usdt,
            "lot_min_qty_usdt": lot_min_qty_usdt,
            "effective_min_order_usdt": eff_min_order_usdt,
            "min_valid_steps": min_valid_steps,
            "smallest_valid_order_usdt": smallest_valid_order_usdt,
            "binding_constraint": binding_constraint,
            "taker_fee_bps_side": VIP0_TAKER_BPS_SIDE,
            "maker_fee_bps_side": VIP0_MAKER_BPS_SIDE,
            "cost_floor_bps_side": cost_floor_bps_side,
            "cost_floor_bps_rt": cost_floor_bps_rt,
            "slippage_stress_bps_rt": ASSUMED_SLIPPAGE_BPS_RT,
            "all_in_bps_rt_stress": all_in_bps_rt_stress,
            "is_crypto_coin": is_crypto_coin,
            "is_index": is_index,
            "is_stablecoin": is_stablecoin,
            "is_commodity_rwa": is_commodity_rwa,
            "is_pure_crypto_eligible": is_pure_crypto_eligible,
            "passes_age_60d": age_days >= MIN_AGE_DAYS,
            "passes_prereg_100": (
                is_pure_crypto_eligible
                and age_days >= MIN_AGE_DAYS
                and smallest_valid_order_usdt <= PREREG_MAX_MIN_ORDER_USDT
                and lot_step_usdt <= PREREG_MAX_STEP_USDT
            ),
            "passes_prereg_100_strict": (
                is_pure_crypto_eligible
                and age_days >= MIN_AGE_DAYS
                and smallest_valid_order_usdt <= PREREG_MAX_MIN_ORDER_USDT
                and lot_step_usdt <= PREREG_STRICT_STEP_USDT
            ),
            "passes_prereg_100_q500": (
                is_pure_crypto_eligible
                and age_days >= MIN_AGE_DAYS
                and smallest_valid_order_usdt <= PREREG_ORIG_MAX_MIN_ORDER_USDT
                and lot_step_usdt <= PREREG_MAX_STEP_USDT
            ),
            "passes_prereg_100_q560": (
                is_pure_crypto_eligible
                and age_days >= MIN_AGE_DAYS
                and smallest_valid_order_usdt <= PREREG_SENS_MAX_MIN_ORDER_USDT
                and lot_step_usdt <= PREREG_MAX_STEP_USDT
            ),
            "passes_prereg_100_unquant_500": (
                is_pure_crypto_eligible
                and age_days >= MIN_AGE_DAYS
                and eff_min_order_usdt <= PREREG_ORIG_MAX_MIN_ORDER_USDT
                and lot_step_usdt <= PREREG_MAX_STEP_USDT
            ),
        }

        # Slot fit & step-size rounding metrics
        slot_configs = [
            ("e100_n30", 100.0, 30),
            ("e100_n5", 100.0, 5),
            ("e100_n4", 100.0, 4),
            ("e100_n3", 100.0, 3),
            ("e100_n1", 100.0, 1),
            ("e1k_n30", 1_000.0, 30),
            ("e1k_n5", 1_000.0, 5),
            ("e10k_n30", 10_000.0, 30),
            ("e10k_n5", 10_000.0, 5),
        ]
        for tag, eq, n in slot_configs:
            slot = eq / n
            row[f"fit_{tag}_full"] = smallest_valid_order_usdt <= slot
            row[f"fit_{tag}_postfloor"] = smallest_valid_order_usdt <= slot
            row[f"half_step_pct_{tag}"] = 0.5 * lot_step_usdt / slot * 100.0
            row[f"full_step_pct_{tag}"] = lot_step_usdt / slot * 100.0
            # Exact floor-rounded notional error on full slot
            if smallest_valid_order_usdt <= slot:
                floored_notional = floor_to_step(slot / mid_price, parsed["effective_step_size"]) * mid_price
                row[f"floor_err_pct_{tag}"] = (slot - floored_notional) / slot * 100.0
            else:
                row[f"floor_err_pct_{tag}"] = math.nan

        # Partial target & rebalance feasibility at $100 N=5 ($20 slot) and $1,000 N=5 ($200 slot)
        for eq_tag, slot in [("e100_n5", 20.0), ("e1k_n5", 200.0), ("e10k_n5", 2000.0), ("e1k_n30", 1000.0 / 30.0)]:
            for sc_tag, sc in SCALES.items():
                tgt = slot * sc
                row[f"fit_{eq_tag}_{sc_tag}"] = smallest_valid_order_usdt <= tgt
                if eq_tag == "e100_n5":
                    row[f"half_step_pct_{eq_tag}_{sc_tag}"] = 0.5 * lot_step_usdt / tgt * 100.0

        # Smallest single-slot equity where quantized valid order fits at full 100% / 38% / 10% (RT-P0-03 fix)
        row["min_slot_usdt_full"] = smallest_valid_order_usdt
        row["min_slot_usdt_vol20"] = smallest_valid_order_usdt / 0.38
        row["min_slot_usdt_rebal10"] = smallest_valid_order_usdt / 0.10
        row["min_slot_usdt_step5pct_full"] = max(smallest_valid_order_usdt, lot_step_usdt / 0.05)

        rows.append(row)

    df = pd.DataFrame(rows)
    df = df.sort_values(["quote_volume_24h_usdt", "symbol"], ascending=[False, True]).reset_index(drop=True)
    df.insert(0, "rank_qv_24h", np.arange(1, len(df) + 1))

    # Pre-registered ranks among eligible passing symbols
    pass_idx = df.index[df["passes_prereg_100"]]
    df["rank_prereg_100"] = np.nan
    df.loc[pass_idx, "rank_prereg_100"] = np.arange(1, len(pass_idx) + 1)

    strict_idx = df.index[df["passes_prereg_100_strict"]]
    df["rank_prereg_100_strict"] = np.nan
    df.loc[strict_idx, "rank_prereg_100_strict"] = np.arange(1, len(strict_idx) + 1)

    out_sym = PHASE0_DIR / "symbol_feasibility.parquet"
    _round_like_csv(df, 8).to_parquet(out_sym, index=False)

    # Build account_comparison.parquet
    baskets: dict[str, tuple[pd.DataFrame, int]] = {
        "top30_unfiltered": (df.head(30), 30),
        "top30_prereg_alt_only": (df[df["passes_prereg_100"]].head(30), 30),
        "top5_unfiltered": (df.head(5), 5),
        "top5_prereg_100": (df[df["passes_prereg_100"]].head(5), 5),
        "top5_prereg_100_strict": (df[df["passes_prereg_100_strict"]].head(5), 5),
        "top4_prereg_100": (df[df["passes_prereg_100"]].head(4), 4),
        "top3_unfiltered": (df.head(3), 3),
        "top3_prereg_100": (df[df["passes_prereg_100"]].head(3), 3),
        "single_btc": (df[df["symbol"] == "BTCUSDT"], 1),
        "single_eth": (df[df["symbol"] == "ETHUSDT"], 1),
        "single_top1_prereg": (df[df["passes_prereg_100"]].head(1), 1),
    }

    comp_rows: list[dict[str, Any]] = []
    # Section A: Basket x Account Size x Fixed-Cost Tier
    for b_name, (sub, n_slots) in baskets.items():
        syms_preview = ",".join(sub["symbol"].tolist()[:5]) + ("..." if len(sub) > 5 else "")
        min_eq_order_full = min_equity_for_basket(sub, n_slots, 1.00, include_step_cap=False)
        min_eq_order_vol20 = min_equity_for_basket(sub, n_slots, 0.38, include_step_cap=False)
        min_eq_order_vol15 = min_equity_for_basket(sub, n_slots, 0.29, include_step_cap=False)
        min_eq_order_rebal10 = min_equity_for_basket(sub, n_slots, 0.10, include_step_cap=False)

        min_eq_exec_full = min_equity_for_basket(sub, n_slots, 1.00, include_step_cap=True)
        min_eq_exec_vol20 = min_equity_for_basket(sub, n_slots, 0.38, include_step_cap=True)
        min_eq_exec_vol15 = min_equity_for_basket(sub, n_slots, 0.29, include_step_cap=True)
        min_eq_exec_rebal10 = min_equity_for_basket(sub, n_slots, 0.10, include_step_cap=True)

        mean_spread_bps = float(sub["spread_bps"].mean())
        mean_cost_rt_bps = float(sub["cost_floor_bps_rt"].mean())
        mean_stress_rt_bps = float(sub["all_in_bps_rt_stress"].mean())

        for eq in ACCOUNT_SIZES:
            slot = eq / n_slots
            n_fit_full = int((sub["smallest_valid_order_usdt"] <= slot).sum())
            n_fit_vol20 = int((sub["smallest_valid_order_usdt"] <= slot * 0.38).sum())
            n_fit_vol15 = int((sub["smallest_valid_order_usdt"] <= slot * 0.29).sum())
            n_fit_rebal10 = int((sub["smallest_valid_order_usdt"] <= slot * 0.10).sum())
            max_half_step_full = float((0.5 * sub["lot_step_usdt"] / slot * 100.0).max())
            max_full_step_full = float((sub["lot_step_usdt"] / slot * 100.0).max())
            mean_half_step_full = float((0.5 * sub["lot_step_usdt"] / slot * 100.0).mean())

            for vps_name, c_mo, vps_note in VPS_SCENARIOS:
                c_yr = 12.0 * c_mo
                drag_pct = c_yr / eq * 100.0
                # Required Sharpe at sigma=20% and 15% (before turnover costs)
                sr_arith_20 = (c_yr / eq) / 0.20
                sr_log_20 = (c_yr / eq + 0.5 * 0.20**2) / 0.20
                sr_arith_15 = (c_yr / eq) / 0.15
                sr_log_15 = (c_yr / eq + 0.5 * 0.15**2) / 0.15

                # Economic fixed-cost minimum (<= 5%/yr and <= 2%/yr)
                min_eq_fc_5pct = c_yr / 0.05 if c_yr > 0 else 0.0
                min_eq_fc_2pct = c_yr / 0.02 if c_yr > 0 else 0.0
                # Sharpe-drag <= 0.25 minimum
                min_eq_sr025_v20 = c_yr / (0.25 * 0.20) if c_yr > 0 else 0.0
                min_eq_sr025_v15 = c_yr / (0.25 * 0.15) if c_yr > 0 else 0.0

                comp_rows.append(
                    {
                        "basket": b_name,
                        "n_slots": n_slots,
                        "symbols_preview": syms_preview,
                        "account_usdt": eq,
                        "slot_usdt": slot,
                        "vps_tier": vps_name,
                        "vps_cost_mo_usdt": c_mo,
                        "vps_cost_yr_usdt": c_yr,
                        "vps_drag_pct_yr": drag_pct,
                        "api_cost_mo_usdt": 0.0,
                        "n_coins_fit_full": n_fit_full,
                        "n_coins_fit_vol20_38pct": n_fit_vol20,
                        "n_coins_fit_vol15_29pct": n_fit_vol15,
                        "n_coins_fit_rebal10pct": n_fit_rebal10,
                        "pct_coins_reject_full": (1.0 - n_fit_full / n_slots) * 100.0,
                        "max_half_step_pct_full": max_half_step_full,
                        "mean_half_step_pct_full": mean_half_step_full,
                        "max_full_step_pct_full": max_full_step_full,
                        "mean_spread_bps": mean_spread_bps,
                        "mean_cost_floor_rt_bps": mean_cost_rt_bps,
                        "mean_all_in_stress_rt_bps": mean_stress_rt_bps,
                        "breakeven_sr_arith_v20": sr_arith_20,
                        "breakeven_sr_log_v20": sr_log_20,
                        "breakeven_sr_arith_v15": sr_arith_15,
                        "breakeven_sr_log_v15": sr_log_15,
                        "min_eq_order_only_full": min_eq_order_full,
                        "min_eq_order_only_vol20": min_eq_order_vol20,
                        "min_eq_order_only_vol15": min_eq_order_vol15,
                        "min_eq_order_only_rebal10": min_eq_order_rebal10,
                        "min_eq_exec_step5pct_full": min_eq_exec_full,
                        "min_eq_exec_step5pct_vol20": min_eq_exec_vol20,
                        "min_eq_exec_step5pct_vol15": min_eq_exec_vol15,
                        "min_eq_exec_step5pct_rebal10": min_eq_exec_rebal10,
                        "min_eq_fixed_cost_5pct": min_eq_fc_5pct,
                        "min_eq_fixed_cost_2pct": min_eq_fc_2pct,
                        "min_eq_sr_drag_025_v20": min_eq_sr025_v20,
                        "min_eq_sr_drag_025_v15": min_eq_sr025_v15,
                        "viable_all_orders_full": n_fit_full == n_slots,
                        "viable_fc_5pct": drag_pct <= 5.0,
                        "viable_combined_full_fc5": (n_fit_full == n_slots) and (drag_pct <= 5.0),
                        "vps_note": vps_note,
                    }
                )

    comp_df = pd.DataFrame(comp_rows)
    out_comp = PHASE0_DIR / "account_comparison.parquet"
    _round_like_csv(comp_df, 6).to_parquet(out_comp, index=False)

    # Print concise quantitative summary for report verification
    print(f"Snapshot UTC: {ref_utc_str}")
    print(f"TRADING USDT-M PERPETUAL symbols written: {len(df)}")
    print(f"TRADIFI_PERPETUAL (TRADING USDT) excluded: {len(tradifi_top)}")
    print(f"Pure crypto eligible (RT-P0-11 strict 'Crypto' subtype): {int(df['is_pure_crypto_eligible'].sum())}")
    print(f"Passing prereg 100 USDT (quant <=$6.00 |a|>=0.30, step<=$1): {int(df['passes_prereg_100'].sum())}")
    print(f"Passing prereg 100 USDT strict (quant <=$6.00, step<=$0.15): {int(df['passes_prereg_100_strict'].sum())}")
    print(f"Passing prereg 100 USDT (quant <=$5.00 |a|>=0.25, step<=$1): {int(df['passes_prereg_100_q500'].sum())}")
    print(f"Passing prereg 100 USDT (quant <=$5.60 |a|>=0.28, step<=$1): {int(df['passes_prereg_100_q560'].sum())}")
    print(f"Passing prereg 100 USDT (unquant eff<=$5.00, step<=$1): {int(df['passes_prereg_100_unquant_500'].sum())}")
    print("\n--- BINDING CONSTRAINTS (517 TRADING USDT-M PERPETUALs) ---")
    print(df["binding_constraint"].value_counts().to_string())

    top30 = df.head(30)
    print("\n--- TOP-30 FIT COUNTS (out of 30, exact post-floor quantized) ---")
    for col in [
        "fit_e100_n30_postfloor",
        "fit_e100_n5_postfloor",
        "fit_e100_n4_postfloor",
        "fit_e100_n3_postfloor",
        "fit_e100_n1_postfloor",
        "fit_e1k_n30_postfloor",
        "fit_e1k_n5_postfloor",
        "fit_e10k_n30_postfloor",
        "fit_e10k_n5_postfloor",
    ]:
        print(f"  {col:26s}: {int(top30[col].sum()):2d} / 30")

    print("\n--- TOP-5 PRE-REGISTERED 100 USDT ($5 minN, $1 step) ---")
    p5 = df[df["passes_prereg_100"]].head(5)
    for _, r in p5.iterrows():
        print(
            f"  #{int(r['rank_prereg_100'])} (qv#{int(r['rank_qv_24h']):2d}) {r['symbol']:12s} "
            f"qv=${r['quote_volume_24h_usdt']/1e6:7.1f}M mid=${r['mid_price']:10.5f} "
            f"eff=${r['effective_min_order_usdt']:4.2f} step=${r['lot_step_usdt']:.4f} "
            f"spr={r['spread_bps']:.2f}bp rtFloor={r['cost_floor_bps_rt']:.2f}bp "
            f"rtStress={r['all_in_bps_rt_stress']:.2f}bp "
            f"hStep@20={r['half_step_pct_e100_n5']:.2f}% hStep@7.6(v20)={r['half_step_pct_e100_n5_vol20_38']:.2f}%"
        )

    print("\n--- TOP-5 PRE-REGISTERED STRICT (<= $0.15 step) ---")
    p5s = df[df["passes_prereg_100_strict"]].head(5)
    for _, r in p5s.iterrows():
        print(
            f"  #{int(r['rank_prereg_100_strict'])} (qv#{int(r['rank_qv_24h']):2d}) {r['symbol']:12s} "
            f"qv=${r['quote_volume_24h_usdt']/1e6:7.1f}M eff=${r['effective_min_order_usdt']:4.2f} "
            f"step=${r['lot_step_usdt']:.4f} spr={r['spread_bps']:.2f}bp hStep@20={r['half_step_pct_e100_n5']:.2f}%"
        )

    print("\n--- SMALLEST VIABLE ACCOUNTS (execution & economic) ---")
    sv = comp_df[(comp_df["account_usdt"] == 100.0) & (comp_df["vps_tier"] == "vps_entry_5")]
    for _, r in sv.iterrows():
        print(
            f"  {r['basket']:24s} ordFull=${r['min_eq_order_only_full']:8.1f} "
            f"ordReb10=${r['min_eq_order_only_rebal10']:9.1f} "
            f"execFull=${r['min_eq_exec_step5pct_full']:9.1f} "
            f"execVol20=${r['min_eq_exec_step5pct_vol20']:9.1f} "
            f"execReb10=${r['min_eq_exec_step5pct_rebal10']:10.1f}"
        )


if __name__ == "__main__":
    main()
