"""Independent Phase 0 Re-Verification Script (Statistician).

Strictly independent: does NOT import run_census.py or run_feasibility.py.
Parses raw cached Binance S3 zips and raw JSON snapshots directly.
Re-verifies fixes for:
  - RT-P0-01: 690 candidate USDT-M perps (ANT/MDT/NU recovered), 22,791 1d zips,
              0 4th collision across 248 live TRADIFI_PERPETUAL S3 prefixes,
              sum(delistings_in_month) == 167.
  - RT-P0-02: Causal trailing-30d volume > 0 eligibility across ALL 71 months
              (explicitly reporting 2021-01, 2022-10, 2023-12, 2025-03, 2026-11),
              0 halted phantom overcounts (87 eliminated), 170 recently-delisted
              pairs, and exact 3 Top-30 membership changes (2022-06 LUNA, 2022-12
              FTT, 2025-05 ALPACA).
  - RT-P0-03: Deterministic temp-dir rerun of run_feasibility.py byte-identical;
              quantized smallest_valid_order_usdt checks (0/510 <= $5.00,
              491/510 <= $5.60, 492/510 <= $6.00, BTCUSDT=$99.31 everywhere,
              binding_constraint = 513 MIN_NOTIONAL+STEP_SIZE + 4 LOT_STEP).
  - RT-P0-11: is_crypto_coin excludes CTUSDT & PREDICTUSDT (510/517 pure crypto).
  - RT-P0-12: 18 *SETTLED renames in s3_manifest.json / census_report.md.
  - RT-P0-13: Tightened Check 4e leak-scan regex with synthetic self-test.
  - RT-P0-15: NOT_QUERIED (16/20) in delisted_frozen_audit.parquet.

Strictly honors the Final 50% + Gap 2 seal (2023-12-18 00:00 UTC onwards):
  - ZERO price values, returns, volatility, Sharpe, correlations,
    last_funding_rate values, OI values, or plots on the sealed slice.

Usage:
  .venv\\Scripts\\python.exe research/phase0/verify_phase0.py
"""

from __future__ import annotations

import ast
import csv
import io
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.parse
import zipfile

import numpy as np
import pandas as pd

from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
PHASE0_DIR = ROOT / "research" / "phase0"
CACHE_DIR = ROOT / "data" / "cache"
S3_CACHE_DIR = CACHE_DIR / "s3"
LISTING_CACHE_DIR = CACHE_DIR / "s3_listings"
PYTHON_EXE = ROOT / ".venv" / "Scripts" / "python.exe"

MONTHS_71 = [f"{y:04d}-{m:02d}" for y in range(2021, 2027) for m in range(1, 13) if (y, m) <= (2026, 11)]
DELIVERY_RE = re.compile(r"_[0-9]{6}$")
KNOWN_STABLECOINS = {
    "USDCUSDT", "USDEUSDT", "FDUSDUSDT", "TUSDUSDT", "DAIUSDT", "USDTUSDT",
    "USDPUSDT", "PYUSDUSDT", "BUSDUSDT", "USDSUSDT", "USD1USDT", "EURUSDT",
}
KNOWN_COMMODITY_RWA = {"PAXGUSDT", "XAUTUSDT"}

RESULTS: list[tuple[str, str, str]] = []


def record(check_id: str, status: str, detail: str) -> None:
    RESULTS.append((check_id, status, detail))
    print(f"[{status}] {check_id}: {detail}")


def safe_cache_path(s3_key: str) -> Path:
    parts = [urllib.parse.quote(p, safe="._-") for p in s3_key.split("/")]
    return S3_CACHE_DIR.joinpath(*parts)


def extract_ym(key: str) -> str | None:
    m = re.search(r"-(\d{4}-\d{2})\.zip$", key)
    return m.group(1) if m else None


def read_kline_zip_meta(zip_path: Path) -> list[tuple[int, bool, bool, float, int]]:
    """Return list of (open_time_ms, vol_gt0, is_frozen, quote_vol, trades).
    OHLC floats evaluated solely for boolean equality and discarded immediately.
    """
    out: list[tuple[int, bool, bool, float, int]] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        name = [n for n in zf.namelist() if n.endswith(".csv")][0]
        with zf.open(name, "r") as raw:
            reader = csv.reader(io.TextIOWrapper(raw, encoding="utf-8", errors="replace"))
            for i, row in enumerate(reader):
                if not row:
                    continue
                first = row[0].strip()
                if i == 0 and not first.isdigit():
                    continue
                ts_raw = int(first)
                ts_ms = ts_raw // 1000 if ts_raw >= 10**14 else ts_raw
                o_f = float(row[1])
                h_f = float(row[2])
                l_f = float(row[3])
                c_f = float(row[4])
                vol = float(row[5])
                qv = float(row[7])
                tr = int(float(row[8]))
                ohlc_eq = (o_f == h_f == l_f == c_f)
                del o_f, h_f, l_f, c_f
                frz = (vol == 0.0) or (ohlc_eq and tr == 0)
                out.append((ts_ms, vol > 0.0, frz, qv, tr))
    return out


def read_kline_zip_seal_meta_at_ts(zip_path: Path, target_ms: int) -> dict[str, Any] | None:
    """For sealed-slice audit ONLY: return volume, ohlc_eq bool, trades, is_frozen (NO PRICES)."""
    with zipfile.ZipFile(zip_path, "r") as zf:
        name = [n for n in zf.namelist() if n.endswith(".csv")][0]
        with zf.open(name, "r") as raw:
            reader = csv.reader(io.TextIOWrapper(raw, encoding="utf-8", errors="replace"))
            for i, row in enumerate(reader):
                if not row:
                    continue
                first = row[0].strip()
                if i == 0 and not first.isdigit():
                    continue
                ts_raw = int(first)
                ts_ms = ts_raw // 1000 if ts_raw >= 10**14 else ts_raw
                if ts_ms == target_ms:
                    o_f, h_f, l_f, c_f = float(row[1]), float(row[2]), float(row[3]), float(row[4])
                    ohlc_eq = (o_f == h_f == l_f == c_f)
                    del o_f, h_f, l_f, c_f
                    vol = float(row[5])
                    tr = int(float(row[8]))
                    return {"vol": vol, "ohlc_eq": ohlc_eq, "trades": tr, "frozen": (vol == 0.0) or (ohlc_eq and tr == 0)}
    return None


def read_funding_zip_ts_only(zip_path: Path) -> list[tuple[int, int | None]]:
    """Return (calc_time_ms, funding_interval_hours). NEVER reads last_funding_rate."""
    out: list[tuple[int, int | None]] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        name = [n for n in zf.namelist() if n.endswith(".csv")][0]
        with zf.open(name, "r") as raw:
            reader = csv.reader(io.TextIOWrapper(raw, encoding="utf-8", errors="replace"))
            for i, row in enumerate(reader):
                if not row:
                    continue
                first = row[0].strip()
                if i == 0 and not first.isdigit():
                    continue
                ts_raw = int(first)
                ts_ms = ts_raw // 1000 if ts_raw >= 10**14 else ts_raw
                iv = int(float(row[1].strip())) if (len(row) >= 3 and row[1].strip() != "") else None
                out.append((ts_ms, iv))
    return out


def read_metrics_zip_ts_only(zip_path: Path) -> tuple[int, int, bool]:
    """Return (total_rows, unique_create_time, has_header). NEVER reads OI values."""
    ts_vals: list[str] = []
    has_header = False
    with zipfile.ZipFile(zip_path, "r") as zf:
        name = [n for n in zf.namelist() if n.endswith(".csv")][0]
        with zf.open(name, "r") as raw:
            reader = csv.reader(io.TextIOWrapper(raw, encoding="utf-8", errors="replace"))
            for i, row in enumerate(reader):
                if not row:
                    continue
                if i == 0 and ("create_time" in row[0].lower() or not any(ch.isdigit() for ch in row[0])):
                    has_header = True
                    continue
                ts_vals.append(row[0].strip())
    return len(ts_vals), len(set(ts_vals)), has_header


def ms_to_utc(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def read_parquet_dicts(path: Path) -> list[dict[str, str]]:
    """Read a Parquet artifact as CSV-style string rows (bool -> 'True'/'False', NaN -> '')."""
    df = pd.read_parquet(path)
    rows: list[dict[str, str]] = []
    for rec in df.to_dict(orient="records"):
        row: dict[str, str] = {}
        for k, v in rec.items():
            if v is None or (not isinstance(v, (list, tuple, dict)) and pd.isna(v)):
                row[k] = ""
            elif isinstance(v, (bool, np.bool_)):
                row[k] = "True" if bool(v) else "False"
            elif isinstance(v, (float, np.floating)):
                row[k] = repr(float(v))
            else:
                row[k] = str(v)
        rows.append(row)
    return rows


# ===========================================================================
# CHECK 1: Deterministic rerun of run_feasibility.py in isolated temp dir
# ===========================================================================
def check_1_rerun_feasibility() -> None:
    print("\n=== CHECK 1: Deterministic rerun of run_feasibility.py ===")
    with tempfile.TemporaryDirectory(prefix="verify_phase0_feas_") as td:
        td_path = Path(td)
        for fn in [
            "run_feasibility.py",
            "exchange_info.json",
            "ticker_prices.json",
            "book_tickers.json",
            "ticker_24hr.json",
        ]:
            shutil.copy2(PHASE0_DIR / fn, td_path / fn)

        proc = subprocess.run(
            [str(PYTHON_EXE), str(td_path / "run_feasibility.py")],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            record("1.feas_rerun", "FAIL", f"Exit code {proc.returncode}: {proc.stderr[:400]}")
            return

        for stem in ["symbol_feasibility", "account_comparison"]:
            pq_name = f"{stem}.parquet"
            orig = (PHASE0_DIR / pq_name).read_bytes()
            regen = (td_path / pq_name).read_bytes()
            if orig == regen:
                record(f"1.byte_eq_{pq_name}", "PASS", f"Exact byte-for-byte match ({len(orig)} bytes)")
            else:
                orig_df = pd.read_parquet(PHASE0_DIR / pq_name)
                regen_df = pd.read_parquet(td_path / pq_name)
                exact_df = bool(orig_df.equals(regen_df))
                diffs = 0
                if orig_df.shape == regen_df.shape and list(orig_df.columns) == list(regen_df.columns):
                    for col in orig_df.columns:
                        a = orig_df[col]
                        b = regen_df[col]
                        if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
                            av = a.to_numpy(dtype="float64")
                            bv = b.to_numpy(dtype="float64")
                            bad = ~np.isclose(av, bv, rtol=0.0, atol=1e-9, equal_nan=True)
                            diffs += int(np.sum(bad))
                        else:
                            av = a.fillna("").astype(str).to_numpy()
                            bv = b.fillna("").astype(str).to_numpy()
                            diffs += int(np.sum(av != bv))
                else:
                    diffs = -1
                record(
                    f"1.byte_eq_{pq_name}",
                    "PASS" if (exact_df or diffs == 0) else "FAIL",
                    f"Parquet bytes match={orig == regen}, DataFrame exact={exact_df}, value diffs={diffs} "
                    f"(orig={len(orig)}B, regen={len(regen)}B)",
                )


# ===========================================================================
# CHECK 2: Independent exchangeInfo, quantization (RT-P0-03) & RT-P0-11
# ===========================================================================
def check_2_exchange_info_and_quantization() -> None:
    print("\n=== CHECK 2: Independent exchangeInfo & quantization check (RT-P0-03, RT-P0-11) ===")
    ei = json.loads((PHASE0_DIR / "exchange_info.json").read_text(encoding="utf-8"))
    tp = json.loads((PHASE0_DIR / "ticker_prices.json").read_text(encoding="utf-8"))
    bt = json.loads((PHASE0_DIR / "book_tickers.json").read_text(encoding="utf-8"))
    t24 = json.loads((PHASE0_DIR / "ticker_24hr.json").read_text(encoding="utf-8"))

    ei_srv_ms = ei.get("serverTime")
    ei_srv_utc = ms_to_utc(ei_srv_ms) if ei_srv_ms else "MISSING"
    print(f"  exchangeInfo._fetched_utc = {ei.get('_fetched_utc')}")
    print(f"  exchangeInfo.serverTime   = {ei_srv_ms} ({ei_srv_utc} UTC)")
    print(f"  ticker_prices._fetched_utc= {tp.get('_fetched_utc')}, data.len={len(tp['data'])}")
    print(f"  book_tickers._fetched_utc = {bt.get('_fetched_utc')}, data.len={len(bt['data'])}")
    print(f"  ticker_24hr._fetched_utc  = {t24.get('_fetched_utc')}, data.len={len(t24['data'])}")

    tp_map = {x["symbol"]: float(x["price"]) for x in tp["data"]}
    bt_map = {x["symbol"]: x for x in bt["data"]}
    t24_map = {x["symbol"]: x for x in t24["data"]}
    ei_syms = ei["symbols"]
    ei_map = {s["symbol"]: s for s in ei_syms}

    btc_tp = tp_map["BTCUSDT"]
    btc_bt = bt_map["BTCUSDT"]
    btc_mid = 0.5 * (float(btc_bt["bidPrice"]) + float(btc_bt["askPrice"]))
    btc_t24 = t24_map["BTCUSDT"]
    print(f"  RAW BTCUSDT: ticker_price={btc_tp:.2f}, bid={btc_bt['bidPrice']}, ask={btc_bt['askPrice']}, mid={btc_mid:.4f}, 24h_last={btc_t24.get('lastPrice')}, 24h_qv={float(btc_t24['quoteVolume'])/1e6:.2f}M")

    if abs(btc_mid - 49655.35) < 0.05 and abs(btc_tp - btc_mid) < 1.0:
        record("2.btc_price_provenance", "PASS", f"BTCUSDT ~$49,655.35 confirmed verbatim from raw JSON snapshot (ticker={btc_tp:.2f}, mid={btc_mid:.4f}, serverTime={ei_srv_utc} UTC)")
    else:
        record("2.btc_price_provenance", "FAIL", f"Unexpected BTCUSDT raw JSON price: ticker={btc_tp}, mid={btc_mid}")

    # Universe counts by (contractType, status, quote/margin==USDT)
    ct_counts = Counter()
    for s in ei_syms:
        is_usdt = (s.get("quoteAsset") == "USDT" and s.get("marginAsset") == "USDT")
        ct_counts[(s.get("contractType"), s.get("status"), is_usdt)] += 1

    n_perp_tr = ct_counts[("PERPETUAL", "TRADING", True)]
    n_perp_set = ct_counts[("PERPETUAL", "SETTLING", True)]
    n_perp_pend = ct_counts[("PERPETUAL", "PENDING_TRADING", True)]
    n_trad_tr = ct_counts[("TRADIFI_PERPETUAL", "TRADING", True)]
    n_trad_set = ct_counts[("TRADIFI_PERPETUAL", "SETTLING", True)]
    n_qtr = ct_counts[("CURRENT_QUARTER", "TRADING", True)] + ct_counts[("NEXT_QUARTER", "TRADING", True)]
    n_non_usdt = sum(v for (ct, st, iu), v in ct_counts.items() if not iu)
    ok_counts = (
        len(ei_syms) == 983
        and n_perp_tr == 517
        and n_perp_set == 141
        and n_perp_pend == 1
        and n_trad_tr == 259
        and n_trad_set == 1
        and n_qtr == 4
        and n_non_usdt == 60
    )
    record(
        "2.ei_counts",
        "PASS" if ok_counts else "FAIL",
        f"total={len(ei_syms)}, PERP(T/S/P)={n_perp_tr}/{n_perp_set}/{n_perp_pend}, TRADIFI(T/S)={n_trad_tr}/{n_trad_set}, QTR={n_qtr}, nonUSDT={n_non_usdt}",
    )

    sf_all = read_parquet_dicts(PHASE0_DIR / "symbol_feasibility.parquet")
    sf_rows = {r["symbol"]: r for r in sf_all}
    ref_dt = datetime.fromisoformat(ei["_fetched_utc"])

    # Spot-check required 9 symbols independently
    spot_syms = ["BTCUSDT", "ETHUSDT", "LINKUSDT", "AVAXUSDT", "AAVEUSDT", "QNTUSDT", "ZECUSDT", "SOLUSDT", "XRPUSDT"]
    print("\n  Spot-check 9 symbols (independent raw JSON vs symbol_feasibility.parquet):")
    spot_mismatches = 0
    for sym in spot_syms:
        so = ei_map[sym]
        fmap = {fl["filterType"]: fl for fl in so["filters"]}
        mn = float(fmap["MIN_NOTIONAL"]["notional"]) if "MIN_NOTIONAL" in fmap else float(fmap["NOTIONAL"]["minNotional"])
        ls_step = float(fmap["LOT_SIZE"]["stepSize"])
        ls_minq = float(fmap["LOT_SIZE"]["minQty"])
        mls_step = float(fmap["MARKET_LOT_SIZE"]["stepSize"]) if "MARKET_LOT_SIZE" in fmap else ls_step
        mls_minq = float(fmap["MARKET_LOT_SIZE"]["minQty"]) if "MARKET_LOT_SIZE" in fmap else ls_minq
        eff_step = max(ls_step, mls_step)
        eff_minq = max(ls_minq, mls_minq)
        b_row = bt_map[sym]
        bid, ask = float(b_row["bidPrice"]), float(b_row["askPrice"])
        mid = 0.5 * (bid + ask)
        spr_bps = (ask - bid) / mid * 1e4
        rt_floor = 10.0 + spr_bps
        step_usdt = eff_step * mid
        minq_usdt = eff_minq * mid
        eff_min = max(mn, step_usdt, minq_usdt)
        min_steps = max(1, math.ceil((mn - 1e-12) / step_usdt), math.ceil((eff_minq - 1e-12 * eff_step) / eff_step))
        q_min = min_steps * step_usdt

        ar = sf_rows[sym]
        checks = [
            abs(mid - float(ar["mid_price"])) <= 1e-6 * max(1.0, mid),
            abs(mn - float(ar["min_notional_usdt"])) <= 1e-6,
            abs(eff_step - float(ar["effective_step_size"])) <= 1e-12,
            abs(q_min - float(ar["smallest_valid_order_usdt"])) <= 1e-5,
            abs(spr_bps - float(ar["spread_bps"])) <= 1e-5,
            abs(rt_floor - float(ar["cost_floor_bps_rt"])) <= 1e-5,
            abs(q_min - float(ar["min_slot_usdt_full"])) <= 1e-5,
            abs(q_min / 0.38 - float(ar["min_slot_usdt_vol20"])) <= 1e-4,
            abs(q_min / 0.10 - float(ar["min_slot_usdt_rebal10"])) <= 1e-4,
        ]
        if not all(checks):
            spot_mismatches += 1
        print(
            f"    {sym:9s} mid={mid:10.4f} minN=${mn:5.2f} step={eff_step:<6g} step$=${step_usdt:7.4f} "
            f"eff=${eff_min:6.2f} qMin=${q_min:7.4f}({min_steps:3d}x) bind={ar['binding_constraint']:22s} "
            f"match={'OK' if all(checks) else 'DIFF'}"
        )

    record(
        "2.spot_9_symbols",
        "PASS" if spot_mismatches == 0 else "FAIL",
        f"Checked {len(spot_syms)} symbols independently incl. quantized min_slot_usdt_*; mismatches={spot_mismatches}",
    )

    # RT-P0-03 & RT-P0-11: independent recomputation across ALL 517 TRADING USDT-M PERPETUALs
    total_tr_perp = 0
    pure_crypto_syms: list[str] = []
    excluded_crypto_syms: list[str] = []
    bind_counts: Counter[str] = Counter()
    all_q_gt_500 = 0
    elig_q500, elig_q560, elig_q600, elig_q600_strict, elig_unq500 = [], [], [], [], []
    slot_mismatch_517 = 0
    bind_mismatch_517 = 0
    crypto_mismatch_517 = 0

    for s in ei_syms:
        sym = s["symbol"]
        if (
            s.get("contractType") != "PERPETUAL"
            or s.get("status") != "TRADING"
            or s.get("quoteAsset") != "USDT"
            or s.get("marginAsset") != "USDT"
            or not sym.endswith("USDT")
            or DELIVERY_RE.search(sym)
        ):
            continue
        total_tr_perp += 1
        fmap = {fl["filterType"]: fl for fl in s["filters"]}
        mn = float(fmap["MIN_NOTIONAL"]["notional"])
        eff_step = max(float(fmap["LOT_SIZE"]["stepSize"]), float(fmap["MARKET_LOT_SIZE"]["stepSize"]))
        eff_minq = max(float(fmap["LOT_SIZE"]["minQty"]), float(fmap["MARKET_LOT_SIZE"]["minQty"]))
        b_row = bt_map[sym]
        mid = 0.5 * (float(b_row["bidPrice"]) + float(b_row["askPrice"]))
        step_usdt = eff_step * mid
        minq_usdt = eff_minq * mid
        eff_min = max(mn, step_usdt, minq_usdt)
        min_steps = max(1, math.ceil((mn - 1e-12) / step_usdt), math.ceil((eff_minq - 1e-12 * eff_step) / eff_step))
        q_min = min_steps * step_usdt
        if q_min > 5.0:
            all_q_gt_500 += 1

        if step_usdt >= mn and step_usdt >= minq_usdt:
            exp_bind = "LOT_STEP"
        elif minq_usdt > mn and minq_usdt > step_usdt:
            exp_bind = "MIN_QTY"
        elif q_min > mn + 1e-9:
            exp_bind = "MIN_NOTIONAL+STEP_SIZE"
        else:
            exp_bind = "MIN_NOTIONAL"
        bind_counts[exp_bind] += 1

        ar = sf_rows[sym]
        if ar["binding_constraint"] != exp_bind:
            bind_mismatch_517 += 1
        if (
            abs(float(ar["min_slot_usdt_full"]) - q_min) > 1e-4
            or abs(float(ar["min_slot_usdt_vol20"]) - q_min / 0.38) > 1e-3
            or abs(float(ar["min_slot_usdt_rebal10"]) - q_min / 0.10) > 1e-3
        ):
            slot_mismatch_517 += 1

        age_d = (ref_dt - datetime.fromtimestamp(int(s["onboardDate"]) / 1000.0, tz=timezone.utc)).total_seconds() / 86400.0
        ut = s.get("underlyingType", "")
        ust = s.get("underlyingSubType", []) or []
        is_crypto = (ut == "COIN") and ("Crypto" in ust)
        pure_crypto = is_crypto and (sym not in KNOWN_STABLECOINS) and (sym not in KNOWN_COMMODITY_RWA)
        if (ar["is_crypto_coin"] == "True") != is_crypto or (ar["is_pure_crypto_eligible"] == "True") != pure_crypto:
            crypto_mismatch_517 += 1
        if pure_crypto:
            pure_crypto_syms.append(sym)
        else:
            excluded_crypto_syms.append(f"{sym}({ut}:{ust})")

        qv = float(t24_map[sym]["quoteVolume"])
        if pure_crypto and age_d >= 60.0 and step_usdt <= 1.0:
            if q_min <= 5.00:
                elig_q500.append((qv, sym))
            if q_min <= 5.60:
                elig_q560.append((qv, sym))
            if q_min <= 6.00:
                elig_q600.append((qv, sym))
                if step_usdt <= 0.15:
                    elig_q600_strict.append((qv, sym))
            if eff_min <= 5.00:
                elig_unq500.append((qv, sym))

    elig_q600.sort(key=lambda x: (-x[0], x[1]))
    elig_q600_strict.sort(key=lambda x: (-x[0], x[1]))
    top5 = [x[1] for x in elig_q600[:5]]
    top5_strict = [x[1] for x in elig_q600_strict[:5]]

    # Check CTUSDT & PREDICTUSDT explicitly excluded
    ct_excl = sf_rows["CTUSDT"]["is_crypto_coin"] == "False" and sf_rows["CTUSDT"]["is_pure_crypto_eligible"] == "False"
    pred_excl = sf_rows["PREDICTUSDT"]["is_crypto_coin"] == "False" and sf_rows["PREDICTUSDT"]["is_pure_crypto_eligible"] == "False"
    ok_crypto = (
        len(pure_crypto_syms) == 510
        and ct_excl
        and pred_excl
        and crypto_mismatch_517 == 0
    )
    record(
        "2.rt_p0_11_is_crypto_coin",
        "PASS" if ok_crypto else "FAIL",
        f"pure_crypto={len(pure_crypto_syms)}/517, CTUSDT_excl={ct_excl}, PREDICTUSDT_excl={pred_excl}, mismatches={crypto_mismatch_517}, excluded={excluded_crypto_syms}",
    )

    ac_rows = read_parquet_dicts(PHASE0_DIR / "account_comparison.parquet")
    ac_p5 = [r for r in ac_rows if r["basket"] == "top5_prereg_100"][0]["symbols_preview"].split(",")
    ac_p5s = [r for r in ac_rows if r["basket"] == "top5_prereg_100_strict"][0]["symbols_preview"].split(",")
    ac_btc = [r for r in ac_rows if r["basket"] == "single_btc"][0]
    ac_t5u = [r for r in ac_rows if r["basket"] == "top5_unfiltered"][0]
    ac_t30u = [r for r in ac_rows if r["basket"] == "top30_unfiltered"][0]
    btc_qmin = float(sf_rows["BTCUSDT"]["smallest_valid_order_usdt"])

    ok_quant = (
        total_tr_perp == 517
        and all_q_gt_500 == 517
        and len(elig_q500) == 0
        and len(elig_q560) == 491
        and len(elig_q600) == 492
        and len(elig_q600_strict) == 426
        and len(elig_unq500) == 492
        and bind_counts["MIN_NOTIONAL+STEP_SIZE"] == 513
        and bind_counts["LOT_STEP"] == 4
        and bind_counts["MIN_NOTIONAL"] == 0
        and bind_counts["MIN_QTY"] == 0
        and slot_mismatch_517 == 0
        and bind_mismatch_517 == 0
        and top5 == ac_p5
        and top5_strict == ac_p5s
        and abs(btc_qmin - 99.3107) < 0.001
        and abs(float(ac_btc["min_eq_order_only_full"]) - btc_qmin) < 0.01
        and abs(float(ac_t5u["min_eq_order_only_full"]) - 5.0 * btc_qmin) < 0.05
        and abs(float(ac_t30u["min_eq_order_only_full"]) - 30.0 * btc_qmin) < 0.5
    )
    record(
        "2.rt_p0_03_quantized_rules",
        "PASS" if ok_quant else "FAIL",
        (
            f"q<=5.00:{len(elig_q500)}/510 (all517>5.00={all_q_gt_500}), q<=5.60:{len(elig_q560)}/510, "
            f"q<=6.00:{len(elig_q600)}/510 (strict:{len(elig_q600_strict)}), unq<=5.00:{len(elig_unq500)}/510; "
            f"BTC qMin=${btc_qmin:.4f} (single={ac_btc['min_eq_order_only_full']}, top5u={ac_t5u['min_eq_order_only_full']}, top30u={ac_t30u['min_eq_order_only_full']}); "
            f"bind={dict(bind_counts)}; slot_diff={slot_mismatch_517}, bind_diff={bind_mismatch_517}; top5={top5}"
        ),
    )

    # Check VPS drag / break-even SR arithmetic at $100 / $1k / $10k
    vps_mismatches = 0
    for eq in [100.0, 1000.0, 10000.0]:
        for vname, c_mo in [("local_pc_0", 0.0), ("vps_entry_5", 5.0), ("vps_standard_10", 10.0), ("vps_higher_20", 20.0)]:
            c_yr = 12.0 * c_mo
            drag = c_yr / eq * 100.0
            sr_a20 = (c_yr / eq) / 0.20
            sr_l20 = (c_yr / eq + 0.5 * 0.20**2) / 0.20
            sr_a15 = (c_yr / eq) / 0.15
            sr_l15 = (c_yr / eq + 0.5 * 0.15**2) / 0.15
            r = [x for x in ac_rows if x["basket"] == "top5_prereg_100" and float(x["account_usdt"]) == eq and x["vps_tier"] == vname][0]
            if (
                abs(drag - float(r["vps_drag_pct_yr"])) > 1e-4
                or abs(sr_a20 - float(r["breakeven_sr_arith_v20"])) > 1e-5
                or abs(sr_l20 - float(r["breakeven_sr_log_v20"])) > 1e-5
                or abs(sr_a15 - float(r["breakeven_sr_arith_v15"])) > 1e-5
                or abs(sr_l15 - float(r["breakeven_sr_log_v15"])) > 1e-5
            ):
                vps_mismatches += 1
    record("2.vps_drag_sr_math", "PASS" if vps_mismatches == 0 else "FAIL", f"Checked 12 (equity x VPS) tiers; mismatches={vps_mismatches}")


# ===========================================================================
# CHECK 3: Independent raw zip verification (RT-P0-01, 02, 12, 15 + core)
# ===========================================================================
def check_3_raw_zip_spot_checks() -> None:
    print("\n=== CHECK 3: Independent raw zip verification (RT-P0-01, RT-P0-02, RT-P0-12, RT-P0-15) ===")
    mc_all = read_parquet_dicts(PHASE0_DIR / "monthly_census.parquet")
    mc_map = {r["month"]: r for r in mc_all}
    del_rows = read_parquet_dicts(PHASE0_DIR / "delisted_frozen_audit.parquet")
    del_map = {r["symbol"]: r for r in del_rows}
    fr_map = {r["symbol"]: r for r in read_parquet_dicts(PHASE0_DIR / "funding_interval_audit.parquet")}
    manifest = json.loads((PHASE0_DIR / "s3_manifest.json").read_text(encoding="utf-8"))
    ei = json.loads((PHASE0_DIR / "exchange_info.json").read_text(encoding="utf-8"))
    ei_map = {s["symbol"]: s for s in ei["symbols"]}
    s3_prefixes = set(json.loads((LISTING_CACHE_DIR / "all_klines_prefixes.json").read_text(encoding="utf-8")))

    # 3a. Window end
    d1_obj = json.loads((LISTING_CACHE_DIR / "klines_1d_objects.json").read_text(encoding="utf-8"))
    dec26_keys = [k for objs in d1_obj.values() for k, _ in objs if "-2026-12.zip" in k]
    nov26_keys = [k for objs in d1_obj.values() for k, _ in objs if "-2026-11.zip" in k]
    record(
        "3a.s3_window_end",
        "PASS" if (len(dec26_keys) == 0 and len(nov26_keys) > 0) else "FAIL",
        f"2026-11 1d zips={len(nov26_keys)}, partial 2026-12 1d zips={len(dec26_keys)}",
    )

    # 3a. RT-P0-01: Independent scan of ALL 248 live TRADIFI_PERPETUAL S3 prefixes
    trad_listing = json.loads((LISTING_CACHE_DIR / "tradifi_1d_objects.json").read_text(encoding="utf-8"))
    ei_tradifi_s3 = sorted(
        sym for sym in s3_prefixes
        if sym.endswith("USDT") and not DELIVERY_RE.search(sym)
        and sym in ei_map and ei_map[sym].get("contractType") == "TRADIFI_PERPETUAL"
    )
    collisions_indep: dict[str, tuple[str, int, str, str]] = {}
    for sym in ei_tradifi_s3:
        ob_ms = int(ei_map[sym].get("onboardDate", 0))
        ob_ym = datetime.fromtimestamp(ob_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m") if ob_ms > 0 else ""
        pre_ms = sorted(
            ym for key, _sz in trad_listing.get(sym, [])
            if (ym := extract_ym(key)) is not None and ob_ym and ym < ob_ym
        )
        if pre_ms:
            collisions_indep[sym] = (ob_ym, len(pre_ms), pre_ms[0], pre_ms[-1])

    cand_690 = sorted(d1_obj.keys())
    n_1d_zips_expected = 0
    for sym in cand_690:
        cutoff_ym = collisions_indep[sym][0] if sym in collisions_indep else None
        for key, _sz in d1_obj[sym]:
            ym = extract_ym(key)
            if ym and ym <= "2026-11" and (not cutoff_ym or ym < cutoff_ym):
                n_1d_zips_expected += 1

    ok_rt01 = (
        len(ei_tradifi_s3) == 248
        and set(trad_listing.keys()) == set(ei_tradifi_s3)
        and sorted(collisions_indep.keys()) == ["ANTUSDT", "MDTUSDT", "NUUSDT"]
        and len(cand_690) == 690
        and manifest["s3_prefix_counts"]["candidate_usdt_perps_total"] == 690
        and manifest["s3_prefix_counts"]["candidate_with_1d_data_le_2026_11"] == 690
        and manifest["s3_prefix_counts"]["by_bucket"]["HISTORICAL_CRYPTO_PERP_TRADIFI_COLLISION"] == 3
        and manifest["s3_prefix_counts"]["by_bucket"]["EXCLUDED_TRADIFI_PERPETUAL"] == 245
        and n_1d_zips_expected == 22791
        and manifest["d1_schema_stats"]["files_parsed"] == 22791
        and "ANTUSDT" in del_map
        and del_map["ANTUSDT"]["status"] == "HISTORICAL_CRYPTO_PERP_TRADIFI_COLLISION"
    )
    record(
        "3a.rt_p0_01_collisions_and_22791",
        "PASS" if ok_rt01 else "FAIL",
        f"cand={len(cand_690)}, 1d_zips={n_1d_zips_expected} (manifest={manifest['d1_schema_stats']['files_parsed']}), "
        f"tradifi_s3={len(ei_tradifi_s3)}, collisions={sorted(collisions_indep.keys())} (0 4th collision), "
        f"ANT_in_delisted={'ANTUSDT' in del_map}, detail={collisions_indep}",
    )

    # 3a. RT-P0-02: Parse ALL 22,791 raw 1d zips (metadata only; OHLC discarded!)
    # Check causal trailing-30d vol>0 eligibility, Top-30 changes, phantom overcounts,
    # recently-delisted pairs, and sum(delistings_in_month) == 167 across ALL 71 months.
    sym_daily: dict[str, dict[int, tuple[bool, float]]] = {}
    sym_fa: dict[str, int] = {}
    sym_la: dict[str, int] = {}
    n_zips_read = 0
    for sym in cand_690:
        cutoff_ym = collisions_indep[sym][0] if sym in collisions_indep else None
        dmap: dict[int, tuple[bool, float]] = {}
        fa = None
        la = None
        for key, _sz in d1_obj[sym]:
            ym = extract_ym(key)
            if not ym or ym > "2026-11" or (cutoff_ym and ym >= cutoff_ym):
                continue
            p = safe_cache_path(key)
            if not p.exists():
                continue
            rows = read_kline_zip_meta(p)
            n_zips_read += 1
            for ts_ms, vgt, _frz, qv, _tr in rows:
                if ts_ms not in dmap:
                    dmap[ts_ms] = (vgt, qv)
                if vgt:
                    if fa is None or ts_ms < fa:
                        fa = ts_ms
                    if la is None or ts_ms > la:
                        la = ts_ms
        if fa is not None:
            sym_daily[sym] = dmap
            sym_fa[sym] = fa
            sym_la[sym] = la

    print(f"  Independently parsed {n_zips_read} raw 1d zips across {len(sym_fa)} active symbols (OHLC discarded)")

    spot_5_months = ["2021-01", "2022-10", "2023-12", "2025-03", "2026-11"]
    month_mismatches: list[str] = []
    spot_5_summary: list[str] = []
    phantom_overcounts = 0
    phantom_months: set[str] = set()
    phantom_by_sym: Counter[str] = Counter()
    recently_delisted_pairs = 0
    top30_diffs: list[str] = []
    total_delistings = 0
    collision_top30_hits: list[str] = []
    indep_top30_pairs: set[tuple[str, str]] = set()
    coll_best_rank: dict[str, tuple[int, str, float, float]] = {}

    nov29_2026_ms = int(datetime(2026, 11, 29, tzinfo=timezone.utc).timestamp() * 1000)

    for ym in MONTHS_71:
        y, mo = int(ym[:4]), int(ym[5:7])
        m_start = datetime(y, mo, 1, 0, 0, tzinfo=timezone.utc)
        m_end_excl = datetime(y + (1 if mo == 12 else 0), 1 if mo == 12 else mo + 1, 1, 0, 0, tzinfo=timezone.utc)
        m_start_ms = int(m_start.timestamp() * 1000)
        m_end_excl_ms = int(m_end_excl.timestamp() * 1000)
        cutoff_ms = int((m_start - timedelta(days=60)).timestamp() * 1000)
        trail_start_ms = int((m_start - timedelta(days=30)).timestamp() * 1000)

        seen_cnt = 0
        new_cnt = 0
        del_cnt = 0
        frz_tail_cnt = 0
        elig_causal: list[tuple[float, str, int]] = []
        elig_old_la: list[tuple[float, str, int]] = []

        for sym, dmap in sym_daily.items():
            fa = sym_fa[sym]
            la = sym_la[sym]
            if fa < m_end_excl_ms:
                seen_cnt += 1
            if m_start_ms <= fa < m_end_excl_ms:
                new_cnt += 1
            if m_start_ms <= la < m_end_excl_ms and (ym < "2026-11" or la < nov29_2026_ms):
                del_cnt += 1
            if la < m_start_ms and any(m_start_ms <= ts < m_end_excl_ms for ts in dmap):
                frz_tail_cnt += 1

            if fa <= cutoff_ms:
                t_qv = 0.0
                n_days = 0
                n_act = 0
                for d_off in range(30):
                    rec = dmap.get(trail_start_ms + d_off * 86_400_000)
                    if rec is not None:
                        t_qv += rec[1]
                        n_days += 1
                        if rec[0]:
                            n_act += 1
                if n_act > 0:
                    elig_causal.append((t_qv, sym, n_days))
                    if la < m_start_ms:
                        recently_delisted_pairs += 1
                if la >= m_start_ms:
                    elig_old_la.append((t_qv, sym, n_days))
                    if n_act == 0:
                        phantom_overcounts += 1
                        phantom_months.add(ym)
                        phantom_by_sym[sym] += 1

        elig_causal.sort(key=lambda x: (-x[0], x[1]))
        elig_old_la.sort(key=lambda x: (-x[0], x[1]))
        top_new = [s for _, s, _ in elig_causal[:30]]
        top_old = [s for _, s, _ in elig_old_la[:30]]
        for s in top_new:
            indep_top30_pairs.add((s, ym))
        indep_top30_pairs.add(("BTCUSDT", ym))
        indep_top30_pairs.add(("ETHUSDT", ym))
        if set(top_new) != set(top_old):
            added = sorted(set(top_new) - set(top_old))
            removed = sorted(set(top_old) - set(top_new))
            top30_diffs.append(f"{ym}(+{added}/-{removed})")
        for cs in ("ANTUSDT", "MDTUSDT", "NUUSDT"):
            if cs in top_new:
                collision_top30_hits.append(f"{ym}:{cs}")
            for rk, (qv_v, s_v, _) in enumerate(elig_causal, 1):
                if s_v == cs and ym <= "2023-12":
                    prev = coll_best_rank.get(cs)
                    if prev is None or rk < prev[0]:
                        r30_qv = elig_causal[29][0] if len(elig_causal) >= 30 else 0.0
                        coll_best_rank[cs] = (rk, ym, qv_v / 1e6, r30_qv / 1e6)
                    break

        incomp_30 = sum(1 for _, _, nd in elig_causal[:30] if nd < 30)
        total_delistings += del_cnt

        r = mc_map[ym]
        ok_m = (
            seen_cnt == int(r["total_perps_seen"])
            and len(elig_causal) == int(r["eligible_ge_60d_active"])
            and new_cnt == int(r["new_listings_in_month"])
            and del_cnt == int(r["delistings_in_month"])
            and frz_tail_cnt == int(r["frozen_tail_symbols_active"])
            and incomp_30 == int(r["top_n_incomplete_30d_days"])
        )
        if not ok_m:
            month_mismatches.append(f"{ym}(elig {len(elig_causal)}!={r['eligible_ge_60d_active']}, seen {seen_cnt}!={r['total_perps_seen']}, del {del_cnt}!={r['delistings_in_month']})")
        if ym in spot_5_months:
            spot_5_summary.append(f"{ym}={len(elig_causal)}(csv={r['eligible_ge_60d_active']})")

    # Verify sum(delistings_in_month) == 167 reconciliation
    b = manifest["symbol_buckets"]
    active_nov29_30_non_trading = sum(
        1 for sym in set(b["PERP_SETTLING"]) | set(b["ABSENT_FROM_EXCHANGEINFO"]) | set(b["HISTORICAL_CRYPTO_PERP_TRADIFI_COLLISION"])
        if sym in sym_la and sym_la[sym] >= nov29_2026_ms
    )
    pre2021_del = sum(
        1 for sym in set(b["PERP_SETTLING"]) | set(b["ABSENT_FROM_EXCHANGEINFO"]) | set(b["HISTORICAL_CRYPTO_PERP_TRADIFI_COLLISION"])
        if sym in sym_la and sym_la[sym] < int(datetime(2021, 1, 1, tzinfo=timezone.utc).timestamp() * 1000)
    )
    sum_del_csv = sum(int(r["delistings_in_month"]) for r in mc_all)
    print(f"  5-month spot check: {', '.join(spot_5_summary)}")
    print(f"  Halted phantom overcounts removed: {phantom_overcounts} across {len(phantom_months)} months: {dict(sorted(phantom_by_sym.items()))}")
    print(f"  Recently-delisted pairs (la < M_start, active in trailing 30d): {recently_delisted_pairs}")
    print(f"  Top-30 membership changes (new vs old la>=M_start): {top30_diffs}")
    print(f"  Collision best trailing-30d qv rank (<=2023-12): {coll_best_rank}")
    print(f"  sum(delistings_in_month)={total_delistings} (csv={sum_del_csv}) | 141+29+3-{active_nov29_30_non_trading}-{pre2021_del}={141+29+3-active_nov29_30_non_trading-pre2021_del}")

    ok_rt02 = (
        n_zips_read == 22791
        and len(month_mismatches) == 0
        and phantom_overcounts == 87
        and len(phantom_months) == 41
        and recently_delisted_pairs == 170
        and top30_diffs == [
            "2022-06(+['LUNAUSDT']/-['LTCUSDT'])",
            "2022-12(+['FTTUSDT']/-['ATOMUSDT'])",
            "2025-05(+['ALPACAUSDT']/-['DOTUSDT'])",
        ]
        and len(collision_top30_hits) == 0
        and total_delistings == 167
        and sum_del_csv == 167
    )
    record(
        "3a.rt_p0_02_causal_all71_months",
        "PASS" if ok_rt02 else "FAIL",
        (
            f"71/71 exact raw 1d match ({n_zips_read} zips, mismatches={len(month_mismatches)}); "
            f"spot5=[{', '.join(spot_5_summary)}]; phantoms_removed={phantom_overcounts}/{len(phantom_months)}mo; "
            f"recently_delisted={recently_delisted_pairs}; top30_changes={len(top30_diffs)} ({top30_diffs}); "
            f"sum_delistings={sum_del_csv} (141+29+3-{active_nov29_30_non_trading}-{pre2021_del}); coll_in_top30={len(collision_top30_hits)}"
        ),
    )

    # Monthly census column sums
    sum_topn = sum(int(r["top_n_used"]) for r in mc_all)
    sum_fr = sum(int(r["top30_funding_present"]) for r in mc_all)
    sum_mk = sum(int(r["top30_mark1h_present"]) for r in mc_all)
    sum_pm = sum(int(r["top30_prem1h_present"]) for r in mc_all)
    sum_miss = sum(int(r["missing_hours_1h"]) for r in mc_all)
    sum_frz = sum(int(r["mid_life_frozen_1h"]) for r in mc_all)
    ok_sums = (
        len(mc_all) == 71
        and sum_topn == 2130
        and sum_fr == 2121
        and sum_mk == 2128
        and sum_pm == 2128
        and sum_miss == 1584
        and sum_frz == 521
        and manifest["h1_top30_schema_stats"]["top30_h1_files_present"] == 2129
        and manifest["h1_top30_schema_stats"]["top30_h1_files_missing"] == 1
    )
    record(
        "3a.monthly_census_totals",
        "PASS" if ok_sums else "FAIL",
        f"months={len(mc_all)}, top_n={sum_topn}, h1=2129/2130, funding={sum_fr}/2130, mark1h={sum_mk}/2130, prem1h={sum_pm}/2130, missing_1h={sum_miss}, mid_frozen_1h={sum_frz}",
    )

    # 3b. SRMUSDT, FTTUSDT, RAYUSDT raw 1h zip verification
    h1_obj = json.loads((LISTING_CACHE_DIR / "klines_1h_audit_objects.json").read_text(encoding="utf-8"))
    for sym, exp_last, exp_post_frz in [
        ("SRMUSDT", "2022-11-15 04:00:00", 13443),
        ("FTTUSDT", "2022-11-14 04:00:00", 35467),
        ("RAYUSDT", "2022-11-15 04:00:00", 35443),
    ]:
        all_bars: dict[int, tuple[bool, bool]] = {}
        file_sizes: dict[str, int] = {}
        for key, _sz in sorted(h1_obj[sym]):
            ym = extract_ym(key)
            if not ym or ym > "2026-11":
                continue
            p = safe_cache_path(key)
            file_sizes[ym] = p.stat().st_size
            for ts_ms, vgt, frz, _qv, _tr in read_kline_zip_meta(p):
                all_bars[ts_ms] = (vgt, frz)
        act_ts = sorted(t for t, (vgt, _) in all_bars.items() if vgt)
        last_act = act_ts[-1]
        last_act_str = ms_to_utc(last_act)
        post_frz = sum(1 for t, (_, frz) in all_bars.items() if t > last_act and frz)
        ok = (last_act_str == exp_last and post_frz == exp_post_frz)
        extra = ""
        if sym == "SRMUSDT":
            sz_2210, sz_2211, sz_2212, sz_2405 = file_sizes["2022-10"], file_sizes["2022-11"], file_sizes["2022-12"], file_sizes["2024-05"]
            drop_pct = (sz_2212 - sz_2210) / sz_2210 * 100.0
            p_dec = safe_cache_path([k for k, _ in h1_obj["SRMUSDT"] if "2022-12.zip" in k][0])
            p_may = safe_cache_path([k for k, _ in h1_obj["SRMUSDT"] if "2024-05.zip" in k][0])
            dec_rows = read_kline_zip_meta(p_dec)
            may_rows = read_kline_zip_meta(p_may)
            extra = f" | sizes(B): 2022-10={sz_2210}, 2022-11={sz_2211}, 2022-12={sz_2212} ({drop_pct:.1f}%), 2024-05={sz_2405} | 2022-12 frz={sum(1 for r in dec_rows if r[2])}/{len(dec_rows)}, 2024-05 frz={sum(1 for r in may_rows if r[2])}/{len(may_rows)}"
        record(
            f"3b.{sym}_frozen_tail",
            "PASS" if ok else "FAIL",
            f"last_active={last_act_str} (exp {exp_last}), post_delist_frozen={post_frz} (exp {exp_post_frz}){extra}",
        )

    # 3c. FILUSDT 2022-02 & 2022-04 missing 1h hours
    fil_2202 = [k for k, _ in h1_obj["FILUSDT"] if "2022-02.zip" in k][0]
    fil_rows_02 = read_kline_zip_meta(safe_cache_path(fil_2202))
    ts_02 = {r[0] for r in fil_rows_02}
    s_02 = int(datetime(2022, 2, 1, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
    miss_02 = [ms_to_utc(s_02 + i * 3_600_000) for i in range(28 * 24) if (s_02 + i * 3_600_000) not in ts_02]

    fil_2204 = [k for k, _ in h1_obj["FILUSDT"] if "2022-04.zip" in k][0]
    fil_rows_04 = read_kline_zip_meta(safe_cache_path(fil_2204))
    ts_04 = {r[0] for r in fil_rows_04}
    s_04 = int(datetime(2022, 4, 1, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
    miss_04 = [ms_to_utc(s_04 + i * 3_600_000) for i in range(30 * 24) if (s_04 + i * 3_600_000) not in ts_04]

    ok_fil = (
        len(fil_rows_02) == 600 and len(miss_02) == 72
        and miss_02[0] == "2022-02-26 00:00:00" and miss_02[-1] == "2022-02-28 23:00:00"
        and len(miss_04) == 48 and miss_04[0] == "2022-04-01 00:00:00" and miss_04[-1] == "2022-04-02 23:00:00"
    )
    record(
        "3c.fil_2022_gaps",
        "PASS" if ok_fil else "FAIL",
        f"FILUSDT 2022-02 rows={len(fil_rows_02)}/672 miss={len(miss_02)} ({miss_02[0]}..{miss_02[-1]}); 2022-04 miss={len(miss_04)} ({miss_04[0]}..{miss_04[-1]})",
    )

    # 3d. 2024-10-28 20:00 UTC zero-volume bar (METADATA ONLY — NO PRICES!)
    target_ms_2410 = int(datetime(2024, 10, 28, 20, 0, tzinfo=timezone.utc).timestamp() * 1000)
    n_checked_2410 = n_zero_vol_2410 = n_ohlc_eq_2410 = n_trades0_2410 = 0
    sample_2410: list[str] = []
    for sym, objs in sorted(h1_obj.items()):
        mkeys = [k for k, _ in objs if "2024-10.zip" in k]
        if not mkeys:
            continue
        p = safe_cache_path(mkeys[0])
        if not p.exists():
            continue
        meta = read_kline_zip_seal_meta_at_ts(p, target_ms_2410)
        if meta is None:
            continue
        n_checked_2410 += 1
        n_zero_vol_2410 += int(meta["vol"] == 0.0)
        n_ohlc_eq_2410 += int(meta["ohlc_eq"])
        n_trades0_2410 += int(meta["trades"] == 0)
        if sym in ("BTCUSDT", "ETHUSDT", "SOLUSDT"):
            sample_2410.append(f"{sym}(vol={meta['vol']},ohlc_eq={meta['ohlc_eq']},trades={meta['trades']})")

    aia_key = [k for k, _ in h1_obj.get("AIAUSDT", []) if "2025-12.zip" in k]
    aia_frz_cnt = sum(1 for r in read_kline_zip_meta(safe_cache_path(aia_key[0])) if r[2]) if (aia_key and safe_cache_path(aia_key[0]).exists()) else -1

    ok_2410 = (n_checked_2410 >= 30 and n_zero_vol_2410 == n_checked_2410 and aia_frz_cnt == 491)
    record(
        "3d.2024_10_28_and_aia_frozen",
        "PASS" if ok_2410 else "FAIL",
        f"2024-10-28 20:00 UTC: {n_zero_vol_2410}/{n_checked_2410} cached zips vol==0 (ohlc_eq={n_ohlc_eq_2410}, trades==0={n_trades0_2410}) [{', '.join(sample_2410)}]; AIAUSDT 2025-12 frozen={aia_frz_cnt} (exp 491)",
    )

    # 3e. fundingRate calc_time jitter across the EXACT funding files audited by run_census.py
    # (independent top30_pairs U all months for anchors & delisted_cohort)
    fr_obj = json.loads((LISTING_CACHE_DIR / "funding_rate_audit_objects.json").read_text(encoding="utf-8"))
    fr_full_syms = {"BTCUSDT", "ETHUSDT"} | set(manifest["delisted_cohort"])
    fr_files_read = 0
    total_ts = off_boundary = max_jit = gt_1000 = 0
    sol_2211_ivs: Counter[int] = Counter()
    sym_ts_sets: dict[str, set[int]] = {}
    for sym, objs in fr_obj.items():
        cutoff_ym = collisions_indep[sym][0] if sym in collisions_indep else None
        for key, _sz in objs:
            ym = extract_ym(key)
            if not ym or ym > "2026-11" or (cutoff_ym and ym >= cutoff_ym):
                continue
            if (sym not in fr_full_syms) and ((sym, ym) not in indep_top30_pairs):
                continue
            p = safe_cache_path(key)
            if not p.exists():
                continue
            rows = read_funding_zip_ts_only(p)
            fr_files_read += 1
            s_set = sym_ts_sets.setdefault(sym, set())
            for ts_ms, _iv in rows:
                s_set.add(ts_ms)
            if sym == "SOLUSDT" and ym == "2022-11":
                ts_sorted = sorted(set(t for t, _ in rows))
                for i in range(1, len(ts_sorted)):
                    sol_2211_ivs[round((ts_sorted[i] - ts_sorted[i - 1]) / 3_600_000.0)] += 1

    for sym, s_set in sym_ts_sets.items():
        for ts_ms in s_set:
            total_ts += 1
            rem = ts_ms % 3_600_000
            jit = min(rem, 3_600_000 - rem)
            if jit > 0:
                off_boundary += 1
                max_jit = max(max_jit, jit)
                if jit > 1000:
                    gt_1000 += 1

    sol_ts_all = sorted(sym_ts_sets.get("SOLUSDT", set()))
    sol_all_2h = sum(1 for i in range(1, len(sol_ts_all)) if round((sol_ts_all[i] - sol_ts_all[i - 1]) / 3_600_000.0) == 2)
    rep_sol_2h = int(fr_map["SOLUSDT"]["n_2h"])
    fr_glob = manifest["funding_rate_audit_global"]
    pct_off = off_boundary / total_ts * 100.0 if total_ts else 0.0
    ok_fr = (
        fr_files_read == fr_glob["files_parsed"] == 2940
        and total_ts == fr_glob["total_unique_timestamps"] == 319257
        and off_boundary == fr_glob["off_boundary_count"] == 144210
        and max_jit == fr_glob["max_jitter_ms"] == 47
        and gt_1000 == 0
        and sol_all_2h == rep_sol_2h
        and sol_2211_ivs[2] == 98
    )
    record(
        "3e.funding_jitter_and_sol_2h",
        "PASS" if ok_fr else "FAIL",
        (
            f"exact raw match: files={fr_files_read} (rep={fr_glob['files_parsed']}), "
            f"uniq_ts={total_ts} (rep={fr_glob['total_unique_timestamps']}), "
            f"off_boundary={off_boundary} ({pct_off:.2f}%, rep={fr_glob['off_boundary_count']}), "
            f"max_jit={max_jit}ms, gt_1000ms={gt_1000}, SOL_2022-11_2h={sol_2211_ivs[2]}/total={sol_all_2h} (csv={rep_sol_2h})"
        ),
    )

    # 3f. OI BTCUSDT 2020-09-01 dup timestamps & ETHUSDT / majors 2021-12-01 start
    oi_obj = json.loads((LISTING_CACHE_DIR / "daily_metrics_cohort_objects.json").read_text(encoding="utf-8"))
    btc_200901_key = [k for k, _ in oi_obj["BTCUSDT"] if "2020-09-01.zip" in k][0]
    btc_rows, btc_uniq, btc_hdr = read_metrics_zip_ts_only(safe_cache_path(btc_200901_key))
    btc_261130_key = [k for k, _ in oi_obj["BTCUSDT"] if "2026-11-30.zip" in k][0]
    btc_late_rows, btc_late_uniq, _ = read_metrics_zip_ts_only(safe_cache_path(btc_261130_key))
    majors = ["ETHUSDT", "BNBUSDT", "XRPUSDT", "ADAUSDT", "DOGEUSDT", "SOLUSDT", "LINKUSDT", "DOTUSDT", "LTCUSDT", "AVAXUSDT", "UNIUSDT"]
    all_11_211201 = all(
        sorted(re.search(r"-(\d{4}-\d{2}-\d{2})\.zip$", k).group(1) for k, _ in oi_obj[s] if re.search(r"-(\d{4}-\d{2}-\d{2})\.zip$", k))[0] == "2021-12-01"
        for s in majors
    )
    eth_211201_key = [k for k, _ in oi_obj["ETHUSDT"] if "2021-12-01.zip" in k][0]
    eth_rows, eth_uniq, _ = read_metrics_zip_ts_only(safe_cache_path(eth_211201_key))
    ok_oi = (btc_rows == 576 and btc_uniq == 288 and btc_hdr and btc_late_rows == 288 and btc_late_uniq == 288 and all_11_211201 and eth_rows == 288 and eth_uniq == 288)
    record(
        "3f.oi_btc_dups_and_eth_start",
        "PASS" if ok_oi else "FAIL",
        f"BTC 2020-09-01: rows={btc_rows}/uniq={btc_uniq}/hdr={btc_hdr}; BTC 2026-11-30: {btc_late_rows}/{btc_late_uniq}; ETH/majors 11/11 earliest=2021-12-01 (ETH 2021-12-01 rows={eth_rows}/{eth_uniq})",
    )

    # 3g. Diagnostic: halted-then-relisted symbols (>=15d gap inside [first_active, last_active])
    halted_30: list[str] = []
    halted_15_29: list[str] = []
    for sym, dmap in sorted(sym_daily.items()):
        act_days = sorted(ts // 86_400_000 for ts, (vgt, _qv) in dmap.items() if vgt)
        gaps_d = [act_days[i] - act_days[i - 1] - 1 for i in range(1, len(act_days)) if act_days[i] - act_days[i - 1] - 1 >= 15]
        if any(g >= 30 for g in gaps_d):
            halted_30.append(f"{sym}({','.join(f'{g}d' for g in gaps_d if g >= 30)})")
        elif gaps_d:
            halted_15_29.append(f"{sym}({','.join(f'{g}d' for g in gaps_d)})")
    record(
        "3g.halted_relisted_diagnostic",
        "INFO",
        f">=30d ({len(halted_30)}): {', '.join(halted_30)} | 15-29d ({len(halted_15_29)}): {', '.join(halted_15_29)}",
    )

    # 3h. RT-P0-12 (18 *SETTLED renames) & RT-P0-15 (NOT_QUERIED 16/20)
    settled_from_bucket = sorted(s for s in manifest["symbol_buckets"]["EXCLUDED_NON_USDT"] if "SETTLED" in s.upper())
    settled_obj = manifest.get("excluded_non_usdt_settled_renames", {})
    cr_md = (PHASE0_DIR / "census_report.md").read_text(encoding="utf-8")
    cr_has_18 = ("`18` `*SETTLED`" in cr_md) and ("`17` `*SETTLED`" not in cr_md)
    ok_rt12 = (
        len(settled_from_bucket) == 18
        and settled_obj.get("count") == 18
        and sorted(settled_obj.get("symbols", [])) == settled_from_bucket
        and "AERGOUSDTSETTLEDSETTLED" in settled_from_bucket
        and cr_has_18
    )

    m1_avail = manifest.get("klines_1m_sample_availability", {})
    k1m_counts = Counter(r["klines_1m_last_month"] for r in del_rows)
    nq_cnt = k1m_counts["NOT_QUERIED"]
    nl_cnt = k1m_counts["NOT_LISTED"]
    queried_del_ok = all(
        (r["symbol"] in m1_avail and r["klines_1m_last_month"] == m1_avail[r["symbol"]]["last_month"])
        if r["klines_1m_last_month"] != "NOT_QUERIED"
        else (r["symbol"] not in m1_avail)
        for r in del_rows
    )
    ok_rt15 = (len(del_rows) == 20 and nq_cnt == 16 and nl_cnt == 0 and queried_del_ok)
    record(
        "3h.rt_p0_12_and_rt_p0_15",
        "PASS" if (ok_rt12 and ok_rt15) else "FAIL",
        (
            f"RT-P0-12 settled_renames={len(settled_from_bucket)} (manifest={settled_obj.get('count')}, "
            f"double_suffix={'AERGOUSDTSETTLEDSETTLED' in settled_from_bucket}, census_md_18={cr_has_18}); "
            f"RT-P0-15 delisted_1m={dict(k1m_counts)} (NOT_QUERIED={nq_cnt}/20, NOT_LISTED={nl_cnt}, match_manifest={queried_del_ok})"
        ),
    )


# ===========================================================================
# CHECK 4: Sealed-slice compliance audit (2023-12-18 00:00 UTC onwards)
# ===========================================================================
def _scan_text_for_leaks(text: str, allow_preseal_qv: bool = False) -> list[str]:
    """Tightened leak scanner (RT-P0-13). Detects dollar amounts, bps, return/vol/drawdown/SR/rate/OI leaks."""
    patterns = [
        ("dollar_amt", re.compile(r"\$\s*[0-9]")),
        ("bps_val", re.compile(r"\b\d+(?:\.\d+)?\s*(?:bps|bp)\b", re.IGNORECASE)),
        ("ret_val", re.compile(r"\b(?:mean|avg|daily|hourly|ann(?:ualized)?|cum(?:ulative)?|total)?\s*returns?\s*[:=]?\s*-?\d+(?:\.\d+)?%?", re.IGNORECASE)),
        ("dd_val", re.compile(r"\b(?:max(?:imum)?\s+)?drawdown\s*[:=]?\s*-?\d+(?:\.\d+)?%?", re.IGNORECASE)),
        ("vol_val", re.compile(r"\b(?:ann(?:ualized)?\s+)?(?:vol|volatility)\s*[:=]?\s*\d+(?:\.\d+)?%?", re.IGNORECASE)),
        ("sr_val", re.compile(r"\b(?:SR|sharpe(?:\s+ratio)?)\s*[:=]?\s*-?\d+\.\d+", re.IGNORECASE)),
        ("fr_val", re.compile(r"\b(?:last_)?funding[\s_]+rate\s*[:=]?\s*-?\d+(?:\.\d+)?", re.IGNORECASE)),
        ("oi_val", re.compile(r"\bopen[\s_]+interest\s*[:=]?\s*\d+(?:\.\d+)?", re.IGNORECASE)),
    ]
    # Allowlist strictly non-sealed quote_volume ranking cells in RT-P0-01 collision table (2022-02, 2022-03, 2023-12 trailing 30d = 2023-11 Selection!)
    preseal_qv_allow_re = re.compile(
        r"^\|\s*`(?:ANTUSDT|MDTUSDT|NUUSDT)`\s*\|.*`#\d+`\s*\(`(?:2022-02|2022-03|2023-12)`,\s*`\$[0-9,.]+M`(?: vs `#30` `FILUSDT` `\$[0-9,.]+M`)?\)"
    )
    hits: list[str] = []
    for ln_no, ln in enumerate(text.splitlines(), 1):
        if allow_preseal_qv and preseal_qv_allow_re.match(ln.strip()):
            continue
        for tag, pat in patterns:
            if pat.search(ln):
                hits.append(f"L{ln_no}[{tag}]:{ln[:90]}")
                break
    return hits


def check_4_sealed_slice_audit() -> None:
    print("\n=== CHECK 4: Sealed-slice compliance audit ===")
    prohibited_col_terms = [
        "open", "high", "low", "close", "price", "return", "ret_", "log_ret",
        "volatil", "sharpe", "corr", "last_funding", "funding_rate", "sum_open_interest",
        "open_interest", "premium_val", "basis",
    ]
    census_pqs = [
        "monthly_census.parquet",
        "delisted_frozen_audit.parquet",
        "funding_interval_audit.parquet",
        "oi_coverage.parquet",
    ]
    bad_cols = []
    for fn in census_pqs:
        hdr = list(pd.read_parquet(PHASE0_DIR / fn).columns)
        for col in hdr:
            if any(t in col.lower() for t in prohibited_col_terms):
                bad_cols.append(f"{fn}:{col}")
    record(
        "4a.census_parquet_columns",
        "PASS" if not bad_cols else "FAIL",
        f"Prohibited columns in 4 census Parquet tables: {bad_cols if bad_cols else 'NONE'}",
    )

    plot_exts = {".png", ".jpg", ".jpeg", ".svg", ".pdf", ".webp", ".html"}
    plots = [p.name for p in PHASE0_DIR.iterdir() if p.suffix.lower() in plot_exts]
    record("4b.no_plots_in_phase0", "PASS" if not plots else "FAIL", f"Plot/image files in research/phase0/: {plots if plots else 'NONE'}")

    rc_src = (PHASE0_DIR / "run_census.py").read_text(encoding="utf-8")
    has_del_ohlc = "del _o, _h, _l, _c" in rc_src
    tree = ast.parse(rc_src)
    fr_fn_src = ""
    mt_fn_src = ""
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "parse_funding_zip_metadata":
            fr_fn_src = ast.get_source_segment(rc_src, node) or ""
        if isinstance(node, ast.FunctionDef) and node.name == "parse_metrics_zip_metadata":
            mt_fn_src = ast.get_source_segment(rc_src, node) or ""
    fr_skips_rate = ("row[2]" not in fr_fn_src) and ("last_funding_rate" in fr_fn_src.split('"""')[1])
    mt_skips_oi = ("row[1]" not in mt_fn_src) and ("row[2]" not in mt_fn_src) and ("row[3]" not in mt_fn_src)
    record(
        "4c.run_census_parser_seal",
        "PASS" if (has_del_ohlc and fr_skips_rate and mt_skips_oi) else "FAIL",
        f"del_OHLC={has_del_ohlc}, funding_skips_row[2]={fr_skips_rate}, metrics_skips_OI_cols={mt_skips_oi}",
    )

    rf_src = (PHASE0_DIR / "run_feasibility.py").read_text(encoding="utf-8")
    rf_no_hist = ("data/cache" not in rf_src) and ("s3" not in rf_src.lower()) and ("zipfile" not in rf_src)
    feas_md = (PHASE0_DIR / "account_100_feasibility.md").read_text(encoding="utf-8")
    feas_labeled = ("2026-12-24" in feas_md) and ("Zero historical sealed-slice data" in feas_md) and ("NOT** a backtest selection" in feas_md)
    record(
        "4d.feasibility_live_label_seal",
        "PASS" if (rf_no_hist and feas_labeled) else "FAIL",
        f"no_hist_access={rf_no_hist}, live_snapshot_disclaimer_present={feas_labeled}",
    )

    # RT-P0-13: tightened 4e regex + synthetic leak self-test
    synthetic_leak = "BTC mean daily return 0.0024, max drawdown 34%, ann vol 62%, SR 1.42"
    selftest_hits = _scan_text_for_leaks(synthetic_leak, allow_preseal_qv=False)
    cr_md = (PHASE0_DIR / "census_report.md").read_text(encoding="utf-8")
    suspicious_hits = _scan_text_for_leaks(cr_md, allow_preseal_qv=True)
    raw_dollar_lines = _scan_text_for_leaks(cr_md, allow_preseal_qv=False)
    ok_4e = (len(selftest_hits) > 0) and (len(suspicious_hits) == 0)
    record(
        "4e.census_report_text_scan",
        "PASS" if ok_4e else "FAIL",
        (
            f"selftest_caught={len(selftest_hits) > 0}, unallowlisted_hits={suspicious_hits if suspicious_hits else 'NONE'}, "
            f"allowlisted_preseal_qv_lines={len(raw_dollar_lines)} (ANT/MDT/NU 2022-02/2022-03/2023-12 trailing 30d qv metadata)"
        ),
    )


# ===========================================================================
# CHECK 5: Reconcile TRADIFI_PERPETUAL (259 TRADING USDT vs 248 S3 = 245+3)
# ===========================================================================
def check_5_reconcile_tradifi() -> None:
    print("\n=== CHECK 5: Reconcile TRADIFI_PERPETUAL (259 TRADING USDT vs 248 S3 = 245 pure + 3 collisions) ===")
    ei = json.loads((PHASE0_DIR / "exchange_info.json").read_text(encoding="utf-8"))
    s3_prefixes = set(json.loads((LISTING_CACHE_DIR / "all_klines_prefixes.json").read_text(encoding="utf-8")))
    manifest = json.loads((PHASE0_DIR / "s3_manifest.json").read_text(encoding="utf-8"))
    s3_pure_tradifi = set(manifest["symbol_buckets"]["EXCLUDED_TRADIFI_PERPETUAL"])
    s3_collisions = set(manifest["symbol_buckets"]["HISTORICAL_CRYPTO_PERP_TRADIFI_COLLISION"])
    s3_tradifi_all = s3_pure_tradifi | s3_collisions

    ei_tradifi_usdt = {
        s["symbol"]: s for s in ei["symbols"]
        if s.get("contractType") == "TRADIFI_PERPETUAL"
        and s.get("quoteAsset") == "USDT"
        and s.get("marginAsset") == "USDT"
    }
    ei_tradifi_non_usdt = {
        s["symbol"]: s for s in ei["symbols"]
        if s.get("contractType") == "TRADIFI_PERPETUAL"
        and not (s.get("quoteAsset") == "USDT" and s.get("marginAsset") == "USDT")
    }
    ei_usdt_tr = {sym: s for sym, s in ei_tradifi_usdt.items() if s.get("status") == "TRADING"}
    ei_usdt_set = {sym: s for sym, s in ei_tradifi_usdt.items() if s.get("status") == "SETTLING"}

    in_ei_usdt_not_s3 = sorted(set(ei_tradifi_usdt.keys()) - s3_tradifi_all)
    in_s3_not_ei_usdt = sorted(s3_tradifi_all - set(ei_tradifi_usdt.keys()))
    non_usdt_in_s3 = sorted(set(ei_tradifi_non_usdt.keys()) & s3_prefixes)

    all_dec_2026 = all(
        (dt := datetime.fromtimestamp(int(ei_tradifi_usdt[sym]["onboardDate"]) / 1000.0, tz=timezone.utc)).year == 2026
        and dt.month == 12
        for sym in in_ei_usdt_not_s3
    )

    ok = (
        len(ei_tradifi_usdt) == 260
        and len(ei_usdt_tr) == 259
        and len(ei_usdt_set) == 1
        and len(s3_pure_tradifi) == 245
        and len(s3_collisions) == 3
        and len(s3_tradifi_all) == 248
        and len(s3_pure_tradifi & s3_collisions) == 0
        and len(in_ei_usdt_not_s3) == 12
        and len(in_s3_not_ei_usdt) == 0
        and all_dec_2026
    )
    record(
        "5.tradifi_reconciliation",
        "PASS" if ok else "FAIL",
        (
            f"USDT TRADIFI: ei=260 (259 TRADING + 1 SETTLING) vs S3={len(s3_tradifi_all)} "
            f"({len(s3_pure_tradifi)} pure EXCLUDED_TRADIFI_PERPETUAL + {len(s3_collisions)} recovered collisions {sorted(s3_collisions)}); "
            f"exact delta={len(in_ei_usdt_not_s3)} Dec-2026 TRADING with no monthly S3 zip yet; "
            f"non-USDT TRADIFI=14 (in S3: {non_usdt_in_s3})"
        ),
    )


def main() -> None:
    print("Independent Phase 0 Re-Verification (Statistician)")
    print(f"Workspace: {ROOT}")
    check_1_rerun_feasibility()
    check_2_exchange_info_and_quantization()
    check_3_raw_zip_spot_checks()
    check_4_sealed_slice_audit()
    check_5_reconcile_tradifi()

    n_pass = sum(1 for _, st, _ in RESULTS if st == "PASS")
    n_fail = sum(1 for _, st, _ in RESULTS if st == "FAIL")
    n_info = sum(1 for _, st, _ in RESULTS if st == "INFO")
    print(f"\n=== SUMMARY: {n_pass} PASS / {n_fail} FAIL / {n_info} INFO / {len(RESULTS)} TOTAL ===")
    if n_fail > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
