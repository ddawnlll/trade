"""Tournament-arm driver (issue #16): replay the 8 preregistered variants.

Usage (from repo root, on Modal via `python ...` / `kos`):
    python research/phase18/measure_tournament.py [--out research/phase18/tournament_results.json]
        [--trades-out research/phase18/tournament_trades.csv]

Reads panel_v3 (hourly_payout conventions of trade.data.panel: we rebuild the
needed hourly arrays directly from the parquet files to avoid the 3 GB local
cap; the math is identical: UTC daily bars, ATR24 via trade.risk.stops) and the
1-minute bars in /home/quant/data/phase18_1m. Nothing >= 2025-01-01 is read.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "src"))

from trade.risk.costs import compute_exit_cost_components  # noqa: E402
from trade.risk.stops import compute_atr_same_epoch  # noqa: E402

from research.phase18.tournament import (  # noqa: E402
    VARIANTS,
    assert_before_seal,
    breakout_signals,
    compression_range,
    daily_ohlc,
    pass_verdict,
    replay_trade_1m,
    squeeze_mask,
    summarize_trades,
)

PANEL_DIR = REPO / "data" / "panel_v3"
ONE_M_ROOT = Path("/home/quant/data/phase18_1m")
TEST_START_MS = int(pd.Timestamp("2022-01-01", tz="UTC").timestamp() * 1000)
TEST_END_MS = int(pd.Timestamp("2025-01-01", tz="UTC").timestamp() * 1000)  # exclusive
DAY_MS = 86_400_000
HOUR_MS = 3_600_000


def load_hourly_arrays(panel_dir: Path):
    """Rebuild the hourly matrices the signals need, from panel_v3 parquet.

    Mirrors load_unsealed_panel (v3) field-for-field for the columns used here:
    open/high/low/close, mark_close, funding settle/rate, contract_epoch,
    is_frozen, present, tradable, in_top30, tier spreads. Warmup (2020 H1) holds
    the first signals' lookbacks.
    """
    cols = ["open_time_ms", "symbol", "open", "high", "low", "close", "volume",
            "quote_volume", "trades", "mark_close", "funding_event_rate",
            "funding_settles_at_close", "month", "contract_epoch", "is_frozen",
            "in_top30_pit", "tradable"]
    hp = pd.read_parquet(panel_dir / "hourly_panel.parquet", columns=cols)
    wp = pd.read_parquet(panel_dir / "warmup_2020_h1.parquet", columns=[c for c in cols if c != "in_top30_pit"])
    wp["in_top30_pit"] = False
    mu = pd.read_parquet(panel_dir / "monthly_universe.parquet",
                          columns=["month", "symbol", "rank_top30"])
    hp = hp.merge(mu, on=["month", "symbol"], how="left")
    hp["rank_top30"] = hp["rank_top30"].fillna(-1).astype(np.int16)
    wp["rank_top30"] = np.int16(-1)
    df = pd.concat([wp, hp], ignore_index=True).sort_values(["open_time_ms", "symbol"])
    del hp, wp
    ts_min = int(df["open_time_ms"].min()); ts_max = int(df["open_time_ms"].max())
    assert_before_seal(np.array([ts_max]), "load_hourly_arrays")
    ts_ms = np.arange(ts_min, ts_max + HOUR_MS, HOUR_MS, dtype=np.int64)
    symbols = sorted(df["symbol"].unique().tolist())
    sym_to_idx = {s: i for i, s in enumerate(symbols)}
    t_idx = ((df["open_time_ms"].to_numpy(np.int64) - ts_min) // HOUR_MS).astype(np.int64)
    s_idx = df["symbol"].map(sym_to_idx).to_numpy(np.int64)

    def mat(col, fill, dtype):
        a = np.full((len(ts_ms), len(symbols)), fill, dtype=dtype)
        a[t_idx, s_idx] = df[col].to_numpy(dtype=dtype, na_value=fill)
        return a

    out = {
        "ts_ms": ts_ms, "symbols": symbols, "sym_to_idx": sym_to_idx,
        "open": mat("open", np.nan, np.float64), "high": mat("high", np.nan, np.float64),
        "low": mat("low", np.nan, np.float64), "close": mat("close", np.nan, np.float64),
        "mark_close": mat("mark_close", np.nan, np.float64),
        "fund_rate": mat("funding_event_rate", np.nan, np.float64),
        "fund_settles": mat("funding_settles_at_close", False, bool),
        "epoch": mat("contract_epoch", -1, np.int32),
        "frozen": mat("is_frozen", False, bool),
        "tradable": mat("tradable", False, bool),
        "in_top30": mat("in_top30_pit", False, bool),
        "rank": mat("rank_top30", -1, np.int16),
    }
    present = np.zeros((len(ts_ms), len(symbols)), dtype=bool)
    present[t_idx, s_idx] = True
    out["present"] = present
    # tiers exactly as panel.py does
    tier_hs = np.full((len(ts_ms), len(symbols)), 2.00)
    tier_bs = np.full((len(ts_ms), len(symbols)), 2.00)
    rank = out["rank"]
    tier_hs[(rank >= 3) & (rank <= 15)] = 1.00
    for maj in ("BTCUSDT", "ETHUSDT"):
        if maj in sym_to_idx:
            tier_hs[:, sym_to_idx[maj]] = 0.25
            tier_bs[:, sym_to_idx[maj]] = 1.00
    out["tier_hs"] = tier_hs; out["tier_bs"] = tier_bs
    # sigma_720 as in panel.py (rolling std of 1h log returns, min 168)
    active = present & (~out["frozen"]) & np.isfinite(out["close"]) & (out["close"] > 0) & (out["epoch"] >= 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_c = np.where(active, np.log(out["close"]), np.nan)
    r1 = np.full_like(log_c, np.nan)
    v1 = active[1:] & active[:-1] & (out["epoch"][1:] == out["epoch"][:-1])
    r1[1:] = np.where(v1, log_c[1:] - log_c[:-1], np.nan)
    out["sigma720"] = pd.DataFrame(r1).rolling(720, min_periods=168).std(ddof=1).to_numpy(np.float64)
    return out


class _FakePanel:
    """Minimal panel shim for compute_atr_same_epoch (only fields it reads)."""
    pass


def compute_atr(hourly):
    p = _FakePanel()
    p.high = hourly["high"]; p.low = hourly["low"]; p.close = hourly["close"]
    p.contract_epoch = hourly["epoch"]; p.present = hourly["present"]; p.is_frozen = hourly["frozen"]
    return compute_atr_same_epoch(p, window=24, min_valid=18)


def month_of(ts_ms: int) -> str:
    return pd.Timestamp(int(ts_ms), unit="ms", tz="UTC").strftime("%Y-%m")


def load_minutes(symbol: str, start_ms: int, end_ms: int) -> pd.DataFrame:
    """Load 1m bars for symbol covering [start_ms, end_ms); month files only, sealed-safe."""
    dfs = []
    cur = pd.Timestamp(int(start_ms), unit="ms", tz="UTC").to_period("M")
    last = pd.Timestamp(int(end_ms - 1), unit="ms", tz="UTC").to_period("M")
    while cur <= last:
        ym = str(cur)
        path = ONE_M_ROOT / symbol / f"{symbol}-1m-{ym}.parquet"
        if path.exists():
            d = pd.read_parquet(path, columns=["open_time_ms", "open", "high", "low", "close"])
            dfs.append(d)
        cur += 1
    if not dfs:
        return pd.DataFrame(columns=["open_time_ms", "open", "high", "low", "close"])
    df = pd.concat(dfs, ignore_index=True).sort_values("open_time_ms")
    df = df[(df["open_time_ms"] >= start_ms) & (df["open_time_ms"] < min(end_ms, TEST_END_MS))]
    assert_before_seal(df["open_time_ms"].to_numpy(np.int64), f"load_minutes.{symbol}")
    return df.reset_index(drop=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit-coins", type=int, default=0, help="debug: restrict to first N symbols")
    ap.add_argument("--out", type=Path, default=REPO / "research/phase18/tournament_results.json")
    ap.add_argument("--trades-out", type=Path, default=REPO / "research/phase18/tournament_trades.csv")
    args = ap.parse_args()
    t0 = time.time()
    H = load_hourly_arrays(PANEL_DIR)
    print(f"hourly loaded {H['close'].shape} in {time.time()-t0:.1f}s", flush=True)
    atr = compute_atr(H)
    print(f"atr done {time.time()-t0:.1f}s", flush=True)
    day_start, dH, dL, dC, dvalid, hour_to_day = daily_ohlc(
        H["ts_ms"], H["open"], H["high"], H["low"], H["close"], H["present"])
    assert_before_seal(H["ts_ms"], "driver.hourly")
    print(f"daily {dH.shape} valid frac {dvalid.mean():.3f} {time.time()-t0:.1f}s", flush=True)
    R = compression_range(dH, dL, dvalid)
    sq = squeeze_mask(R)
    longs, shorts = breakout_signals(dH, dL, dC, dvalid, sq)
    print(f"signals long={int(longs.sum())} short={int(shorts.sum())} {time.time()-t0:.1f}s", flush=True)

    symbols = H["symbols"]; sym_to_idx = H["sym_to_idx"]
    ts_ms = H["ts_ms"]
    # day index of each hour row; last hour index before day d starts
    # hour_to_day maps hour row -> day row index in dH
    day_first_hour = np.full(len(day_start), -1, dtype=np.int64)
    for d in range(len(day_start)):
        rows = np.flatnonzero(hour_to_day == d)
        if rows.size:
            day_first_hour[d] = int(rows[0])
    # ATR at the last hourly bar strictly before day d = atr[day_first_hour[d]-1]
    rank_map = {}
    mu = pd.read_parquet(PANEL_DIR / "monthly_universe.parquet", columns=["month", "symbol", "rank_top30"])
    for _, r in mu.iterrows():
        rank_map[(str(r["month"]), str(r["symbol"]))] = int(r["rank_top30"])

    # candidate signals in test window, per symbol sorted by day
    cands: list[dict] = []
    for d in range(len(day_start)):
        dms = int(day_start[d])
        if dms < TEST_START_MS or dms >= TEST_END_MS:
            continue
        sig_l = np.flatnonzero(longs[d]); sig_s = np.flatnonzero(shorts[d])
        for side, cols in ((1, sig_l), (-1, sig_s)):
            for g in cols:
                cands.append({"day": d, "g": int(g), "side": side, "day_ms": dms})
    cands.sort(key=lambda x: (x["day_ms"], x["g"]))
    print(f"test-window candidates {len(cands)}", flush=True)
    if args.limit_coins:
        keep = set(symbols[: args.limit_coins])
        cands = [c for c in cands if symbols[c["g"]] in keep]
        print(f"limited to {len(cands)}", flush=True)

    # per-symbol minute cache (loaded lazily, covering candidate windows)
    minute_cache: dict[str, pd.DataFrame] = {}

    def minutes_for(sym: str, start_ms: int, end_ms: int) -> pd.DataFrame:
        key = sym
        if key not in minute_cache:
            minute_cache[key] = load_minutes(sym, start_ms - DAY_MS, end_ms)
        else:
            # extend if needed (load wider window once per coin-month span is overkill; reload wide)
            have = minute_cache[key]
            if len(have) == 0 or int(have["open_time_ms"].min()) > start_ms or int(have["open_time_ms"].max()) < end_ms:
                minute_cache[key] = load_minutes(sym, start_ms - DAY_MS, end_ms)
        return minute_cache[key]

    results = {v.vid: {"variant": v.vid, "top_n": v.top_n, "stop_mult": v.stop_mult, "tp_r": v.tp_r,
                       "net1": [], "net2": [], "meta": []} for v in VARIANTS}
    trade_rows = []
    skipped = {"no_entry_bar": 0, "bad_atr": 0, "no_rank": 0, "overlap": 0, "no_minutes": 0}
    # per-symbol blocked-until day (no overlapping trades in same coin)
    blocked_until_day: dict[int, int] = {}

    for ci, c in enumerate(cands):
        d = c["day"]; g = c["g"]; side = c["side"]; dms = c["day_ms"]
        sym = symbols[g]
        if blocked_until_day.get(g, -1) >= d:
            skipped["overlap"] += 1
            continue
        # entry minute = first 1m bar of day d (00:00 UTC)
        dfm = minutes_for(sym, dms, min(dms + 15 * DAY_MS, TEST_END_MS))
        if len(dfm) == 0:
            skipped["no_minutes"] += 1
            continue
        day_rows = dfm[(dfm["open_time_ms"] >= dms) & (dfm["open_time_ms"] < dms + DAY_MS)]
        day_rows = day_rows[day_rows["open_time_ms"] == dms]
        if len(day_rows) == 0:
            skipped["no_entry_bar"] += 1
            continue
        entry_px = float(day_rows.iloc[0]["open"])
        entry_ms = dms
        if not (math.isfinite(entry_px) and entry_px > 0):
            skipped["no_entry_bar"] += 1
            continue
        fh = int(day_first_hour[d]) - 1
        if fh < 0 or not math.isfinite(atr[fh, g]) or atr[fh, g] <= 0:
            skipped["bad_atr"] += 1
            continue
        atr0 = float(atr[fh, g])
        # rank from entry month PIT universe
        ym = month_of(entry_ms)
        rank = rank_map.get((ym, sym), -1)
        if rank <= 0:
            skipped["no_rank"] += 1
            continue
        # funding events in (entry, entry+15d]
        fund_mask = H["fund_settles"][:, g] & (ts_ms > entry_ms) & (ts_ms <= entry_ms + 15 * DAY_MS - HOUR_MS)
        fidx = np.flatnonzero(fund_mask)
        fund_events = [(int(ts_ms[i]), float(H["mark_close"][i, g]), float(H["fund_rate"][i, g])) for i in fidx
                       if math.isfinite(H["fund_rate"][i, g])]
        hs0 = float(H["tier_hs"][fh, g]); bs0 = float(H["tier_bs"][fh, g]); s70 = float(H["sigma720"][fh, g])
        if not math.isfinite(s70):
            s70 = 0.0
        win = dfm[(dfm["open_time_ms"] > entry_ms) & (dfm["open_time_ms"] < entry_ms + 15 * DAY_MS)]
        if len(win) == 0:
            skipped["no_minutes"] += 1
            continue
        mts = win["open_time_ms"].to_numpy(np.int64)
        mo = win["open"].to_numpy(np.float64); mh = win["high"].to_numpy(np.float64)
        ml = win["low"].to_numpy(np.float64); mc = win["close"].to_numpy(np.float64)

        def entry_cost(cost_mult: float) -> float:
            c, _, _, _ = compute_exit_cost_components(hs0, bs0, s70, cost_mult, stressed_stop=False)
            return c

        def make_cost_fn(cost_mult: float, stressed: bool):
            def fn(_px: float, _t: int) -> float:
                c, _, _, _ = compute_exit_cost_components(hs0, bs0, s70, cost_mult, stressed_stop=stressed)
                return c
            return fn

        for v in VARIANTS:
            if not (1 <= rank <= v.top_n):
                continue
            r1 = replay_trade_1m(
                side=side, entry_px=entry_px, entry_ms=entry_ms, atr0=atr0,
                stop_mult=v.stop_mult, tp_r=v.tp_r,
                minute_ts=mts, minute_open=mo, minute_high=mh, minute_low=ml, minute_close=mc,
                funding_events=fund_events,
                entry_cost_frac=entry_cost(1.0),
                normal_exit_cost_frac_at=make_cost_fn(1.0, False),
                stressed_exit_cost_frac_at=make_cost_fn(1.0, True),
            )
            r2 = replay_trade_1m(
                side=side, entry_px=entry_px, entry_ms=entry_ms, atr0=atr0,
                stop_mult=v.stop_mult, tp_r=v.tp_r,
                minute_ts=mts, minute_open=mo, minute_high=mh, minute_low=ml, minute_close=mc,
                funding_events=fund_events,
                entry_cost_frac=entry_cost(2.0),
                normal_exit_cost_frac_at=make_cost_fn(2.0, False),
                stressed_exit_cost_frac_at=make_cost_fn(2.0, True),
            )
            assert r1["exit_ms"] == r2["exit_ms"] and r1["reason"] == r2["reason"], "cost replay diverged"
            res = results[v.vid]
            res["net1"].append(r1["net_frac"]); res["net2"].append(r2["net_frac"])
            res["meta"].append({"symbol": sym, "side": side, "entry_ms": entry_ms, "exit_ms": r1["exit_ms"],
                                "reason": r1["reason"], "hold_min": r1["hold_min"], "rank": rank})
            trade_rows.append({
                "variant": v.vid, "symbol": sym, "side": side, "rank": rank,
                "entry_ms": entry_ms, "exit_ms": r1["exit_ms"], "reason": r1["reason"],
                "hold_min": r1["hold_min"], "net1_frac": r1["net_frac"], "net2_frac": r2["net_frac"],
                "gross_frac": r1["gross_frac"], "r_mult2": r2["r_mult"],
                "entry_year": pd.Timestamp(entry_ms, unit="ms", tz="UTC").year,
            })
        # block same coin until exit day (max hold across variants is the same entry;
        # use the trail exit day of the widest variant as the conservative block)
        exit_day = int(max(m["exit_ms"] for m in results[VARIANTS[0].vid]["meta"][-1:]) // DAY_MS) if False else None
        # conservative: block through entry+14d day index
        blocked_until_day[g] = d + 14
        if ci % 200 == 0:
            print(f"candidate {ci}/{len(cands)} elapsed {time.time()-t0:.1f}s", flush=True)

    out_results = []
    for v in VARIANTS:
        res = results[v.vid]
        s = summarize_trades(np.array(res["net1"]), cost2_fracs=np.array(res["net2"]))
        passed, verdict = pass_verdict(s)
        reasons: dict[str, int] = {}
        for m in res["meta"]:
            reasons[m["reason"]] = reasons.get(m["reason"], 0) + 1
        by_year = {}
        for y in (2022, 2023, 2024):
            ys = [m for m, n2 in zip(res["meta"], res["net2"])
                  if pd.Timestamp(m["entry_ms"], unit="ms", tz="UTC").year == y]
            by_year[str(y)] = {"n": len(ys)}
        out_results.append({
            "variant": v.vid, "top_n": v.top_n, "stop_mult": v.stop_mult, "tp_r": v.tp_r,
            "passed": passed, "verdict": verdict, "summary": s,
            "exit_reasons": reasons, "by_year_n": by_year,
            "mean_hold_min": float(np.mean([m["hold_min"] for m in res["meta"]])) if res["meta"] else float("nan"),
        })
        print(v.vid, verdict, s, flush=True)

    any_p = any(r["passed"] for r in out_results)
    payload = {
        "generated_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "preregistration": "research/phase18/TOURNAMENT.md (committed before any run)",
        "skipped": skipped,
        "candidates_in_window": len(cands),
        "variants": out_results,
        "any_pass": bool(any_p),
        "verdict": "PASS" if any_p else "KILL",
        "leverage_tested": "1x only (2x cost); no leverage rescue",
        "seal": "all timestamps < 2025-01-01 (1735689600000)",
        "elapsed_s": time.time() - t0,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, default=float), encoding="utf-8")
    if trade_rows:
        pd.DataFrame(trade_rows).to_csv(args.trades_out, index=False)
    print(json.dumps({"verdict": payload["verdict"], "any_pass": payload["any_pass"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
