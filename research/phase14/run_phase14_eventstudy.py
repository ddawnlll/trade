"""Phase 14A event study (Amendment 1): 1m taker-flow IC decay + bookTicker queue subtest.

Hypotheses (locked in phase14 preregistration + Amendment 1):
  H1 ofi15/ofi1 persistence, H3 Kyle-lambda exhaustion, H4 BTC cross-impact,
  H5 funding-settlement dislocation, H6 burst exhaustion (all on futures-um 1m klines).
  H2 queue imbalance: bookTicker DAILY subtest 2023-10-16/17/18 x {BTC,ETH,SOL} only.
Costs: roundtrip fee 10bps (5bp/side taker) + half-spread at entry/exit (panel tier proxy).
Gates: ADVANCE iff exists horizon with IC day-block bootstrap CI>0 AND tercile directional
net>0 AND daily-feature vs E6 correlation <0.60. Everything else KILL (by data or by gate).
"""

from __future__ import annotations

import io
import json
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(0, str(ROOT))

MONTHS = ["2021-05", "2021-11", "2023-03", "2023-10"]
HORIZONS = [5, 15, 60, 240, 1440]
SEED = 20261231
B_BOOT = 200
KLINE_COLUMNS = ["open_time", "open", "high", "low", "close", "volume", "close_time",
                 "quote_volume", "count", "taker_buy_volume", "taker_buy_quote_volume", "ignore"]


def read_klines_zip(path: Path) -> pd.DataFrame:
    with zipfile.ZipFile(path) as z:
        name = z.namelist()[0]
        raw = z.read(name)
    first = raw.split(b"\n", 1)[0].decode("utf-8", "ignore")
    if "open_time" in first:
        df = pd.read_csv(io.BytesIO(raw))
    else:
        df = pd.read_csv(io.BytesIO(raw), header=None, names=KLINE_COLUMNS)
    return df


def build_frame(path: Path) -> pd.DataFrame:
    df = read_klines_zip(path)
    df = df.sort_values("open_time").reset_index(drop=True)
    close = df["close"].to_numpy(dtype=np.float64)
    vol = df["volume"].to_numpy(dtype=np.float64)
    qv = df["quote_volume"].to_numpy(dtype=np.float64)
    tbqv = df["taker_buy_quote_volume"].to_numpy(dtype=np.float64)
    signed = 2.0 * tbqv - qv
    s_qv = pd.Series(qv); s_signed = pd.Series(signed); s_close = pd.Series(close); s_vol = pd.Series(vol)
    with np.errstate(divide="ignore", invalid="ignore"):
        ofi1 = np.where(qv > 0, signed / np.where(qv == 0, np.nan, qv), np.nan)
        ofi15 = (s_signed.rolling(15, min_periods=10).sum() / s_qv.rolling(15, min_periods=10).sum()).to_numpy()
        ret15 = np.log(s_close / s_close.shift(15)).to_numpy()
        vwap60 = (s_qv.rolling(60, min_periods=30).sum() / s_vol.rolling(60, min_periods=30).sum()).to_numpy()
        dislocation = np.where(vwap60 > 0, (close - vwap60) / vwap60, np.nan)
        qv_mean = s_qv.rolling(1440, min_periods=240).mean().to_numpy()
        qv_std = s_qv.rolling(1440, min_periods=240).std().to_numpy()
        vol_z = np.where(qv_std > 0, (qv - qv_mean) / qv_std, np.nan)
        ret1_abs = np.abs(np.log(s_close / s_close.shift(1))).to_numpy()
        imb_abs = np.where(qv > 0, np.abs(signed) / np.where(qv == 0, np.nan, qv), np.nan)
        lam = ret1_abs / (imb_abs + 0.05)
        lam_med = pd.Series(lam).rolling(1440, min_periods=240).median().to_numpy()
        lam_ratio = np.where(lam_med > 0, lam / lam_med, np.nan)
    minute_of_day = ((df["open_time"].to_numpy(dtype=np.int64) // 60_000) % 1440)
    mins_since_settle = minute_of_day % 480
    out = pd.DataFrame({
        "ts": df["open_time"].to_numpy(dtype=np.int64),
        "close": close,
        "ofi1": ofi1,
        "ofi15": ofi15,
        "ret15": ret15,
        "kyle_exhaust": -np.sign(ret15) * np.clip(lam_ratio, 0, 5),
        "funding_disl": np.where(mins_since_settle <= 60, dislocation, 0.0),
        "burst_exhaust": -np.sign(ret15) * np.clip(vol_z - 2.0, 0, 10) * np.abs(ofi15),
    })
    return out


def spearman_sub(x: np.ndarray, y: np.ndarray, max_n: int = 1_000_000) -> float:
    if len(x) > max_n:
        step = int(np.ceil(len(x) / max_n))
        x, y = x[::step], y[::step]
    if len(x) < 100:
        return float("nan")
    return float(spearmanr(x, y).statistic)


def boot_ci(feat: np.ndarray, fwd: np.ndarray, day: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    days = np.unique(day)
    idx_by_day = {d: np.flatnonzero(day == d) for d in days}
    ics = []
    for _ in range(B_BOOT):
        sampled = rng.choice(days, size=len(days), replace=True)
        idx = np.concatenate([idx_by_day[d] for d in sampled])
        if len(idx) > 200_000:
            idx = rng.choice(idx, size=200_000, replace=False)
        x, y = feat[idx], fwd[idx]
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() < 100:
            continue
        ics.append(float(spearmanr(x[ok], y[ok]).statistic))
    if not ics:
        return float("nan"), float("nan")
    return float(np.percentile(ics, 2.5)), float(np.percentile(ics, 97.5))


def main() -> dict:
    t0 = time.time()
    from trade.data.panel import load_unsealed_panel
    from trade.signals.e6_tsmom import compute_e6_at

    panel = load_unsealed_panel()
    sym_to_idx = panel.sym_to_idx
    hour_to_row = {int(ts): i for i, ts in enumerate(panel.ts_ms)}
    tier_med = float(np.nanmedian(panel.tier_half_spread_bps)) if np.isfinite(panel.tier_half_spread_bps).any() else 2.0

    def half_spread(ts_arr: np.ndarray, g: int) -> np.ndarray:
        hour_ms = (ts_arr // 3_600_000) * 3_600_000
        rows = np.array([hour_to_row.get(int(h), -1) for h in hour_ms], dtype=np.int64)
        out = np.full(len(ts_arr), tier_med, dtype=np.float64)
        ok = rows >= 0
        if ok.any():
            vals = panel.tier_half_spread_bps[rows[ok], g]
            out[ok] = np.where(np.isfinite(vals), vals, tier_med)
        return out

    uni = pd.read_parquet(ROOT / "data/unsealed_panel/monthly_universe.parquet")
    frames: dict[tuple[str, str], pd.DataFrame] = {}
    coverage: list[dict] = []
    for ym in MONTHS:
        syms = sorted(uni.loc[(uni["month"] == ym) & (uni["in_top30_pit"]), "symbol"].tolist())
        for s in syms:
            p = ROOT / f"data/cache/tick1m/{s}/{s}-1m-{ym}.zip"
            if not p.exists():
                coverage.append({"sym": s, "month": ym, "status": "missing_file"})
                continue
            fr = build_frame(p)
            fr["_sym"] = s; fr["_ym"] = ym
            frames[(s, ym)] = fr
    print(f"frames={len(frames)} coverage_missing={sum(1 for c in coverage if c['status']=='missing_file')}", flush=True)

    # BTC ofi15 by month for cross-impact
    btc_ofi: dict[str, dict[int, float]] = {}
    for ym in MONTHS:
        b = frames.get(("BTCUSDT", ym))
        if b is not None:
            btc_ofi[ym] = {int(t): float(v) for t, v in zip(b["ts"], b["ofi15"])}

    hyps = ["ofi15", "ofi1", "kyle_exhaust", "btc_ofi15", "funding_disl", "burst_exhaust"]
    results: dict[str, Any] = {"coverage": coverage, "n_frames": len(frames), "hypotheses": {}}
    rng = np.random.default_rng(SEED)

    # per-frame arrays cache
    frame_arrays: dict[tuple[str, str], dict] = {}
    for (s, ym), fr in frames.items():
        g = sym_to_idx.get(s, -1)
        half = half_spread(fr["ts"].to_numpy(), g) if g >= 0 else np.full(len(fr), tier_med)
        btc = btc_ofi.get(ym, {})
        frame_arrays[(s, ym)] = {
            "ts": fr["ts"].to_numpy(), "close": fr["close"].to_numpy(dtype=np.float64),
            "half": half, "day": (fr["ts"].to_numpy(dtype=np.int64) // 86_400_000).astype(np.int64),
            "feats": {
                "ofi15": fr["ofi15"].to_numpy(dtype=np.float64),
                "ofi1": fr["ofi1"].to_numpy(dtype=np.float64),
                "kyle_exhaust": fr["kyle_exhaust"].to_numpy(dtype=np.float64),
                "btc_ofi15": np.array([btc.get(int(t), np.nan) for t in fr["ts"]], dtype=np.float64),
                "funding_disl": fr["funding_disl"].to_numpy(dtype=np.float64),
                "burst_exhaust": fr["burst_exhaust"].to_numpy(dtype=np.float64),
            },
        }

    def pooled(hyp: str, h: int):
        fs, rs, cs, ds = [], [], [], []
        for (s, ym), fa in frame_arrays.items():
            ts, close = fa["ts"], fa["close"]
            if len(ts) <= h:
                continue
            valid = (ts[h:] - ts[:-h] == h * 60_000)
            fwd = np.full(len(ts), np.nan)
            with np.errstate(divide="ignore", invalid="ignore"):
                fwd[:-h] = np.where(valid, np.log(close[h:] / close[:-h]), np.nan)
            cost = np.full(len(ts), np.nan)
            cost[:-h] = np.where(valid, 10.0 + fa["half"][:-h] + fa["half"][h:], np.nan)
            fs.append(fa["feats"][hyp]); rs.append(fwd); cs.append(cost); ds.append(fa["day"])
        f = np.concatenate(fs); r = np.concatenate(rs); c = np.concatenate(cs); d = np.concatenate(ds)
        ok = np.isfinite(f) & np.isfinite(r) & np.isfinite(c)
        return f[ok], r[ok], c[ok], d[ok]

    prelim_advance: dict[str, bool] = {}
    for hyp in hyps:
        entry: dict[str, Any] = {}
        adv = False
        for h in HORIZONS:
            f, r, c, d = pooled(hyp, h)
            ic = spearman_sub(f, r)
            lo, hi = boot_ci(f, r, d, rng)
            if len(f) >= 100:
                q33, q67 = np.quantile(f, [1/3, 2/3])
                sgn = np.where(f >= q67, 1.0, np.where(f <= q33, -1.0, 0.0))
                traded = sgn != 0
                net_bps = float(np.mean(sgn[traded] * r[traded] * 1e4 - c[traded])) if traded.any() else float("nan")
                n_tr = int(traded.sum())
            else:
                net_bps, n_tr = float("nan"), 0
            ok_h = bool(np.isfinite(ic) and lo > 0 and np.isfinite(net_bps) and net_bps > 0)
            adv = adv or ok_h
            entry[str(h)] = {"ic": ic, "ci_low": lo, "ci_high": hi, "tercile_net_bps": net_bps,
                             "n": int(len(f)), "n_trades": n_tr, "horizon_pass": ok_h}
        prelim_advance[hyp] = adv
        results["hypotheses"][hyp] = {"horizons": entry, "prelim_advance": adv}

    # orthogonality vs E6 (daily feature means) for prelim advancers
    e6_by_day: dict[tuple[int, int], float] = {}
    sample_day_starts = sorted({int(np.floor(ts / 86_400_000) * 86_400_000) for fa in frame_arrays.values() for ts in fa["ts"][::1440]})
    ts_to_bar = {int(ts): i for i, ts in enumerate(panel.ts_ms)}
    for d0 in sample_day_starts:
        tbar = ts_to_bar.get(d0)
        if tbar is None:
            continue
        u = np.flatnonzero(panel.in_top30[tbar] & panel.present[tbar])
        if len(u) == 0:
            continue
        so = compute_e6_at(panel, tbar, u, panel.can_hold_next_top30)
        for g, s in zip(so.idxs, so.signals):
            e6_by_day[(d0, int(g))] = float(s)
    for hyp in hyps:
        if not prelim_advance.get(hyp):
            results["hypotheses"][hyp]["advance"] = False
            results["hypotheses"][hyp]["kill_reason"] = "prelim gate failed (IC CI or tercile net)"
            continue
        xs, ys = [], []
        for (s, ym), fa in frame_arrays.items():
            g = sym_to_idx.get(s, -1)
            if g < 0:
                continue
            fvals = fa["feats"][hyp]
            days = fa["day"]
            for d in np.unique(days):
                m = days == d
                if m.sum() < 60:
                    continue
                e6 = e6_by_day.get((int(d) * 86_400_000, g))
                if e6 is None or not np.isfinite(e6):
                    continue
                v = fvals[m]
                if np.isfinite(v).sum() >= 60:
                    xs.append(float(np.nanmean(v))); ys.append(e6)
        corr = float(np.corrcoef(xs, ys)[0, 1]) if len(xs) > 50 else float("nan")
        results["hypotheses"][hyp]["e6_daily_corr"] = corr
        adv = bool(np.isfinite(corr) and corr < 0.60)
        results["hypotheses"][hyp]["advance"] = adv
        results["hypotheses"][hyp]["kill_reason"] = "" if adv else f"orthogonality corr={corr:.3f} >= 0.60 or nan"

    # ---- H2 bookTicker daily subtest (2023-10-16/17/18 x BTC/ETH/SOL) ----
    h2: dict[str, Any] = {"horizons": {}}
    try:
        rows_bt = []
        for s in ["BTCUSDT", "ETHUSDT", "SOLUSDT"]:
            for dstr in ["2023-10-16", "2023-10-17", "2023-10-18"]:
                p = ROOT / f"data/cache/tick/bookTickerDaily/{s}/{s}-bookTicker-{dstr}.zip"
                if not p.exists():
                    continue
                last: dict[int, tuple[float, float, float]] = {}
                with zipfile.ZipFile(p) as z:
                    raw_name = z.namelist()[0]
                    with z.open(raw_name) as fh:
                        for chunk in pd.read_csv(fh, chunksize=1_000_000,
                                                  usecols=["best_bid_price", "best_bid_qty", "best_ask_price", "best_ask_qty", "transaction_time"]):
                            mins = (chunk["transaction_time"].to_numpy(dtype=np.int64) // 60_000)
                            bid = chunk["best_bid_price"].to_numpy(dtype=np.float64)
                            ask = chunk["best_ask_price"].to_numpy(dtype=np.float64)
                            bq = chunk["best_bid_qty"].to_numpy(dtype=np.float64)
                            aq = chunk["best_ask_qty"].to_numpy(dtype=np.float64)
                            for mi, bd, ak, bqq, aqq in zip(mins, bid, ask, bq, aq):
                                last[int(mi)] = (float(bd), float(bqq), float(ak), float(aqq))
                mins_sorted = np.array(sorted(last.keys()), dtype=np.int64)
                vals = np.array([last[int(m)] for m in mins_sorted], dtype=np.float64)
                bidp, bidq, askp, askq = vals[:, 0], vals[:, 1], vals[:, 2], vals[:, 3]
                mid = (bidp + askp) / 2.0
                queue = np.where((bidq + askq) > 0, (bidq - askq) / np.where(bidq + askq == 0, np.nan, bidq + askq), np.nan)
                spread_bps = np.where(mid > 0, (askp - bidp) / mid * 1e4, np.nan)
                rows_bt.append({"sym": s, "date": dstr, "minute_ms": mins_sorted * 60_000,
                                "mid": mid, "queue": queue, "spread": spread_bps})
        pooled_f: dict[int, list] = {}
        for h in [5, 15, 60]:
            fs, rs, cs, ds = [], [], [], []
            for r_ in rows_bt:
                ts = r_["minute_ms"]; mid = r_["mid"]
                if len(ts) <= h:
                    continue
                valid = (ts[h:] - ts[:-h] == h * 60_000)
                fwd = np.full(len(ts), np.nan); cost = np.full(len(ts), np.nan)
                with np.errstate(divide="ignore", invalid="ignore"):
                    fwd[:-h] = np.where(valid, np.log(mid[h:] / mid[:-h]), np.nan)
                cost[:-h] = np.where(valid, 10.0 + r_["spread"][:-h] / 2 + r_["spread"][h:] / 2, np.nan)
                fs.append(r_["queue"]); rs.append(fwd); cs.append(cost)
                ds.append(np.full(len(ts), hash((r_["sym"], r_["date"])) % (2**31), dtype=np.int64))
            if not fs:
                h2["horizons"][str(h)] = {"status": "no_data"}
                continue
            f = np.concatenate(fs); r = np.concatenate(rs); c = np.concatenate(cs); dd = np.concatenate(ds)
            ok = np.isfinite(f) & np.isfinite(r) & np.isfinite(c)
            f, r, c, dd = f[ok], r[ok], c[ok], dd[ok]
            ic = spearman_sub(f, r)
            lo, hi = boot_ci(f, r, dd, rng)
            q33, q67 = np.quantile(f, [1/3, 2/3]) if len(f) else (np.nan, np.nan)
            sgn = np.where(f >= q67, 1.0, np.where(f <= q33, -1.0, 0.0))
            traded = sgn != 0
            net_bps = float(np.mean(sgn[traded] * r[traded] * 1e4 - c[traded])) if traded.any() else float("nan")
            h2["horizons"][str(h)] = {"ic": ic, "ci_low": lo, "ci_high": hi, "tercile_net_bps": net_bps,
                                      "n": int(len(f)), "n_trades": int(traded.sum())}
        h2["n_sym_days"] = len(rows_bt)
        h2["advance"] = any(v.get("ci_low", -1) > 0 and v.get("tercile_net_bps", -1) > 0 for v in h2["horizons"].values() if isinstance(v, dict))
    except Exception as e:  # noqa: BLE001
        h2["error"] = f"{type(e).__name__}: {e}"
        h2["advance"] = False
    results["h2_queue_subtest"] = h2
    results["elapsed_s"] = round(time.time() - t0, 1)
    out = ROOT / "research/phase14/phase14_results.json"
    out.write_text(json.dumps(results, indent=1, default=str), encoding="utf-8")
    print(json.dumps({k: {"prelim": v.get("prelim_advance"), "advance": v.get("advance"),
                          "e6_corr": v.get("e6_daily_corr"),
                          "horizons": {hh: {"ic": round(vv["ic"], 4) if isinstance(vv.get("ic"), float) else vv.get("ic"),
                                            "ci": [round(vv["ci_low"], 4), round(vv["ci_high"], 4)] if isinstance(vv.get("ci_low"), float) else None,
                                            "net_bps": round(vv["tercile_net_bps"], 2) if isinstance(vv.get("tercile_net_bps"), float) else None}
                                       for hh, vv in v["horizons"].items()}}
                      for k, v in results["hypotheses"].items()}, indent=1, default=str))
    print("H2:", json.dumps(h2, default=str)[:1200])
    print(f"elapsed={results['elapsed_s']}s wrote={out}")
    return results


if __name__ == "__main__":
    main()
