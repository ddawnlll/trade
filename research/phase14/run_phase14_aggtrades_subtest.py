"""Phase 14A supplement (auditor fix): aggTrades DAILY subtest on the H2 window
(2023-10-16/17/18 x BTC/ETH/SOL). Tests trade-level size distribution features that
the 1m-klines proxy could not: tick signed OFI, large-trade (p99 qty) signed imbalance.
Costs: roundtrip 10bps fee + panel tier half-spread entry/exit. Horizons 5/15/60min.
"""

from __future__ import annotations

import io
import json
import subprocess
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

SYMS = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
DATES = ["2023-10-16", "2023-10-17", "2023-10-18"]
HORIZONS = [5, 15, 60]
ALT_COLS = ["agg_trade_id", "price", "quantity", "first_trade_id", "last_trade_id", "transact_time", "is_buyer_maker"]


def fetch(dest: Path, url: str) -> bool:
    if dest.exists() and dest.stat().st_size > 0 and zipfile.is_zipfile(dest):
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    r = subprocess.run(["curl", "-fsSL", "--max-time", "300", "-o", str(tmp), url], capture_output=True, timeout=320)
    if r.returncode == 0 and tmp.exists() and zipfile.is_zipfile(tmp):
        tmp.replace(dest)
        return True
    tmp.unlink(missing_ok=True)
    return False


def read_agg(path: Path) -> pd.DataFrame:
    with zipfile.ZipFile(path) as z:
        raw = z.read(z.namelist()[0])
    first = raw.split(b"\n", 1)[0].decode("utf-8", "ignore")
    if "agg_trade_id" in first or "price" in first:
        return pd.read_csv(io.BytesIO(raw))
    return pd.read_csv(io.BytesIO(raw), header=None, names=ALT_COLS)


def main() -> dict:
    t0 = time.time()
    from trade.data.panel import load_unsealed_panel

    panel = load_unsealed_panel()
    hour_to_row = {int(ts): i for i, ts in enumerate(panel.ts_ms)}
    tier_med = float(np.nanmedian(panel.tier_half_spread_bps))

    def half(ts_arr: np.ndarray, g: int) -> np.ndarray:
        rows = np.array([hour_to_row.get(int((t // 3_600_000) * 3_600_000), -1) for t in ts_arr], dtype=np.int64)
        out = np.full(len(ts_arr), tier_med)
        ok = rows >= 0
        if ok.any():
            v = panel.tier_half_spread_bps[rows[ok], g]
            out[ok] = np.where(np.isfinite(v), v, tier_med)
        return out

    frames = []
    coverage = []
    for s in SYMS:
        g = panel.sym_to_idx[s]
        for d in DATES:
            dest = ROOT / f"data/cache/tick/aggTradesDaily/{s}/{s}-aggTrades-{d}.zip"
            url = f"https://data.binance.vision/data/futures/um/daily/aggTrades/{s}/{s}-aggTrades-{d}.zip"
            if not fetch(dest, url):
                coverage.append({"sym": s, "date": d, "status": "missing"})
                continue
            df = read_agg(dest)
            tcol = "transact_time" if "transact_time" in df.columns else df.columns[5]
            price = pd.to_numeric(df["price"], errors="coerce").to_numpy(dtype=np.float64)
            qty = pd.to_numeric(df["quantity"], errors="coerce").to_numpy(dtype=np.float64)
            tms = pd.to_numeric(df[tcol], errors="coerce").to_numpy(dtype=np.int64)
            maker = df["is_buyer_maker"].astype(str).str.lower().isin(["true", "1", "t"]).to_numpy()
            signed = np.where(maker, -qty, qty)
            minute = (tms // 60_000) * 60_000
            # per-minute last price + aggregates
            order = np.argsort(tms, kind="stable")
            minute, price, qty, signed = minute[order], price[order], qty[order], signed[order]
            thr99 = float(np.nanpercentile(qty, 99)) if len(qty) else np.inf
            large = qty >= thr99
            mins, inv = np.unique(minute, return_inverse=True)
            n_min = len(mins)
            tot = np.bincount(inv, weights=qty, minlength=n_min)
            sgn = np.bincount(inv, weights=signed, minlength=n_min)
            l_tot = np.bincount(inv, weights=np.where(large, qty, 0.0), minlength=n_min)
            l_sgn = np.bincount(inv, weights=np.where(large, signed, 0.0), minlength=n_min)
            last_px = np.full(n_min, np.nan)
            last_px[inv] = price  # last in sorted order wins per group as indices increase
            frames.append({
                "sym": s, "date": d, "minute_ms": mins, "close": last_px,
                "ofi_tick": np.where(tot > 0, sgn / np.where(tot == 0, np.nan, tot), np.nan),
                "large_imb": np.where(l_tot > 0, l_sgn / np.where(l_tot == 0, np.nan, l_tot), np.nan),
                "large_share": np.where(tot > 0, l_tot / np.where(tot == 0, np.nan, tot), np.nan),
                "half": half(mins.astype(np.int64), g),
                "block": f"{s}_{d}",
            })
            print(f"{s} {d}: rows={len(df)} thr99={thr99:.4f} minutes={n_min}", flush=True)

    rng = np.random.default_rng(20261231)
    hyps = {"ofi_tick": "ofi_tick", "large_imb": "large_imb", "large_share_signed": None}
    results: dict = {"coverage": coverage, "n_sym_days": len(frames), "hypotheses": {}}
    # large_share_signed feature = large_share * sign(ofi) computed on fly per frame below via stored arrays
    for hyp in hyps:
        entry = {}
        for h in HORIZONS:
            fs, rs, cs, ds = [], [], [], []
            for fr in frames:
                ts, close = fr["minute_ms"], fr["close"]
                if hyp == "large_share_signed":
                    f = fr["large_share"] * np.sign(fr["ofi_tick"])
                else:
                    f = fr[hyp]
                if len(ts) <= h:
                    continue
                valid = (ts[h:] - ts[:-h] == h * 60_000)
                fwd = np.full(len(ts), np.nan); cost = np.full(len(ts), np.nan)
                with np.errstate(divide="ignore", invalid="ignore"):
                    fwd[:-h] = np.where(valid, np.log(close[h:] / close[:-h]), np.nan)
                cost[:-h] = np.where(valid, 10.0 + fr["half"][:-h] + fr["half"][h:], np.nan)
                fs.append(f); rs.append(fwd); cs.append(cost)
                ds.append(np.full(len(ts), hash(fr["block"]) % (2**31), dtype=np.int64))
            if not fs:
                entry[str(h)] = {"status": "no_data"}
                continue
            f = np.concatenate(fs); r = np.concatenate(rs); c = np.concatenate(cs); dd = np.concatenate(ds)
            ok = np.isfinite(f) & np.isfinite(r) & np.isfinite(c)
            f, r, c, dd = f[ok], r[ok], c[ok], dd[ok]
            ic = float(spearmanr(f, r).statistic) if len(f) >= 100 else float("nan")
            days = np.unique(dd)
            idx_by = {d0: np.flatnonzero(dd == d0) for d0 in days}
            ics = []
            for _ in range(200):
                samp = rng.choice(days, size=len(days), replace=True)
                idx = np.concatenate([idx_by[d0] for d0 in samp])
                if len(idx) > 200_000:
                    idx = rng.choice(idx, size=200_000, replace=False)
                if len(idx) >= 100:
                    ics.append(float(spearmanr(f[idx], r[idx]).statistic))
            lo = float(np.percentile(ics, 2.5)) if ics else float("nan")
            hi = float(np.percentile(ics, 97.5)) if ics else float("nan")
            q33, q67 = np.quantile(f, [1/3, 2/3]) if len(f) else (np.nan, np.nan)
            sgn = np.where(f >= q67, 1.0, np.where(f <= q33, -1.0, 0.0))
            traded = sgn != 0
            net = float(np.mean(sgn[traded] * r[traded] * 1e4 - c[traded])) if traded.any() else float("nan")
            entry[str(h)] = {"ic": ic, "ci_low": lo, "ci_high": hi, "tercile_net_bps": net,
                             "n": int(len(f)), "n_trades": int(traded.sum()),
                             "horizon_pass": bool(np.isfinite(ic) and lo > 0 and np.isfinite(net) and net > 0)}
        adv = any(v.get("horizon_pass") for v in entry.values() if isinstance(v, dict))
        results["hypotheses"][hyp] = {"horizons": entry, "advance": bool(adv)}
    results["elapsed_s"] = round(time.time() - t0, 1)
    out = ROOT / "research/phase14/aggtrades_subtest_results.json"
    out.write_text(json.dumps(results, indent=1, default=str), encoding="utf-8")
    print(json.dumps(results, indent=1, default=str)[:3000])
    print(f"WROTE {out}")
    return results


if __name__ == "__main__":
    main()
