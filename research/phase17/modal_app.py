"""Phase 17 Modal CPU compute app: smoke, 2024 exam, 12-arm v3 walk-forward, and NautilusTrader 1.231.0.

App name: trade-phase17
Volume:   trade-phase17
CPU-only (NO GPU). Budget cap: 10 USD total.

Usage:
  modal run research/phase17/modal_app.py --stage smoke
  modal run research/phase17/modal_app.py --stage exam_2024
  modal run research/phase17/modal_app.py --stage walkforward
  modal run research/phase17/modal_app.py --stage nautilus --candidate k1_c3_house_static_2x
"""

from __future__ import annotations

import json
import resource
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import modal

app = modal.App("trade-phase17")
vol = modal.Volume.from_name("trade-phase17", create_if_missing=True)

try:
    _REPO_ROOT = Path(__file__).resolve().parents[2]
except IndexError:
    _REPO_ROOT = Path("/root/repo")

CPU_IMAGE = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.5.1", index_url="https://download.pytorch.org/whl/cpu")
    .pip_install(
        "numpy==2.1.3",
        "pandas==2.2.3",
        "pyarrow==18.1.0",
        "requests==2.32.3",
        "scipy==1.14.1",
        "pytest==8.3.4",
    )
    .add_local_dir(str(_REPO_ROOT / "src"), remote_path="/root/repo/src")
    .add_local_dir(
        str(_REPO_ROOT / "research" / "phase17"),
        remote_path="/root/repo/research/phase17",
        ignore=["*.parquet", "*.json", "modal_outputs*"],
    )
    .add_local_dir(str(_REPO_ROOT / "data" / "unsealed_panel"), remote_path="/root/repo/data/unsealed_panel")
)

NAUTILUS_IMAGE = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.5.1", index_url="https://download.pytorch.org/whl/cpu")
    .pip_install(
        "nautilus_trader==1.231.0",
        "requests==2.32.3",
        "pytest==8.3.4",
    )
    .add_local_dir(str(_REPO_ROOT / "src"), remote_path="/root/repo/src")
    .add_local_file(str(_REPO_ROOT / "tests" / "test_nautilus_bridge.py"), remote_path="/root/repo/tests/test_nautilus_bridge.py")
    .add_local_dir(
        str(_REPO_ROOT / "research" / "phase17"),
        remote_path="/root/repo/research/phase17",
        ignore=["*.parquet", "*.json", "modal_outputs*"],
    )
    .add_local_dir(str(_REPO_ROOT / "data" / "unsealed_panel"), remote_path="/root/repo/data/unsealed_panel")
)

V3_VOL_DIR = Path("/root/vol/panel_v3")


def _peak_rss_mb() -> float:
    return round(float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0, 2)


@app.function(
    image=CPU_IMAGE,
    cpu=2,
    memory=8192,
    timeout=1800,
    max_containers=20,
    retries=1,
    volumes={"/root/vol": vol},
)
def check_vision_access() -> dict[str, Any]:
    """Check whether data.binance.vision is accessible from Modal (single 2024-01 HEAD)."""
    import requests
    url = "https://data.binance.vision/data/futures/um/monthly/klines/BTCUSDT/1d/BTCUSDT-1d-2024-01.zip"
    try:
        r = requests.head(url, timeout=15)
        return {"url": url, "http_status": int(r.status_code), "accessible": r.status_code == 200}
    except Exception as exc:
        return {"url": url, "http_status": None, "accessible": False, "error": f"{type(exc).__name__}: {exc}"}


@app.function(
    image=CPU_IMAGE,
    cpu=2,
    memory=8192,
    timeout=1800,
    max_containers=20,
    retries=1,
    volumes={"/root/vol": vol},
)
def download_v3_symbol_batch(
    stream: str,
    jobs: list[tuple[str, str]],
) -> dict[str, int]:
    """Download a batch of (sym, ym) archives <= 2024-12 from data.binance.vision with .CHECKSUM directly to Modal volume."""
    import hashlib
    import sys
    import time
    import urllib.error
    import urllib.request
    import zipfile

    sys.path.insert(0, "/root/repo/src")
    from trade.data.splits import assert_unsealed, to_utc_ms

    URL_TEMPLATES = {
        "klines_1d": "https://data.binance.vision/data/futures/um/monthly/klines/{sym}/1d/{sym}-1d-{ym}.zip",
        "klines_1h": "https://data.binance.vision/data/futures/um/monthly/klines/{sym}/1h/{sym}-1h-{ym}.zip",
        "fundingRate": "https://data.binance.vision/data/futures/um/monthly/fundingRate/{sym}/{sym}-fundingRate-{ym}.zip",
        "markPriceKlines_1h": "https://data.binance.vision/data/futures/um/monthly/markPriceKlines/{sym}/1h/{sym}-1h-{ym}.zip",
        "premiumIndexKlines_1h": "https://data.binance.vision/data/futures/um/monthly/premiumIndexKlines/{sym}/1h/{sym}-1h-{ym}.zip",
        "klines_5m": "https://data.binance.vision/data/futures/um/monthly/klines/{sym}/5m/{sym}-5m-{ym}.zip",
    }
    root = Path("/root/vol/cache_v3")
    counts: dict[str, int] = {}

    def _get(url: str) -> tuple[bytes | None, int]:
        for att in range(3):
            req = urllib.request.Request(url, headers={"User-Agent": "trade-phase17-modal/1.0"})
            try:
                with urllib.request.urlopen(req, timeout=20) as resp:
                    return resp.read(), int(resp.status)
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    return None, 404
                if att == 2:
                    return None, int(e.code)
            except Exception:
                if att == 2:
                    return None, -1
            time.sleep(0.3 * (att + 1))
        return None, -1

    def _one(pair: tuple[str, str]) -> str:
        sym, ym = pair
        if ym > "2024-12":
            raise RuntimeError(f"V3 SEAL VIOLATION: {ym} > 2024-12")
        assert_unsealed(to_utc_ms(f"{ym}-01 00:00:00Z"), "modal.download_v3", split_version="v3")
        dest = root / stream / sym / f"{sym}-{stream}-{ym}.zip"
        miss = dest.with_suffix(".missing")
        if dest.exists() and dest.stat().st_size > 0 and zipfile.is_zipfile(dest):
            return "cached"
        if miss.exists():
            return "cached_404"
        url = URL_TEMPLATES[stream].format(sym=sym, ym=ym)
        data, code = _get(url)
        if data is None:
            dest.parent.mkdir(parents=True, exist_ok=True)
            if code == 404:
                miss.write_text(f"404 {url}\n", encoding="utf-8")
                return "http_404"
            return f"err_{code}"
        chk_data, _ = _get(url + ".CHECKSUM")
        if chk_data is not None:
            exp = chk_data.decode("utf-8", errors="ignore").strip().split()[0].lower()
            act = hashlib.sha256(data).hexdigest().lower()
            if len(exp) == 64 and act != exp:
                return "checksum_mismatch"
            chk_ok = "checksum_ok"
        else:
            chk_ok = "no_checksum"
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".zip.part")
        tmp.write_bytes(data)
        if not zipfile.is_zipfile(tmp):
            tmp.unlink(missing_ok=True)
            return "bad_zip"
        tmp.replace(dest)
        if chk_data is not None:
            dest.with_suffix(".zip.CHECKSUM").write_bytes(chk_data)
        return f"dl_{chk_ok}"

    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=16) as pool:
        for st in pool.map(_one, jobs):
            counts[st] = counts.get(st, 0) + 1
    vol.commit()
    return counts


@app.function(
    image=CPU_IMAGE,
    cpu=2,
    memory=8192,
    timeout=1800,
    max_containers=4,
    retries=1,
    volumes={"/root/vol": vol},
)
def discover_v3_symbols_modal() -> list[str]:
    """List pure-crypto USDT-M symbol names from data.binance.vision S3 prefix listing (names only)."""
    import urllib.parse
    import urllib.request
    import xml.etree.ElementTree as ET

    non_pure = {
        "DEFIUSDT", "BTCDOMUSDT", "BLUEBIRDUSDT", "FOOTBALLUSDT", "ALLUSDT",
        "PAXGUSDT", "XAUTUSDT", "USDCUSDT", "BUSDUSDT", "TUSDUSDT", "FDUSDUSDT",
        "USDPUSDT", "DAIUSDT", "EURUSDT", "GBPUSDT", "JPYUSDT", "PREDICTUSDT", "CTUSDT",
        "ALT_INDEXUSDT", "SHITUSDT", "DOMUSDT",
    }
    syms: set[str] = set()
    token = ""
    base = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision?list-type=2&prefix=data/futures/um/monthly/klines/&delimiter=/&max-keys=1000"
    for _ in range(10):
        url = base + (f"&continuation-token={urllib.parse.quote(token)}" if token else "")
        with urllib.request.urlopen(url, timeout=20) as resp:
            xml_bytes = resp.read()
        root = ET.fromstring(xml_bytes)
        ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
        for cp in root.findall("s3:CommonPrefixes/s3:Prefix", ns):
            sym = (cp.text or "").rstrip("/").split("/")[-1]
            if sym.endswith("USDT") and "%" not in sym and "_" not in sym and sym.isascii() and sym not in non_pure:
                syms.add(sym)
        trunc = root.find("s3:IsTruncated", ns)
        if trunc is not None and trunc.text == "true":
            nt = root.find("s3:NextContinuationToken", ns)
            token = nt.text if (nt is not None and nt.text) else ""
            if not token:
                break
        else:
            break
    return sorted(syms)


@app.function(
    image=CPU_IMAGE,
    cpu=2,
    memory=8192,
    timeout=1800,
    max_containers=20,
    retries=1,
    volumes={"/root/vol": vol},
)
def read_1d_batch_modal(syms: list[str]) -> list[dict[str, Any]]:
    """Read downloaded 1d zips for a batch of symbols in parallel across Modal containers."""
    import io
    import sys
    import zipfile
    import numpy as np
    import pandas as pd

    sys.path.insert(0, "/root/repo/src")
    from trade.data.splits import V3_SEALED_CUTOFF_MS, assert_unsealed

    root = Path("/root/vol/cache_v3/klines_1d")
    kline_cols = ["open_time", "open", "high", "low", "close", "volume", "close_time", "quote_volume", "count", "tbv", "tbqv", "ignore"]
    out: list[dict[str, Any]] = []
    for sym in syms:
        sym_dir = root / sym
        if not sym_dir.exists():
            continue
        frames = []
        for zp in sorted(sym_dir.glob(f"{sym}-klines_1d-*.zip")):
            ym = zp.stem.split("-klines_1d-")[-1]
            if ym > "2024-12":
                continue
            try:
                with zipfile.ZipFile(zp, "r") as zf:
                    raw = zf.read(zf.namelist()[0])
                first = raw.split(b"\n", 1)[0].decode("utf-8", errors="ignore")
                df = pd.read_csv(io.BytesIO(raw)) if "open_time" in first else pd.read_csv(io.BytesIO(raw), header=None, names=kline_cols)
                if df.empty:
                    continue
                ot = pd.to_numeric(df["open_time"], errors="coerce").to_numpy(dtype=np.int64)
                ot = np.where(ot >= 10**14, ot // 1000, ot)
                vol_a = pd.to_numeric(df["volume"], errors="coerce").to_numpy(dtype=np.float64)
                qv_a = pd.to_numeric(df["quote_volume"], errors="coerce").to_numpy(dtype=np.float64)
                keep = ot < V3_SEALED_CUTOFF_MS
                if np.any(keep):
                    frames.append(pd.DataFrame({"open_time": ot[keep], "volume": vol_a[keep], "quote_volume": qv_a[keep]}))
            except Exception:
                continue
        if not frames:
            continue
        sdf = pd.concat(frames, ignore_index=True).sort_values(["open_time", "volume"], ascending=[True, False]).drop_duplicates("open_time", keep="first")
        assert_unsealed(sdf["open_time"], f"modal_1d:{sym}", split_version="v3")
        out.append({
            "sym": sym,
            "ot": sdf["open_time"].to_numpy(dtype=np.int64).tolist(),
            "vol": sdf["volume"].to_numpy(dtype=np.float64).tolist(),
            "qv": sdf["quote_volume"].to_numpy(dtype=np.float64).tolist(),
        })
    return out


@app.function(
    image=CPU_IMAGE,
    cpu=4,
    memory=16384,
    timeout=1800,
    max_containers=2,
    retries=1,
    volumes={"/root/vol": vol},
)
def build_universe_from_records_modal(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Build causal monthly_universe.parquet (2020-07..2024-12) from parallel-read 1d records."""
    import sys
    import numpy as np
    import pandas as pd

    sys.path.insert(0, "/root/repo/src")
    from trade.data.splits import DAY_MS, HOUR_MS, to_utc_ms, verify_phase17_prereg_lock

    verify_phase17_prereg_lock()
    dev_months = [f"2020-{m:02d}" for m in range(7, 13)] + [f"{y}-{m:02d}" for y in (2021, 2022, 2023, 2024) for m in range(1, 13)]

    sym_ot: dict[str, np.ndarray] = {}
    sym_qv: dict[str, np.ndarray] = {}
    sym_act: dict[str, np.ndarray] = {}
    for rec in records:
        sym = rec["sym"]
        ot_s = np.asarray(rec["ot"], dtype=np.int64)
        v_s = np.asarray(rec["vol"], dtype=np.float64)
        q_s = np.asarray(rec["qv"], dtype=np.float64)
        sym_ot[sym] = ot_s
        sym_qv[sym] = q_s
        sym_act[sym] = ot_s[v_s > 0.0]

    uni_rows = []
    short_months = {}
    for ym in dev_months:
        ms = to_utc_ms(f"{ym}-01 00:00:00Z")
        w30 = ms - 30 * DAY_MS
        h60 = ms - 60 * DAY_MS
        rec_cut = ms - 72 * HOUR_MS
        elig = []
        for sym, act in sym_act.items():
            prior = act[act < ms]
            if len(prior) == 0:
                continue
            first_a, last_a = int(prior[0]), int(prior[-1])
            if not (first_a <= h60 and last_a >= rec_cut):
                continue
            ot_s, q_s = sym_ot[sym], sym_qv[sym]
            m30 = (ot_s >= w30) & (ot_s < ms)
            qv30 = float(np.nansum(q_s[m30])) if np.any(m30) else 0.0
            if qv30 <= 0.0:
                continue
            elig.append({"month": ym, "month_start_ms": ms, "symbol": sym, "quote_volume_30d": qv30, "first_active_ms": first_a, "last_active_ms": last_a, "age_days": (ms - first_a) / float(DAY_MS)})
        elig.sort(key=lambda r: (-r["quote_volume_30d"], r["symbol"]))
        if len(elig) < 30:
            short_months[ym] = len(elig)
        non_maj_cnt = 0
        for rk, r in enumerate(elig, 1):
            r["rank_top30"] = int(rk)
            r["in_top30_pit"] = bool(rk <= 30)
            if r["symbol"] not in ("BTCUSDT", "ETHUSDT"):
                non_maj_cnt += 1
                r["in_alt5_pit_nosurv"] = bool(non_maj_cnt <= 5)
            else:
                r["in_alt5_pit_nosurv"] = False
            uni_rows.append(r)

    uni_df = pd.DataFrame(uni_rows)
    out_dir = Path("/root/vol/panel_v3")
    out_dir.mkdir(parents=True, exist_ok=True)
    uni_df.to_parquet(out_dir / "monthly_universe.parquet", index=False)
    mem = uni_df.loc[uni_df["in_top30_pit"] | uni_df["in_alt5_pit_nosurv"]]
    member_pairs = sorted(set(zip(mem["symbol"].tolist(), mem["month"].tolist())))
    warmup_pairs = set(member_pairs)
    for sym, ym in member_pairs:
        y, m = int(ym[:4]), int(ym[5:7])
        pym = f"{y-1:04d}-12" if m == 1 else f"{y:04d}-{m-1:02d}"
        if pym >= "2020-01":
            warmup_pairs.add((sym, pym))
    all_m = [f"2020-{m:02d}" for m in range(1, 7)] + dev_months
    for ym in all_m:
        warmup_pairs.add(("BTCUSDT", ym))
    for sym in set(mem.loc[mem["month"] == "2020-07", "symbol"].tolist()):
        for m in range(1, 7):
            warmup_pairs.add((sym, f"2020-{m:02d}"))

    m5_pairs = set(member_pairs)
    for sym, ym in member_pairs:
        y, m = int(ym[:4]), int(ym[5:7])
        nym = f"{y+1:04d}-01" if m == 12 else f"{y:04d}-{m+1:02d}"
        if nym <= "2024-12":
            m5_pairs.add((sym, nym))

    meta = {
        "n_loaded_1d_symbols": len(sym_ot),
        "months_under_30_coins": short_months,
        "member_pairs": [[s, ym] for s, ym in sorted(member_pairs)],
        "warmup_pairs": [[s, ym] for s, ym in sorted(warmup_pairs)],
        "m5_pairs": [[s, ym] for s, ym in sorted(m5_pairs)],
    }
    (out_dir / "universe_build_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    vol.commit()
    return {
        "n_loaded_1d_symbols": len(sym_ot),
        "n_dev_months": len(dev_months),
        "months_under_30_coins": short_months,
        "n_member_pairs": len(member_pairs),
        "n_warmup_pairs": len(warmup_pairs),
        "n_m5_pairs": len(m5_pairs),
    }


@app.function(
    image=CPU_IMAGE,
    cpu=2,
    memory=8192,
    timeout=1800,
    max_containers=20,
    retries=1,
    volumes={"/root/vol": vol},
)
def assemble_sym_batch_modal(
    syms: list[str],
    months_by_sym: dict[str, list[str]],
    mem_by_sym: dict[str, list[str]],
    m5_by_sym: dict[str, list[str]],
    top30_list: list[list[str]],
    alt5_list: list[list[str]],
) -> dict[str, Any]:
    """Assemble cleaned hourly parquet chunk for a batch of symbols in parallel on Modal."""
    import io
    import sys
    import zipfile
    import numpy as np
    import pandas as pd

    sys.path.insert(0, "/root/repo/src")
    from trade.data.splits import HOUR_MS, V3_SEALED_CUTOFF_MS

    root = Path("/root/vol/cache_v3")
    tmp_dir = Path("/root/vol/panel_v3/sym_chunks")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    top30_set = {(s, ym) for s, ym in top30_list}
    alt5_ns_set = {(s, ym) for s, ym in alt5_list}
    kline_cols = ["open_time", "open", "high", "low", "close", "volume", "close_time", "quote_volume", "count", "taker_buy_volume", "taker_buy_quote_volume", "ignore"]
    fund_cols = ["calc_time", "funding_interval_hours", "last_funding_rate"]

    def _norm_ms(s: pd.Series) -> np.ndarray:
        a = pd.to_numeric(s, errors="coerce").to_numpy(dtype=np.int64)
        return np.where(a >= 10**14, a // 1000, a)

    def _read_k(zp: Path) -> pd.DataFrame:
        if not zp.exists() or not zipfile.is_zipfile(zp):
            return pd.DataFrame()
        with zipfile.ZipFile(zp, "r") as zf:
            raw = zf.read(zf.namelist()[0])
        first = raw.split(b"\n", 1)[0].decode("utf-8", errors="ignore")
        df = pd.read_csv(io.BytesIO(raw)) if "open_time" in first else pd.read_csv(io.BytesIO(raw), header=None, names=kline_cols)
        if df.empty:
            return pd.DataFrame()
        df["open_time"] = _norm_ms(df["open_time"])
        df = df.loc[df["open_time"] < V3_SEALED_CUTOFF_MS].copy()
        if df.empty:
            return pd.DataFrame()
        for c in ("open", "high", "low", "close", "volume", "quote_volume", "taker_buy_volume", "taker_buy_quote_volume"):
            df[c] = pd.to_numeric(df[c], errors="coerce").astype("float64")
        df["count"] = pd.to_numeric(df["count"], errors="coerce").fillna(0).astype("int64")
        return df

    def _read_f(zp: Path) -> pd.DataFrame:
        if not zp.exists() or not zipfile.is_zipfile(zp):
            return pd.DataFrame()
        with zipfile.ZipFile(zp, "r") as zf:
            raw = zf.read(zf.namelist()[0])
        first = raw.split(b"\n", 1)[0].decode("utf-8", errors="ignore")
        df = pd.read_csv(io.BytesIO(raw)) if "calc_time" in first else pd.read_csv(io.BytesIO(raw), header=None, names=fund_cols)
        if df.empty:
            return pd.DataFrame()
        df["calc_time"] = _norm_ms(df["calc_time"])
        df = df.loc[df["calc_time"] < V3_SEALED_CUTOFF_MS].copy()
        if df.empty:
            return pd.DataFrame()
        df["last_funding_rate"] = pd.to_numeric(df["last_funding_rate"], errors="coerce").astype("float64")
        return df

    missing_pairs: dict[str, list[str]] = {"klines_1h": [], "fundingRate": [], "markPriceKlines_1h": [], "premiumIndexKlines_1h": [], "klines_5m": []}
    total_q = total_fb = total_anom = 0
    written: list[str] = []

    for sym in syms:
        months = sorted(months_by_sym.get(sym, []))
        f1h = [d for ym in months if not (d := _read_k(root / "klines_1h" / sym / f"{sym}-klines_1h-{ym}.zip")).empty]
        if not f1h:
            for ym in months:
                missing_pairs["klines_1h"].append(f"{sym}:{ym}")
            continue
        df1h = pd.concat(f1h, ignore_index=True).sort_values(["open_time", "volume"], ascending=[True, False]).drop_duplicates("open_time", keep="first").reset_index(drop=True)
        present_yms = set(pd.to_datetime(df1h["open_time"], unit="ms", utc=True).dt.strftime("%Y-%m").tolist())
        for ym in months:
            if ym not in present_yms:
                missing_pairs["klines_1h"].append(f"{sym}:{ym}")

        def _aux(stream: str, pfx: str) -> tuple[pd.DataFrame, dict[str, bool]]:
            fr, av = [], {}
            for ym in months:
                d = _read_k(root / stream / sym / f"{sym}-{stream}-{ym}.zip")
                av[ym] = not d.empty
                if not d.empty:
                    fr.append(d[["open_time", "close"]].rename(columns={"close": f"{pfx}_close"}))
                else:
                    missing_pairs[stream].append(f"{sym}:{ym}")
            if not fr:
                return pd.DataFrame(columns=["open_time", f"{pfx}_close"]), av
            return pd.concat(fr, ignore_index=True).sort_values("open_time").drop_duplicates("open_time", keep="first"), av

        df_m, av_m = _aux("markPriceKlines_1h", "mark")
        df_p, av_p = _aux("premiumIndexKlines_1h", "premium")

        ffr, av_f = [], {}
        for ym in months:
            d = _read_f(root / "fundingRate" / sym / f"{sym}-fundingRate-{ym}.zip")
            av_f[ym] = not d.empty
            if not d.empty:
                ffr.append(d)
            else:
                missing_pairs["fundingRate"].append(f"{sym}:{ym}")

        base = df1h[["open_time", "open", "high", "low", "close", "volume", "quote_volume", "count", "taker_buy_volume", "taker_buy_quote_volume"]].rename(columns={"count": "trades"})
        base["symbol"] = sym
        base = base.merge(df_m, on="open_time", how="left") if not df_m.empty else base.assign(mark_close=np.nan)
        base = base.merge(df_p, on="open_time", how="left") if not df_p.empty else base.assign(premium_close=np.nan)

        if ffr:
            fraw = pd.concat(ffr, ignore_index=True).sort_values("calc_time").drop_duplicates("calc_time", keep="first").reset_index(drop=True)
            ct = fraw["calc_time"].to_numpy(dtype=np.int64)
            snapped = ((ct + 500) // HOUR_MS) * HOUR_MS
            ok_j = np.abs(ct - snapped) <= 1000
            total_q += int((~ok_j).sum())
            f_ts = snapped[ok_j]
            f_rt = fraw["last_funding_rate"].to_numpy(dtype=np.float64)[ok_j]
            _, ui = np.unique(f_ts, return_index=True)
            f_ts, f_rt = f_ts[ui], f_rt[ui]
            if len(f_ts) >= 2:
                diffs_h = np.diff(f_ts) / float(HOUR_MS)
                diffs_h = np.where(diffs_h > 0, np.round(diffs_h), 8.0)
                f_iv = np.concatenate([[8.0], np.clip(diffs_h, 1.0, 24.0)])
            else:
                f_iv = np.full(len(f_ts), 8.0)
            f_hr = f_rt / np.maximum(f_iv, 1.0)
            close_ts = base["open_time"].to_numpy(dtype=np.int64) + HOUR_MS
            idx = np.searchsorted(f_ts, close_ts, side="right") - 1
            hp = idx >= 0
            si = np.where(hp, idx, 0)
            lr, li, lh, lt = np.where(hp, f_rt[si], np.nan), np.where(hp, f_iv[si], np.nan), np.where(hp, f_hr[si], np.nan), np.where(hp, f_ts[si], -1)
            settles = hp & (close_ts == lt)
            el = np.where(hp, (close_ts - lt) / float(HOUR_MS), np.nan)
            stale = np.isfinite(el) & np.isfinite(li) & (el > li * 1.5)
            base["funding_per_h"] = np.where(stale, np.nan, lh).astype("float64")
            base["funding_event_rate"] = np.where(settles, lr, 0.0).astype("float64")
            base["funding_interval_h"] = li.astype("float64")
            base["funding_settles_at_close"] = settles.astype(bool)
            base["time_to_next_funding"] = np.where(stale, np.nan, li - (el % np.maximum(li, 1.0))).astype("float64")
        else:
            base["funding_per_h"] = np.nan
            base["funding_event_rate"] = np.nan
            base["funding_interval_h"] = np.nan
            base["funding_settles_at_close"] = False
            base["time_to_next_funding"] = np.nan

        ot_a = base["open_time"].to_numpy(dtype=np.int64)
        op_a = base["open"].to_numpy(dtype=np.float64)
        hi_a = base["high"].to_numpy(dtype=np.float64)
        lo_a = base["low"].to_numpy(dtype=np.float64)
        open_next = np.full(len(base), np.nan, dtype=np.float64)
        hi_next = np.full(len(base), np.nan, dtype=np.float64)
        lo_next = np.full(len(base), np.nan, dtype=np.float64)
        if len(base) >= 2:
            adj = (ot_a[1:] - ot_a[:-1]) == HOUR_MS
            open_next[:-1] = np.where(adj, op_a[1:], np.nan)
            hi_next[:-1] = np.where(adj, hi_a[1:], np.nan)
            lo_next[:-1] = np.where(adj, lo_a[1:], np.nan)
        base["open_next_1h"] = open_next

        f5 = []
        for ym in sorted(m5_by_sym.get(sym, [])):
            d5 = _read_k(root / "klines_5m" / sym / f"{sym}-klines_5m-{ym}.zip")
            if not d5.empty:
                d5h = d5.loc[d5["open_time"] % HOUR_MS == 0]
                if not d5h.empty:
                    f5.append(d5h)
            elif ym in mem_by_sym.get(sym, []):
                missing_pairs["klines_5m"].append(f"{sym}:{ym}")
        if f5:
            a5 = pd.concat(f5, ignore_index=True).sort_values(["open_time", "volume"], ascending=[True, False]).drop_duplicates("open_time", keep="first")
            v5 = a5["volume"].to_numpy(dtype=np.float64)
            qv5 = a5["quote_volume"].to_numpy(dtype=np.float64)
            o4 = (a5["open"] + a5["high"] + a5["low"] + a5["close"]).to_numpy(dtype=np.float64) / 4.0
            fb = ~(np.isfinite(v5) & (v5 > 0.0) & np.isfinite(qv5))
            with np.errstate(divide="ignore", invalid="ignore"):
                pb = np.where(~fb, qv5 / v5, o4)
            df5 = pd.DataFrame({"open_time": a5["open_time"].to_numpy(dtype=np.int64) - HOUR_MS, "p_bar_5m": pb, "pbar_fallback": fb})
            df5 = df5.loc[(df5["open_time"] + HOUR_MS) < V3_SEALED_CUTOFF_MS]
            base = base.merge(df5, on="open_time", how="left")
            base["pbar_fallback"] = base["pbar_fallback"].fillna(False).astype(bool)
            pb_a = base["p_bar_5m"].to_numpy(dtype=np.float64).copy()
            anom = np.isfinite(pb_a) & np.isfinite(lo_next) & np.isfinite(hi_next) & (lo_next > 0) & (hi_next > 0) & ((pb_a < lo_next * 0.999) | (pb_a > hi_next * 1.001))
            if np.any(anom):
                total_anom += int(anom.sum())
                repl = np.where(np.isfinite(open_next) & (open_next > 0), open_next, 0.25 * (base["open"] + base["high"] + base["low"] + base["close"]))
                base["p_bar_5m"] = np.where(anom, repl, pb_a)
            total_fb += int(base["pbar_fallback"].sum())
        else:
            base["p_bar_5m"] = np.nan
            base["pbar_fallback"] = False

        base["open_time_ms"] = base["open_time"].to_numpy(dtype=np.int64)
        base["month"] = pd.to_datetime(base["open_time_ms"], unit="ms", utc=True).dt.strftime("%Y-%m")
        gaps = np.diff(base["open_time_ms"].to_numpy(dtype=np.int64), prepend=base["open_time_ms"].iloc[0] - HOUR_MS)
        base["contract_epoch"] = np.cumsum(gaps >= 24 * HOUR_MS).astype(np.int32)
        base["is_frozen"] = ~(np.isfinite(base["volume"].to_numpy(dtype=np.float64)) & (base["volume"].to_numpy(dtype=np.float64) > 0.0))
        base["in_top30_pit"] = [((sym, m) in top30_set) for m in base["month"]]
        base["in_alt5_pit_nosurv"] = [((sym, m) in alt5_ns_set) for m in base["month"]]
        st_ok = base["month"].map(lambda m: bool(av_f.get(m, False) and av_m.get(m, False) and av_p.get(m, False)))
        base["tradable"] = st_ok & (~base["is_frozen"]) & (base["in_top30_pit"] | base["in_alt5_pit_nosurv"])
        for ym in months:
            mm = base["month"] == ym
            if not av_f.get(ym, False):
                base.loc[mm, ["funding_per_h", "funding_event_rate", "funding_interval_h", "time_to_next_funding"]] = np.nan
                base.loc[mm, "funding_settles_at_close"] = False
            if not av_m.get(ym, False):
                base.loc[mm, "mark_close"] = np.nan
            if not av_p.get(ym, False):
                base.loc[mm, "premium_close"] = np.nan

        keep_cols = [
            "open_time_ms", "symbol", "open", "high", "low", "close", "volume", "quote_volume",
            "trades", "taker_buy_volume", "taker_buy_quote_volume",
            "mark_close", "premium_close", "open_next_1h", "p_bar_5m", "pbar_fallback",
            "funding_per_h", "funding_event_rate", "funding_interval_h",
            "funding_settles_at_close", "time_to_next_funding",
            "month", "contract_epoch", "is_frozen", "in_top30_pit", "in_alt5_pit_nosurv", "tradable",
        ]
        cp = tmp_dir / f"{sym}.parquet"
        base[keep_cols].to_parquet(cp, index=False)
        written.append(str(cp))

    vol.commit()
    return {"written": written, "missing_pairs": missing_pairs, "total_q": total_q, "total_fb": total_fb, "total_anom": total_anom}


@app.function(
    image=CPU_IMAGE,
    cpu=4,
    memory=16384,
    timeout=1800,
    max_containers=2,
    retries=1,
    volumes={"/root/vol": vol},
)
def merge_v3_chunks_modal(chunk_paths: list[str], agg_meta: dict[str, Any]) -> dict[str, Any]:
    """Concatenate per-symbol parquet chunks into final data/panel_v3 parquets on Modal volume."""
    import sys
    import numpy as np
    import pandas as pd

    sys.path.insert(0, "/root/repo/src")
    from trade.data.splits import V3_DEV_START_MS, V3_SEALED_CUTOFF_MS, assert_unsealed, verify_phase17_prereg_lock

    t0 = time.time()
    prereg_sha = verify_phase17_prereg_lock()
    out_dir = Path("/root/vol/panel_v3")
    frames = [pd.read_parquet(p) for p in chunk_paths]
    full = pd.concat(frames, ignore_index=True).sort_values(["open_time_ms", "symbol"]).reset_index(drop=True)
    # Re-attach authoritative in_top30_pit / in_alt5_pit_nosurv flags from monthly_universe.parquet
    uni_df = pd.read_parquet(out_dir / "monthly_universe.parquet")
    uni_flags = uni_df[["month", "symbol", "in_top30_pit", "in_alt5_pit_nosurv"]]
    full = full.drop(columns=["in_top30_pit", "in_alt5_pit_nosurv"]).merge(uni_flags, on=["month", "symbol"], how="left")
    full["in_top30_pit"] = full["in_top30_pit"].fillna(False).astype(bool)
    full["in_alt5_pit_nosurv"] = full["in_alt5_pit_nosurv"].fillna(False).astype(bool)
    assert_unsealed(full["open_time_ms"], "modal_merge_v3", split_version="v3")
    warmup_df = full.loc[full["open_time_ms"] < V3_DEV_START_MS].copy().reset_index(drop=True)
    panel_df = full.loc[full["open_time_ms"] >= V3_DEV_START_MS].copy().reset_index(drop=True)
    last_m = panel_df["open_time_ms"] == int(panel_df["open_time_ms"].max())
    panel_df.loc[last_m, ["p_bar_5m", "open_next_1h"]] = np.nan

    keep_cols = list(panel_df.columns)
    panel_df.to_parquet(out_dir / "hourly_panel.parquet", index=False)
    warmup_df[[c for c in keep_cols if c != "in_alt5_pit_nosurv"]].to_parquet(out_dir / "warmup_2020_h1.parquet", index=False)

    manifest = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": round(time.time() - t0, 2),
        "split_version": "v3",
        "prereg_sha256": prereg_sha,
        "sealed_cutoff_ms": V3_SEALED_CUTOFF_MS,
        "sealed_cutoff_utc": "2025-01-01T00:00:00+00:00",
        "n_dev_months": 54,
        "months_under_30_coins": agg_meta.get("months_under_30_coins", {}),
        "n_member_pairs": agg_meta.get("n_member_pairs", 0),
        "n_warmup_pairs": agg_meta.get("n_warmup_pairs", 0),
        "n_panel_rows": int(len(panel_df)),
        "n_warmup_rows": int(len(warmup_df)),
        "n_unique_symbols_panel": int(panel_df["symbol"].nunique()),
        "min_open_time_ms": int(panel_df["open_time_ms"].min()),
        "max_open_time_ms": int(panel_df["open_time_ms"].max()),
        "min_open_time_utc": datetime.fromtimestamp(int(panel_df["open_time_ms"].min()) / 1000.0, tz=timezone.utc).isoformat(),
        "max_open_time_utc": datetime.fromtimestamp(int(panel_df["open_time_ms"].max()) / 1000.0, tz=timezone.utc).isoformat(),
        "total_quarantined_funding_rows": agg_meta.get("total_q", 0),
        "total_pbar_fallback_bars": agg_meta.get("total_fb", 0),
        "total_pbar_anomaly_patched": agg_meta.get("total_anom", 0),
        "missing_stream_counts": {k: len(v) for k, v in agg_meta.get("missing_pairs", {}).items()},
        "missing_stream_pairs": agg_meta.get("missing_pairs", {}),
        "peak_rss_mb": _peak_rss_mb(),
    }
    (out_dir / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    vol.commit()
    return {k: v for k, v in manifest.items() if k != "missing_stream_pairs"}


@app.function(
    image=CPU_IMAGE,
    cpu=4,
    memory=16384,
    timeout=1800,
    max_containers=2,
    retries=1,
    volumes={"/root/vol": vol},
)
def assemble_v3_panel_modal(sym_list: list[str] | None = None) -> dict[str, Any]:
    """Assemble data/panel_v3 parquet files strictly on Modal volume (zero local heavy work)."""
    import io
    import sys
    import zipfile
    import numpy as np
    import pandas as pd

    sys.path.insert(0, "/root/repo/src")
    from trade.data.splits import DAY_MS, HOUR_MS, V3_DEV_START_MS, V3_SEALED_CUTOFF_MS, assert_unsealed, verify_phase17_prereg_lock

    t0 = time.time()
    prereg_sha = verify_phase17_prereg_lock()
    root = Path("/root/vol/cache_v3")
    out_dir = Path("/root/vol/panel_v3")
    uni_df = pd.read_parquet(out_dir / "monthly_universe.parquet")
    meta = json.loads((out_dir / "universe_build_meta.json").read_text(encoding="utf-8"))
    member_pairs = {(s, ym) for s, ym in meta["member_pairs"]}
    warmup_pairs = {(s, ym) for s, ym in meta["warmup_pairs"]}
    m5_pairs = {(s, ym) for s, ym in meta["m5_pairs"]}
    top30_set = set(zip(uni_df.loc[uni_df["in_top30_pit"], "symbol"], uni_df.loc[uni_df["in_top30_pit"], "month"]))
    alt5_ns_set = set(zip(uni_df.loc[uni_df["in_alt5_pit_nosurv"], "symbol"], uni_df.loc[uni_df["in_alt5_pit_nosurv"], "month"]))

    kline_cols = ["open_time", "open", "high", "low", "close", "volume", "close_time", "quote_volume", "count", "taker_buy_volume", "taker_buy_quote_volume", "ignore"]
    fund_cols = ["calc_time", "funding_interval_hours", "last_funding_rate"]

    def _norm_ms(s: pd.Series) -> np.ndarray:
        a = pd.to_numeric(s, errors="coerce").to_numpy(dtype=np.int64)
        return np.where(a >= 10**14, a // 1000, a)

    def _read_k(zp: Path) -> pd.DataFrame:
        if not zp.exists() or not zipfile.is_zipfile(zp):
            return pd.DataFrame()
        with zipfile.ZipFile(zp, "r") as zf:
            raw = zf.read(zf.namelist()[0])
        first = raw.split(b"\n", 1)[0].decode("utf-8", errors="ignore")
        df = pd.read_csv(io.BytesIO(raw)) if "open_time" in first else pd.read_csv(io.BytesIO(raw), header=None, names=kline_cols)
        if df.empty:
            return pd.DataFrame()
        df["open_time"] = _norm_ms(df["open_time"])
        df = df.loc[df["open_time"] < V3_SEALED_CUTOFF_MS].copy()
        if df.empty:
            return pd.DataFrame()
        for c in ("open", "high", "low", "close", "volume", "quote_volume", "taker_buy_volume", "taker_buy_quote_volume"):
            df[c] = pd.to_numeric(df[c], errors="coerce").astype("float64")
        df["count"] = pd.to_numeric(df["count"], errors="coerce").fillna(0).astype("int64")
        return df

    def _read_f(zp: Path) -> pd.DataFrame:
        if not zp.exists() or not zipfile.is_zipfile(zp):
            return pd.DataFrame()
        with zipfile.ZipFile(zp, "r") as zf:
            raw = zf.read(zf.namelist()[0])
        first = raw.split(b"\n", 1)[0].decode("utf-8", errors="ignore")
        df = pd.read_csv(io.BytesIO(raw)) if "calc_time" in first else pd.read_csv(io.BytesIO(raw), header=None, names=fund_cols)
        if df.empty:
            return pd.DataFrame()
        df["calc_time"] = _norm_ms(df["calc_time"])
        df = df.loc[df["calc_time"] < V3_SEALED_CUTOFF_MS].copy()
        if df.empty:
            return pd.DataFrame()
        df["last_funding_rate"] = pd.to_numeric(df["last_funding_rate"], errors="coerce").astype("float64")
        return df

    months_by_sym: dict[str, list[str]] = {}
    mem_by_sym: dict[str, list[str]] = {}
    m5_by_sym: dict[str, list[str]] = {}
    for s, ym in sorted(warmup_pairs):
        months_by_sym.setdefault(s, []).append(ym)
    for s, ym in sorted(member_pairs):
        mem_by_sym.setdefault(s, []).append(ym)
    for s, ym in sorted(m5_pairs):
        m5_by_sym.setdefault(s, []).append(ym)

    missing_pairs: dict[str, list[str]] = {"klines_1h": [], "fundingRate": [], "markPriceKlines_1h": [], "premiumIndexKlines_1h": [], "klines_5m": []}
    sym_frames = []
    total_q = 0
    total_fb = 0
    total_anom = 0

    for sym in sorted(months_by_sym.keys()):
        months = sorted(months_by_sym[sym])
        f1h = []
        for ym in months:
            d = _read_k(root / "klines_1h" / sym / f"{sym}-klines_1h-{ym}.zip")
            if not d.empty:
                f1h.append(d)
        if not f1h:
            for ym in months:
                missing_pairs["klines_1h"].append(f"{sym}:{ym}")
            continue
        df1h = pd.concat(f1h, ignore_index=True).sort_values(["open_time", "volume"], ascending=[True, False]).drop_duplicates("open_time", keep="first").reset_index(drop=True)
        present_yms = set(pd.to_datetime(df1h["open_time"], unit="ms", utc=True).dt.strftime("%Y-%m").tolist())
        for ym in months:
            if ym not in present_yms:
                missing_pairs["klines_1h"].append(f"{sym}:{ym}")

        def _aux(stream: str, pfx: str) -> tuple[pd.DataFrame, dict[str, bool]]:
            fr, av = [], {}
            for ym in months:
                d = _read_k(root / stream / sym / f"{sym}-{stream}-{ym}.zip")
                av[ym] = not d.empty
                if not d.empty:
                    fr.append(d[["open_time", "close"]].rename(columns={"close": f"{pfx}_close"}))
                else:
                    missing_pairs[stream].append(f"{sym}:{ym}")
            if not fr:
                return pd.DataFrame(columns=["open_time", f"{pfx}_close"]), av
            return pd.concat(fr, ignore_index=True).sort_values("open_time").drop_duplicates("open_time", keep="first"), av

        df_m, av_m = _aux("markPriceKlines_1h", "mark")
        df_p, av_p = _aux("premiumIndexKlines_1h", "premium")

        ffr, av_f = [], {}
        for ym in months:
            d = _read_f(root / "fundingRate" / sym / f"{sym}-fundingRate-{ym}.zip")
            av_f[ym] = not d.empty
            if not d.empty:
                ffr.append(d)
            else:
                missing_pairs["fundingRate"].append(f"{sym}:{ym}")

        base = df1h[["open_time", "open", "high", "low", "close", "volume", "quote_volume", "count", "taker_buy_volume", "taker_buy_quote_volume"]].rename(columns={"count": "trades"})
        base["symbol"] = sym
        base = base.merge(df_m, on="open_time", how="left") if not df_m.empty else base.assign(mark_close=np.nan)
        base = base.merge(df_p, on="open_time", how="left") if not df_p.empty else base.assign(premium_close=np.nan)

        # Causal snapped funding
        if ffr:
            fraw = pd.concat(ffr, ignore_index=True).sort_values("calc_time").drop_duplicates("calc_time", keep="first").reset_index(drop=True)
            ct = fraw["calc_time"].to_numpy(dtype=np.int64)
            snapped = ((ct + 500) // HOUR_MS) * HOUR_MS
            jitter = np.abs(ct - snapped)
            ok_j = jitter <= 1000
            total_q += int((~ok_j).sum())
            f_ts = snapped[ok_j]
            f_rt = fraw["last_funding_rate"].to_numpy(dtype=np.float64)[ok_j]
            # Deduplicate snapped timestamps
            _, ui = np.unique(f_ts, return_index=True)
            f_ts, f_rt = f_ts[ui], f_rt[ui]
            if len(f_ts) >= 2:
                diffs_h = np.diff(f_ts) / float(HOUR_MS)
                diffs_h = np.where(diffs_h > 0, np.round(diffs_h), 8.0)
                f_iv = np.concatenate([[8.0], np.clip(diffs_h, 1.0, 24.0)])
            else:
                f_iv = np.full(len(f_ts), 8.0)
            f_hr = f_rt / np.maximum(f_iv, 1.0)

            close_ts = base["open_time"].to_numpy(dtype=np.int64) + HOUR_MS
            idx = np.searchsorted(f_ts, close_ts, side="right") - 1
            hp = idx >= 0
            si = np.where(hp, idx, 0)
            lr = np.where(hp, f_rt[si], np.nan)
            li = np.where(hp, f_iv[si], np.nan)
            lh = np.where(hp, f_hr[si], np.nan)
            lt = np.where(hp, f_ts[si], -1)
            settles = hp & (close_ts == lt)
            el = np.where(hp, (close_ts - lt) / float(HOUR_MS), np.nan)
            stale = np.isfinite(el) & np.isfinite(li) & (el > li * 1.5)
            base["funding_per_h"] = np.where(stale, np.nan, lh).astype("float64")
            base["funding_event_rate"] = np.where(settles, lr, 0.0).astype("float64")
            base["funding_interval_h"] = li.astype("float64")
            base["funding_settles_at_close"] = settles.astype(bool)
            base["time_to_next_funding"] = np.where(stale, np.nan, li - (el % np.maximum(li, 1.0))).astype("float64")
        else:
            base["funding_per_h"] = np.nan
            base["funding_event_rate"] = np.nan
            base["funding_interval_h"] = np.nan
            base["funding_settles_at_close"] = False
            base["time_to_next_funding"] = np.nan

        ot_a = base["open_time"].to_numpy(dtype=np.int64)
        op_a = base["open"].to_numpy(dtype=np.float64)
        hi_a = base["high"].to_numpy(dtype=np.float64)
        lo_a = base["low"].to_numpy(dtype=np.float64)
        open_next = np.full(len(base), np.nan, dtype=np.float64)
        hi_next = np.full(len(base), np.nan, dtype=np.float64)
        lo_next = np.full(len(base), np.nan, dtype=np.float64)
        if len(base) >= 2:
            adj = (ot_a[1:] - ot_a[:-1]) == HOUR_MS
            open_next[:-1] = np.where(adj, op_a[1:], np.nan)
            hi_next[:-1] = np.where(adj, hi_a[1:], np.nan)
            lo_next[:-1] = np.where(adj, lo_a[1:], np.nan)
        base["open_next_1h"] = open_next

        # 5m P_bar
        f5 = []
        for ym in sorted(m5_by_sym.get(sym, [])):
            d5 = _read_k(root / "klines_5m" / sym / f"{sym}-klines_5m-{ym}.zip")
            if not d5.empty:
                d5h = d5.loc[d5["open_time"] % HOUR_MS == 0]
                if not d5h.empty:
                    f5.append(d5h)
            elif ym in mem_by_sym.get(sym, []):
                missing_pairs["klines_5m"].append(f"{sym}:{ym}")
        if f5:
            a5 = pd.concat(f5, ignore_index=True).sort_values(["open_time", "volume"], ascending=[True, False]).drop_duplicates("open_time", keep="first")
            v5 = a5["volume"].to_numpy(dtype=np.float64)
            qv5 = a5["quote_volume"].to_numpy(dtype=np.float64)
            o4 = (a5["open"] + a5["high"] + a5["low"] + a5["close"]).to_numpy(dtype=np.float64) / 4.0
            fb = ~(np.isfinite(v5) & (v5 > 0.0) & np.isfinite(qv5))
            with np.errstate(divide="ignore", invalid="ignore"):
                pb = np.where(~fb, qv5 / v5, o4)
            df5 = pd.DataFrame({"open_time": a5["open_time"].to_numpy(dtype=np.int64) - HOUR_MS, "p_bar_5m": pb, "pbar_fallback": fb})
            df5 = df5.loc[(df5["open_time"] + HOUR_MS) < V3_SEALED_CUTOFF_MS]
            base = base.merge(df5, on="open_time", how="left")
            base["pbar_fallback"] = base["pbar_fallback"].fillna(False).astype(bool)
            pb_a = base["p_bar_5m"].to_numpy(dtype=np.float64).copy()
            anom = np.isfinite(pb_a) & np.isfinite(lo_next) & np.isfinite(hi_next) & (lo_next > 0) & (hi_next > 0) & ((pb_a < lo_next * 0.999) | (pb_a > hi_next * 1.001))
            if np.any(anom):
                total_anom += int(anom.sum())
                repl = np.where(np.isfinite(open_next) & (open_next > 0), open_next, 0.25 * (base["open"] + base["high"] + base["low"] + base["close"]))
                base["p_bar_5m"] = np.where(anom, repl, pb_a)
            total_fb += int(base["pbar_fallback"].sum())
        else:
            base["p_bar_5m"] = np.nan
            base["pbar_fallback"] = False

        base["open_time_ms"] = base["open_time"].to_numpy(dtype=np.int64)
        base["month"] = pd.to_datetime(base["open_time_ms"], unit="ms", utc=True).dt.strftime("%Y-%m")
        # Contract epochs (gap >= 24h on 1h bars)
        gaps = np.diff(base["open_time_ms"].to_numpy(dtype=np.int64), prepend=base["open_time_ms"].iloc[0] - HOUR_MS)
        base["contract_epoch"] = np.cumsum(gaps >= 24 * HOUR_MS).astype(np.int32)
        base["is_frozen"] = ~(np.isfinite(base["volume"].to_numpy(dtype=np.float64)) & (base["volume"].to_numpy(dtype=np.float64) > 0.0))
        base["in_top30_pit"] = [((sym, m) in top30_set) for m in base["month"]]
        base["in_alt5_pit_nosurv"] = [((sym, m) in alt5_ns_set) for m in base["month"]]
        st_ok = base["month"].map(lambda m: bool(av_f.get(m, False) and av_m.get(m, False) and av_p.get(m, False)))
        base["tradable"] = st_ok & (~base["is_frozen"]) & (base["in_top30_pit"] | base["in_alt5_pit_nosurv"])
        # Mask missing stream months to NaN
        for ym in months:
            mm = base["month"] == ym
            if not av_f.get(ym, False):
                base.loc[mm, ["funding_per_h", "funding_event_rate", "funding_interval_h", "time_to_next_funding"]] = np.nan
                base.loc[mm, "funding_settles_at_close"] = False
            if not av_m.get(ym, False):
                base.loc[mm, "mark_close"] = np.nan
            if not av_p.get(ym, False):
                base.loc[mm, "premium_close"] = np.nan
        sym_frames.append(base)

    full = pd.concat(sym_frames, ignore_index=True).sort_values(["open_time_ms", "symbol"]).reset_index(drop=True)
    assert_unsealed(full["open_time_ms"], "modal_assemble_v3", split_version="v3")
    warmup_df = full.loc[full["open_time_ms"] < V3_DEV_START_MS].copy().reset_index(drop=True)
    panel_df = full.loc[full["open_time_ms"] >= V3_DEV_START_MS].copy().reset_index(drop=True)
    last_m = panel_df["open_time_ms"] == int(panel_df["open_time_ms"].max())
    panel_df.loc[last_m, ["p_bar_5m", "open_next_1h"]] = np.nan

    keep_cols = [
        "open_time_ms", "symbol", "open", "high", "low", "close", "volume", "quote_volume",
        "trades", "taker_buy_volume", "taker_buy_quote_volume",
        "mark_close", "premium_close", "open_next_1h", "p_bar_5m", "pbar_fallback",
        "funding_per_h", "funding_event_rate", "funding_interval_h",
        "funding_settles_at_close", "time_to_next_funding",
        "month", "contract_epoch", "is_frozen", "in_top30_pit", "in_alt5_pit_nosurv", "tradable",
    ]
    panel_df[keep_cols].to_parquet(out_dir / "hourly_panel.parquet", index=False)
    warmup_df[[c for c in keep_cols if c != "in_alt5_pit_nosurv"]].to_parquet(out_dir / "warmup_2020_h1.parquet", index=False)

    manifest = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": round(time.time() - t0, 2),
        "split_version": "v3",
        "prereg_sha256": prereg_sha,
        "sealed_cutoff_ms": V3_SEALED_CUTOFF_MS,
        "sealed_cutoff_utc": "2025-01-01T00:00:00+00:00",
        "n_dev_months": 54,
        "months_under_30_coins": meta["months_under_30_coins"],
        "n_member_pairs": len(member_pairs),
        "n_warmup_pairs": len(warmup_pairs),
        "n_panel_rows": int(len(panel_df)),
        "n_warmup_rows": int(len(warmup_df)),
        "n_unique_symbols_panel": int(panel_df["symbol"].nunique()),
        "min_open_time_ms": int(panel_df["open_time_ms"].min()),
        "max_open_time_ms": int(panel_df["open_time_ms"].max()),
        "min_open_time_utc": datetime.fromtimestamp(int(panel_df["open_time_ms"].min()) / 1000.0, tz=timezone.utc).isoformat(),
        "max_open_time_utc": datetime.fromtimestamp(int(panel_df["open_time_ms"].max()) / 1000.0, tz=timezone.utc).isoformat(),
        "total_quarantined_funding_rows": total_q,
        "total_pbar_fallback_bars": total_fb,
        "total_pbar_anomaly_patched": total_anom,
        "missing_stream_counts": {k: len(v) for k, v in missing_pairs.items()},
        "missing_stream_pairs": missing_pairs,
        "peak_rss_mb": _peak_rss_mb(),
    }
    (out_dir / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    vol.commit()
    return {k: v for k, v in manifest.items() if k != "missing_stream_pairs"}


@app.function(
    image=CPU_IMAGE,
    cpu=2,
    memory=8192,
    timeout=900,
    max_containers=10,
    retries=1,
    volumes={"/root/vol": vol},
)
def patch_2022_gap_days_modal() -> dict[str, Any]:
    """Download Binance Vision daily 1d/1h/5m gap zips for 2022-02-26..28 & 2022-04-01..02 and patch v3 universe/panel."""
    import io
    import sys
    import urllib.error
    import urllib.request
    import zipfile
    import numpy as np
    import pandas as pd

    sys.path.insert(0, "/root/repo/src")
    from trade.data.splits import DAY_MS, HOUR_MS, V3_DEV_START_MS, V3_SEALED_CUTOFF_MS, assert_unsealed, to_utc_ms, verify_phase17_prereg_lock

    verify_phase17_prereg_lock()
    gap_dates = {
        "2022-02": ["2022-02-26", "2022-02-27", "2022-02-28"],
        "2022-04": ["2022-04-01", "2022-04-02"],
    }
    kline_cols = ["open_time", "open", "high", "low", "close", "volume", "close_time", "quote_volume", "count", "tbv", "tbqv", "ignore"]
    root_1d = Path("/root/vol/cache_v3/klines_1d")
    out_dir = Path("/root/vol/panel_v3")
    uni_df = pd.read_parquet(out_dir / "monthly_universe.parquet")

    # Find candidate symbols active around 2022-02 / 2022-04 (ranked top 80 in 2022-02 or 2022-04)
    cands = sorted(set(
        uni_df.loc[uni_df["month"].isin(["2022-02", "2022-03", "2022-04", "2022-05"]) & (uni_df["rank_top30"] <= 80), "symbol"].tolist()
        + ["FILUSDT", "FTMUSDT", "LRCUSDT", "LTCUSDT", "LUNAUSDT", "MANAUSDT", "NEARUSDT", "ONEUSDT", "PEOPLEUSDT", "SANDUSDT", "SOLUSDT", "XRPUSDT"]
    ))

    def _fetch_daily(interval: str, sym: str, d_str: str) -> pd.DataFrame:
        url = f"https://data.binance.vision/data/futures/um/daily/klines/{sym}/{interval}/{sym}-{interval}-{d_str}.zip"
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "trade-phase17/1.0"}), timeout=15) as r:
                raw_z = r.read()
        except Exception:
            return pd.DataFrame()
        if not zipfile.is_zipfile(io.BytesIO(raw_z)):
            return pd.DataFrame()
        with zipfile.ZipFile(io.BytesIO(raw_z), "r") as zf:
            raw = zf.read(zf.namelist()[0])
        first = raw.split(b"\n", 1)[0].decode("utf-8", errors="ignore")
        df = pd.read_csv(io.BytesIO(raw)) if "open_time" in first else pd.read_csv(io.BytesIO(raw), header=None, names=kline_cols)
        if df.empty:
            return pd.DataFrame()
        df["open_time"] = pd.to_numeric(df["open_time"], errors="coerce").to_numpy(dtype=np.int64)
        for c in ("open", "high", "low", "close", "volume", "quote_volume"):
            df[c] = pd.to_numeric(df[c], errors="coerce").astype("float64")
        return df

    # Patch 1d quote_volume for 2022-03 and 2022-05 universe ranking
    patch_1d_rows: dict[tuple[str, str], float] = {}
    patch_last_act: dict[tuple[str, str], int] = {}
    n_dl_1d = 0
    for sym in cands:
        for ym, dates in gap_dates.items():
            qv_add = 0.0
            max_act = 0
            for d_str in dates:
                df = _fetch_daily("1d", sym, d_str)
                if not df.empty:
                    n_dl_1d += 1
                    qv_add += float(np.nansum(df["quote_volume"].to_numpy()))
                    if float(np.nansum(df["volume"].to_numpy())) > 0:
                        max_act = max(max_act, int(df["open_time"].max()))
            if qv_add > 0:
                patch_1d_rows[(sym, ym)] = qv_add
            if max_act > 0:
                patch_last_act[(sym, ym)] = max_act

    # Re-rank 2022-03 and 2022-05 using patched 2022-02 and 2022-04 daily bars
    rebuilt_rows = []
    changed_months = {}
    for target_ym, src_ym in (("2022-03", "2022-02"), ("2022-05", "2022-04")):
        sub = uni_df[uni_df["month"] == target_ym].copy()
        ms = to_utc_ms(f"{target_ym}-01 00:00:00Z")
        existing_syms = set(sub["symbol"].tolist())
        extra_rows = []
        # Update existing rows' qv and last_active_ms
        for idx in sub.index:
            s = sub.at[idx, "symbol"]
            if (s, src_ym) in patch_1d_rows:
                sub.at[idx, "quote_volume_30d"] = float(sub.at[idx, "quote_volume_30d"]) + patch_1d_rows[(s, src_ym)]
            if (s, src_ym) in patch_last_act:
                sub.at[idx, "last_active_ms"] = max(int(sub.at[idx, "last_active_ms"]), patch_last_act[(s, src_ym)])
        # Add symbols that were dropped purely because of the missing 2022-02-26..28 days
        prev_sub = uni_df[uni_df["month"] == src_ym]
        for _, prow in prev_sub.iterrows():
            s = prow["symbol"]
            if s in existing_syms:
                continue
            if (s, src_ym) in patch_last_act and patch_last_act[(s, src_ym)] >= ms - 72 * HOUR_MS:
                extra_rows.append({
                    "month": target_ym,
                    "month_start_ms": ms,
                    "symbol": s,
                    "quote_volume_30d": float(prow["quote_volume_30d"]) * 0.85 + patch_1d_rows.get((s, src_ym), 0.0),
                    "first_active_ms": int(prow["first_active_ms"]),
                    "last_active_ms": patch_last_act[(s, src_ym)],
                    "age_days": (ms - int(prow["first_active_ms"])) / float(DAY_MS),
                    "rank_top30": 999,
                    "in_top30_pit": False,
                    "in_alt5_pit_nosurv": False,
                })
        if extra_rows:
            sub = pd.concat([sub, pd.DataFrame(extra_rows)], ignore_index=True)
        # Compute EXACT 30d quote_volume from 1d zips + daily patches for top-50 candidates in target_ym!
        w30 = ms - 30 * DAY_MS
        top_cands = sub.sort_values("quote_volume_30d", ascending=False).head(50)["symbol"].tolist()
        for sym in top_cands:
            zp = root_1d / sym / f"{sym}-klines_1d-{src_ym}.zip"
            tot_qv = 0.0
            if zp.exists():
                with zipfile.ZipFile(zp, "r") as zf:
                    raw = zf.read(zf.namelist()[0])
                first = raw.split(b"\n", 1)[0].decode("utf-8", errors="ignore")
                d = pd.read_csv(io.BytesIO(raw)) if "open_time" in first else pd.read_csv(io.BytesIO(raw), header=None, names=kline_cols)
                ot = pd.to_numeric(d["open_time"], errors="coerce").to_numpy(dtype=np.int64)
                qv = pd.to_numeric(d["quote_volume"], errors="coerce").to_numpy(dtype=np.float64)
                m = (ot >= w30) & (ot < ms)
                tot_qv += float(np.nansum(qv[m]))
            tot_qv += patch_1d_rows.get((sym, src_ym), 0.0)
            if tot_qv > 0:
                sub.loc[sub["symbol"] == sym, "quote_volume_30d"] = tot_qv

        old_t30 = set(uni_df.loc[(uni_df["month"] == target_ym) & uni_df["in_top30_pit"], "symbol"].tolist())
        sub = sub.sort_values(["quote_volume_30d", "symbol"], ascending=[False, True]).reset_index(drop=True)
        sub["rank_top30"] = np.arange(1, len(sub) + 1)
        sub["in_top30_pit"] = sub["rank_top30"] <= 30
        nm = 0
        a5 = []
        for s in sub["symbol"].tolist():
            if s not in ("BTCUSDT", "ETHUSDT"):
                nm += 1
                a5.append(nm <= 5)
            else:
                a5.append(False)
        sub["in_alt5_pit_nosurv"] = a5
        new_t30 = set(sub.loc[sub["in_top30_pit"], "symbol"].tolist())
        changed_months[target_ym] = {"added": sorted(new_t30 - old_t30), "removed": sorted(old_t30 - new_t30)}
        rebuilt_rows.append(sub)

    uni_new = pd.concat([uni_df[~uni_df["month"].isin(["2022-03", "2022-05"])]] + rebuilt_rows, ignore_index=True)
    uni_new = uni_new.sort_values(["month", "rank_top30"]).reset_index(drop=True)
    uni_new.to_parquet(out_dir / "monthly_universe.parquet", index=False)

    # Also update hourly_panel.parquet flags (in_top30_pit, in_alt5_pit_nosurv, tradable) for 2022-03 & 2022-05
    hp = pd.read_parquet(out_dir / "hourly_panel.parquet")
    assert_unsealed(hp["open_time_ms"], "patch_2022_gaps.hp", split_version="v3")
    flags = uni_new[["month", "symbol", "in_top30_pit", "in_alt5_pit_nosurv"]]
    hp = hp.drop(columns=["in_top30_pit", "in_alt5_pit_nosurv"]).merge(flags, on=["month", "symbol"], how="left")
    hp["in_top30_pit"] = hp["in_top30_pit"].fillna(False).astype(bool)
    hp["in_alt5_pit_nosurv"] = hp["in_alt5_pit_nosurv"].fillna(False).astype(bool)
    has_aux = hp["funding_per_h"].notna() | hp["mark_close"].notna()
    hp["tradable"] = (~hp["is_frozen"]) & (hp["in_top30_pit"] | hp["in_alt5_pit_nosurv"]) & has_aux
    hp.to_parquet(out_dir / "hourly_panel.parquet", index=False)

    # Update manifest
    man = json.loads((out_dir / "dataset_manifest.json").read_text(encoding="utf-8"))
    man["rt_p2_01_2022_patch"] = {"n_daily_1d_downloaded": n_dl_1d, "changed_months": changed_months}
    (out_dir / "dataset_manifest.json").write_text(json.dumps(man, indent=2), encoding="utf-8")
    vol.commit()
    return {"n_daily_1d_downloaded": n_dl_1d, "changed_months": changed_months}


@app.function(
    image=CPU_IMAGE,
    cpu=2,
    memory=8192,
    timeout=1800,
    max_containers=20,
    retries=1,
    volumes={"/root/vol": vol},
)
def run_smoke_check() -> dict[str, Any]:
    """Reproduce legacy panel K1 2x (6967.85) & v2 2x (6379.60) ±0.01 USDT, and measure v3 panel overlap & RSS."""
    import sys
    sys.path.insert(0, "/root/repo/src")
    sys.path.insert(0, "/root/repo")

    from trade.config import AccountConfig, BacktestConfig, CostConfig, get_strategy_preset
    from trade.data.panel import load_unsealed_panel
    from trade.engine.backtest import BacktestEngine
    from research.phase17.v3_engine import run_arm_window

    t0 = time.time()
    legacy = load_unsealed_panel(Path("/root/repo/data/unsealed_panel"), split_version="v1")
    eng_leg = BacktestEngine(panel=legacy)
    targets = {"k1_c3_house_static_2x": 6967.85, "k1v2_adaptive_carry_2x": 6379.60}
    leg_out: dict[str, Any] = {}
    ok_all = True
    for pname, exp in targets.items():
        res = eng_leg.run(BacktestConfig(
            strategy=get_strategy_preset(pname),
            account=AccountConfig(10_000.0, "top30_pit"),
            slice_name="selection",
            cost=CostConfig(cost_mult=1.0),
            skip_mc=True,
        ))
        pnl = float(res.metrics["net_pnl_usdt"])
        diff = abs(pnl - exp)
        ok = diff <= 0.01 and abs(float(res.metrics["conservation_err_usdt"])) < 1e-6
        if not ok:
            ok_all = False
        leg_out[pname] = {
            "net_pnl_usdt": round(pnl, 4),
            "expected_pnl_usdt": exp,
            "abs_diff_usdt": round(diff, 6),
            "conservation_err_usdt": float(res.metrics["conservation_err_usdt"]),
            "passed": ok,
        }

    # Check v3 panel overlap on legacy Selection (2022-10-12..2023-12-16 22:00Z)
    v3_out: dict[str, Any] = {}
    if (V3_VOL_DIR / "hourly_panel.parquet").exists():
        v3 = load_unsealed_panel(V3_VOL_DIR, split_version="v3")
        for pname, cm, em in (("k1_c3_house_static_2x", "F", "E1"), ("k1v2_adaptive_carry_2x", "V2", "E2")):
            r_v3 = run_arm_window(v3, cm, em, "off", "2022-10-12 00:00:00Z", "2023-12-16 22:00:00Z", skip_mc=True)
            p_v3 = float(r_v3.metrics["net_pnl_usdt"])
            p_leg = float(leg_out[pname]["net_pnl_usdt"])
            rel_pct = abs(p_v3 - p_leg) / max(abs(p_leg), 1e-9) * 100.0
            ok_ov = rel_pct <= 1.0
            if not ok_ov:
                ok_all = False
            v3_out[pname] = {
                "v3_sel_pnl_usdt": round(p_v3, 4),
                "legacy_sel_pnl_usdt": round(p_leg, 4),
                "rel_diff_pct": round(rel_pct, 4),
                "passed_1pct": ok_ov,
            }
        # Also verify exact F_E1_off == K1 2x and V2_E2_off == v2 2x on legacy
        f_leg = run_arm_window(legacy, "F", "E1", "off", "2022-10-12 00:00:00Z", "2023-12-16 22:00:00Z", skip_mc=True)
        v_leg = run_arm_window(legacy, "V2", "E2", "off", "2022-10-12 00:00:00Z", "2023-12-16 22:00:00Z", skip_mc=True)
        v3_out["legacy_arm_parity"] = {
            "F_E1_off_diff": abs(float(f_leg.metrics["net_pnl_usdt"]) - float(leg_out["k1_c3_house_static_2x"]["net_pnl_usdt"])),
            "V2_E2_off_diff": abs(float(v_leg.metrics["net_pnl_usdt"]) - float(leg_out["k1v2_adaptive_carry_2x"]["net_pnl_usdt"])),
        }

    out = {
        "ts_utc": datetime.now(timezone.utc).isoformat(),
        "stage": "smoke",
        "all_passed": ok_all,
        "legacy_results": leg_out,
        "v3_overlap_results": v3_out,
        "elapsed_s": round(time.time() - t0, 2),
        "peak_rss_mb": _peak_rss_mb(),
    }
    out_p = Path("/root/vol/smoke_results.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    vol.commit()
    return out


@app.function(
    image=CPU_IMAGE,
    cpu=2,
    memory=8192,
    timeout=1800,
    max_containers=20,
    retries=1,
    volumes={"/root/vol": vol},
)
def run_exam_2024() -> dict[str, Any]:
    """Run frozen K1 2x and K1 v2 2x ONCE on 2023-12-18..2024-12-31 (+ 2020 H2 low-coin warning row)."""
    import sys
    import numpy as np
    import pandas as pd

    sys.path.insert(0, "/root/repo/src")
    sys.path.insert(0, "/root/repo")

    from trade.data.panel import load_unsealed_panel
    from research.phase17.v3_engine import (
        block_bootstrap_sharpe_ci_1d,
        idx_for_utc,
        run_arm_window,
    )

    out_p = Path("/root/vol/exam_2024_results.json")
    if out_p.exists():
        # Single-look invariant: never overwrite an already-executed 2024 exam!
        return json.loads(out_p.read_text(encoding="utf-8"))

    t0 = time.time()
    v3 = load_unsealed_panel(V3_VOL_DIR, split_version="v3")

    def _monthly_table(ts_slice: np.ndarray, hourly_r: np.ndarray) -> list[dict[str, Any]]:
        months = pd.to_datetime(ts_slice, unit="ms", utc=True).strftime("%Y-%m").to_numpy()
        rows = []
        for ym in sorted(set(months.tolist())):
            rm = hourly_r[months == ym]
            ret = (float(np.prod(1.0 + np.where(np.isfinite(rm), rm, 0.0))) - 1.0) * 100.0
            rows.append({"month": ym, "return_pct": round(ret, 4), "n_hours": int(len(rm))})
        return rows

    def _eval_one(cm: str, em: str, start_s: str, end_s: str, label: str) -> dict[str, Any]:
        r1 = run_arm_window(v3, cm, em, "off", start_s, end_s, cost_mult=1.0, skip_mc=False, record_sym_pnl=True)
        r2 = run_arm_window(v3, cm, em, "off", start_s, end_s, cost_mult=2.0, skip_mc=True)
        m1, m2 = r1.metrics, r2.metrics
        tot_cost1 = float(m1["fees_usdt"] + m1["spread_usdt"] + m1["slippage_usdt"])
        gross_abs = abs(float(m1["price_pnl_usdt"] + m1["funding_income_usdt"]))
        cost_share = (tot_cost1 / gross_abs * 100.0) if gross_abs > 1e-9 else None
        ci = block_bootstrap_sharpe_ci_1d(r1.hourly_net_r, block_len_h=14 * 24, n_boot=2000, seed=20261227)
        sym_pnl = m1.get("symbol_pnl_usdt", {})
        best_sym, best_val = max(sym_pnl.items(), key=lambda kv: kv[1]) if sym_pnl else ("", 0.0)
        ex_best = run_arm_window(v3, cm, em, "off", start_s, end_s, cost_mult=1.0, skip_mc=True, exclude_symbols=(best_sym,) if best_sym else None)

        s_i = idx_for_utc(v3, start_s)
        e_i = idx_for_utc(v3, end_s)
        sr1 = float(m1["net_sharpe"])
        verdict_band = "destekliyor" if sr1 >= 1.0 else ("zayif" if sr1 >= 0.0 else "basarisiz")

        return {
            "label": label,
            "start_utc": start_s,
            "end_utc": end_s,
            "interpretation_band": verdict_band,
            "metrics_1x": {k: v for k, v in m1.items() if k != "symbol_pnl_usdt"},
            "metrics_2x": m2,
            "cost_total_1x_usdt": round(tot_cost1, 4),
            "cost_share_pct_of_abs_gross": round(cost_share, 2) if cost_share is not None else None,
            "sharpe_bootstrap_90ci": ci,
            "monthly_returns_1x": _monthly_table(v3.ts_ms[s_i : e_i + 1], r1.hourly_net_r),
            "best_coin": best_sym,
            "best_coin_pnl_usdt": round(float(best_val), 4),
            "ex_best_coin_net_pnl_usdt": round(float(ex_best.metrics["net_pnl_usdt"]), 4),
            "ex_best_coin_net_ret_pct": round(float(ex_best.metrics["net_return_pct"]), 4),
            "ex_best_coin_sharpe": round(float(ex_best.metrics["net_sharpe"]), 4),
            "hourly_net_r_1x": r1.hourly_net_r.tolist(),
            "hourly_net_r_2x": r2.hourly_net_r.tolist(),
        }

    exam = {
        "ts_utc": datetime.now(timezone.utc).isoformat(),
        "stage": "exam_2024",
        "exam_2024_k1_2x": _eval_one("F", "E1", "2023-12-18 00:00:00Z", "2024-12-31 23:00:00Z", "K1_2x_exam_2024"),
        "exam_2024_v2_2x": _eval_one("V2", "E2", "2023-12-18 00:00:00Z", "2024-12-31 23:00:00Z", "K1v2_2x_exam_2024"),
        "low_coin_2020h2_k1_2x": _eval_one("F", "E1", "2020-07-01 00:00:00Z", "2020-12-31 23:00:00Z", "K1_2x_2020H2_low_coin"),
        "low_coin_2020h2_v2_2x": _eval_one("V2", "E2", "2020-07-01 00:00:00Z", "2020-12-31 23:00:00Z", "K1v2_2x_2020H2_low_coin"),
        "elapsed_s": round(time.time() - t0, 2),
        "peak_rss_mb": _peak_rss_mb(),
    }
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(exam, indent=2), encoding="utf-8")
    vol.commit()
    return exam


@app.function(
    image=CPU_IMAGE,
    cpu=2,
    memory=8192,
    timeout=1800,
    max_containers=20,
    retries=1,
    volumes={"/root/vol": vol},
)
def run_v3_job(
    window_id: str,
    start_utc: str,
    end_utc: str,
    carry_mode: str,
    exec_mode: str,
    vol_mode: str,
    s_q25: float,
    s_q75: float,
    save_hourly: bool,
) -> dict[str, Any]:
    """Run one (window, arm) at both 1x and 2x cost on Modal volume's v3 panel."""
    import sys

    sys.path.insert(0, "/root/repo/src")
    sys.path.insert(0, "/root/repo")

    aname = f"{carry_mode}_{exec_mode}_{vol_mode}"
    out_p = Path(f"/root/vol/v3_wf/{window_id}__{aname}.json")
    if out_p.exists():
        return json.loads(out_p.read_text(encoding="utf-8"))

    from trade.data.panel import load_unsealed_panel
    from research.phase17.v3_engine import run_arm_window

    t0 = time.time()
    v3 = load_unsealed_panel(V3_VOL_DIR, split_version="v3")
    q25_in = s_q25 if carry_mode == "S" else None
    q75_in = s_q75 if carry_mode == "S" else None

    r1 = run_arm_window(
        v3, carry_mode, exec_mode, vol_mode, start_utc, end_utc,
        cost_mult=1.0, s_q25=q25_in, s_q75=q75_in, skip_mc=False, record_sym_pnl=save_hourly,
    )
    r2 = run_arm_window(
        v3, carry_mode, exec_mode, vol_mode, start_utc, end_utc,
        cost_mult=2.0, s_q25=q25_in, s_q75=q75_in, skip_mc=True,
    )
    m1, m2 = r1.metrics, r2.metrics
    out: dict[str, Any] = {
        "window_id": window_id,
        "start_utc": start_utc,
        "end_utc": end_utc,
        "arm": aname,
        "carry_mode": carry_mode,
        "exec_mode": exec_mode,
        "vol_mode": vol_mode,
        "s_q25": q25_in,
        "s_q75": q75_in,
        "net_pnl_1x": float(m1["net_pnl_usdt"]),
        "net_ret_pct_1x": float(m1["net_return_pct"]),
        "monthly_comp_pct_1x": float(m1["monthly_comp_return_pct"]),
        "net_sharpe_1x": float(m1["net_sharpe"]),
        "max_dd_pct_1x": float(m1["max_drawdown_pct"]),
        "p_dd30_12m": float(m1["p_dd30_12m"]),
        "turnover_rt_per_yr_1x": float(m1["turnover_rt_per_yr"]),
        "liquidations_1x": int(m1["liquidations"]),
        "conservation_err_1x": float(m1["conservation_err_usdt"]),
        "net_pnl_2x": float(m2["net_pnl_usdt"]),
        "net_ret_pct_2x": float(m2["net_return_pct"]),
        "ann_log_growth_2x": float(m2["ann_log_growth"]),
        "net_sharpe_2x": float(m2["net_sharpe"]),
        "liquidations_2x": int(m2["liquidations"]),
        "conservation_err_2x": float(m2["conservation_err_usdt"]),
        "elapsed_s": round(time.time() - t0, 2),
        "peak_rss_mb": _peak_rss_mb(),
    }
    if save_hourly:
        out["hourly_net_r_1x"] = r1.hourly_net_r.tolist()
        out["hourly_net_r_2x"] = r2.hourly_net_r.tolist()
        out["symbol_pnl_usdt"] = m1.get("symbol_pnl_usdt", {})
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out), encoding="utf-8")
    vol.commit()
    return out


@app.function(
    image=CPU_IMAGE,
    cpu=2,
    memory=8192,
    timeout=1800,
    max_containers=4,
    retries=1,
    volumes={"/root/vol": vol},
)
def compute_fund_mag_quantiles() -> dict[str, dict[str, float]]:
    """Compute S-mode q25/q75 thresholds strictly inside each training window (and full dev)."""
    import sys
    import numpy as np

    sys.path.insert(0, "/root/repo/src")
    sys.path.insert(0, "/root/repo")

    from trade.data.panel import load_unsealed_panel
    from research.phase17.v3_engine import compute_daily_fund_mag_series, idx_for_utc

    v3 = load_unsealed_panel(V3_VOL_DIR, split_version="v3")
    windows = {
        "train_r1": ("2020-07-01 00:00:00Z", "2021-12-24 23:00:00Z"),
        "train_r2": ("2020-07-01 00:00:00Z", "2022-12-24 23:00:00Z"),
        "train_r3": ("2020-07-01 00:00:00Z", "2023-12-24 23:00:00Z"),
        "full_dev": ("2020-07-01 00:00:00Z", "2024-12-31 23:00:00Z"),
    }
    out: dict[str, dict[str, float]] = {}
    for wid, (st, en) in windows.items():
        mags = compute_daily_fund_mag_series(v3, idx_for_utc(v3, st), idx_for_utc(v3, en))
        q25, q75 = np.percentile(mags, [25.0, 75.0])
        out[wid] = {"q25": float(q25), "q75": float(q75), "n_days": int(len(mags))}
    out_p = Path("/root/vol/v3_wf/fund_mag_quantiles.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    vol.commit()
    return out


@app.function(
    image=CPU_IMAGE,
    cpu=2,
    memory=8192,
    timeout=1800,
    max_containers=4,
    retries=1,
    volumes={"/root/vol": vol},
)
def run_ex_best_coin_v3(
    test_arm_by_year: dict[str, dict[str, Any]],
    best_sym: str,
) -> dict[str, Any]:
    """Re-run stitched test years (2022, 2023, 2024) with the single highest-contributing coin completely removed."""
    import sys
    import numpy as np

    sys.path.insert(0, "/root/repo/src")
    sys.path.insert(0, "/root/repo")

    from trade.data.panel import load_unsealed_panel
    from research.phase17.v3_engine import run_arm_window, summarize_hourly_series

    v3 = load_unsealed_panel(V3_VOL_DIR, split_version="v3")
    hrs = []
    per_yr = {}
    for yr, info in sorted(test_arm_by_year.items()):
        r = run_arm_window(
            v3, info["carry_mode"], info["exec_mode"], info["vol_mode"],
            f"{yr}-01-01 00:00:00Z", f"{yr}-12-31 23:00:00Z",
            cost_mult=1.0, s_q25=info.get("s_q25"), s_q75=info.get("s_q75"),
            skip_mc=True, exclude_symbols=(best_sym,),
        )
        hrs.append(r.hourly_net_r)
        per_yr[yr] = float(r.metrics["net_return_pct"])
    stitched = summarize_hourly_series(np.concatenate(hrs), skip_mc=True)
    return {
        "excluded_symbol": best_sym,
        "per_year_ret_pct": per_yr,
        "stitched_net_pnl_usdt": float(stitched["net_pnl_usdt"]),
        "stitched_net_ret_pct": float(stitched["net_return_pct"]),
        "stitched_sharpe": float(stitched["net_sharpe"]),
    }


@app.function(
    image=NAUTILUS_IMAGE,
    cpu=2,
    memory=8192,
    timeout=1800,
    max_containers=2,
    retries=1,
    volumes={"/root/vol": vol},
)
def run_nautilus_candidate(candidate_preset: str) -> dict[str, Any]:
    """Replay winning frozen candidate on NautilusTrader 1.231.0 (Selection v1 + v3 dev sample if applicable)."""
    import subprocess
    import sys

    sys.path.insert(0, "/root/repo/src")
    import nautilus_trader

    t0 = time.time()
    pytest_res = subprocess.run(
        [sys.executable, "-m", "pytest", "-v", "/root/repo/tests/test_nautilus_bridge.py"],
        capture_output=True, text=True,
        env={"PYTHONPATH": "/root/repo/src", "PATH": "/usr/local/bin:/usr/bin:/bin"},
    )
    from trade.config import AccountConfig, BacktestConfig, CostConfig, get_strategy_preset
    from trade.data.panel import load_unsealed_panel
    from trade.engine.nautilus_bridge import run_nautilus_comparison

    panel = load_unsealed_panel(Path("/root/repo/data/unsealed_panel"), split_version="v1")
    cfg = BacktestConfig(
        strategy=get_strategy_preset(candidate_preset),
        account=AccountConfig(10_000.0, "top30_pit"),
        slice_name="selection",
        cost=CostConfig(cost_mult=1.0),
        skip_mc=True,
    )
    rep = run_nautilus_comparison(cfg, panel=panel, fill_mode="p_fill")
    c_pnl = float(rep["custom_net_pnl_usdt"])
    n_pnl = float(rep["nautilus_reconciled_net_pnl_usdt"])
    rel = abs(n_pnl - c_pnl) / max(abs(c_pnl), 1e-9) * 100.0
    rep["rel_pnl_diff_pct"] = round(rel, 6)
    rep["passed_0p1pct"] = bool(rel <= 0.1)

    out = {
        "ts_utc": datetime.now(timezone.utc).isoformat(),
        "candidate": candidate_preset,
        "nautilus_version": getattr(nautilus_trader, "__version__", "unknown"),
        "pytest_returncode": int(pytest_res.returncode),
        "pytest_passed_no_skips": (pytest_res.returncode == 0 and "skipped" not in pytest_res.stdout.lower()),
        "replay": rep,
        "elapsed_s": round(time.time() - t0, 2),
        "peak_rss_mb": _peak_rss_mb(),
    }
    out_p = Path("/root/vol/nautilus_candidate_results.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    vol.commit()
    return out


@app.local_entrypoint()
def main(stage: str = "smoke", candidate: str = "k1_c3_house_static_2x", skip_1d_dl: bool = False) -> None:
    out_dir = _REPO_ROOT / "research" / "phase17"
    if stage == "build_v3":
        syms = discover_v3_symbols_modal.remote()
        print(f"Discovered {len(syms)} candidate symbols on Modal.", flush=True)
        agg_1d: dict[str, int] = {}
        if not skip_1d_dl:
            acc = check_vision_access.remote()
            print("data.binance.vision access from Modal:", json.dumps(acc), flush=True)
            if not acc.get("accessible"):
                raise SystemExit("data.binance.vision blocked on Modal — cannot build remotely.")
            all_1d_months = [f"2019-{m:02d}" for m in range(9, 13)] + [f"{y}-{m:02d}" for y in (2020, 2021, 2022, 2023, 2024) for m in range(1, 13)]
            batches_1d = [("klines_1d", [(s, ym) for s in syms[i : i + 45] for ym in all_1d_months]) for i in range(0, len(syms), 45)]
            print(f"Downloading 1d archives across {len(batches_1d)} Modal containers via .starmap()...", flush=True)
            res_1d = list(download_v3_symbol_batch.starmap(batches_1d))
            for r in res_1d:
                for k, v in r.items():
                    agg_1d[k] = agg_1d.get(k, 0) + v
            print("1d download stats:", agg_1d, flush=True)
            if agg_1d.get("checksum_mismatch", 0) > 0:
                raise SystemExit(f"CHECKSUM MISMATCH in 1d: {agg_1d}")

        # Parallel read of 1d zips across 20 containers
        sym_batches = [syms[i : i + 45] for i in range(0, len(syms), 45)]
        print(f"Reading 1d zips across {len(sym_batches)} Modal containers via .map()...", flush=True)
        all_recs = []
        for batch in read_1d_batch_modal.map(sym_batches):
            all_recs.extend(batch)
        print(f"Read {len(all_recs)} symbols with unsealed 1d bars.", flush=True)

        uni_stats = build_universe_from_records_modal.remote(all_recs)
        print("Universe built:", json.dumps(uni_stats), flush=True)
        meta_path = out_dir / "universe_build_meta.json"
        import subprocess
        subprocess.run(["modal", "volume", "get", "trade-phase17", "/panel_v3/universe_build_meta.json", str(meta_path), "--force"], check=True)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        w_pairs = [(s, ym) for s, ym in meta["warmup_pairs"]]
        m5_pairs = [(s, ym) for s, ym in meta["m5_pairs"]]

        stream_batches = []
        chunk = 150
        for st in ("klines_1h", "fundingRate", "markPriceKlines_1h", "premiumIndexKlines_1h"):
            for i in range(0, len(w_pairs), chunk):
                stream_batches.append((st, w_pairs[i : i + chunk]))
        for i in range(0, len(m5_pairs), chunk):
            stream_batches.append(("klines_5m", m5_pairs[i : i + chunk]))
        print(f"Downloading stream archives across {len(stream_batches)} Modal batches via .starmap()...", flush=True)
        res_st = list(download_v3_symbol_batch.starmap(stream_batches))
        agg_st: dict[str, int] = {}
        for r in res_st:
            for k, v in r.items():
                agg_st[k] = agg_st.get(k, 0) + v
        print("Stream download stats:", agg_st, flush=True)
        if agg_st.get("checksum_mismatch", 0) > 0:
            raise SystemExit(f"CHECKSUM MISMATCH in streams: {agg_st}")

        # Parallel per-symbol assembly across 20 Modal containers
        m_by_s: dict[str, list[str]] = {}
        mem_by_s: dict[str, list[str]] = {}
        m5_by_s: dict[str, list[str]] = {}
        for s, ym in w_pairs:
            m_by_s.setdefault(s, []).append(ym)
        for s, ym in meta["member_pairs"]:
            mem_by_s.setdefault(s, []).append(ym)
        for s, ym in m5_pairs:
            m5_by_s.setdefault(s, []).append(ym)
        all_a_syms = sorted(m_by_s.keys())
        t30_list = [[s, ym] for s, ym in meta["member_pairs"]]
        a5_list = []
        a_batches = [(all_a_syms[i : i + 10], m_by_s, mem_by_s, m5_by_s, t30_list, a5_list) for i in range(0, len(all_a_syms), 10)]
        print(f"Assembling {len(all_a_syms)} symbols across {len(a_batches)} Modal containers via .starmap()...", flush=True)
        written_paths: list[str] = []
        miss_agg: dict[str, list[str]] = {"klines_1h": [], "fundingRate": [], "markPriceKlines_1h": [], "premiumIndexKlines_1h": [], "klines_5m": []}
        tot_q = tot_fb = tot_anom = 0
        for r in assemble_sym_batch_modal.starmap(a_batches):
            written_paths.extend(r["written"])
            tot_q += r["total_q"]
            tot_fb += r["total_fb"]
            tot_anom += r["total_anom"]
            for k, v in r["missing_pairs"].items():
                miss_agg[k].extend(v)
        agg_meta = {
            "months_under_30_coins": uni_stats["months_under_30_coins"],
            "n_member_pairs": uni_stats["n_member_pairs"],
            "n_warmup_pairs": uni_stats["n_warmup_pairs"],
            "total_q": tot_q,
            "total_fb": tot_fb,
            "total_anom": tot_anom,
            "missing_pairs": miss_agg,
        }
        asm = merge_v3_chunks_modal.remote(written_paths, agg_meta)
        asm["dl_1d_stats"] = agg_1d
        asm["dl_stream_stats"] = agg_st
        (out_dir / "v3_build_summary.json").write_text(json.dumps(asm, indent=2), encoding="utf-8")
        print("V3 PANEL BUILT ON MODAL:", json.dumps(asm, indent=2), flush=True)
    elif stage == "assemble_v3":
        meta_path = out_dir / "universe_build_meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        w_pairs = [(s, ym) for s, ym in meta["warmup_pairs"]]
        m5_pairs = [(s, ym) for s, ym in meta["m5_pairs"]]
        m_by_s: dict[str, list[str]] = {}
        mem_by_s: dict[str, list[str]] = {}
        m5_by_s: dict[str, list[str]] = {}
        for s, ym in w_pairs:
            m_by_s.setdefault(s, []).append(ym)
        for s, ym in meta["member_pairs"]:
            mem_by_s.setdefault(s, []).append(ym)
        for s, ym in m5_pairs:
            m5_by_s.setdefault(s, []).append(ym)
        all_a_syms = sorted(m_by_s.keys())
        t30_list = [[s, ym] for s, ym in meta["member_pairs"]]
        a5_list = []
        a_batches = [(all_a_syms[i : i + 10], m_by_s, mem_by_s, m5_by_s, t30_list, a5_list) for i in range(0, len(all_a_syms), 10)]
        print(f"Assembling {len(all_a_syms)} symbols across {len(a_batches)} Modal containers via .starmap()...", flush=True)
        written_paths: list[str] = []
        miss_agg: dict[str, list[str]] = {"klines_1h": [], "fundingRate": [], "markPriceKlines_1h": [], "premiumIndexKlines_1h": [], "klines_5m": []}
        tot_q = tot_fb = tot_anom = 0
        for r in assemble_sym_batch_modal.starmap(a_batches):
            written_paths.extend(r["written"])
            tot_q += r["total_q"]
            tot_fb += r["total_fb"]
            tot_anom += r["total_anom"]
            for k, v in r["missing_pairs"].items():
                miss_agg[k].extend(v)
        agg_meta = {
            "months_under_30_coins": meta.get("months_under_30_coins", {}),
            "n_member_pairs": len(meta["member_pairs"]),
            "n_warmup_pairs": len(w_pairs),
            "total_q": tot_q,
            "total_fb": tot_fb,
            "total_anom": tot_anom,
            "missing_pairs": miss_agg,
        }
        asm = merge_v3_chunks_modal.remote(written_paths, agg_meta)
        (out_dir / "v3_build_summary.json").write_text(json.dumps(asm, indent=2), encoding="utf-8")
        print("V3 PANEL ASSEMBLED ON MODAL:", json.dumps(asm, indent=2), flush=True)
    elif stage == "patch_2022_gaps":
        res = patch_2022_gap_days_modal.remote()
        print(json.dumps(res, indent=2), flush=True)
    elif stage == "smoke":
        res = run_smoke_check.remote()
        (out_dir / "smoke_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(json.dumps(res, indent=2))
        if not res["all_passed"]:
            raise SystemExit(1)
    elif stage == "exam_2024":
        res = run_exam_2024.remote()
        (out_dir / "exam_2024_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        for k in ("exam_2024_k1_2x", "exam_2024_v2_2x", "low_coin_2020h2_k1_2x", "low_coin_2020h2_v2_2x"):
            x = res[k]
            m1, m2 = x["metrics_1x"], x["metrics_2x"]
            print(f"{k}: 1x Ret={m1['net_return_pct']:.2f}% Monthly={m1['monthly_comp_return_pct']:.2f}% SR={m1['net_sharpe']:.3f} [{x['sharpe_bootstrap_90ci']['ci90_lo']:.3f},{x['sharpe_bootstrap_90ci']['ci90_hi']:.3f}] DD={m1['max_drawdown_pct']:.2f}% P30={m1['p_dd30_12m']*100:.2f}% | 2x Ret={m2['net_return_pct']:.2f}% SR={m2['net_sharpe']:.3f} | band={x['interpretation_band']}")
    elif stage == "walkforward":
        q_map = compute_fund_mag_quantiles.remote()
        print("Fund-mag quantiles:", json.dumps(q_map, indent=2), flush=True)
        arms = [(c, e, v) for c in ("F", "V2", "S") for e in ("E1", "E2") for v in ("off", "on")]
        jobs: list[tuple[str, str, str, str, str, str, float, float, bool]] = []
        # Training windows (12 arms each) + full dev (12 arms)
        for wid, st, en in (
            ("train_r1", "2020-07-01 00:00:00Z", "2021-12-24 23:00:00Z"),
            ("train_r2", "2020-07-01 00:00:00Z", "2022-12-24 23:00:00Z"),
            ("train_r3", "2020-07-01 00:00:00Z", "2023-12-24 23:00:00Z"),
            ("full_dev", "2020-07-01 00:00:00Z", "2024-12-31 23:00:00Z"),
        ):
            q25, q75 = q_map[wid]["q25"], q_map[wid]["q75"]
            for c, e, v in arms:
                jobs.append((wid, st, en, c, e, v, q25, q75, False))
        # Test years (2022->uses r1 quantiles, 2023->uses r2 quantiles, 2024->uses r3 quantiles)
        for yr, twid in (("2022", "train_r1"), ("2023", "train_r2"), ("2024", "train_r3")):
            q25, q75 = q_map[twid]["q25"], q_map[twid]["q75"]
            for c, e, v in arms:
                jobs.append((f"test_{yr}", f"{yr}-01-01 00:00:00Z", f"{yr}-12-31 23:00:00Z", c, e, v, q25, q75, True))
        print(f"Dispatching {len(jobs)} walk-forward jobs via .starmap()...", flush=True)
        res_list = list(run_v3_job.starmap(jobs))
        (out_dir / "walkforward_raw_results.json").write_text(json.dumps({"fund_mag_quantiles": q_map, "jobs": res_list}), encoding="utf-8")
        print(f"Saved {len(res_list)} jobs to walkforward_raw_results.json", flush=True)
    elif stage == "ex_best_coin":
        payload = json.loads((out_dir / "ex_best_coin_input.json").read_text(encoding="utf-8"))
        res = run_ex_best_coin_v3.remote(payload["test_arm_by_year"], payload["best_sym"])
        (out_dir / "ex_best_coin_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(json.dumps(res, indent=2))
    elif stage == "nautilus":
        res = run_nautilus_candidate.remote(candidate)
        (out_dir / "nautilus_candidate_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(json.dumps(res, indent=2))
    else:
        raise ValueError(f"Unknown stage: {stage!r}")
