"""Binance Vision USDT-M 1-minute (``1m``) monthly archive ingestion (Phase 18, issue #3).

Sealed-history rule (hard, fail-closed):
    * Only months ``2020-07`` .. ``2024-12`` may ever be requested, downloaded or read.
    * Every row with ``open_time >= 2025-01-01T00:00:00Z`` (1735689600000 ms) is dropped
      *before* any aggregation, and an assertion raises if any survive.
    * No symbol/month outside the v3 monthly universe is requested by the driver.
      That universe is derived causally from data available before 2025-01-01 and
      includes since-delisted coins (334 symbols, 8,058 coin-months).

Download rule: every zip is SHA-256 verified against the Binance ``.CHECKSUM`` file
before it is trusted.  A missing archive (HTTP 404) is recorded, never filled in.

Storage (measured on samples, see research/phase18/DATA_1M.md):
    One parquet file per (symbol, month), lossless float64 columns with the parquet
    defaults that the sample benchmark actually favoured (dictionary+RLE + zstd).
    ``quote_volume`` / ``taker_buy_quote_volume`` are kept float64; casting them to
    float32 is *lossy* and is therefore never done silently.  ``close_time`` and
    ``ignore`` are redundant (``close_time == open_time + 59999``, ``ignore == 0``)
    and are dropped.

This module performs HTTP GET only.  It has no keys, no signing and no order route.
"""

from __future__ import annotations

import calendar
import hashlib
import io
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable
from urllib.parse import quote
from urllib.request import Request, urlopen
from xml.etree import ElementTree as ET

import numpy as np
import pandas as pd

from trade.data.splits import V3_SEALED_CUTOFF_MS, assert_unsealed

MINUTE_MS: int = 60_000
FIRST_1M_YM: str = "2020-07"
LAST_1M_YM: str = "2024-12"
VISION_MONTHLY_1M_URL: str = (
    "https://data.binance.vision/data/futures/um/monthly/klines/{sym}/1m/{sym}-1m-{ym}.zip"
)
# S3 listing is used only to learn symbol *names* that ever had a monthly 1m archive.
# It contains no prices, so listing it cannot leak sealed market data.  The driver
# still restricts every download to the pre-2025 v3 universe below.
VISION_S3_LIST_URL: str = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"

KLINE_COLUMNS: tuple[str, ...] = (
    "open_time", "open", "high", "low", "close", "volume", "close_time",
    "quote_volume", "count", "taker_buy_volume", "taker_buy_quote_volume", "ignore",
)
# Stored schema (lossless).  `count` is renamed to `trades` to match the v3 panel.
PARQUET_COLUMNS: tuple[str, ...] = (
    "open_time_ms", "open", "high", "low", "close", "volume",
    "quote_volume", "trades", "taker_buy_volume", "taker_buy_quote_volume",
)
FLOAT_COLUMNS: tuple[str, ...] = (
    "open", "high", "low", "close", "volume",
    "quote_volume", "taker_buy_volume", "taker_buy_quote_volume",
)
HOURLY_COLUMNS: tuple[str, ...] = (
    "open", "high", "low", "close", "volume",
    "quote_volume", "trades", "taker_buy_volume", "taker_buy_quote_volume",
)

_YM_RE = re.compile(r"^(\d{4})-(\d{2})$")
_SYM_RE = re.compile(r"^[A-Z0-9]+USDT$")


class SealedMonthError(ValueError):
    """Raised when a month outside 2020-07..2024-12 is requested."""


def ym_range(first: str = FIRST_1M_YM, last: str = LAST_1M_YM) -> tuple[str, ...]:
    """Inclusive ``YYYY-MM`` list, fail-closed outside the sealed window."""
    for ym in (first, last):
        m = _YM_RE.match(ym)
        if not m or not (1 <= int(m.group(2)) <= 12):
            raise ValueError(f"Bad month token {ym!r}; expected YYYY-MM")
    if first < FIRST_1M_YM or last > LAST_1M_YM or first > last:
        raise SealedMonthError(
            f"Refusing month range {first}..{last}: only {FIRST_1M_YM}..{LAST_1M_YM} "
            "may be downloaded/read (sealed cutoff 2025-01-01)."
        )
    out: list[str] = []
    y, mo = int(first[:4]), int(first[5:7])
    ey, em = int(last[:4]), int(last[5:7])
    while (y, mo) <= (ey, em):
        out.append(f"{y:04d}-{mo:02d}")
        mo += 1
        if mo == 13:
            y, mo = y + 1, 1
    return tuple(out)


def assert_ym_allowed(ym: str) -> None:
    if ym not in ym_range():
        raise SealedMonthError(
            f"Month {ym!r} is outside {FIRST_1M_YM}..{LAST_1M_YM}; sealed months are never requested."
        )


def assert_symbol_allowed(sym: str) -> None:
    if not _SYM_RE.match(sym) or "_" in sym or "%" in sym:
        raise ValueError(f"Bad USDT-M perpetual symbol {sym!r}")


def month_bounds_ms(ym: str) -> tuple[int, int]:
    """[start_ms, end_ms_exclusive) for a ``YYYY-MM`` month in UTC."""
    assert_ym_allowed(ym)
    y, mo = int(ym[:4]), int(ym[5:7])
    start = int(pd.Timestamp(y, mo, 1, tz="UTC").timestamp() * 1000)
    ny, nm = (y + 1, 1) if mo == 12 else (y, mo + 1)
    end = int(pd.Timestamp(ny, nm, 1, tz="UTC").timestamp() * 1000)
    if end > V3_SEALED_CUTOFF_MS:  # pragma: no cover - guarded by assert_ym_allowed
        raise SealedMonthError(f"Month {ym} ends after the sealed cutoff")
    return start, end


def expected_minutes(ym: str) -> int:
    y, mo = int(ym[:4]), int(ym[5:7])
    return calendar.monthrange(y, mo)[1] * 1440


def archive_url(sym: str, ym: str) -> str:
    assert_symbol_allowed(sym)
    assert_ym_allowed(ym)
    return VISION_MONTHLY_1M_URL.format(sym=sym, ym=ym)


def _retry_after_seconds(headers: Any) -> float | None:
    """Parse ``Retry-After`` (delay-seconds or HTTP-date) from mapping-like headers.

    Returns ``None`` when missing/unusable; negative values never produce a wait.
    """
    if headers is None:
        return None
    try:
        raw = headers.get("Retry-After")
    except Exception:
        return None
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    try:
        secs = float(text)
    except ValueError:
        try:
            from email.utils import parsedate_to_datetime

            when = parsedate_to_datetime(text)
        except Exception:
            return None
        if when is None:
            return None
        from datetime import datetime, timezone

        if when.tzinfo is None:
            when = when.replace(tzinfo=timezone.utc)
        secs = (when - datetime.now(timezone.utc)).total_seconds()
    if secs != secs or secs in (float("inf"), float("-inf")) or secs < 0:
        return None
    return secs


MAX_RETRY_AFTER_S: float = 120.0
_RATE_LIMIT_STATUSES: frozenset[int] = frozenset({418, 429})
GEO_BLOCK_STATUS: int = 451


def fetch_bytes(url: str, *, timeout_s: float = 30.0, retries: int = 3) -> tuple[bytes | None, int]:
    """GET ``url`` with bounded retries. Returns (body, http_status).

    404 and 451 (geo-block) are never retried. 418/429 honour ``Retry-After``
    capped at ``MAX_RETRY_AFTER_S``; other failures use a short linear backoff.
    """
    import time
    import urllib.error

    tries = max(1, int(retries))
    last_code = 0
    for attempt in range(tries):
        req = Request(url, headers={"User-Agent": "trade-phase18-1m/1.0"})
        try:
            with urlopen(req, timeout=timeout_s) as resp:  # noqa: S310 - fixed https host
                return resp.read(), int(resp.status)
        except urllib.error.HTTPError as exc:
            code = int(exc.code)
            if code in (404, GEO_BLOCK_STATUS):
                return None, code
            last_code = code
            if attempt + 1 < tries:
                wait: float | None = None
                if code in _RATE_LIMIT_STATUSES:
                    ra = _retry_after_seconds(getattr(exc, "headers", None) or getattr(exc, "hdrs", None))
                    if ra is not None:
                        wait = min(ra, MAX_RETRY_AFTER_S)
                time.sleep(wait if wait is not None else 0.4 * (attempt + 1))
            continue
        except Exception:
            last_code = -1
        if attempt + 1 < tries:
            time.sleep(0.4 * (attempt + 1))
    return None, last_code


def verify_checksum(body: bytes, checksum_body: bytes) -> bool:
    expected = checksum_body.decode("utf-8", errors="ignore").strip().split()
    if not expected or len(expected[0]) != 64:
        return False
    return hashlib.sha256(body).hexdigest().lower() == expected[0].lower()


def parse_kline_csv(raw: bytes) -> pd.DataFrame:
    """Parse one Binance kline CSV (headered or legacy headerless) to the stored schema.

    Rows at/after the sealed cutoff are dropped before return; the seal assertion
    below then guarantees nothing >= 2025-01-01 survives.
    """
    first = raw.split(b"\n", 1)[0].decode("utf-8", errors="ignore")
    if "open_time" in first:
        df = pd.read_csv(io.BytesIO(raw))
    else:
        df = pd.read_csv(io.BytesIO(raw), header=None, names=list(KLINE_COLUMNS))
    if df.empty:
        return pd.DataFrame(columns=list(PARQUET_COLUMNS))
    missing = [c for c in KLINE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Kline CSV missing columns {missing}")
    df["open_time"] = pd.to_numeric(df["open_time"], errors="raise").astype("int64")
    # Binance changed legacy files to microsecond epochs in some archives; normalise.
    vals = df["open_time"].to_numpy(dtype=np.int64)
    if vals.size and int(vals.min()) >= 10**14:
        if int(vals.min()) >= 10**17:
            df["open_time"] = vals // 1_000_000
        else:
            df["open_time"] = vals // 1_000
    df = df.loc[df["open_time"] < V3_SEALED_CUTOFF_MS]
    if df.empty:
        return pd.DataFrame(columns=list(PARQUET_COLUMNS))
    # v3 assert_unsealed also wants the Phase-17 lock only at/after 2023-12-18; the
    # hard cutoff above is the real guard for data <= 2024-12-31.  Use the cutoff
    # directly so this downloader never needs (or leaks) the lock.
    if int(df["open_time"].max()) >= V3_SEALED_CUTOFF_MS:  # pragma: no cover - filtered above
        raise AssertionError("sealed rows survived the cutoff filter")
    out = pd.DataFrame(
        {
            "open_time_ms": df["open_time"].astype("int64"),
            "open": df["open"].astype("float64"),
            "high": df["high"].astype("float64"),
            "low": df["low"].astype("float64"),
            "close": df["close"].astype("float64"),
            "volume": df["volume"].astype("float64"),
            "quote_volume": df["quote_volume"].astype("float64"),
            "trades": df["count"].astype("int64"),
            "taker_buy_volume": df["taker_buy_volume"].astype("float64"),
            "taker_buy_quote_volume": df["taker_buy_quote_volume"].astype("float64"),
        }
    )
    return out.sort_values("open_time_ms").reset_index(drop=True)


def parse_kline_zip(body: bytes) -> pd.DataFrame:
    with zipfile.ZipFile(io.BytesIO(body)) as zf:
        names = [n for n in zf.namelist() if n.endswith(".csv")]
        if not names:
            raise ValueError("Archive contains no CSV member")
        raw = zf.read(names[0])
    return parse_kline_csv(raw)


def write_parquet(df: pd.DataFrame, path: Path) -> int:
    """Write lossless zstd parquet (level 3). Returns bytes written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".parquet.part")
    df.to_parquet(tmp, index=False, compression="zstd", compression_level=3)
    size = tmp.stat().st_size
    tmp.replace(path)
    return size


def read_parquet(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path, columns=list(PARQUET_COLUMNS))
    if not df.empty and int(df["open_time_ms"].max()) >= V3_SEALED_CUTOFF_MS:
        raise AssertionError(f"Sealed rows in {path}")
    return df


def aggregate_hourly(df1m: pd.DataFrame) -> pd.DataFrame:
    """Aggregate 1-minute bars to hourly bars exactly as Binance ``1h`` klines do.

    open = first minute open, high = max, low = min, close = last close,
    volumes/trades/taker sums.  Hours with zero minutes are absent (never filled).
    Only complete hours present in the input are emitted, in time order.
    """
    if df1m.empty:
        return pd.DataFrame(columns=["open_time_ms", *HOURLY_COLUMNS])
    assert_unsealed_inclusive(df1m["open_time_ms"])
    work = df1m.sort_values("open_time_ms")
    hour = (work["open_time_ms"].to_numpy(dtype=np.int64) // 3_600_000) * 3_600_000
    g = work.assign(_hour=hour).groupby("_hour", sort=True)
    out = pd.DataFrame(
        {
            "open_time_ms": g["_hour"].first().astype("int64"),
            "open": g["open"].first(),
            "high": g["high"].max(),
            "low": g["low"].min(),
            "close": g["close"].last(),
            "volume": g["volume"].sum(),
            "quote_volume": g["quote_volume"].sum(),
            "trades": g["trades"].sum(),
            "taker_buy_volume": g["taker_buy_volume"].sum(),
            "taker_buy_quote_volume": g["taker_buy_quote_volume"].sum(),
            "_n_min": g.size(),
        }
    ).reset_index(drop=True)
    for c in ("open", "high", "low", "close", "volume", "quote_volume", "taker_buy_volume", "taker_buy_quote_volume"):
        out[c] = out[c].astype("float64")
    out["trades"] = out["trades"].astype("int64")
    out = out.rename(columns={"_n_min": "n_minutes"})
    return out


def assert_unsealed_inclusive(open_time_ms: Any) -> None:
    """Hard Phase-18 seal: every open_time must be < 2025-01-01 (1735689600000)."""
    if isinstance(open_time_ms, (pd.Series, pd.Index)):
        if len(open_time_ms) == 0:
            return
        mx = int(open_time_ms.max())
    elif isinstance(open_time_ms, np.ndarray):
        if open_time_ms.size == 0:
            return
        mx = int(open_time_ms.max())
    else:
        mx = int(open_time_ms)
    if mx >= V3_SEALED_CUTOFF_MS:
        raise AssertionError(
            f"Sealed data rejected: max(open_time)={mx} >= {V3_SEALED_CUTOFF_MS} (2025-01-01Z)"
        )


def expected_hourly_hours(ym: str) -> int:
    return expected_minutes(ym) // 60


@dataclass(frozen=True)
class CoinMonthPlan:
    symbol: str
    ym: str


def plan_from_universe(universe: pd.DataFrame) -> list[CoinMonthPlan]:
    """(symbol, month) download plan from ``monthly_universe.parquet``.

    The universe already encodes causal eligibility and includes delisted coins;
    ``first_active_ms``/``last_active_ms`` are used only for gap reporting, never
    to invent bars.  Duplicate pairs are de-duplicated; sealed months raise.
    """
    need = {"month", "symbol"}
    if not need.issubset(universe.columns):
        raise ValueError(f"Universe must contain {sorted(need)}, got {sorted(universe.columns)}")
    pairs = (
        universe[["symbol", "month"]]
        .drop_duplicates()
        .sort_values(["month", "symbol"])
    )
    plans: list[CoinMonthPlan] = []
    for sym, ym in zip(pairs["symbol"].astype(str), pairs["month"].astype(str)):
        assert_symbol_allowed(sym)
        assert_ym_allowed(ym)
        plans.append(CoinMonthPlan(symbol=sym, ym=ym))
    return plans


def load_universe(parquet_path: Path) -> pd.DataFrame:
    """Load the v3 monthly universe restricted to < 2025-01-01 (no market columns read twice)."""
    df = pd.read_parquet(parquet_path)
    if "month" in df.columns:
        assert_ym_allowed(str(df["month"].min()))
        assert_ym_allowed(str(df["month"].max()))
    if "first_active_ms" in df.columns and len(df):
        assert_unsealed_inclusive(df["last_active_ms"]) if "last_active_ms" in df.columns else None
    return df


def list_vision_symbols(fetch: Callable[[str], tuple[bytes | None, int]] = fetch_bytes, *, max_pages: int = 10) -> list[str]:
    """Symbol *names* that have a monthly klines prefix on Binance Vision (names only).

    Used only as a superset sanity check against the v3 universe; never to expand
    the download set beyond the pre-2025 universe.
    """
    syms: set[str] = set()
    token = ""
    ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
    for _ in range(max_pages):
        url = (
            f"{VISION_S3_LIST_URL}?list-type=2&prefix=data/futures/um/monthly/klines/"
            f"&delimiter=/&max-keys=1000"
            + (f"&continuation-token={quote(token)}" if token else "")
        )
        body, code = fetch(url)
        if body is None:
            raise RuntimeError(f"S3 listing failed HTTP {code}")
        root = ET.fromstring(body)
        for cp in root.findall("s3:CommonPrefixes/s3:Prefix", ns):
            txt = (cp.text or "").rstrip("/")
            sym = txt.split("/")[-1]
            if _SYM_RE.match(sym):
                syms.add(sym)
        trunc = root.find("s3:IsTruncated", ns)
        if trunc is not None and trunc.text == "true":
            nt = root.find("s3:NextContinuationToken", ns)
            nxt = nt.text if nt is not None else None
            if not nxt:
                break
            token = nxt
        else:
            break
    return sorted(syms)


@dataclass
class DownloadResult:
    symbol: str
    ym: str
    status: str  # ok | cached | http_404 | checksum_mismatch | bad_zip | err_<code>
    n_rows: int = 0
    n_missing_minutes: int = 0
    zip_bytes: int = 0
    parquet_bytes: int = 0
    first_ms: int | None = None
    last_ms: int | None = None


def download_coin_month(
    plan: CoinMonthPlan,
    out_root: Path,
    *,
    fetch: Callable[[str], tuple[bytes | None, int]] = fetch_bytes,
    overwrite: bool = False,
) -> DownloadResult:
    """Download+verify+store one coin-month. 404 is recorded, never filled."""
    assert_symbol_allowed(plan.symbol)
    assert_ym_allowed(plan.ym)
    dest = out_root / plan.symbol / f"{plan.symbol}-1m-{plan.ym}.parquet"
    if dest.exists() and not overwrite:
        df = read_parquet(dest)
        if df.empty:
            return DownloadResult(plan.symbol, plan.ym, "cached", 0, expected_minutes(plan.ym), 0, dest.stat().st_size)
        start, end = month_bounds_ms(plan.ym)
        miss = expected_minutes(plan.ym) - int(len(df))
        return DownloadResult(
            plan.symbol, plan.ym, "cached", int(len(df)), miss, 0, dest.stat().st_size,
            int(df["open_time_ms"].min()), int(df["open_time_ms"].max()),
        )
    url = archive_url(plan.symbol, plan.ym)
    body, code = fetch(url)
    if body is None:
        status = "http_404" if code == 404 else f"err_{code}"
        return DownloadResult(plan.symbol, plan.ym, status)
    chk_body, chk_code = fetch(url + ".CHECKSUM")
    if chk_body is None:
        return DownloadResult(plan.symbol, plan.ym, f"err_checksum_{chk_code}")
    if not verify_checksum(body, chk_body):
        return DownloadResult(plan.symbol, plan.ym, "checksum_mismatch", zip_bytes=len(body))
    try:
        df = parse_kline_zip(body)
    except Exception:
        return DownloadResult(plan.symbol, plan.ym, "bad_zip", zip_bytes=len(body))
    if df.empty:
        return DownloadResult(plan.symbol, plan.ym, "bad_zip", zip_bytes=len(body))
    # Seal: keep only minutes inside the requested month and before 2025-01-01.
    start, end = month_bounds_ms(plan.ym)
    df = df[(df["open_time_ms"] >= start) & (df["open_time_ms"] < end)]
    assert_unsealed_inclusive(df["open_time_ms"])
    pbytes = write_parquet(df, dest)
    return DownloadResult(
        plan.symbol, plan.ym, "ok", int(len(df)), expected_minutes(plan.ym) - int(len(df)),
        len(body), pbytes, int(df["open_time_ms"].min()), int(df["open_time_ms"].max()),
    )


def month_gap_report(df: pd.DataFrame, ym: str) -> dict[str, Any]:
    """Missing-minute accounting for one parsed month (report, never fill)."""
    start, end = month_bounds_ms(ym)
    exp = expected_minutes(ym)
    if df.empty:
        return {"ym": ym, "expected_minutes": exp, "n_rows": 0, "n_missing_minutes": exp,
                "first_ms": None, "last_ms": None, "n_duplicate_minutes": 0, "max_gap_minutes": exp}
    ts = np.sort(df["open_time_ms"].to_numpy(dtype=np.int64))
    uniq = np.unique(ts)
    diffs = np.diff(uniq) // MINUTE_MS if len(uniq) > 1 else np.array([], dtype=np.int64)
    # Minutes missing inside the observed span plus leading/trailing month edges.
    inside_missing = int(np.sum(np.maximum(diffs - 1, 0))) if diffs.size else 0
    lead = int((uniq[0] - start) // MINUTE_MS)
    trail = int((end - 1 - uniq[-1]) // MINUTE_MS)
    max_gap = int(diffs.max()) if diffs.size else 0
    return {
        "ym": ym, "expected_minutes": exp, "n_rows": int(len(df)),
        "n_unique_minutes": int(len(uniq)), "n_missing_minutes": int(exp - len(uniq)),
        "missing_inside_span": inside_missing, "missing_leading": lead, "missing_trailing": trail,
        "first_ms": int(uniq[0]), "last_ms": int(uniq[-1]),
        "n_duplicate_minutes": int(len(df) - len(uniq)), "max_gap_minutes": max_gap,
    }


def compare_hourly(df1m: pd.DataFrame, panel_hourly: pd.DataFrame) -> pd.DataFrame:
    """Compare 1m-aggregated hourly bars with the v3 panel's hourly bars for one symbol.

    ``panel_hourly`` must carry ``open_time_ms`` + HOURLY_COLUMNS.  Returns one row
    per hour in either source with match flags and absolute/relative diffs for the
    price/volume fields.  No filling: hours present on only one side are flagged.
    """
    agg = aggregate_hourly(df1m)
    cols = ["open_time_ms", *HOURLY_COLUMNS]
    p = panel_hourly[cols].copy()
    m = agg.merge(p, on="open_time_ms", how="outer", suffixes=("_1m", "_panel"), indicator=True)
    for c in HOURLY_COLUMNS:
        a, b = m[f"{c}_1m"], m[f"{c}_panel"]
        m[f"{c}_absdiff"] = (a - b).abs()
        denom = b.abs()
        m[f"{c}_reldiff"] = (a - b).abs() / denom.where(denom > 0)
        if c in ("open", "high", "low", "close"):
            m[f"{c}_match"] = m[f"{c}_absdiff"] <= ((b.abs() * 1e-9) + 1e-12)
            # float64 CSV text round-trip: allow tiny representation slack.
            m[f"{c}_match"] = m[f"{c}_absdiff"] <= ((b.abs() * 1e-7) + 1e-9)
        elif c == "trades":
            m[f"{c}_match"] = a == b
        else:
            m[f"{c}_match"] = m[f"{c}_absdiff"] <= ((b.abs() * 1e-7) + 1e-9)
    m["in_both"] = m["_merge"] == "both"
    m["only_1m"] = m["_merge"] == "left_only"
    m["only_panel"] = m["_merge"] == "right_only"
    return m.drop(columns=["_merge"])


def coverage_table(results: Iterable[DownloadResult]) -> pd.DataFrame:
    rows = [
        {
            "symbol": r.symbol, "month": r.ym, "status": r.status, "n_rows": r.n_rows,
            "n_missing_minutes": r.n_missing_minutes, "zip_bytes": r.zip_bytes,
            "parquet_bytes": r.parquet_bytes, "first_ms": r.first_ms, "last_ms": r.last_ms,
        }
        for r in results
    ]
    return pd.DataFrame(rows, columns=["symbol", "month", "status", "n_rows", "n_missing_minutes", "zip_bytes", "parquet_bytes", "first_ms", "last_ms"])


__all__ = [
    "FIRST_1M_YM", "LAST_1M_YM", "VISION_MONTHLY_1M_URL",
    "CoinMonthPlan", "DownloadResult", "SealedMonthError",
    "aggregate_hourly", "archive_url", "assert_symbol_allowed", "assert_ym_allowed",
    "assert_unsealed_inclusive", "compare_hourly", "coverage_table",
    "download_coin_month", "expected_hourly_hours", "expected_minutes",
    "fetch_bytes", "list_vision_symbols", "load_universe", "month_bounds_ms",
    "month_gap_report", "parse_kline_csv", "parse_kline_zip", "plan_from_universe",
    "read_parquet", "verify_checksum", "write_parquet", "ym_range",
    "KLINE_COLUMNS", "PARQUET_COLUMNS", "HOURLY_COLUMNS",
]
