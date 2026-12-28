"""Binance Vision USDT-M ``daily/metrics`` 5-minute open interest & long/short ratios.

Phase 18, issue #5.  Public archive only: HTTP GET, zero API keys, zero signing,
zero order route, zero exchange write of any kind.

Archive
-------
One zip per (symbol, UTC day)::

    https://data.binance.vision/data/futures/um/daily/metrics/<SYM>/<SYM>-metrics-<YYYY-MM-DD>.zip

Each zip holds one CSV with a header and up to 288 rows (one per 5-minute slot,
rows arrive in *shuffled* order)::

    create_time, symbol,
    sum_open_interest, sum_open_interest_value,
    count_toptrader_long_short_ratio, sum_toptrader_long_short_ratio,
    count_long_short_ratio, sum_taker_long_short_vol_ratio

Measured archive coverage (S3 listing only: object names + sizes, never the
sealed period): 333 of the 334 v3-universe symbols have metrics files,
2020-09-01 .. 2024-12-31.  Only ``BTCUSDT`` starts before 2021-12
(2020-09-01).  134 symbols start in 2021-12 (130 of them on 2021-12-01) and the
rest later.  See ``research/phase18/DATA_OI.md`` for the full coin x month table.

Three hard rules are implemented here
-------------------------------------
1. Seal.  Any date >= ``2025-01-01`` is refused *before* a URL or file path is
   built (``SealedDateError``); listing prefixes cannot name a year >= 2025;
   parsed rows at/after the cutoff are dropped and then asserted absent.  Only
   ``2020-01-01 .. 2024-12-31`` is reachable.
2. Publication lag.  A snapshot stamped ``create_time = c`` is assumed to be
   published at ``c + PUBLICATION_LAG_MS``: one full 5-minute step (300 s).
   ``align_to_grid`` rejects any lag below one step, so a value can never be
   used at its own timestamp -- the decision grid point ``t`` only sees the
   snapshot stamped ``t - lag``.  No forward fill and no interpolation: a
   missing snapshot leaves NaN and ``missing=True``.
3. Missing is not zero.  Two kinds of missing exist and both keep NaN in the
   value columns, never 0:
     * missing slot: no archived row for that 5-minute step ->
       ``present=False, missing=True, n_values=0``;
     * empty CSV field (``""``) inside an archived row -> NaN in that value
       column, ``present=True`` and ``n_values < 6``.
   An explicit ``0E-8`` / ``0E-16`` in the archive is real data and stays 0.0.

Storage
-------
Lossless float64 parquet per (symbol, month), outside the repo by default:
``<out>/<SYM>/<SYM>-metrics-<YYYY-MM>.parquet`` holding ``create_time_ms``
(int64) + the six value columns (zstd-3).  The ratio columns really carry full
float64 precision in the archive (up to 17 significant decimals, e.g.
``2.2931596091205213``), so float32 or fixed-point integer packing would be
lossy and is not done.  A month with no archived day writes no parquet file,
only a coverage row with ``status="empty"``.  Missing slots are *not* stored:
the dense 5-minute grid is reconstructed by ``align_to_grid``.
"""

from __future__ import annotations

import calendar
import hashlib
import io
import json
import re
import time
import zipfile
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import date as _date
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

from trade.data.splits import V3_SEALED_CUTOFF_MS

# ---- time constants -------------------------------------------------------
METRICS_STEP_MS: int = 300_000  # 5 minutes
EXPECTED_SLOTS_PER_DAY: int = 288  # 24 h * 12 five-minute slots
PUBLICATION_LAG_STEPS: int = 1  # minimum admitted by the issue
PUBLICATION_LAG_MS: int = PUBLICATION_LAG_STEPS * METRICS_STEP_MS  # 300 s

# ---- seal / window --------------------------------------------------------
SEALED_CUTOFF_MS: int = int(V3_SEALED_CUTOFF_MS)  # 2025-01-01T00:00:00Z
SEALED_CUTOFF_DATE: str = "2025-01-01"
SEALED_CUTOFF_YM: str = "2025-01"
FIRST_ALLOWED_DATE: str = "2020-01-01"
LAST_ALLOWED_DATE: str = "2024-12-31"
FIRST_ALLOWED_YM: str = "2020-01"
LAST_ALLOWED_YM: str = "2024-12"

# Phase-18 walk-forward rounds that can use this branch at all: round 2 tests
# 2023 (train < 2022-12-25) and round 3 tests 2024 (train < 2023-12-25).  Round 1
# tests 2022 with training that ends 2021-12-24, when only BTCUSDT has OI
# history (480 days; the other 125 symbols <= 24 days) -> 2022 is not testable
# for this branch.  2025+ is sealed.
TESTABLE_YEARS: tuple[int, ...] = (2023, 2024)

# ---- archive locations ----------------------------------------------------
VISION_DAILY_METRICS_URL: str = (
    "https://data.binance.vision/data/futures/um/daily/metrics/{sym}/{sym}-metrics-{date}.zip"
)
VISION_S3_BASE: str = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
VISION_S3_METRICS_PREFIX: str = "data/futures/um/daily/metrics/"
_S3_NS: dict[str, str] = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}

# ---- schema ---------------------------------------------------------------
RAW_COLUMNS: tuple[str, ...] = (
    "create_time",
    "symbol",
    "sum_open_interest",
    "sum_open_interest_value",
    "count_toptrader_long_short_ratio",
    "sum_toptrader_long_short_ratio",
    "count_long_short_ratio",
    "sum_taker_long_short_vol_ratio",
)
VALUE_COLUMNS: tuple[str, ...] = RAW_COLUMNS[2:]
STORED_COLUMNS: tuple[str, ...] = ("create_time_ms", *VALUE_COLUMNS)
GRID_COLUMNS: tuple[str, ...] = (
    "ts_ms",
    "obs_time_ms",
    "present",
    "missing",
    "n_values",
    *VALUE_COLUMNS,
)

_DATE_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})$")
_YM_RE = re.compile(r"^(\d{4})-(\d{2})$")
_SYM_RE = re.compile(r"^[A-Z0-9]+USDT$")
_LISTING_YEAR_RE = re.compile(r"metrics-(\d{4})")

FetchFn = Callable[[str], tuple[bytes | None, int]]


class SealedDateError(ValueError):
    """Raised for any date/month at or after 2025-01-01 (or before the 2020 window)."""


class MetricsSchemaError(ValueError):
    """Raised when an archive CSV/zip does not match the documented metrics schema."""


# ---- date helpers (fail closed) -------------------------------------------


def _assert_symbol(symbol: str) -> str:
    s = str(symbol)
    if not _SYM_RE.match(s):
        raise ValueError(f"Bad USDT-M perpetual symbol {symbol!r}")
    return s


def assert_date_allowed(date: str) -> str:
    """Validate ``YYYY-MM-DD`` and refuse anything >= 2025-01-01 or < 2020-01-01."""
    m = _DATE_RE.match(str(date))
    if not m:
        raise ValueError(f"Bad date token {date!r}; expected YYYY-MM-DD")
    y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
    try:
        _date(y, mo, d)
    except ValueError as exc:
        raise ValueError(f"Invalid calendar date {date!r}: {exc}") from exc
    norm = f"{y:04d}-{mo:02d}-{d:02d}"
    if norm >= SEALED_CUTOFF_DATE:
        raise SealedDateError(
            f"Refusing date {norm}: sealed cutoff is {SEALED_CUTOFF_DATE} "
            "(2025-01-01 and later are never downloaded or read)."
        )
    if norm < FIRST_ALLOWED_DATE:
        raise ValueError(f"Date {norm} is before the allowed window {FIRST_ALLOWED_DATE}..{LAST_ALLOWED_DATE}")
    return norm


def assert_ym_allowed(ym: str) -> str:
    """Validate ``YYYY-MM`` and refuse months >= 2025-01 (fail closed)."""
    m = _YM_RE.match(str(ym))
    if not m:
        raise ValueError(f"Bad month token {ym!r}; expected YYYY-MM")
    y, mo = int(m.group(1)), int(m.group(2))
    if not 1 <= mo <= 12:
        raise ValueError(f"Bad month token {ym!r}; month must be 01..12")
    norm = f"{y:04d}-{mo:02d}"
    if norm >= SEALED_CUTOFF_YM:
        raise SealedDateError(
            f"Refusing month {norm}: sealed cutoff is {SEALED_CUTOFF_DATE} "
            "(2025-01 and later are never downloaded or read)."
        )
    if norm < FIRST_ALLOWED_YM or norm > LAST_ALLOWED_YM:
        raise ValueError(f"Month {norm} is outside the allowed window {FIRST_ALLOWED_YM}..{LAST_ALLOWED_YM}")
    return norm


def assert_year_allowed(year: int) -> int:
    """Validate a calendar year for archive scanning (2020..2024 only)."""
    y = int(year)
    if y >= 2025:
        raise SealedDateError(
            f"Refusing year {y}: sealed cutoff is {SEALED_CUTOFF_DATE} "
            "(2025 and later are never listed, downloaded or read)."
        )
    if y < 2020:
        raise ValueError(f"Year {y} is before the allowed window 2020..2024")
    return y


def month_dates(ym: str) -> tuple[str, ...]:
    """Every UTC calendar date of ``YYYY-MM`` as ``YYYY-MM-DD`` strings."""
    y = assert_ym_allowed(ym)
    year, month = int(y[:4]), int(y[5:7])
    n = calendar.monthrange(year, month)[1]
    return tuple(f"{year:04d}-{month:02d}-{d:02d}" for d in range(1, n + 1))


def date_bounds_ms(date: str) -> tuple[int, int]:
    """``[start_ms, end_ms_exclusive)`` of one UTC day."""
    d = assert_date_allowed(date)
    start = int(pd.Timestamp(d, tz="UTC").value // 1_000_000)
    return start, start + 86_400_000


def month_bounds_ms(ym: str) -> tuple[int, int]:
    """``[start_ms, end_ms_exclusive)`` of one UTC month."""
    y = assert_ym_allowed(ym)
    year, month = int(y[:4]), int(y[5:7])
    start = int(pd.Timestamp(year, month, 1, tz="UTC").value // 1_000_000)
    end = int(pd.Timestamp(year + 1, 1, 1, tz="UTC").value // 1_000_000) if month == 12 else int(
        pd.Timestamp(year, month + 1, 1, tz="UTC").value // 1_000_000
    )
    if end > SEALED_CUTOFF_MS:  # pragma: no cover - guarded by assert_ym_allowed
        raise SealedDateError(f"Month {y} ends after the sealed cutoff")
    return start, end


def archive_url(symbol: str, date: str) -> str:
    """Daily metrics zip URL; refuses sealed dates before building the URL."""
    sym = _assert_symbol(symbol)
    d = assert_date_allowed(date)
    return VISION_DAILY_METRICS_URL.format(sym=sym, date=d)


def scan_prefix(symbol: str, year: int) -> str:
    """S3 listing prefix for one symbol-year.  The year suffix caps every key at that year."""
    sym = _assert_symbol(symbol)
    y = assert_year_allowed(year)
    return f"{VISION_S3_METRICS_PREFIX}{sym}/{sym}-metrics-{y:04d}"


# ---- HTTP (GET only) ------------------------------------------------------


def _retry_after_seconds(headers: Any) -> float | None:
    """Parse ``Retry-After`` (delay-seconds or HTTP-date) from mapping-like headers."""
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
    """GET ``url`` with bounded retries.  Returns ``(body, http_status)``.

    404 and 451 (geo-block) are never retried. 418/429 honour ``Retry-After``
    capped at ``MAX_RETRY_AFTER_S``; other failures use a short linear backoff.
    """
    tries = max(1, int(retries))
    last_code = 0
    for attempt in range(tries):
        req = Request(url, headers={"User-Agent": "trade-phase18-metrics/1.0"})
        try:
            with urlopen(req, timeout=timeout_s) as resp:  # noqa: S310 - fixed https host
                return resp.read(), int(resp.status)
        except HTTPError as exc:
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
    """SHA-256 check against a Binance ``.CHECKSUM`` text (``<hex>  <file>``)."""
    expected = checksum_body.decode("utf-8", errors="ignore").strip().split()
    if not expected or len(expected[0]) != 64:
        return False
    return hashlib.sha256(body).hexdigest().lower() == expected[0].lower()


# ---- parsing --------------------------------------------------------------


def _parse_create_time_ms(values: pd.Series) -> np.ndarray:
    """``YYYY-MM-DD HH:MM:SS`` (UTC) -> epoch milliseconds, resolution-safe for pandas 2/3."""
    ts = pd.to_datetime(values, format="%Y-%m-%d %H:%M:%S", utc=True, errors="raise")
    # Drop the timezone wrapper so np.datetime_data can report the resolution
    # (pandas 3 defaults to microseconds; pandas 2 uses nanoseconds).
    ts = ts.dt.tz_convert("UTC").dt.tz_localize(None)
    unit = np.datetime_data(ts.dtype)[0]
    raw = ts.astype("int64").to_numpy(dtype=np.int64)
    if unit == "s":
        return raw * 1_000
    if unit == "ms":
        return raw
    if unit == "us":
        if np.any(raw % 1_000 != 0):
            raise MetricsSchemaError("create_time carries sub-millisecond precision")
        return raw // 1_000
    if unit == "ns":
        if np.any(raw % 1_000_000 != 0):
            raise MetricsSchemaError("create_time carries sub-millisecond precision")
        return raw // 1_000_000
    raise MetricsSchemaError(f"Unexpected datetime resolution {unit!r}")


def parse_metrics_csv(
    raw: bytes, *, symbol: str | None = None, stats: dict[str, int] | None = None
) -> pd.DataFrame:
    """Parse one metrics CSV to ``create_time_ms`` + the six float64 value columns.

    * rows are sorted by ``create_time`` (the archive ships them shuffled);
    * ``""`` CSV fields become NaN (never 0) while explicit zeros stay 0.0;
    * rows at/after 2025-01-01 are dropped and then asserted absent;
    * exact duplicate rows (archive files before ~2021-09 list every slot twice,
      identical bytes) are dropped and counted in ``stats``; *conflicting*
      duplicate timestamps or a symbol mismatch raise ``MetricsSchemaError``.
    """
    try:
        df = pd.read_csv(io.BytesIO(raw))
    except Exception as exc:  # noqa: BLE001 - surface as schema error
        raise MetricsSchemaError(f"unreadable metrics CSV: {exc}") from exc
    missing = [c for c in RAW_COLUMNS if c not in df.columns]
    if missing:
        raise MetricsSchemaError(f"metrics CSV missing columns {missing}")
    if symbol is not None:
        sym = _assert_symbol(symbol)
        got = df["symbol"].astype(str)
        if len(got) and bool((got != sym).any()):
            bad = sorted(set(got[got != sym].tolist()))[:3]
            raise MetricsSchemaError(f"metrics CSV symbol mismatch: expected {sym}, got {bad}")
    if df.empty:
        if stats is not None:
            stats.update({"n_rows_raw": 0, "n_sealed_rows_dropped": 0, "n_duplicate_rows_removed": 0})
        return pd.DataFrame(
            {
                "create_time_ms": pd.Series(dtype="int64"),
                **{c: pd.Series(dtype="float64") for c in VALUE_COLUMNS},
            }
        )
    ms = _parse_create_time_ms(df["create_time"].astype(str))
    out = pd.DataFrame({"create_time_ms": ms.astype("int64")})
    for c in VALUE_COLUMNS:
        arr = pd.to_numeric(df[c], errors="raise").to_numpy(dtype="float64")
        if np.isinf(arr).any():
            raise MetricsSchemaError(f"infinite values in column {c}")
        out[c] = arr
    n_raw = int(len(out))
    # Seal: rows at/after the cutoff never survive.
    out = out.loc[out["create_time_ms"].to_numpy() < SEALED_CUTOFF_MS].reset_index(drop=True)
    if len(out) and int(out["create_time_ms"].max()) >= SEALED_CUTOFF_MS:  # pragma: no cover
        raise AssertionError("sealed rows survived the cutoff filter")
    n_sealed_dropped = n_raw - int(len(out))
    # Exact duplicate rows exist in early archives (each 5-minute slot listed twice
    # with identical values): drop them, never invent or average.  Conflicting
    # duplicates (same timestamp, different values) are a schema error.
    n_dup_exact = 0
    if len(out):
        first = out.drop_duplicates()
        n_dup_exact = int(len(out) - len(first))
        if n_dup_exact:
            out = first
        if out["create_time_ms"].duplicated().any():
            n_conflict = int(out["create_time_ms"].duplicated().sum())
            raise MetricsSchemaError(f"conflicting duplicate create_time rows in metrics CSV: {n_conflict}")
    out = out.sort_values("create_time_ms", kind="mergesort").reset_index(drop=True)
    if stats is not None:
        stats.update(
            {
                "n_rows_raw": n_raw,
                "n_sealed_rows_dropped": int(n_sealed_dropped),
                "n_duplicate_rows_removed": int(n_dup_exact),
            }
        )
    return out[list(STORED_COLUMNS)]


def parse_metrics_zip(
    body: bytes,
    *,
    symbol: str | None = None,
    date: str | None = None,
    stats: dict[str, int] | None = None,
) -> pd.DataFrame:
    """Parse a daily metrics zip (single CSV member) and enforce the day window."""
    try:
        with zipfile.ZipFile(io.BytesIO(body)) as zf:
            names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
            if len(names) != 1:
                raise MetricsSchemaError(f"metrics zip must hold exactly one CSV member, got {names}")
            raw = zf.read(names[0])
    except zipfile.BadZipFile as exc:
        raise MetricsSchemaError(f"bad metrics zip: {exc}") from exc
    df = parse_metrics_csv(raw, symbol=symbol, stats=stats)
    if date is not None:
        d = assert_date_allowed(date)
        lo, hi = date_bounds_ms(d)
        if len(df):
            outside = int(((df["create_time_ms"] < lo) | (df["create_time_ms"] >= hi)).sum())
            if outside:
                raise MetricsSchemaError(f"{outside} rows dated outside {d} inside the daily archive")
    return df


# ---- storage (parquet per symbol-month) -----------------------------------


def month_parquet_path(out_root: Path | str, symbol: str, ym: str) -> Path:
    sym = _assert_symbol(symbol)
    y = assert_ym_allowed(ym)  # refuses 2025-01+ before any path exists
    return Path(out_root) / sym / f"{sym}-metrics-{y}.parquet"


def month_meta_path(out_root: Path | str, symbol: str, ym: str) -> Path:
    """Sidecar JSON with the measured status/counters of one symbol-month (cache audit)."""
    sym = _assert_symbol(symbol)
    y = assert_ym_allowed(ym)
    return Path(out_root) / sym / f"{sym}-metrics-{y}.meta.json"


def _write_month_meta(path: Path, res: MonthResult) -> None:
    payload = {
        "symbol": res.symbol,
        "month": res.ym,
        "status": res.status,
        "days_in_month": res.days_in_month,
        "days_ok": res.days_ok,
        "days_http_404": res.days_http_404,
        "days_error": res.days_error,
        "n_rows": res.n_rows,
        "expected_rows": res.expected_rows,
        "n_missing_rows": res.n_missing_rows,
        "n_field_missing": dict(res.n_field_missing),
        "n_zero_values": res.n_zero_values,
        "n_duplicate_rows_removed": res.n_duplicate_rows_removed,
        "n_sealed_rows_dropped": res.n_sealed_rows_dropped,
        "parquet_bytes": res.parquet_bytes,
        "first_ms": res.first_ms,
        "last_ms": res.last_ms,
        "day_status": dict(res.day_status),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.part")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def _read_month_meta(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_parquet(df: pd.DataFrame, path: Path) -> int:
    """Write lossless zstd-3 parquet atomically; returns bytes written."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".parquet.part")
    df.to_parquet(tmp, index=False, compression="zstd", compression_level=3)
    size = int(tmp.stat().st_size)
    tmp.replace(path)
    return size


def read_month(out_root: Path | str, symbol: str, ym: str) -> pd.DataFrame:
    """Read one stored symbol-month parquet; refuses sealed months and sealed rows."""
    path = month_parquet_path(out_root, symbol, ym)
    if not path.exists():
        raise FileNotFoundError(f"No stored metrics month: {path}")
    df = pd.read_parquet(path, columns=list(STORED_COLUMNS))
    if len(df):
        if int(df["create_time_ms"].max()) >= SEALED_CUTOFF_MS:
            raise AssertionError(f"Sealed rows in {path}")
        lo, hi = month_bounds_ms(ym)
        if int(df["create_time_ms"].min()) < lo or int(df["create_time_ms"].max()) >= hi:
            raise AssertionError(f"Rows outside {ym} in {path}")
    return df


# ---- download -------------------------------------------------------------


@dataclass
class MonthResult:
    """Outcome of one (symbol, month): downloaded, cached, partial or empty."""

    symbol: str
    ym: str
    status: str  # ok | cached | partial | empty
    days_in_month: int
    days_ok: int = 0
    days_http_404: int = 0
    days_error: int = 0
    n_rows: int = 0
    expected_rows: int = 0
    n_missing_rows: int = 0
    n_field_missing: dict[str, int] = field(default_factory=dict)
    n_zero_values: int = 0
    n_duplicate_rows_removed: int = 0
    n_sealed_rows_dropped: int = 0
    parquet_bytes: int = 0
    first_ms: int | None = None
    last_ms: int | None = None
    day_status: dict[str, str] = field(default_factory=dict)
    from_cache: bool = False


def summarise_month(df: pd.DataFrame, symbol: str, ym: str, status: str) -> MonthResult:
    """Measured coverage of one parsed symbol-month frame (never fills)."""
    days = month_dates(ym)
    exp = len(days) * EXPECTED_SLOTS_PER_DAY
    n = int(len(df))
    field_missing = {c: int(df[c].isna().sum()) for c in VALUE_COLUMNS} if n else {c: 0 for c in VALUE_COLUMNS}
    zeros = int((df[list(VALUE_COLUMNS)].to_numpy(dtype="float64") == 0.0).sum()) if n else 0
    return MonthResult(
        symbol=symbol,
        ym=ym,
        status=status,
        days_in_month=len(days),
        n_rows=n,
        expected_rows=exp,
        n_missing_rows=max(0, exp - n),
        n_field_missing=field_missing,
        n_zero_values=zeros,
        parquet_bytes=0,
        first_ms=int(df["create_time_ms"].min()) if n else None,
        last_ms=int(df["create_time_ms"].max()) if n else None,
    )


def _empty_stored_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "create_time_ms": pd.Series(dtype="int64"),
            **{c: pd.Series(dtype="float64") for c in VALUE_COLUMNS},
        }
    )


def download_month(
    symbol: str,
    ym: str,
    out_root: Path | str,
    *,
    fetch: FetchFn = fetch_bytes,
    overwrite: bool = False,
) -> MonthResult:
    """Download + checksum-verify + store one symbol-month (never 2025+, never fills gaps).

    HTTP 404 days and bad files are recorded in ``day_status`` and counted; they
    are never filled and never become zero rows.  Exact duplicate rows in early
    archive files are dropped and counted (``n_duplicate_rows_removed``);
    conflicting duplicates fail the day.  A cached month is re-read from its
    parquet + sidecar JSON without any network call.
    """
    sym = _assert_symbol(symbol)
    y = assert_ym_allowed(ym)  # refuses >= 2025-01 before any URL/path
    dest = month_parquet_path(out_root, sym, y)
    meta_path = month_meta_path(out_root, sym, y)
    days = month_dates(y)

    if not overwrite and (dest.exists() or meta_path.exists()):
        if meta_path.exists():
            meta = _read_month_meta(meta_path)
            res = MonthResult(
                symbol=sym,
                ym=y,
                status=str(meta.get("status", "empty")),
                days_in_month=len(days),
                days_ok=int(meta.get("days_ok", 0)),
                days_http_404=int(meta.get("days_http_404", 0)),
                days_error=int(meta.get("days_error", 0)),
                n_rows=int(meta.get("n_rows", 0)),
                expected_rows=int(meta.get("expected_rows", len(days) * EXPECTED_SLOTS_PER_DAY)),
                n_missing_rows=int(meta.get("n_missing_rows", 0)),
                n_field_missing={c: int(meta.get("n_field_missing", {}).get(c, 0)) for c in VALUE_COLUMNS},
                n_zero_values=int(meta.get("n_zero_values", 0)),
                n_duplicate_rows_removed=int(meta.get("n_duplicate_rows_removed", 0)),
                n_sealed_rows_dropped=int(meta.get("n_sealed_rows_dropped", 0)),
                parquet_bytes=int(dest.stat().st_size) if dest.exists() else 0,
                first_ms=meta.get("first_ms"),
                last_ms=meta.get("last_ms"),
                day_status=dict(meta.get("day_status", {})),
                from_cache=True,
            )
            return res
        # Legacy cache without a sidecar: recompute what the parquet can tell us.
        df = read_month(out_root, sym, y)
        have_days: set[str] = set()
        if len(df):
            have_days = set(
                pd.to_datetime(df["create_time_ms"], unit="ms", utc=True).dt.strftime("%Y-%m-%d").tolist()
            )
        n_ok = int(len(have_days))
        res = summarise_month(df, sym, y, "ok" if n_ok == len(days) else ("empty" if n_ok == 0 else "partial"))
        res.parquet_bytes = int(dest.stat().st_size)
        res.day_status = {d: ("ok" if d in have_days else "http_404") for d in days}
        res.days_ok = n_ok
        res.days_http_404 = len(days) - n_ok
        res.from_cache = True
        return res

    day_status: dict[str, str] = {}
    frames: list[pd.DataFrame] = []
    n_dup_removed = 0
    n_sealed_dropped = 0
    for d in days:
        url = archive_url(sym, d)
        body, code = fetch(url)
        if body is None:
            day_status[d] = "http_404" if code == 404 else f"err_{code}"
            continue
        chk, chk_code = fetch(url + ".CHECKSUM")
        if chk is None:
            day_status[d] = f"err_checksum_{chk_code}"
            continue
        if not verify_checksum(body, chk):
            day_status[d] = "checksum_mismatch"
            continue
        stats: dict[str, int] = {}
        try:
            part = parse_metrics_zip(body, symbol=sym, date=d, stats=stats)
        except Exception:  # noqa: BLE001 - recorded as a bad archive day, never hidden
            day_status[d] = "bad_file"
            continue
        n_dup_removed += int(stats.get("n_duplicate_rows_removed", 0))
        n_sealed_dropped += int(stats.get("n_sealed_rows_dropped", 0))
        day_status[d] = "ok" if len(part) else "empty_day"
        if len(part):
            frames.append(part)

    df = pd.concat(frames, ignore_index=True) if frames else _empty_stored_frame()
    if len(df):
        df = df.sort_values("create_time_ms", kind="mergesort").reset_index(drop=True)
        if int(df["create_time_ms"].max()) >= SEALED_CUTOFF_MS:  # pragma: no cover
            raise AssertionError("sealed rows survived download_month")
        lo, hi = month_bounds_ms(y)
        if int(df["create_time_ms"].min()) < lo or int(df["create_time_ms"].max()) >= hi:
            raise AssertionError(f"rows outside {y} inside download_month")
        if df["create_time_ms"].duplicated().any():
            raise AssertionError(f"duplicate timestamps across days in {sym} {y}")

    n_fail = sum(1 for v in day_status.values() if v not in ("ok", "empty_day"))
    if len(df) == 0:
        status = "empty"
    elif n_fail == 0 and all(v == "ok" for v in day_status.values()):
        status = "ok"
    else:
        status = "partial"

    res = summarise_month(df, sym, y, status)
    res.day_status = day_status
    res.days_ok = int(sum(1 for v in day_status.values() if v == "ok"))
    res.days_http_404 = int(sum(1 for v in day_status.values() if v == "http_404"))
    res.days_error = int(sum(1 for v in day_status.values() if v not in ("ok", "http_404", "empty_day")))
    res.n_duplicate_rows_removed = int(n_dup_removed)
    res.n_sealed_rows_dropped = int(n_sealed_dropped)
    if len(df):
        res.parquet_bytes = write_parquet(df[list(STORED_COLUMNS)], dest)
    _write_month_meta(meta_path, res)
    return res


def measured_coverage_table(results: Iterable[MonthResult]) -> pd.DataFrame:
    """One row per measured symbol-month (for CSV/parquet reporting)."""
    rows: list[dict[str, Any]] = []
    for r in results:
        row: dict[str, Any] = {
            "symbol": r.symbol,
            "month": r.ym,
            "status": r.status,
            "days_in_month": r.days_in_month,
            "days_ok": r.days_ok,
            "days_http_404": r.days_http_404,
            "days_error": r.days_error,
            "n_rows": r.n_rows,
            "expected_rows": r.expected_rows,
            "n_missing_rows": r.n_missing_rows,
            "n_zero_values": r.n_zero_values,
            "n_duplicate_rows_removed": r.n_duplicate_rows_removed,
            "n_sealed_rows_dropped": r.n_sealed_rows_dropped,
            "parquet_bytes": r.parquet_bytes,
            "first_ms": r.first_ms,
            "last_ms": r.last_ms,
        }
        for c in VALUE_COLUMNS:
            row[f"nan_{c}"] = int(r.n_field_missing.get(c, 0))
        rows.append(row)
    return pd.DataFrame(rows)


# ---- dense 5-minute grid alignment (publication lag + missing flag) --------


def align_to_grid(
    df: pd.DataFrame,
    start_ms: int,
    end_ms: int,
    *,
    lag_ms: int = PUBLICATION_LAG_MS,
) -> pd.DataFrame:
    """Dense 5-minute decision grid from ``start_ms`` (inclusive) to ``end_ms`` (exclusive).

    The grid point ``t`` shows the snapshot stamped ``create_time == t - lag_ms``
    (``lag_ms`` must be at least one 5-minute step).  A value is therefore never
    visible at its own timestamp.  Missing slots are NaN with ``missing=True``
    and ``present=False``; nothing is filled (no 0, no carry, no interpolation).
    ``obs_time_ms`` is ``-1`` where missing and ``n_values`` counts finite values.
    """
    if isinstance(lag_ms, bool) or not isinstance(lag_ms, (int, np.integer)):
        raise ValueError(f"lag_ms must be an integer, got {lag_ms!r}")
    lag_ms = int(lag_ms)
    if lag_ms < METRICS_STEP_MS:
        raise ValueError(
            f"lag_ms={lag_ms} is smaller than one 5-minute step ({METRICS_STEP_MS}); "
            "publication lag must be at least one step"
        )
    start_ms, end_ms = int(start_ms), int(end_ms)
    if start_ms >= end_ms:
        raise ValueError(f"empty grid: start_ms={start_ms} >= end_ms={end_ms}")
    if start_ms % METRICS_STEP_MS != 0 or end_ms % METRICS_STEP_MS != 0:
        raise ValueError("grid bounds must be multiples of the 5-minute step")
    if end_ms > SEALED_CUTOFF_MS:
        raise SealedDateError(
            f"grid end {end_ms} reaches the sealed cutoff {SEALED_CUTOFF_MS} (2025-01-01Z)"
        )
    if start_ms < date_bounds_ms(FIRST_ALLOWED_DATE)[0]:
        raise ValueError(f"grid start {start_ms} is before {FIRST_ALLOWED_DATE}")

    need = {"create_time_ms", *VALUE_COLUMNS}
    cols = set(df.columns)
    if not need.issubset(cols):
        raise ValueError(f"align_to_grid needs columns {sorted(need)}, got {sorted(cols)}")

    grid = np.arange(start_ms, end_ms, METRICS_STEP_MS, dtype=np.int64)
    n = int(grid.size)

    work = df.loc[:, ["create_time_ms", *VALUE_COLUMNS]].sort_values("create_time_ms", kind="mergesort")
    c_ms = work["create_time_ms"].to_numpy(dtype=np.int64)
    if c_ms.size and np.any(np.diff(c_ms) == 0):
        raise ValueError("duplicate create_time_ms rows passed to align_to_grid")
    avail = c_ms + lag_ms
    if c_ms.size and np.any((c_ms - start_ms) % METRICS_STEP_MS != 0):
        # create_time itself must sit on the 5-minute lattice
        raise ValueError("create_time_ms not aligned to the 5-minute grid")
    idx = (avail - start_ms) // METRICS_STEP_MS
    sel = (idx >= 0) & (idx < n)

    out: dict[str, np.ndarray] = {
        "ts_ms": grid,
        "obs_time_ms": np.full(n, -1, dtype=np.int64),
        "present": np.zeros(n, dtype=bool),
        "missing": np.ones(n, dtype=bool),
    }
    hit = idx[sel]
    out["obs_time_ms"][hit] = c_ms[sel]
    out["present"][hit] = True
    out["missing"] = ~out["present"]
    for c in VALUE_COLUMNS:
        col = np.full(n, np.nan, dtype=np.float64)
        col[hit] = work[c].to_numpy(dtype=np.float64)[sel]
        out[c] = col
    res = pd.DataFrame(out)
    res["n_values"] = (
        np.isfinite(res[list(VALUE_COLUMNS)].to_numpy(dtype=np.float64)).sum(axis=1).astype(np.int8)
    )
    return res.loc[:, list(GRID_COLUMNS)]


# ---- archive coverage (S3 listing: object names + sizes only) -------------


_LISTING_PREFIX_RE = re.compile(
    r"^data/futures/um/daily/metrics/([A-Z0-9]+USDT)/([A-Z0-9]+USDT)-metrics-(\d{4})$"
)


def _assert_listing_prefix_allowed(prefix: str) -> str:
    """Only one symbol-year prefix inside 2020..2024 is listable (caps every key at that year)."""
    p = str(prefix)
    if not p.startswith(VISION_S3_METRICS_PREFIX):
        raise ValueError(f"Refusing listing outside {VISION_S3_METRICS_PREFIX}: {prefix!r}")
    m = _LISTING_YEAR_RE.search(p)
    if m is not None and int(m.group(1)) >= 2025:
        raise SealedDateError(
            f"Refusing listing prefix {prefix!r}: it names a year at/after 2025"
        )
    m2 = _LISTING_PREFIX_RE.match(p)
    if not m2 or m2.group(1) != m2.group(2):
        raise ValueError(
            f"Refusing listing prefix {prefix!r}: expected "
            f"'{VISION_S3_METRICS_PREFIX}<SYM>/<SYM>-metrics-<YYYY>' with year <= 2024"
        )
    assert_year_allowed(int(m2.group(3)))
    return p


def list_vision_prefix(
    prefix: str,
    *,
    fetch: FetchFn = fetch_bytes,
    max_pages: int = 8,
) -> list[tuple[str, int]]:
    """S3 ListObjectsV2 over one allowed metrics prefix -> ``[(key, size), ...]``."""
    p = _assert_listing_prefix_allowed(prefix)
    out: list[tuple[str, int]] = []
    token: str | None = None
    for _ in range(int(max_pages)):
        params: dict[str, str] = {"list-type": "2", "prefix": p, "max-keys": "1000"}
        if token:
            params["continuation-token"] = token
        url = f"{VISION_S3_BASE}?{urlencode(params)}"
        body, code = fetch(url)
        if body is None:
            raise RuntimeError(f"S3 listing failed HTTP {code}: {url}")
        root = ET.fromstring(body)
        for c in root.findall("s3:Contents", _S3_NS):
            key = c.find("s3:Key", _S3_NS).text
            size = int(c.find("s3:Size", _S3_NS).text)
            out.append((str(key), size))
        trunc = root.find("s3:IsTruncated", _S3_NS)
        if trunc is not None and trunc.text == "true":
            nxt = root.find("s3:NextContinuationToken", _S3_NS)
            token = nxt.text if nxt is not None else None
            if not token:
                raise RuntimeError(f"S3 listing truncated without a continuation token: {p}")
        else:
            return out
    raise RuntimeError(f"S3 listing did not finish within {max_pages} pages: {p}")


def parse_listing_keys(keys: Iterable[tuple[str, int]], symbol: str) -> list[dict[str, Any]]:
    """Turn listed object keys into ``{symbol, date, zip_bytes}`` rows (``.CHECKSUM`` skipped).

    Any key that names a date >= 2025-01-01 raises ``SealedDateError``.
    """
    sym = _assert_symbol(symbol)
    pat = re.compile(
        rf"^{re.escape(VISION_S3_METRICS_PREFIX)}{re.escape(sym)}/"
        rf"{re.escape(sym)}-metrics-(\d{{4}}-\d{{2}}-\d{{2}})\.zip$"
    )
    rows: list[dict[str, Any]] = []
    for key, size in keys:
        m = pat.match(str(key))
        if not m:
            continue  # .CHECKSUM members and unrelated keys are not data days
        d = assert_date_allowed(m.group(1))
        rows.append({"symbol": sym, "date": d, "zip_bytes": int(size)})
    return rows


def scan_archive(
    symbols: Sequence[str],
    *,
    years: Sequence[int] = (2020, 2021, 2022, 2023, 2024),
    fetch: FetchFn = fetch_bytes,
    max_workers: int = 8,
) -> pd.DataFrame:
    """Archive coverage scan: one row per (symbol, date) with a daily metrics zip.

    Listing metadata only (names + sizes); no market bytes are fetched.  Prefixes
    are per symbol-year so no key after that year can appear.
    """
    syms = sorted({_assert_symbol(s) for s in symbols})
    ys = sorted({assert_year_allowed(y) for y in years})
    tasks = [(s, y) for s in syms for y in ys]

    def _one(task: tuple[str, int]) -> list[dict[str, Any]]:
        s, y = task
        keys = list_vision_prefix(scan_prefix(s, y), fetch=fetch)
        return parse_listing_keys(keys, s)

    rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, int(max_workers))) as ex:
        for part in ex.map(_one, tasks):
            rows.extend(part)
    df = pd.DataFrame(rows, columns=["symbol", "date", "zip_bytes"])
    if len(df) and bool((df["date"] >= SEALED_CUTOFF_DATE).any()):  # pragma: no cover
        raise AssertionError("sealed dates survived scan_archive")
    if len(df):
        df["zip_bytes"] = df["zip_bytes"].astype("int64")
    return df.sort_values(["symbol", "date"]).reset_index(drop=True)


# ---- coverage tables ------------------------------------------------------


def coverage_by_symbol_month(scan: pd.DataFrame, universe: pd.DataFrame | None = None) -> pd.DataFrame:
    """Coin x month coverage of the archive: archived days vs calendar days + status.

    ``status`` is ``missing`` (no archived day), ``partial`` or ``complete``.
    Universe pairs without any archived day are included with ``status=missing``
    so "yok" is explicit instead of absent.
    """
    need = {"symbol", "date", "zip_bytes"}
    if not need.issubset(scan.columns):
        raise ValueError(f"scan needs columns {sorted(need)}, got {sorted(scan.columns)}")
    s = scan.loc[:, ["symbol", "date", "zip_bytes"]].copy()
    if len(s) and bool((s["date"] >= SEALED_CUTOFF_DATE).any()):
        raise AssertionError("sealed dates inside scan passed to coverage_by_symbol_month")
    s["symbol"] = s["symbol"].astype(str)
    s["month"] = s["date"].astype(str).str[:7]
    g = s.groupby(["symbol", "month"], as_index=False).agg(
        days_with_file=("date", "nunique"),
        first_date=("date", "min"),
        last_date=("date", "max"),
        zip_bytes=("zip_bytes", "sum"),
    )
    arch_pairs = set(zip(g["symbol"], g["month"]))
    univ_pairs: set[tuple[str, str]] = set()
    if universe is not None:
        um = universe.loc[:, ["symbol", "month"]].astype(str)
        univ_pairs = set(zip(um["symbol"], um["month"]))
    all_pairs = sorted(arch_pairs | univ_pairs)
    base = pd.DataFrame(all_pairs, columns=["symbol", "month"])
    out = base.merge(g, on=["symbol", "month"], how="left")
    out["days_with_file"] = out["days_with_file"].fillna(0).astype(int)
    out["zip_bytes"] = out["zip_bytes"].fillna(0).astype("int64")
    out["in_universe"] = (
        [p in univ_pairs for p in zip(out["symbol"], out["month"])]
        if universe is not None
        else True
    )
    out["days_in_month"] = [
        calendar.monthrange(int(m[:4]), int(m[5:7]))[1] for m in out["month"]
    ]
    out["status"] = np.where(
        out["days_with_file"] == 0,
        "missing",
        np.where(out["days_with_file"] >= out["days_in_month"], "complete", "partial"),
    )
    cols = [
        "symbol",
        "month",
        "in_universe",
        "days_in_month",
        "days_with_file",
        "status",
        "first_date",
        "last_date",
        "zip_bytes",
    ]
    return out[cols].sort_values(["symbol", "month"]).reset_index(drop=True)


def coverage_by_month(sym_month: pd.DataFrame) -> pd.DataFrame:
    """Aggregate the symbol x month coverage table to one row per month."""
    rows: list[dict[str, Any]] = []
    for month, g in sym_month.groupby("month", sort=True):
        rows.append(
            {
                "month": str(month),
                "symbol_months": int(len(g)),
                "symbol_months_in_universe": int(g["in_universe"].sum()),
                "symbol_months_complete": int((g["status"] == "complete").sum()),
                "symbol_months_partial": int((g["status"] == "partial").sum()),
                "symbol_months_missing": int((g["status"] == "missing").sum()),
                "days_with_file": int(g["days_with_file"].sum()),
                "zip_bytes": int(g["zip_bytes"].sum()),
            }
        )
    return pd.DataFrame(rows)


def coverage_by_symbol(sym_month: pd.DataFrame) -> pd.DataFrame:
    """Aggregate the symbol x month coverage table to one row per coin."""
    rows: list[dict[str, Any]] = []
    for sym, g in sym_month.groupby("symbol", sort=True):
        have = g[g["days_with_file"] > 0]
        rows.append(
            {
                "symbol": str(sym),
                "first_date": None if have.empty else str(have["first_date"].min()),
                "last_date": None if have.empty else str(have["last_date"].max()),
                "months_with_file": int((g["days_with_file"] > 0).sum()),
                "months_missing": int((g["status"] == "missing").sum()),
                "days_with_file": int(g["days_with_file"].sum()),
                "zip_bytes": int(g["zip_bytes"].sum()),
                "in_universe_months": int(g["in_universe"].sum()),
            }
        )
    return pd.DataFrame(rows)


__all__ = [
    "EXPECTED_SLOTS_PER_DAY",
    "FIRST_ALLOWED_DATE",
    "FIRST_ALLOWED_YM",
    "GRID_COLUMNS",
    "LAST_ALLOWED_DATE",
    "LAST_ALLOWED_YM",
    "METRICS_STEP_MS",
    "PUBLICATION_LAG_MS",
    "PUBLICATION_LAG_STEPS",
    "RAW_COLUMNS",
    "SEALED_CUTOFF_DATE",
    "SEALED_CUTOFF_MS",
    "STORED_COLUMNS",
    "TESTABLE_YEARS",
    "VALUE_COLUMNS",
    "VISION_DAILY_METRICS_URL",
    "MonthResult",
    "MetricsSchemaError",
    "SealedDateError",
    "align_to_grid",
    "archive_url",
    "assert_date_allowed",
    "assert_year_allowed",
    "assert_ym_allowed",
    "coverage_by_month",
    "coverage_by_symbol",
    "coverage_by_symbol_month",
    "date_bounds_ms",
    "download_month",
    "fetch_bytes",
    "list_vision_prefix",
    "measured_coverage_table",
    "month_bounds_ms",
    "month_dates",
    "month_meta_path",
    "month_parquet_path",
    "parse_listing_keys",
    "parse_metrics_csv",
    "parse_metrics_zip",
    "read_month",
    "scan_archive",
    "scan_prefix",
    "summarise_month",
    "verify_checksum",
    "write_parquet",
]
