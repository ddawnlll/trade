"""Binance Vision spot 1-minute (``1m``) monthly archive ingestion (Phase 18, issue #4).

Scope of this module (smallest correct step for issue #4):
    * Measure first: S3 listing metadata (symbol names + zip sizes) for spot
      ``1m`` monthly archives, restricted to ``2017-08``..``2024-12``.  Listing
      objects contain no prices.  The driver never requests a 2025+ object.
    * Map every USDT-M futures symbol of the v3 monthly universe to its spot
      counterpart, including the ``1000*`` contracts
      (``1000SHIBUSDT`` futures -> ``SHIBUSDT`` spot).  Availability on Vision
      decides between the stripped and the unstripped candidate.
    * Exclude stablecoin pairs and leveraged-token pairs from the kept set
      (they are still counted/reported, never silently downloaded as coins).
    * Download + SHA-256-verify (``.CHECKSUM``) + store one lossless parquet
      per (spot symbol, month), exactly like the futures 1m ingester
      (issue #3's ``minute_klines``): float64 columns, ``count`` -> ``trades``.

Sealed-history rule (hard, fail-closed):
    * Only months ``2017-08`` .. ``2024-12`` may ever be requested/read.
    * Every row with ``open_time >= 2025-01-01T00:00:00Z`` (1735689600000 ms)
      is dropped before storage, and an assertion raises if any survive.
    * Month tokens outside the window raise :class:`SealedMonthError`
      *before* any URL is built, so a sealed month is never even requested.

This module performs HTTP GET only.  It has no keys, no signing, no order route.
It deliberately does not import issue #3's ``minute_klines`` (not yet merged
on this branch); the conventions intentionally mirror it so the two modules
can be reconciled at merge time without changing stored schemas.
"""

from __future__ import annotations

import calendar
import hashlib
import io
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence
from urllib.parse import quote
from urllib.request import Request, urlopen
from xml.etree import ElementTree as ET

import numpy as np
import pandas as pd

from trade.data.splits import V3_SEALED_CUTOFF_MS

MINUTE_MS: int = 60_000
FIRST_SPOT_YM: str = "2017-08"
LAST_SPOT_YM: str = "2024-12"
VISION_SPOT_MONTHLY_1M_URL: str = (
    "https://data.binance.vision/data/spot/monthly/klines/{sym}/1m/{sym}-1m-{ym}.zip"
)
# S3 listing is used only to learn symbol *names* and zip *sizes/months* that
# ever had a monthly 1m archive.  It contains no prices, so listing it cannot
# leak sealed market data (and the code below never fetches a 2025+ object).
VISION_S3_LIST_URL: str = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
SPOT_1M_PREFIX: str = "data/spot/monthly/klines/"

KLINE_COLUMNS: tuple[str, ...] = (
    "open_time", "open", "high", "low", "close", "volume", "close_time",
    "quote_volume", "count", "taker_buy_volume", "taker_buy_quote_volume", "ignore",
)
# Real Binance spot CSV headers name the taker columns differently; both
# spellings are accepted and normalised to the futures ingester's names.
HEADER_ALIASES: dict[str, str] = {
    "taker_buy_base_asset_volume": "taker_buy_volume",
    "taker_buy_quote_asset_volume": "taker_buy_quote_volume",
}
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

# Phase-18 exam rounds (DESIGN.md section 6): train ends 7 days before the
# test year starts ("2021-12-24'e kadar" -> open_time < 2021-12-25T00:00Z).
# Stored as the exclusive cutoff the training rows must lie strictly before.
# The literals are pinned independently in tests/test_phase18_spot_1m.py
# (test_phase18_round_cutoffs_match_design_table) so a wrong constant here
# cannot pass by agreeing with itself.
PHASE18_ROUNDS: tuple[tuple[str, int], ...] = (
    ("tur1_test2022", 1640390400000),  # 2021-12-25T00:00:00Z
    ("tur2_test2023", 1671926400000),  # 2022-12-25T00:00:00Z
    ("tur3_test2024", 1703462400000),  # 2023-12-25T00:00:00Z
)

_YM_RE = re.compile(r"^(\d{4})-(\d{2})$")
_SPOT_SYM_RE = re.compile(r"^[A-Z0-9]+$")
_FUTURES_SYM_RE = re.compile(r"^[A-Z0-9]+USDT$")

# Stablecoin bases (mirrors trade.data.binance_public._STABLE_BASES).
STABLECOIN_BASES: frozenset[str] = frozenset(
    {"USDC", "BUSD", "TUSD", "USDP", "FDUSD", "DAI", "USD1"}
)
# Quotes that make a pair a stablecoin/fiat pair rather than a coin/USDT pair.
# "USDT" itself is the numeraire of the kept set and is *not* listed here.
NON_USDT_QUOTES: tuple[str, ...] = (
    "FDUSD", "USDC", "BUSD", "TUSD", "USDP", "EUR", "GBP", "BRL", "TRY",
    "DAI", "AUD", "RUB", "UAH", "NGN", "ARS", "MXN", "BIDR", "VAI",
)
# Leveraged-token suffixes on the base asset (e.g. BTCUP, ETHDOWN, SOLBULL).
# The single-letter UP/DOWN are matched only when the remaining stem is a
# known major base, so tickers like JUPUSDT are not misclassified.
LEVERAGED_SUFFIXES: tuple[str, ...] = ("DOWN", "BULL", "BEAR")
LEVERAGED_SINGLE_LETTER_SUFFIXES: tuple[str, ...] = ("UP", "DOWN")
LEVERAGED_SINGLE_LETTER_STEMS: frozenset[str] = frozenset(
    {"BTC", "ETH", "BNB", "SOL", "XRP", "ADA", "DOGE", "TRX", "AVAX", "MATIC", "LINK"}
)


class SealedMonthError(ValueError):
    """Raised when a month outside 2017-08..2024-12 is requested."""


def ym_range(first: str = FIRST_SPOT_YM, last: str = LAST_SPOT_YM) -> tuple[str, ...]:
    """Inclusive ``YYYY-MM`` list, fail-closed outside the sealed window."""
    for ym in (first, last):
        m = _YM_RE.match(ym)
        if not m or not (1 <= int(m.group(2)) <= 12):
            raise ValueError(f"Bad month token {ym!r}; expected YYYY-MM")
    if first < FIRST_SPOT_YM or last > LAST_SPOT_YM or first > last:
        raise SealedMonthError(
            f"Refusing month range {first}..{last}: only {FIRST_SPOT_YM}..{LAST_SPOT_YM} "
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
            f"Month {ym!r} is outside {FIRST_SPOT_YM}..{LAST_SPOT_YM}; sealed months are never requested."
        )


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


# --------------------------------------------------------------------------
# Symbol mapping / classification (spot <-> futures, 1000* included)
# --------------------------------------------------------------------------

def assert_spot_symbol_allowed(sym: str) -> None:
    if not _SPOT_SYM_RE.match(sym) or "_" in sym or "%" in sym:
        raise ValueError(f"Bad spot symbol {sym!r}")


def assert_futures_symbol_allowed(sym: str) -> None:
    if not _FUTURES_SYM_RE.match(sym) or "_" in sym or "%" in sym:
        raise ValueError(f"Bad USDT-M perpetual symbol {sym!r}")


def split_base_quote(symbol: str) -> tuple[str, str] | None:
    """Split ``symbol`` into (base, quote); longest known quote wins.

    Returns ``None`` when no known quote suffix matches.  ``USDT`` is tried
    first because it is the kept numeraire of this dataset.
    """
    assert_spot_symbol_allowed(symbol)
    for q in ("USDT", *NON_USDT_QUOTES):
        if symbol.endswith(q) and len(symbol) > len(q):
            return symbol[: -len(q)], q
    return None


def is_leveraged_token(symbol: str) -> bool:
    """True for leveraged-token pairs such as ``BTCUPUSDT`` / ``ETHDOWNUSDT``.

    Multi-letter suffixes (DOWN/BULL/BEAR) match any stem; the short UP/DOWN
    suffixes match only a known major stem, so ``JUPUSDT`` (Jupiter) and
    ``SUPUSDT``-style tickers are not misclassified as leveraged tokens.
    """
    parts = split_base_quote(symbol)
    if parts is None:
        return False
    base, _ = parts
    for suf in LEVERAGED_SUFFIXES:
        if base.endswith(suf) and len(base) > len(suf):
            return True
    for suf in LEVERAGED_SINGLE_LETTER_SUFFIXES:
        if base.endswith(suf) and base[: -len(suf)] in LEVERAGED_SINGLE_LETTER_STEMS:
            return True
    return False


def classify_spot_symbol(symbol: str) -> str:
    """Return ``keep`` | ``stablecoin`` | ``leveraged`` | ``non_usdt_quote`` | ``bad``.

    The kept set is exactly ``keep``: a USDT-quoted pair whose base is neither
    a stablecoin nor a leveraged token.  Everything else is reported in the
    coverage/exclusion accounting, never silently treated as a coin.
    """
    try:
        parts = split_base_quote(symbol)
    except ValueError:
        return "bad"
    if parts is None:
        return "bad"
    base, quote = parts
    if is_leveraged_token(symbol):
        return "leveraged"
    if base in STABLECOIN_BASES:
        return "stablecoin"
    if quote != "USDT":
        return "non_usdt_quote"
    return "keep"


def futures_base(sym: str) -> str:
    assert_futures_symbol_allowed(sym)
    return sym[: -len("USDT")]


def spot_candidates(futures_symbol: str) -> tuple[str, ...]:
    """Ordered spot candidates for a futures symbol, ``1000*`` aware.

    ``1000SHIBUSDT`` -> ``("SHIBUSDT", "1000SHIBUSDT")`` (stripped first, the
    usual case); every other symbol -> ``(itself,)``.  Availability decides.
    """
    assert_futures_symbol_allowed(futures_symbol)
    base = futures_symbol[: -len("USDT")]
    cands: list[str] = []
    if base.startswith("1000") and len(base) > 4:
        cands.append(base[4:] + "USDT")
    cands.append(futures_symbol)
    seen: list[str] = []
    for c in cands:
        if c not in seen:
            seen.append(c)
    return tuple(seen)


@dataclass(frozen=True)
class SymbolMapping:
    futures_symbol: str
    spot_symbol: str | None  # None when unmapped/excluded
    reason: str  # mapped_stripped_1000 | mapped_exact | no_spot | stablecoin | leveraged | bad


def map_futures_symbol(
    futures_symbol: str,
    available_spot: set[str] | None = None,
) -> SymbolMapping:
    """Map one futures symbol to spot, honouring availability when given.

    Exclusions are decided on the futures base itself (stablecoin / leveraged
    tokens never enter the kept set).  With ``available_spot=None`` the
    preferred candidate is returned unconditionally (a pure naming rule);
    with a set, the first available candidate wins, else ``no_spot``.
    """
    try:
        assert_futures_symbol_allowed(futures_symbol)
    except ValueError:
        return SymbolMapping(futures_symbol, None, "bad")
    base = futures_symbol[: -len("USDT")]
    stripped_base = base[4:] if base.startswith("1000") and len(base) > 4 else base
    if stripped_base in STABLECOIN_BASES or base in STABLECOIN_BASES:
        return SymbolMapping(futures_symbol, None, "stablecoin")
    if is_leveraged_token(futures_symbol):
        return SymbolMapping(futures_symbol, None, "leveraged")
    cands = spot_candidates(futures_symbol)
    if available_spot is None:
        reason = "mapped_stripped_1000" if len(cands) > 1 else "mapped_exact"
        return SymbolMapping(futures_symbol, cands[0], reason)
    for c in cands:
        if c in available_spot and classify_spot_symbol(c) == "keep":
            reason = "mapped_stripped_1000" if c != futures_symbol else "mapped_exact"
            return SymbolMapping(futures_symbol, c, reason)
    return SymbolMapping(futures_symbol, None, "no_spot")


def build_mapping(
    futures_symbols: Iterable[str],
    available_spot: set[str] | None = None,
) -> pd.DataFrame:
    """One row per futures symbol: futures_symbol, spot_symbol, reason."""
    rows = [map_futures_symbol(s, available_spot) for s in sorted(set(futures_symbols))]
    return pd.DataFrame(
        [
            {"futures_symbol": r.futures_symbol, "spot_symbol": r.spot_symbol, "reason": r.reason}
            for r in rows
        ],
        columns=["futures_symbol", "spot_symbol", "reason"],
    )


# --------------------------------------------------------------------------
# HTTP / parsing / storage (GET only; checksum-verified; seal-filtered)
# --------------------------------------------------------------------------

def archive_url(sym: str, ym: str) -> str:
    assert_spot_symbol_allowed(sym)
    assert_ym_allowed(ym)
    return VISION_SPOT_MONTHLY_1M_URL.format(sym=sym, ym=ym)


def fetch_bytes(url: str, *, timeout_s: float = 30.0, retries: int = 4) -> tuple[bytes | None, int]:
    """GET ``url`` with bounded retries. Returns (body, http_status); 404 is not retried.

    Transient connection failures (the shared network drops some handshakes,
    observed as ``err_-1`` in the issue-#3 futures run) are retried with a
    short backoff instead of being recorded as a permanent failure.
    """
    import time
    import urllib.error

    last_code = 0
    for attempt in range(retries):
        req = Request(url, headers={"User-Agent": "trade-phase18-spot-1m/1.0"})
        try:
            with urlopen(req, timeout=timeout_s) as resp:  # noqa: S310 - fixed https host
                return resp.read(), int(resp.status)
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return None, 404
            last_code = int(exc.code)
        except Exception:
            last_code = -1
        if attempt + 1 < retries:
            time.sleep(0.6 * (attempt + 1))
    return None, last_code


def verify_checksum(body: bytes, checksum_body: bytes) -> bool:
    expected = checksum_body.decode("utf-8", errors="ignore").strip().split()
    if not expected or len(expected[0]) != 64:
        return False
    return hashlib.sha256(body).hexdigest().lower() == expected[0].lower()


def parse_kline_csv(raw: bytes) -> pd.DataFrame:
    """Parse one Binance spot kline CSV (headered or legacy headerless).

    Spot header spellings (``taker_buy_base_asset_volume``) are normalised.
    Rows at/after the sealed cutoff are dropped before return.
    """
    first = raw.split(b"\n", 1)[0].decode("utf-8", errors="ignore")
    if "open_time" in first:
        df = pd.read_csv(io.BytesIO(raw))
        df = df.rename(columns={a: HEADER_ALIASES[a] for a in HEADER_ALIASES if a in df.columns})
    else:
        df = pd.read_csv(io.BytesIO(raw), header=None, names=list(KLINE_COLUMNS))
    if df.empty:
        return pd.DataFrame(columns=list(PARQUET_COLUMNS))
    missing = [c for c in KLINE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Kline CSV missing columns {missing}")
    df["open_time"] = pd.to_numeric(df["open_time"], errors="raise").astype("int64")
    vals = df["open_time"].to_numpy(dtype=np.int64)
    if vals.size and int(vals.min()) >= 10**14:
        if int(vals.min()) >= 10**17:
            df["open_time"] = vals // 1_000_000
        else:
            df["open_time"] = vals // 1_000
    df = df.loc[df["open_time"] < V3_SEALED_CUTOFF_MS]
    if df.empty:
        return pd.DataFrame(columns=list(PARQUET_COLUMNS))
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


def read_open_times(path: Path) -> np.ndarray:
    """Read only the ``open_time_ms`` column (coverage / training counts)."""
    s = pd.read_parquet(path, columns=["open_time_ms"])["open_time_ms"]
    return s.to_numpy(dtype=np.int64)


def aggregate_hourly(df1m: pd.DataFrame) -> pd.DataFrame:
    """Aggregate 1-minute bars to hourly bars exactly as Binance ``1h`` klines do.

    open = first minute open, high = max, low = min, close = last close,
    volumes/trades/taker sums.  Hours with zero minutes are absent (never filled).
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
    return out.rename(columns={"_n_min": "n_minutes"})


def compare_hourly(df1m: pd.DataFrame, other_hourly: pd.DataFrame) -> pd.DataFrame:
    """Compare 1m-aggregated hourly bars with another hourly source (one symbol)."""
    agg = aggregate_hourly(df1m)
    cols = ["open_time_ms", *HOURLY_COLUMNS]
    p = other_hourly[cols].copy()
    m = agg.merge(p, on="open_time_ms", how="outer", suffixes=("_1m", "_other"), indicator=True)
    for c in HOURLY_COLUMNS:
        a, b = m[f"{c}_1m"], m[f"{c}_other"]
        m[f"{c}_absdiff"] = (a - b).abs()
        denom = b.abs()
        m[f"{c}_reldiff"] = (a - b).abs() / denom.where(denom > 0)
        if c == "trades":
            m[f"{c}_match"] = a == b
        else:
            m[f"{c}_match"] = m[f"{c}_absdiff"] <= ((b.abs() * 1e-7) + 1e-9)
    m["in_both"] = m["_merge"] == "both"
    m["only_1m"] = m["_merge"] == "left_only"
    m["only_other"] = m["_merge"] == "right_only"
    return m.drop(columns=["_merge"])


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


# --------------------------------------------------------------------------
# Plans / measurement listing / download / coverage
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class SpotCoinMonthPlan:
    spot_symbol: str
    ym: str
    futures_symbol: str = ""  # provenance ("" for pure-spot additions)


@dataclass
class DownloadResult:
    spot_symbol: str
    ym: str
    status: str  # ok | cached | missing | http_404 | checksum_mismatch | bad_zip | err_<code>
    futures_symbol: str = ""
    n_rows: int = 0
    n_missing_minutes: int = 0
    zip_bytes: int = 0
    parquet_bytes: int = 0
    first_ms: int | None = None
    last_ms: int | None = None


def plan_from_mapping(
    mapping: pd.DataFrame,
    available_months: Mapping[str, Iterable[str]] | None = None,
) -> list[SpotCoinMonthPlan]:
    """Expand a mapping frame to (spot, month) plans.

    With ``available_months`` (spot symbol -> months that exist on Vision,
    all pre-2025), only those months are planned; otherwise every month in
    ``2017-08..2024-12`` is planned and 404s are recorded by the downloader.
    Sealed months raise before any plan is returned.
    """
    need = {"futures_symbol", "spot_symbol", "reason"}
    if not need.issubset(mapping.columns):
        raise ValueError(f"Mapping must contain {sorted(need)}, got {sorted(mapping.columns)}")
    plans: list[SpotCoinMonthPlan] = []
    all_months = ym_range()
    for row in mapping.itertuples(index=False):
        spot = row.spot_symbol
        if spot is None or (isinstance(spot, float) and np.isnan(spot)) or str(spot) == "None" or str(spot) == "":
            continue
        spot = str(spot)
        if classify_spot_symbol(spot) != "keep":
            continue
        months = all_months
        if available_months is not None:
            months = tuple(sorted(available_months.get(spot, ())))
            for ym in months:
                assert_ym_allowed(ym)
        for ym in months:
            plans.append(SpotCoinMonthPlan(spot, ym, str(row.futures_symbol)))
    return plans


_S3_NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}


def _s3_get(url: str, fetch: Callable[[str], tuple[bytes | None, int]]) -> ET.Element:
    body, code = fetch(url)
    if body is None:
        raise RuntimeError(f"S3 listing failed HTTP {code} for {url}")
    return ET.fromstring(body)


def list_spot_symbols(
    fetch: Callable[[str], tuple[bytes | None, int]] = fetch_bytes,
    *,
    max_pages: int = 10,
) -> list[str]:
    """Symbol *names* that have a monthly klines prefix on Binance Vision (names only)."""
    syms: set[str] = set()
    token = ""
    for _ in range(max_pages):
        url = (
            f"{VISION_S3_LIST_URL}?list-type=2&prefix={SPOT_1M_PREFIX}"
            f"&delimiter=/&max-keys=1000"
            + (f"&continuation-token={quote(token)}" if token else "")
        )
        root = _s3_get(url, fetch)
        for cp in root.findall("s3:CommonPrefixes/s3:Prefix", _S3_NS):
            txt = (cp.text or "").rstrip("/")
            sym = txt.split("/")[-1]
            if _SPOT_SYM_RE.match(sym):
                syms.add(sym)
        if root.findtext("s3:IsTruncated", namespaces=_S3_NS) != "true":
            break
        token = root.findtext("s3:NextContinuationToken", namespaces=_S3_NS) or ""
        if not token:
            break
    return sorted(syms)


def list_spot_1m_sizes(
    symbols: Iterable[str],
    fetch: Callable[[str], tuple[bytes | None, int]] = fetch_bytes,
) -> dict[tuple[str, str], int]:
    """{(spot_symbol, ym): zip_bytes} for ``2017-08..2024-12`` 1m objects (metadata only).

   2025+ objects are *not* returned and must never be fetched as data; only
    their existence could appear in a listing page, which is names/sizes only.
    """
    out: dict[tuple[str, str], int] = {}
    for sym in symbols:
        assert_spot_symbol_allowed(sym)
        prefix = f"{SPOT_1M_PREFIX}{sym}/1m/"
        url = f"{VISION_S3_LIST_URL}?list-type=2&prefix={quote(prefix)}&max-keys=1000"
        root = _s3_get(url, fetch)
        for c in root.findall("s3:Contents", _S3_NS):
            k = c.findtext("s3:Key", namespaces=_S3_NS) or ""
            if not k.endswith(".zip"):
                continue
            ym = k[-11:-4]
            if not _YM_RE.match(ym):
                continue
            if not (FIRST_SPOT_YM <= ym <= LAST_SPOT_YM):
                continue
            sz = int(c.findtext("s3:Size", default="0", namespaces=_S3_NS) or 0)
            out[(sym, ym)] = sz
    return out


def download_coin_month(
    plan: SpotCoinMonthPlan,
    out_root: Path,
    *,
    fetch: Callable[[str], tuple[bytes | None, int]] = fetch_bytes,
    overwrite: bool = False,
    fetch_missing: bool = True,
) -> DownloadResult:
    """Download+verify+store one spot coin-month. 404 is recorded, never filled.

    ``fetch_missing=False`` is the verify-only mode: existing parquet files are
    read back and counted, a file that is not on disk is reported as ``missing``
    and nothing is fetched (no network call at all).
    """
    assert_spot_symbol_allowed(plan.spot_symbol)
    assert_ym_allowed(plan.ym)
    if classify_spot_symbol(plan.spot_symbol) != "keep":
        raise ValueError(
            f"Refusing to download excluded spot symbol {plan.spot_symbol!r} "
            f"(class={classify_spot_symbol(plan.spot_symbol)}); only 'keep' pairs are stored."
        )
    dest = out_root / plan.spot_symbol / f"{plan.spot_symbol}-1m-{plan.ym}.parquet"
    if dest.exists() and not overwrite:
        df = read_parquet(dest)
        if df.empty:
            return DownloadResult(plan.spot_symbol, plan.ym, "cached", plan.futures_symbol,
                                  0, expected_minutes(plan.ym), 0, dest.stat().st_size)
        miss = expected_minutes(plan.ym) - int(len(df))
        return DownloadResult(
            plan.spot_symbol, plan.ym, "cached", plan.futures_symbol, int(len(df)), miss, 0,
            dest.stat().st_size, int(df["open_time_ms"].min()), int(df["open_time_ms"].max()),
        )
    if not fetch_missing:
        return DownloadResult(plan.spot_symbol, plan.ym, "missing", plan.futures_symbol,
                              0, expected_minutes(plan.ym), 0, 0, None, None)
    url = archive_url(plan.spot_symbol, plan.ym)
    body, code = fetch(url)
    if body is None:
        status = "http_404" if code == 404 else f"err_{code}"
        return DownloadResult(plan.spot_symbol, plan.ym, status, plan.futures_symbol)
    chk_body, chk_code = fetch(url + ".CHECKSUM")
    if chk_body is None:
        return DownloadResult(plan.spot_symbol, plan.ym, f"err_checksum_{chk_code}",
                              plan.futures_symbol, zip_bytes=len(body))
    if not verify_checksum(body, chk_body):
        return DownloadResult(plan.spot_symbol, plan.ym, "checksum_mismatch",
                              plan.futures_symbol, zip_bytes=len(body))
    try:
        df = parse_kline_zip(body)
    except Exception:
        return DownloadResult(plan.spot_symbol, plan.ym, "bad_zip",
                              plan.futures_symbol, zip_bytes=len(body))
    if df.empty:
        return DownloadResult(plan.spot_symbol, plan.ym, "bad_zip",
                              plan.futures_symbol, zip_bytes=len(body))
    start, end = month_bounds_ms(plan.ym)
    df = df[(df["open_time_ms"] >= start) & (df["open_time_ms"] < end)]
    assert_unsealed_inclusive(df["open_time_ms"])
    pbytes = write_parquet(df, dest)
    return DownloadResult(
        plan.spot_symbol, plan.ym, "ok", plan.futures_symbol, int(len(df)),
        expected_minutes(plan.ym) - int(len(df)), len(body), pbytes,
        int(df["open_time_ms"].min()), int(df["open_time_ms"].max()),
    )


def coverage_table(results: Iterable[DownloadResult]) -> pd.DataFrame:
    rows = [
        {
            "spot_symbol": r.spot_symbol, "futures_symbol": r.futures_symbol, "month": r.ym,
            "status": r.status, "n_rows": r.n_rows, "n_missing_minutes": r.n_missing_minutes,
            "zip_bytes": r.zip_bytes, "parquet_bytes": r.parquet_bytes,
            "first_ms": r.first_ms, "last_ms": r.last_ms,
        }
        for r in results
    ]
    return pd.DataFrame(
        rows,
        columns=["spot_symbol", "futures_symbol", "month", "status", "n_rows",
                 "n_missing_minutes", "zip_bytes", "parquet_bytes", "first_ms", "last_ms"],
    )


def scan_open_times(
    paths: Iterable[Path],
    cutoffs_ms: Sequence[int] | None = None,
) -> dict[str, Any]:
    """One pass over parquet ``open_time_ms``: row totals and rows below cutoffs.

    Returns ``{"n_files": int, "n_rows_total": int, "counts": {cutoff_ms: n}}``
    where ``n_rows_total`` is the total row count of the same files the cutoff
    counts are taken from (so two summaries can never drift apart).  Defaults
    to the three Phase-18 round cutoffs (:data:`PHASE18_ROUNDS`).  Every file
    is checked against the sealed cutoff.
    """
    cuts = list(cutoffs_ms) if cutoffs_ms is not None else [c for _, c in PHASE18_ROUNDS]
    counts: dict[int, int] = {c: 0 for c in cuts}
    n_files = 0
    n_rows_total = 0
    for p in paths:
        ts = read_open_times(Path(p))
        n_files += 1
        if ts.size == 0:
            continue
        assert_unsealed_inclusive(ts)
        n_rows_total += int(ts.size)
        for c in cuts:
            counts[c] += int((ts < c).sum())
    return {"n_files": n_files, "n_rows_total": n_rows_total, "counts": counts}


def count_rows_before_cutoffs(
    paths: Iterable[Path],
    cutoffs_ms: Sequence[int] | None = None,
) -> dict[int, int]:
    """Exact training-row counts: rows with open_time < cutoff, per cutoff.

    Reads only the ``open_time_ms`` column of each parquet file.  Defaults to
    the three Phase-18 round cutoffs (:data:`PHASE18_ROUNDS`).
    """
    return scan_open_times(paths, cutoffs_ms)["counts"]


def round_training_counts(paths: Iterable[Path]) -> dict[str, int]:
    """{round_name: n_training_rows} for the three Phase-18 exam rounds."""
    by_cutoff = count_rows_before_cutoffs(paths)
    return {name: by_cutoff[cut] for name, cut in PHASE18_ROUNDS}


__all__ = [
    "FIRST_SPOT_YM", "LAST_SPOT_YM", "VISION_SPOT_MONTHLY_1M_URL", "SPOT_1M_PREFIX",
    "PHASE18_ROUNDS", "STABLECOIN_BASES", "NON_USDT_QUOTES", "LEVERAGED_SUFFIXES",
    "LEVERAGED_SINGLE_LETTER_STEMS", "LEVERAGED_SINGLE_LETTER_SUFFIXES",
    "KLINE_COLUMNS", "PARQUET_COLUMNS", "HOURLY_COLUMNS",
    "SealedMonthError", "SpotCoinMonthPlan", "DownloadResult", "SymbolMapping",
    "aggregate_hourly", "archive_url", "assert_spot_symbol_allowed",
    "assert_futures_symbol_allowed", "assert_unsealed_inclusive", "assert_ym_allowed",
    "build_mapping", "classify_spot_symbol", "compare_hourly", "count_rows_before_cutoffs",
    "coverage_table", "download_coin_month", "expected_minutes", "fetch_bytes",
    "futures_base", "is_leveraged_token", "list_spot_1m_sizes", "list_spot_symbols",
    "map_futures_symbol", "month_bounds_ms", "month_gap_report", "parse_kline_csv",
    "parse_kline_zip", "plan_from_mapping", "read_open_times", "read_parquet",
    "round_training_counts", "scan_open_times", "split_base_quote", "spot_candidates",
    "verify_checksum", "write_parquet", "ym_range",
]
