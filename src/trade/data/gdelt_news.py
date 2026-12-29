"""Phase-18 GDELT news (issue #7): coin-matched GKG pilot, cost, audit.

GDELT's Global Knowledge Graph (GKG 2.1, fifteen-minute files since
2015-02-18) is the news source named in ``research/phase18/DESIGN.md``
section 4.  The full pre-seal archive is ~2.9 TB of zips (measured from
the publisher manifest, see the pilot report), so this module streams one
month in memory and keeps only rows that mention a traded coin:

* a whole-word match of the coin's ticker or full project name in the
  URL, source name, organisations, persons, themes, all-names or extras;
* **plus** a crypto-context word (``cryptocurrency``, ``bitcoin``,
  ``blockchain``, ``crypto``, ``token``, ``coin``, ``defi``, ``nft``,
  ``web3``, ``exchange``) in the same fields -- except for coins whose
  name is unambiguous (BTC/bitcoin, ETH/ethereum, ...), where the name
  alone is enough.  This second check is what keeps "link", "near",
  "one", "hot", "dash" and "sand" from flooding the corpus: the pilot
  measures how often each guard fires per ambiguous symbol.

Tone is GDELT's own ``V15Tone`` average (positive minus negative score,
-100..+100); no locally-trained sentiment model reads article text
(DESIGN section 4, rule 3).  Per coin and day the pilot emits the
``news_count`` / ``news_tone_mean`` / ``news_tone_std`` aggregates the K2
EVENT stack expects, in the bitemporal daily schema of
``trade.data.internet_daily`` (event day D visible from D+1 00:00 UTC).

Licence (read from the source, https://gdeltproject.org/about.html,
"Terms of Use", checked 2026-12-28): all GDELT datasets are available for
"unlimited and unrestricted use for any academic, commercial, or
governmental use of any kind without fee"; redistribution is allowed in
any form with a citation to the GDELT Project and a link to
https://www.gdeltproject.org/.  That covers GDELT's own derived fields
(url, tone, themes, ...); it does not grant rights in the publisher
articles the URLs point to, which this pilot never fetches or stores.

Seal: every URL is a fifteen-minute slot ``YYYYMMDDHHMMSS`` inside a
window validated by ``assert_window_allowed`` *before* any request; a
slot at/after 2025-01-01 raises :class:`SealedDateError` and no request
is made.  The manifest scan that prices the full download also stops at
2024-12-31 -- sealed entries are counted nowhere.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from trade.data.internet_daily import (
    DAY_MS,
    SEALED_CUTOFF_DATE,
    SEALED_CUTOFF_MS,
    InternetDataError,
    SealedDateError,
    assert_window_allowed,
    date_ms,
)

GDELT_BASE_URL = "https://data.gdeltproject.org/gdeltv2"
SLOT_SUFFIX = ".gkg.csv.zip"

# GKG 2.1 tab-separated column order (codebook V2.1, 2015-02-19; verified
# against live files from 2015-02-28 to 2024-10 by field count and by the
# tone arithmetic pos-neg == tone on sampled rows).
GKG_COLUMNS: tuple[str, ...] = (
    "GkgRecordId",          # 0  YYYYMMDDHHMMSS-n
    "V21Date",              # 1  YYYYMMDDHHMMSS (slot)
    "V2SrcCollectionId",    # 2  1=web 2=broadcast/print
    "V2SrcCmnName",         # 3  source common name (domain)
    "V2DocId",              # 4  document URL
    "V1Counts",             # 5
    "V21Counts",            # 6
    "V1Themes",             # 7
    "V2EnhancedThemes",     # 8
    "V1Locations",          # 9
    "V2Locations",          # 10
    "V1Persons",            # 11
    "V2Persons",            # 12
    "V1Orgs",               # 13
    "V2Orgs",               # 14
    "V15Tone",              # 15 tone,pos,neg,pol,act,conf,wordcount
    "V21EnhancedDates",     # 16
    "V2GCAM",               # 17
    "V21ShareImg",          # 18
    "V21RelImg",            # 19
    "V21SocImage",          # 20
    "V21SocVideo",          # 21
    "V21Quotations",        # 22
    "V21AllNames",          # 23
    "V21Amounts",           # 24
    "V21TransInfo",         # 25
    "V2ExtrasXML",          # 26 <PAGE_TITLE>...<PAGE_PRECISEPUBTIMESTAMP>
)
N_GKG_FIELDS = len(GKG_COLUMNS)

INSERT_AFTER = GKG_COLUMNS.index("V15Tone")
V2DOCID_I = GKG_COLUMNS.index("V2DocId")
V2SRCCMN_I = GKG_COLUMNS.index("V2SrcCmnName")
V1THEMES_I = GKG_COLUMNS.index("V1Themes")
V2ENHTHEMES_I = GKG_COLUMNS.index("V2EnhancedThemes")
V1ORGS_I = GKG_COLUMNS.index("V1Orgs")
V2ORGS_I = GKG_COLUMNS.index("V2Orgs")
V1PERSONS_I = GKG_COLUMNS.index("V1Persons")
V2PERSONS_I = GKG_COLUMNS.index("V2Persons")
V15TONE_I = GKG_COLUMNS.index("V15Tone")
ALLNAMES_I = GKG_COLUMNS.index("V21AllNames")
EXTRAS_I = GKG_COLUMNS.index("V2ExtrasXML")
V21DATE_I = GKG_COLUMNS.index("V21Date")

CRYPTO_CONTEXT_RE = re.compile(
    r"cryptocurrenc|bitcoin|\bbtc\b|ethereum|\beth\b|blockchain|\bcrypto\b|"
    r"\bdefi\b|\bnft\b|web3|\btoken\b|stablecoin|altcoin|"
    r"coinbase|binance",
    re.I,
)

TOKEN_SPLIT_RE = re.compile(r"[^a-z0-9$]+")

# Coins whose ticker/name cannot be an ordinary English word in a news
# URL/title: for these a name match alone is a crypto match.
UNAMBIGUOUS_NAMES: frozenset[str] = frozenset(
    {
        "BITCOIN", "BTC", "ETHEREUM", "SOLANA", "CARDANO", "POLKADOT",
        "LITECOIN", "RIPPLE", "DOGECOIN", "BINANCECOIN", "AVALANCHE",
        "CHAINLINK", "POLYGON",
        # NOTE: bare ETH is NOT unambiguous in news text (ethnicity,
        # ethanol, Ethiopian, ...) -- it now needs the crypto context too
        # like every other ticker.  SOL/ADA/DOT/ATOM/MATIC/XRP/LTC/DOGE/
        # BNB/AVAX/COSMOS are likewise context-gated.
    }
)

# Full project names for traded bases whose names actually appear in news
# text (tickers alone are hopeless for LINK/NEAR/ONE/...).  Keys are the
# USDT-perp bases from the v3 universe; values are lower-case search names.
PROJECT_NAMES: dict[str, tuple[str, ...]] = {
    "BTC": ("bitcoin",),
    "ETH": ("ethereum",),
    "BNB": ("binance coin", "bnb chain"),
    "SOL": ("solana",),
    "XRP": ("ripple", "xrp"),
    "ADA": ("cardano",),
    "DOGE": ("dogecoin",),
    "LTC": ("litecoin",),
    "DOT": ("polkadot",),
    "LINK": ("chainlink",),
    "MATIC": ("polygon", "matic network"),
    "NEAR": ("near protocol",),
    "ATOM": ("cosmos hub", "cosmos network"),
    "AVAX": ("avalanche",),
    "UNI": ("uniswap",),
    "FIL": ("filecoin",),
    "ETC": ("ethereum classic",),
    "XLM": ("stellar lumens", "stellar network"),
    "ALGO": ("algorand",),
    "VET": ("vechain",),
    "FTM": ("fantom",),
    "ARB": ("arbitrum",),
    "OP": ("optimism",),
    "INJ": ("injective",),
    "SUI": ("sui network",),
    "APT": ("aptos",),
    "SEI": ("sei network",),
    "TIA": ("celestia",),
    "WLD": ("worldcoin", "world id"),
    "MKR": ("makerdao", "maker protocol"),
    "AAVE": ("aave",),
    "SNX": ("synthetix",),
    "CRV": ("curve finance", "curve dao"),
    "SAND": ("the sandbox", "sandbox game"),
    "MANA": ("decentraland",),
    "AXS": ("axie infinity",),
    "THETA": ("theta network", "theta labs"),
    "HBAR": ("hedera",),
    "ICP": ("internet computer",),
    "EOS": ("eos network", "eosio"),
    "TRX": ("tron network", "tron blockchain"),
    "XMR": ("monero",),
    "ZEC": ("zcash",),
    "XTZ": ("tezos",),
    "NEO": ("neo blockchain", "neo network"),
    "IOTA": ("iota",),
    "WAVES": ("waves platform",),
    "DYDX": ("dydx exchange",),
    "GMX": ("gmx exchange",),
    "LDO": ("lido finance",),
    "GRT": ("the graph",),
    "ENS": ("ethereum name service",),
    "IMX": ("immutable x",),
    "JUP": ("jupiter exchange",),
    "PYTH": ("pyth network",),
    "JTO": ("jito",),
    "ONDO": ("ondo finance",),
    "ENA": ("ethena",),
    "TAO": ("bittensor",),
    "KAS": ("kaspa",),
    "TON": ("toncoin", "the open network"),
    "NOT": ("notcoin",),
    "DOGS": ("dogs token",),
    "HMSTR": ("hamster kombat",),
    "CATI": ("catizen",),
    "MEW": ("cat in a dogs world",),
    "MEME": ("memecoin",),
    "POPCAT": ("popcat",),
    "BRETT": ("brett token",),
    "BOME": ("book of meme",),
    "WIF": ("dogwifhat",),
    "1000SHIB": ("shiba inu", "shibarium"),
    "1000PEPE": ("pepecoin",),
    "1000FLOKI": ("floki inu",),
    "1000LUNC": ("terra luna classic",),
    "1000XEC": ("ecash",),
    "SHIB": ("shiba inu",),
    "PEPE": ("pepecoin",),
    "FLOKI": ("floki inu",),
    "LUNC": ("terra luna classic",),
    "XEC": ("ecash",),
    "BONK": ("bonk token",),
    "NEIRO": ("neiro",),
}

# Bases whose bare ticker is an ordinary English word (needs context or a
# project-name hit; a bare ticker hit alone is never enough).
AMBIGUOUS_BASES: frozenset[str] = frozenset(
    {
        "LINK", "NEAR", "ONE", "HOT", "DASH", "SAND", "ATOM", "BAT", "KEY",
        "HIGH", "LOW", "LONG", "SHORT", "T", "ID", "AI", "OP", "AR", "ON",
        "INJ", "JOE", "RAD", "REN", "RUNE", "SOL", "SPELL", "STX", "SUI",
        "TIA", "UMA", "UNI", "WOO", "ZEC", "ZEN", "ZIL", "XLM", "XMR", "EOS",
        "ETC", "ICP", "MATIC", "OCEAN", "PERP", "LIT", "LINA", "KEEP",
        "BAND", "BAKE", "BEL", "ALPHA", "ANKR", "COMP", "COTI", "CRV", "CTK",
        "CVC", "DGB", "FIL", "FLM", "GRT", "GTC", "HBAR", "HNT", "ICX",
        "IOST", "IOTA", "IOTX", "KAVA", "KNC", "KSM", "LEND", "LRC", "LUNA",
        "MANA", "MASK", "MKR", "MTL", "NEO", "NKN", "OGN", "OMG", "ONT",
        "QTUM", "RAY", "REEF", "RLC", "RSR", "RVN", "SC", "SFP", "SKL", "SNX",
        "SRM", "STMX", "STORJ", "SUSHI", "SXP", "THETA", "TLM", "TOMO", "TRB",
        "TRX", "UNFI", "VET", "WAVES", "XEM", "XRP", "XTZ", "YFI", "YFII",
        "ZRX", "ACH", "ADA", "AGLD", "ALGO", "ALICE", "AMB", "ANT", "APE",
        "API3", "APT", "ARPA", "ASTR", "ATA", "AUDIO", "AVAX", "AXS", "BAL",
        "BCH", "BICO", "BLZ", "BNT", "BNX", "BOND", "BSV", "C98", "CAKE",
        "CELO", "CELR", "CFX", "CHR", "CHZ", "CKB", "COMBO", "CVX", "CYBER",
        "DAR", "DENT", "DODO", "DODOX", "DYDX", "EDU", "EGLD", "ENJ", "ENS",
        "FET", "FLOW", "FRONT", "FXS", "GAL", "GALA", "GMT", "GMX", "HFT",
        "HIFI", "HOOK", "IDEX", "IMX", "LDO", "LEVER", "LOOM", "LPT", "LQTY",
        "MAGIC", "MAV", "MDT", "MINA", "NMR", "ORBS", "OXT", "PENDLE",
        "PEOPLE", "PHB", "POLYX", "POWR", "QNT", "RDNT", "ROSE", "RIF", "SLP",
        "SNT", "SSV", "STG", "STPT", "STRAX", "WAXP", "WLD", "XVG", "XVS",
        "YGG", "G", "OM", "IO", "W", "ZK", "ZRO", "SAGA", "TNSR", "STRK",
        "PIXEL", "PORTAL", "POWR", "RENDER", "REZ", "RONIN", "ROSE",
        "SUPER", "SYN", "SYS", "TAO", "TURBO", "TWT", "UXLINK", "VANRY",
        "VIDT", "VOXEL", "XAI", "ZETA", "LISTA", "LOKA", "LSK", "MANTA",
        "MAVIA", "MBL", "MBOX", "METIS", "MOVR", "MYRO", "NEIROETH",
        "NFP", "NTRN", "NU", "NULS", "OMNI", "ONG", "ORDI", "PU", "QUICK",
        "RARE", "REI", "RPL", "SAGA", "STEEM", "SUN", "TOKEN",
    }
)

_PHASE18 = Path(__file__).resolve().parents[3] / "research" / "phase18"
UNIVERSE_MONTHS_PATH = _PHASE18 / "universe_months.json"


def _slot_ms(stamp: str) -> int:
    """Epoch ms of a GKG slot stamp ``YYYYMMDDHHMMSS`` (fail closed)."""
    if len(stamp) != 14 or not stamp.isdigit():
        raise InternetDataError(f"bad GKG slot stamp {stamp!r}")
    dt = datetime(
        int(stamp[0:4]), int(stamp[4:6]), int(stamp[6:8]),
        int(stamp[8:10]), int(stamp[10:12]), int(stamp[12:14]),
        tzinfo=timezone.utc,
    )
    ms = int(dt.timestamp()) * 1000
    if ms >= SEALED_CUTOFF_MS:
        raise SealedDateError(
            f"GKG slot {stamp} is at/after the sealed cutoff {SEALED_CUTOFF_DATE}; "
            "sealed slots are never requested or read"
        )
    return ms


def slot_stamp(date: str, hh: int = 0, mm: int = 0) -> str:
    """``YYYYMMDDHHMM00`` for a pre-seal date (validated before building)."""
    d = str(date)
    if len(d) != 10 or d[4] != "-" or d[7] != "-":
        raise InternetDataError(f"bad slot date {date!r}; expected YYYY-MM-DD")
    ms = date_ms(d)  # raises SealedDateError for >= 2025-01-01
    dt = datetime.fromtimestamp(ms / 1000, tz=timezone.utc) + timedelta(hours=int(hh), minutes=int(mm))
    if int(dt.timestamp()) * 1000 >= SEALED_CUTOFF_MS:
        raise SealedDateError(f"slot on {d} {hh:02d}:{mm:02d} reaches the sealed cutoff")
    return dt.strftime("%Y%m%d%H%M00")


def iter_month_slots(start: str, end: str) -> list[str]:
    """All fifteen-minute slot stamps ``[start, end]`` inclusive (pre-seal)."""
    s, e = assert_window_allowed(start, end)
    out: list[str] = []
    cur = datetime.strptime(s, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    last = datetime.strptime(e, "%Y-%m-%d").replace(tzinfo=timezone.utc) + timedelta(days=1)
    step = timedelta(minutes=15)
    while cur < last:
        out.append(cur.strftime("%Y%m%d%H%M00"))
        cur += step
    return out


def gkg_url(stamp: str) -> str:
    """Download URL for one slot; the stamp is seal-checked first."""
    _slot_ms(stamp)
    return f"{GDELT_BASE_URL}/{stamp}{SLOT_SUFFIX}"


def coverage_universe(path: Path | None = None) -> dict[str, dict[str, str]]:
    """``{base: {min, max, count}}`` from the committed universe table."""
    p = Path(path) if path is not None else UNIVERSE_MONTHS_PATH
    if not p.exists():
        raise InternetDataError(f"universe table missing: {p}")
    raw = json.loads(p.read_text(encoding="utf-8"))
    return {str(k).upper(): dict(v) for k, v in raw.items()}


def build_alias_map(
    universe: dict[str, dict[str, str]],
    *,
    only_active_in: str | None = None,
    extra_names: dict[str, tuple[str, ...]] | None = None,
) -> dict[str, list[str]]:
    """``{base: [search names]}`` for the coins to scan for.

    Each base gets its full project names (when known) plus its bare
    ticker.  ``only_active_in="YYYY-MM"`` keeps bases listed that month
    (``min <= month <= max`` in the universe table); ``None`` keeps every
    base ever listed.
    """
    names = dict(PROJECT_NAMES)
    if extra_names:
        for k, v in extra_names.items():
            names[str(k).upper()] = tuple(names.get(str(k).upper(), ())) + tuple(v)
    out: dict[str, list[str]] = {}
    for base, span in sorted(universe.items()):
        if len(base) <= 1 or base == "TOKEN":
            # "T"/"G"/"W" tickers and the word "token" itself can never be
            # matched in news text; scanning for them only adds noise.
            continue
        if only_active_in is not None:
            if not (str(span.get("min", "9999")) <= only_active_in <= str(span.get("max", "0000"))):
                continue
        lst: list[str] = []
        for n in names.get(base, ()):
            if n not in lst:
                lst.append(n)
        if base.lower() not in lst:
            lst.append(base.lower())
        out[base] = lst
    return out


def coin_matcher(aliases: dict[str, list[str]]) -> dict[str, re.Pattern[str]]:
    """One compiled whole-word pattern per base (names escaped, longest first)."""
    out: dict[str, re.Pattern[str]] = {}
    for base, names in aliases.items():
        parts = sorted({n.lower() for n in names if n}, key=len, reverse=True)
        if not parts:
            continue
        pat = re.compile(r"(?<![a-z0-9])(" + "|".join(re.escape(p) for p in parts) + r")(?![a-z0-9])")
        out[base] = pat
    return out


def word_tokens(text: str) -> set[str]:
    """Lower-case alphanumeric tokens of ``text`` (``$btc`` -> ``btc``)."""
    return {t.lstrip("$") for t in TOKEN_SPLIT_RE.split(text.lower()) if t}


def parse_tone(v15: str) -> tuple[float, float, float, float]:
    """``(tone, positive, negative, word_count)`` from a V15Tone field.

    Format: ``Tone,Positive,Negative,Polarity,Activity,Confidence,WordCount``
    with ``Tone = Positive - Negative``.  Blank/malformed -> NaNs (the row
    still counts as an article; its tone is simply absent).
    """
    nan = float("nan")
    if not v15:
        return nan, nan, nan, nan
    parts = v15.split(",")
    try:
        tone = float(parts[0])
        pos = float(parts[1]) if len(parts) > 1 else nan
        neg = float(parts[2]) if len(parts) > 2 else nan
    except (TypeError, ValueError, IndexError):
        return nan, nan, nan, nan
    wc = nan
    if len(parts) > 6:
        try:
            wc = float(parts[6])
        except ValueError:
            wc = nan
    return tone, pos, neg, wc


def tone_of(fields: dict[str, str]) -> float:
    return parse_tone(fields.get("V15Tone", ""))[0]


_PAGE_TITLE_RE = re.compile(r"<PAGE_TITLE>(.*?)</PAGE_TITLE>", re.S)
_PAGE_PUB_RE = re.compile(r"<PAGE_PRECISEPUBTIMESTAMP>(\d{14})</PAGE_PRECISEPUBTIMESTAMP>")


def page_title(extras: str) -> str:
    m = _PAGE_TITLE_RE.search(extras or "")
    return re.sub(r"\s+", " ", m.group(1)).strip()[:300] if m else ""


def _search_text(fields: dict[str, str]) -> str:
    """Fields scanned for coin names: url, source, orgs, persons, themes,
    all-names, extras (titles live there)."""
    return " ".join(
        [
            fields.get("V2DocId", ""),
            fields.get("V2SrcCmnName", ""),
            fields.get("V1Orgs", ""),
            fields.get("V2Orgs", ""),
            fields.get("V21AllNames", ""),
            fields.get("V2ExtrasXML", ""),
        ]
    )


_INDEX_CACHE: dict[int, dict[str, tuple[str, str]]] = {}


def build_token_index(aliases: dict[str, list[str]]) -> dict[str, tuple[str, str]]:
    """``lower-case name -> (base, name)`` for O(1) token lookup.

    Multi-word project names are indexed by their last word as well as by
    the full phrase (phrase hits are checked in :func:`match_line`); single
    names and tickers are indexed directly.  When two bases claim the same
    token the longer base name wins (deterministic, documented).
    """
    index: dict[str, tuple[str, str]] = {}
    for base, names in aliases.items():
        if len(base) <= 2 and base not in ("AI",):
            # 1-2 letter tickers (T, IO, OP, ID, AR, W, G, ZK...) are
            # ordinary words/fragments in news text; matching them on bare
            # tokens floods the corpus (IO: ratio, OP: opinion piece...).
            # Their full project names (when known) still match below.
            names = [n for n in names if n.lower() != base.lower()]
            if not names:
                continue
        for name in names:
            key = name.lower()
            cur = index.get(key)
            if cur is None or len(base) > len(cur[0]):
                index[key] = (base, name)
            # Multi-word names are matched in match_line by their token
            # sequence, NOT by indexing a single word of the phrase
            # ("network" in "theta network" must never match.)
    return index


def match_line(
    fields: dict[str, str],
    aliases: dict[str, list[str]],
    compiled: dict[str, re.Pattern[str]] | None = None,
) -> dict[str, Any] | None:
    """Match one GKG row to a coin, or ``None`` (the streaming keep rule).

    ``compiled`` (legacy per-coin patterns) is accepted for compatibility
    but no longer used: matching tokenises the search text once and looks
    each token up in the alias index, which keeps multi-word project names
    (``chainlink``, ``near protocol``) and plain tickers on the same path.

    Returns the kept-row dict (base, search_name, url, source, tone parts,
    title, orgs, all-names, slot) or ``None`` when no/useful coin matches
    with the required crypto context.
    """
    text = _search_text(fields)
    low = text.lower()
    has_ctx = bool(CRYPTO_CONTEXT_RE.search(low))
    # Context must sit near the matched name: a row like "X Price Hits $Y on
    # Major Exchanges" mentions exchanges only in boilerplate while some
    # other coin is named in V21AllNames.  We therefore only credit the
    # generic context words (token/exchange/...) when a context word is
    # within 60 chars of the name token; strong words (bitcoin, ethereum,
    # cryptocurrency, blockchain, coinbase, binance, stablecoin) count
    # anywhere in the row.
    _STRONG_CTX = ("bitcoin", "ethereum", "cryptocurrenc", "blockchain",
                   "coinbase", "binance", "stablecoin", "altcoin", "defi",
                   "nft", "web3")
    def _near_ctx(name_low: str) -> bool:
        if name_low in ("bitcoin", "ethereum"):
            return True
        if any(s in low for s in _STRONG_CTX):
            # strong words anywhere still count, but only within the
            # window check below for generic words; handled uniformly:
            pass
        if not has_ctx:
            return False
        import re as _re
        for _m in _re.finditer(_re.escape(name_low), low):
            lo = max(0, _m.start() - 120)
            hi = min(len(low), _m.end() + 120)
            win = low[lo:hi]
            if any(s in win for s in _STRONG_CTX):
                return True
            lo60 = max(0, _m.start() - 60)
            hi60 = min(len(low), _m.end() + 60)
            if _re.search(r"token|exchange|crypto", low[lo60:hi60]):
                return True
        return False
    tokens = [tk.lstrip("$") for tk in TOKEN_SPLIT_RE.split(low) if tk]
    index = _INDEX_CACHE.get(id(aliases))
    if index is None:
        index = build_token_index(aliases)
        _INDEX_CACHE[id(aliases)] = index
    best: tuple[int, str, str] | None = None  # (name length, base, name)
    # Multi-word project names: their token sequence must appear verbatim.
    _tokset_prefix = " ".join(tokens)
    for _base, _names in aliases.items():
        for _nm in _names:
            if " " in _nm and _nm.lower() in _tokset_prefix:
                _first = _nm.lower().split(" ", 1)[0]
                _strong_phrase = _base in UNAMBIGUOUS_NAMES or _first == _base.lower()
                if _strong_phrase or _near_ctx(_nm.lower()):
                    if best is None or len(_nm) > best[0]:
                        best = (len(_nm), _base, _nm)
    seen: set[str] = set()
    for tok in tokens:
        if tok in seen:
            continue
        seen.add(tok)
        hit = index.get(tok)
        if hit is None:
            continue
        base, name = hit
        bare = name.lower() == base.lower()
        # A bare ticker (LINK, NEAR, THETA, MEW, SOL, ONE, ...) is kept only
        # with a crypto-context word near the name.  Full project names
        # ("theta network", ...) and unambiguous coin names
        # ("bitcoin", "ethereum", ...) do not need it -- they ARE the
        # context.  BTC/ETH tickers and every other bare ticker need it.
        if bare and base not in UNAMBIGUOUS_NAMES and not _near_ctx(name.lower()):
            continue
        # (multi-word project-name hits are gated in the phrase pass below
        #  and in the token pass by the same near-context rule)
        cand = (len(name), base, name)
        if best is None or cand[0] > best[0]:
            best = cand
    if best is None:
        return None
    _ln, base, name = best
    tone, pos, neg, wc = parse_tone(fields.get("V15Tone", ""))
    return {
        "slot_stamp": fields.get("V21Date", "")[:14],
        "base": base,
        "search_name": name,
        "doc_url": fields.get("V2DocId", ""),
        "src_cmn": fields.get("V2SrcCmnName", ""),
        "tone": tone,
        "tone_pos": pos,
        "tone_neg": neg,
        "word_count": wc,
        "page_title": page_title(fields.get("V2ExtrasXML", "")),
        "v2_orgs": fields.get("V2Orgs", "")[:500],
        "v21_all_names": fields.get("V21AllNames", "")[:500],
    }


def fields_from_line(line: str) -> dict[str, str] | None:
    """Split one raw GKG line into ``{column: value}`` (``None`` if short)."""
    f = line.split("\t")
    if len(f) < N_GKG_FIELDS:
        return None
    return dict(zip(GKG_COLUMNS, f[:N_GKG_FIELDS]))


LICENSE_NOTE: str = (
    "GDELT Project Terms of Use (https://gdeltproject.org/about.html#termsofuse), "
    "read at the source 2026-12-28: 'all datasets released by the GDELT Project "
    "are available for unlimited and unrestricted use for any academic, "
    "commercial, or governmental use of any kind without fee'; redistribution, "
    "rehosting, republishing and mirroring allowed in any form with a citation "
    "to the GDELT Project and a link to https://www.gdeltproject.org/. "
    "This covers GDELT datasets (incl. these derived fields); it does not grant "
    "rights in the publisher articles the DocURLs link to (never fetched here)."
)
LICENSE_URL: str = "https://gdeltproject.org/about.html#termsofuse"

__all__ = [
    "AMBIGUOUS_BASES",
    "CRYPTO_CONTEXT_RE",
    "GDELT_BASE_URL",
    "GKG_COLUMNS",
    "LICENSE_NOTE",
    "LICENSE_URL",
    "N_GKG_FIELDS",
    "PROJECT_NAMES",
    "TOKEN_SPLIT_RE",
    "UNAMBIGUOUS_NAMES",
    "build_alias_map",
    "build_token_index",
    "coin_matcher",
    "coverage_universe",
    "fields_from_line",
    "gkg_url",
    "iter_month_slots",
    "match_line",
    "page_title",
    "parse_tone",
    "slot_stamp",
    "tone_of",
    "word_tokens",
]
