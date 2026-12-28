"""Download the bounded, seal-safe daily internet series for issue #6.

Windows always end <= 2024-12-31 and no request ever asks for a sealed
date.  Revised FRED series (CPIAUCSL, UNRATE) are fetched as ALFRED
first vintages (``vintage_date`` = window end).  Fear/greed and
DefiLlama return full histories upstream -- the API has no date-range
parameter -- so the parsers drop every post-2024 (sealed) row and only
the requested window is stored; that is measured, never modelled.

Run on Modal (all downloads run there, per RULES):

    kos python scripts/download_internet_daily.py --all --overwrite

Downloads are resumable: a series with both parquet and meta already
present is reused without touching the network (``--overwrite`` refetches).
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from trade.data import internet_daily as itd  # noqa: E402

# Downloads run on Modal (RULES); the container keeps /home/quant/work
# between runs and has no /home/quant/data.  Locally the store is the
# usual /home/quant/data/phase18_internet.  Override with
# PHASE18_INTERNET_DIR in either place.
_DEFAULT_STORE = Path("/home/quant/work/phase18_internet") if Path("/home/quant/work").exists() else Path("/home/quant/data/phase18_internet")
STORE = Path(os.environ.get("PHASE18_INTERNET_DIR", str(_DEFAULT_STORE)))

# Bounded measurement plan (all ends <= 2024-12-31).
PLAN: list[dict] = [
    {"kind": "fear_greed", "window": ("2018-02-01", "2024-12-31")},
    {"kind": "wikipedia", "article": "Bitcoin", "window": ("2015-07-01", "2024-12-31")},
    {"kind": "wikipedia", "article": "Ethereum", "window": ("2015-07-01", "2024-12-31")},
    {"kind": "fred", "series": "DGS10", "window": ("2020-01-01", "2024-12-31")},
    {"kind": "fred", "series": "T10Y2Y", "window": ("2020-01-01", "2024-12-31")},
    {"kind": "fred", "series": "VIXCLS", "window": ("2020-01-01", "2024-12-31")},
    {"kind": "fred", "series": "CPIAUCSL", "window": ("2020-01-01", "2024-12-31"), "vintage": True},
    {"kind": "fred", "series": "UNRATE", "window": ("2020-01-01", "2024-12-31"), "vintage": True},
]

# Full-history windows for the model-blocked recorded sources (parser
# drops post-2024 rows; only used to measure coverage, never modelled).
RECORDED_PLAN: list[dict] = [
    {"kind": "defillama", "window": ("2017-11-27", "2024-12-31")},
    {"kind": "coinmetrics", "asset": "btc", "metric": "AdrActCnt", "window": ("2009-01-03", "2024-12-31")},
]


def run_one(item: dict, overwrite: bool) -> dict:
    kind = item["kind"]
    s, e = item["window"]
    if kind == "fear_greed":
        return itd.download_fear_greed(STORE, s, e, overwrite=overwrite)
    if kind == "wikipedia":
        return itd.download_wikipedia(item["article"], STORE, s, e, overwrite=overwrite)
    if kind == "fred":
        vd = e if item.get("vintage") else None
        return itd.download_fred_series(item["series"], STORE, s, e, vintage_date=vd, overwrite=overwrite)
    if kind == "defillama":
        # The API takes no date range, so this branch validates the
        # requested window against the seal *before* the fetch (the URL
        # itself names no date).  A sealed window is refused with zero
        # network calls; parsers then drop any post-2024 rows upstream.
        s, e = itd.assert_window_allowed(s, e)
        dest = STORE / "defillama_stablecoin.parquet"
        meta = STORE / "defillama_stablecoin.meta.json"
        if dest.exists() and meta.exists() and not overwrite:
            import json
            m = json.loads(meta.read_text(encoding="utf-8"))
            m["from_cache"] = True
            return m
        body, code = itd.fetch_bytes(itd.defillama_url())
        if body is None:
            raise itd.InternetDataError(f"defillama download failed HTTP {code}")
        parsed = itd.parse_defillama_stablecoins(body)
        parsed = parsed.loc[(parsed["date"] >= s) & (parsed["date"] <= e)].reset_index(drop=True)
        daily = itd.make_daily_frame("defillama_stablecoins", "stablecoin_supply_total", parsed)
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".parquet.part")
        daily.to_parquet(tmp, index=False, compression="zstd", compression_level=3)
        tmp.replace(dest)
        info = {
            "source": "defillama_stablecoins", "window": [s, e],
            "n_rows": int(len(daily)),
            "first_event": itd.ms_to_date(int(daily["event_ms"].min())) if len(daily) else None,
            "last_event": itd.ms_to_date(int(daily["event_ms"].max())) if len(daily) else None,
            "parquet_bytes": int(dest.stat().st_size), "from_cache": False,
            "model_allowed": False,
        }
        meta.write_text(__import__("json").dumps(info, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return info
    if kind == "coinmetrics":
        return itd.download_coinmetrics(
            item["asset"], item["metric"], STORE, s, e, overwrite=overwrite
        )
    raise ValueError(kind)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--all", action="store_true", help="run the full bounded plan")
    ap.add_argument("--recorded", action="store_true", help="also download the model-blocked recorded sources")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--only", default=None, help="substring filter on kind/series/article")
    args = ap.parse_args(argv)

    items = list(PLAN)
    if args.recorded:
        items = items + RECORDED_PLAN
    if args.only:
        items = [
            it for it in items
            if args.only in str(it.get("series", "")) or args.only in str(it.get("article", "")) or args.only == it["kind"]
        ]
    if not args.all and not args.only:
        ap.error("pass --all or --only <name>")

    STORE.mkdir(parents=True, exist_ok=True)
    for item in items:
        try:
            info = run_one(item, overwrite=args.overwrite)
            print(info, flush=True)
        except Exception as exc:  # noqa: BLE001 - report and continue with the rest
            print({"item": item, "error": f"{type(exc).__name__}: {exc}"}, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
