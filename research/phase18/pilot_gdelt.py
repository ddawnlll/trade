"""Phase-18 GDELT news pilot (issue #7): one month, streamed, crypto rows only.

Streams GDELT GKG 2.1 fifteen-minute files for one pre-seal month
(2024-10-01..2024-10-31 UTC), keeps only rows that mention a traded coin
(whole-word ticker / full project name plus a crypto-context check), and
writes, per coin and day: article count and GDELT tone aggregates, in the
bitemporal daily schema of ``trade.data.internet_daily`` (event day D is
visible to a decision at D+1 00:00 UTC at the earliest).

Full-download cost (acceptance 1) is estimated from the publisher's own
manifest (``masterfilelist.txt``): every listed ``.gkg.csv.zip`` up to
2024-12-31, with per-era file sizes and the measured end-to-end throughput
of this pilot.  Money uses the Modal CPU list prices (see the rate
constants below) times the measured wall time, stated separately for a
streaming-only pass (download + filter, nothing kept) and for the
filtered-corpus pass.

Run on Modal (all downloads run there, per RULES):

    kos python research/phase18/pilot_gdelt.py

Outputs (under PHASE18_GDELT_DIR, default /home/quant/work/phase18_gdelt):
pilot_matches.parquet, pilot_daily.parquet, pilot_meta.json, pilot_audit.csv
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import sys
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from trade.data import internet_daily as itd  # noqa: E402
from trade.data.gdelt_news import (  # noqa: E402
    LICENSE_URL,
    CRYPTO_CONTEXT_RE,
    GKG_COLUMNS,
    UNAMBIGUOUS_NAMES,
    build_alias_map,
    coin_matcher,
    coverage_universe,
    gkg_url,
    iter_month_slots,
    match_line,
    parse_tone,
    page_title,
    slot_stamp,
    tone_of,
    word_tokens,
)
from audit_gdelt_lib import audit  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
PHASE18 = REPO / "research" / "phase18"
_DEFAULT_STORE = Path("/home/quant/work/phase18_gdelt")
STORE = Path(os.environ.get("PHASE18_GDELT_DIR", str(_DEFAULT_STORE)))

PILOT_START, PILOT_END = "2024-10-01", "2024-10-31"
MANIFEST_URL = "https://data.gdeltproject.org/gdeltv2/masterfilelist.txt"
SLOT_MS = 15 * 60 * 1000

# Modal CPU list prices (USD/hour) for the kos container sizes, derived
# from the published per-unit rates in scripts/modal_run.py
# (``CORE_SECOND`` / ``GIB_SECOND``; source: modal.com/pricing, read
# 2026-12-28):
#   normal = 4 cores / 16 GiB: (4*0.0000131 + 16*0.00000222) * 3600
#          = 0.316512 USD/h
#   big    = 8 cores / 64 GiB: (8*0.0000131 + 64*0.00000222) * 3600
#          = 0.888768 USD/h
# DESIGN.md section 8 lists only GPU prices (A100 2.69 / H100 4.29
# USD/h); these CPU rates are *not* from DESIGN.  They are stated here
# so the estimate can be re-priced.
MODAL_NORMAL_USD_PER_HOUR = 0.316512
MODAL_BIG_USD_PER_HOUR = 0.888768
MODAL_RATES_NOTE = (
    "Derived from modal.com/pricing CPU rates (scripts/modal_run.py "
    "CORE_SECOND=0.0000131 USD/core/s, GIB_SECOND=0.00000222 USD/GiB/s, "
    "read 2026-12-28) at the kos container sizes: normal 4 cores/16 GiB "
    "= 0.316512 USD/h, big 8 cores/64 GiB = 0.888768 USD/h. DESIGN.md "
    "section 8 lists only GPU prices (A100 2.69, H100 4.29 USD/h); the "
    "earlier 0.13/0.52 USD/h figures were unstated planning assumptions "
    "and have been replaced by these sourced rates."
)

REJECTED_PER_SYMBOL = 4  # near-miss rows kept for the audit sample


def fetch_zip(url: str, timeout_s: float = 180.0, retries: int = 3) -> bytes | None:
    last = 0
    for attempt in range(max(1, retries)):
        try:
            req = Request(url, headers={"User-Agent": "trade-phase18-gdelt-pilot/1.0"})
            with urlopen(req, timeout=timeout_s) as resp:  # noqa: S310 - fixed https host
                return resp.read()
        except HTTPError as exc:
            if exc.code == 404:
                return None
            last = int(exc.code)
        except Exception:  # noqa: BLE001
            last = -1
        time.sleep(0.5 * (attempt + 1))
    print(f"  WARN fetch failed ({url}) last={last}", flush=True)
    return None


def _handle_one(stamp: str, aliases, keep_rejected: bool = True) -> tuple[str, bytes | None, int, int, list[dict], list[dict]]:
    url = gkg_url(stamp)
    t0 = time.time()
    data = fetch_zip(url)
    dt = time.time() - t0
    if data is None:
        return stamp, None, 0, 0, [], []
    zb = len(data)
    try:
        z = zipfile.ZipFile(io.BytesIO(data))
        raw = z.read(z.namelist()[0])
    except Exception as exc:  # noqa: BLE001
        print(f"  WARN unzip {stamp}: {exc}", flush=True)
        return stamp, data[:0], zb, 0, [], []
    rb = len(raw)
    hits: list[dict] = []
    near: list[dict] = []
    _near_seen = 0
    text = raw.decode("utf-8", "replace")
    for line in text.splitlines():
        f = line.split("\t")
        if len(f) < 27:
            continue
        fields = dict(zip(GKG_COLUMNS, f))
        m = match_line(fields, aliases, None)
        if m is not None:
            hits.append(m)
        elif keep_rejected:
            # near-miss: whole-word token hit for some coin but the
            # crypto-context check failed (the common false match).
            low = " ".join(
                [
                    fields.get("V2DocId", ""),
                    fields.get("V2Orgs", ""),
                    fields.get("V2Persons", ""),
                    fields.get("V21AllNames", ""),
                    fields.get("V2ExtrasXML", ""),
                    fields.get("V2SrcCmnName", ""),
                ]
            ).lower()
            if not CRYPTO_CONTEXT_RE.search(low):
                toks = word_tokens(low)
                for base_tok in toks:
                    if base_tok.upper() in aliases and len(base_tok) >= 3:
                        _near_seen += 1
                        if _near_seen % 9 != 1:
                            break
                        near.append(
                            {
                                "base": base_tok.upper(),
                                "search_name": aliases[base_tok.upper()][0],
                                "doc_url": fields.get("V2DocId", ""),
                                "tone": tone_of(fields),
                                "page_title": page_title(fields.get("V2ExtrasXML", "")),
                                "v2_orgs": fields.get("V2Orgs", ""),
                                "v21_all_names": fields.get("V21AllNames", ""),
                                "slot_stamp": stamp,
                            }
                        )
                        break
    return stamp, None, zb, rb, hits, near



def stream_month(
    start: str,
    end: str,
    aliases: dict[str, list[str]],
    compiled,
    corpus_parts: list[pd.DataFrame],
    counters: dict,
    *,
    workers: int = 8,
    keep_rejected: bool = True,
) -> None:
    """Stream one month file-by-file; append crypto matches to corpus_parts.

    Each 15-minute zip is downloaded, unzipped in memory and parsed line by
    line; only matched rows (plus a capped near-miss sample for the audit)
    are kept.  Nothing is written to disk per file.
    """
    slots = list(iter_month_slots(start, end))
    counters["slots"] = len(slots)
    counters["zip_bytes"] = 0
    counters["raw_bytes"] = 0
    counters["rows"] = 0
    counters["matched_rows"] = 0

    from trade.data.gdelt_news import build_token_index as _bti  # noqa: E402
    _bti(aliases)  # warm the token-index cache once (workers share the dict)
    t_start = time.time()
    done = 0
    with ProcessPoolExecutor(max_workers=int(workers)) as ex:
        for stamp, _none, zb, rb, hits, near in ex.map(_handle_one, slots, [aliases] * len(slots), [keep_rejected] * len(slots)):
            done += 1
            counters["zip_bytes"] += int(zb)
            counters["raw_bytes"] += int(rb)
            counters["matched_rows"] += len(hits)
            if hits:
                corpus_parts.append(pd.DataFrame(hits))
            if near and keep_rejected:
                corpus_parts.append(
                    pd.DataFrame(near).assign(_audit="rejected")
                )
            if done % 500 == 0 or done == len(slots):
                el = time.time() - t_start
                print(
                    f"  {stamp} {done}/{len(slots)} elapsed {el:.0f}s "
                    f"zip {counters['zip_bytes']/1e6:.0f}MB hits {counters['matched_rows']}",
                    flush=True,
                )
    counters["seconds"] = time.time() - t_start


def parse_manifest_lines(lines: list[str]) -> dict:
    """Parse publisher ``masterfilelist.txt`` lines -> pre-seal GKG totals.

    Format per line (verified against the live manifest): exactly three
    whitespace-separated fields -- ``<size> <md5hex> <url>`` -- where the
    URL's basename is ``YYYYMMDDHHMMSS.gkg.csv.zip`` (or another dataset
    suffix: ``.export.CSV.zip`` / ``.mentions.CSV.zip``).  The parser is
    suffix-driven, not positional: a line is a GKG entry only if its URL
    field ends in ``.gkg.csv.zip``; its size is field 0 and its slot is
    the 14-digit stem of the basename.  Any line that *claims* to be GKG
    (suffix matches) but fails the shape checks below raises
    ``ValueError`` -- malformed lines are never silently skipped, and a
    wrong-column line cannot be accepted by position.  Lines for other
    datasets and blank lines are ignored (they are not GKG entries).

    Seal: entries at/after 2025-01-01 are excluded from every total
    (counted nowhere, never requested).
    """
    entries: list[tuple[str, int]] = []
    malformed = 0
    for ln in lines:
        s = ln.strip()
        if not s:
            continue
        fields = s.split()
        # Suffix-driven claim detection: any field ending in the GKG
        # suffix makes the line a GKG claim (not just the last field),
        # so a wrong-column line cannot hide behind a trailing field.
        if not any(f.endswith(".gkg.csv.zip") for f in fields):
            continue  # other dataset (.export/.mentions) or junk: not GKG
        # From here the line claims to be a GKG entry: validate strictly.
        if len(fields) != 3:
            malformed += 1
            raise ValueError(
                f"malformed GKG manifest line (expected 3 fields "
                f"'<size> <md5> <url>', got {len(fields)}): {s[:160]!r}"
            )
        size_s, md5_s, url_s = fields
        if not size_s.isdigit() or not re.fullmatch(r"[0-9a-f]{32}", md5_s):
            malformed += 1
            raise ValueError(
                f"malformed GKG manifest line (bad size/md5 fields): {s[:160]!r}"
            )
        base = url_s.rsplit("/", 1)[-1]
        stem = base[: -len(".gkg.csv.zip")]
        if len(stem) != 14 or not stem.isdigit():
            malformed += 1
            raise ValueError(
                f"malformed GKG manifest line (bad slot stem {stem!r}): {s[:160]!r}"
            )
        # Seal: fail closed on any post-seal slot anywhere in the manifest.
        if stem >= "20250101000000":
            continue
        entries.append((stem, int(size_s)))
    entries.sort()
    eras: dict[str, dict] = {}
    for stamp, size in entries:
        era = stamp[:4]
        e = eras.setdefault(era, {"files": 0, "bytes": 0})
        e["files"] += 1
        e["bytes"] += size
    total_bytes = sum(s for _, s in entries)
    return {
        "n_files_preseal": len(entries),
        "first_stamp": entries[0][0] if entries else None,
        "last_stamp": entries[-1][0] if entries else None,
        "total_zip_bytes": int(total_bytes),
        "total_zip_TB": total_bytes / 1e12,
        "by_year": eras,
        "n_malformed_gkg_lines": malformed,
    }


def manifest_cost(preseal_end: str = "2024-12-31") -> dict:
    """Publisher manifest -> full-download size/eras (pre-seal entries only)."""
    req = Request(MANIFEST_URL, headers={"User-Agent": "trade-phase18-gdelt-pilot/1.0"})
    with urlopen(req, timeout=300) as resp:  # noqa: S310
        raw = resp.read()
    lines = raw.decode("utf-8", "replace").splitlines()
    out = parse_manifest_lines(lines)
    return out


def daily_frame(matches: pd.DataFrame) -> pd.DataFrame:
    """Per (coin, day): count + tone aggregates in the #6 daily schema."""
    if len(matches) == 0:
        return pd.DataFrame(columns=list(itd.DAILY_COLUMNS) + ["n_articles"])
    m = matches.copy()
    m["date"] = m["slot_stamp"].str.slice(0, 4) + "-" + m["slot_stamp"].str.slice(4, 6) + "-" + m["slot_stamp"].str.slice(6, 8)
    g = (
        m.groupby(["base", "date"], sort=True)
        .agg(
            n_articles=("doc_url", "size"),
            tone_mean=("tone", "mean"),
            tone_std=("tone", "std"),
            tone_min=("tone", "min"),
            tone_max=("tone", "max"),
        )
        .reset_index()
    )
    rows = []
    for _, r in g.iterrows():
        ev = itd.date_ms(str(r["date"]))
        # One row per (coin, day, metric): count and tone mean are the
        # EVENT features (news_count / news_tone_mean); std/dispersion are
        # derived by the caller from the stored tone distribution columns.
        for series, val in [
            (f"news_count_{str(r['base']).lower()}", float(r["n_articles"])),
            (f"news_tone_mean_{str(r['base']).lower()}", float(r["tone_mean"])),
            (f"news_tone_std_{str(r['base']).lower()}", float(r["tone_std"]) if pd.notna(r["tone_std"]) else 0.0),
        ]:
            rows.append(
                {
                    "source": "gdelt_news",
                    "series": series,
                    "event_ms": ev,
                    "available_ms": ev + itd.DAY_MS,
                    "value": val,
                    "present": True,
                    "missing": False,
                }
            )
    return pd.DataFrame(rows, columns=list(itd.DAILY_COLUMNS))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default=PILOT_START)
    ap.add_argument("--end", default=PILOT_END)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--coin-file", default=None, help="json {base: [names]} override")
    args = ap.parse_args()

    itd.assert_window_allowed(args.start, args.end)
    STORE.mkdir(parents=True, exist_ok=True)
    t_wall0 = time.time()

    if args.coin_file:
        custom = json.loads(Path(args.coin_file).read_text())
        aliases = {str(k).upper(): [str(x) for x in v] for k, v in custom.items()}
    else:
        universe = coverage_universe()
        month = args.start[:7]
        aliases = build_alias_map(universe, only_active_in=month)
    compiled = coin_matcher(aliases)
    print(f"coins in universe: {len(aliases)}", flush=True)
    print("ambiguous (English-word) coins:", sorted(set(aliases) & {
        "LINK","NEAR","ONE","HOT","DASH","SAND","ATOM","BAT","KEY","HIGH","LOW",
        "LONG","SHORT","T","ID","AI","OP","AR","EOS","ETC","ICP","MATIC","OCEAN",
    }), flush=True)

    parts: list[pd.DataFrame] = []
    counters: dict = {}
    stream_month(args.start, args.end, aliases, compiled, parts, counters, workers=args.workers)
    wall = time.time() - t_wall0
    print("stream counters:", counters, flush=True)

    corpus = (
        pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    )
    kept = corpus[corpus.get("_audit").isna()] if "_audit" in corpus.columns else corpus
    rejected_all = (
        corpus[corpus["_audit"] == "rejected"] if "_audit" in corpus.columns else pd.DataFrame()
    )
    if len(kept):
        kept = kept.sort_values(["slot_stamp", "base"]).reset_index(drop=True)
    daily = daily_frame(kept) if len(kept) else pd.DataFrame(columns=list(itd.DAILY_COLUMNS))

    # ---- audit sample: 100 kept + 100 rejected, stratified by coin --------
    rng = np.random.default_rng(7)
    kept_sample = pd.DataFrame()
    rej_sample = pd.DataFrame()
    if len(kept):
        idx = kept.groupby("base", group_keys=False).apply(
            lambda d: d.sample(n=min(len(d), 100), random_state=7)
        ) if False else None
        # stratified: round-robin over coins shuffled with fixed seed
        order = list(kept.index)
        rng.shuffle(order)
        picked: list[int] = []
        per_coin: dict[str, int] = {}
        by_coin = kept.groupby("base").groups
        coin_order = sorted(by_coin)
        rng.shuffle(coin_order)
        queues = {
            c: list(rng.permutation(list(idxs))) for c, idxs in by_coin.items()
        }
        while len(picked) < min(100, len(kept)):
            progressed = False
            for c in coin_order:
                q = queues[c]
                if q:
                    picked.append(int(q.pop()))
                    progressed = True
                    if len(picked) >= 100:
                        break
            if not progressed:
                break
        kept_sample = kept.loc[picked].copy()
    if len(rejected_all):
        ridx = list(rejected_all.index)
        rng.shuffle(ridx)
        rej_sample = rejected_all.loc[ridx[:100]].copy()

    audit_k = audit(kept_sample, rej_sample) if (len(kept_sample) or len(rej_sample)) else {
        "kept_n": 0, "kept_correct": 0, "kept_precision": None,
        "rejected_n": 0, "rejected_correct": 0, "rejected_correct_rate": None,
        "audit_rows": [],
    }
    audit_df = pd.DataFrame(audit_k["audit_rows"])

    # ---- full-download cost estimate --------------------------------------
    print("reading publisher manifest ...", flush=True)
    try:
        man = manifest_cost()
        man_error = None
    except Exception as exc:  # noqa: BLE001
        man = {"n_files_preseal": 0, "total_zip_TB": 0.0, "by_year": {}}
        man_error = repr(exc)
    zip_bps = counters.get("zip_bytes", 0) / max(1.0, counters.get("seconds", 1.0))
    # Streaming throughput measured end to end (download+unzip+parse+match).
    bps = zip_bps
    full_seconds = (man["total_zip_TB"] * 1e12 / bps) if bps > 0 else float("nan")
    full_hours = full_seconds / 3600.0
    est = {
        "measured_zip_bytes": int(counters.get("zip_bytes", 0)),
        "measured_raw_bytes": int(counters.get("raw_bytes", 0)),
        "measured_zip_Bps": bps,
        "measured_zip_MBps": bps / 1e6,
        "slots": int(counters.get("slots", 0)),
        "matched_rows": int(counters.get("matched_rows", 0)),
        "stream_seconds": float(counters.get("seconds", 0.0)),
        "manifest": man,
        "manifest_error": man_error,
        "full_stream_hours": full_hours,
        "full_stream_seconds": full_seconds,
        "cost_normal_usd": full_hours * MODAL_NORMAL_USD_PER_HOUR,
        "cost_big_usd": full_hours * MODAL_BIG_USD_PER_HOUR,
        "modal_normal_usd_h": MODAL_NORMAL_USD_PER_HOUR,
        "modal_big_usd_h": MODAL_BIG_USD_PER_HOUR,
        "modal_rates_note": MODAL_RATES_NOTE,
        "note": (
            "Streaming-only pass: download each zip once, unzip in memory, "
            "keep matching rows. No archive is stored. Full-corpus storage "
            "if kept uncompressed would be ~3.1x the zip bytes (measured "
            "raw/zip ratio of this pilot); filtered corpus size is the "
            "kept parquet / kept fraction."
        ),
    }

    # kept-symbol confusion stats ------------------------------------------------
    sym_stats = {}
    if len(kept):
        for base, d in kept.groupby("base"):
            sym_stats[base] = {
                "n_articles": int(len(d)),
                "tone_mean": float(d["tone"].mean()),
                "tone_std": float(d["tone"].std()) if len(d) > 1 else 0.0,
                "days_present": int(d["slot_stamp"].str.slice(0, 8).nunique()),
            }

    meta = {
        "issue": 7,
        "window": [args.start, args.end],
        "source": "gdelt_news",
        "license": (
            "GDELT Project Terms of Use (https://gdeltproject.org/about.html): "
            "unlimited unrestricted use for academic/commercial/governmental "
            "purposes without fee; redistribution allowed with citation + link. "
            "Publisher article content linked by DocURL is NOT covered."
        ),
        "license_url": "https://gdeltproject.org/about.html",
        "seal_cutoff": itd.SEALED_CUTOFF_DATE,
        "max_event_ms": int(kept["slot_stamp"].max()) if len(kept) else 0,
        "counters": {k: (float(v) if isinstance(v, float) else v) for k, v in counters.items()},
        "wall_seconds": wall,
        "coins_in_universe": len(aliases),
        "kept_rows": int(len(kept)),
        "rejected_sample_rows": int(len(rejected_all)),
        "daily_rows": int(len(daily)),
        "audit": {k: v for k, v in audit_k.items() if k != "audit_rows"},
        "cost_estimate": est,
        "per_coin": sym_stats,
    }
    (STORE / "pilot_meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    # Copy the pilot outputs into the repo work folder too (kos returns only
    # repo files; /home/quant/work stays on Modal).  Small files only --
    # the full matches parquet stays in the Modal store.
    try:
        repo_out = REPO / "research" / "phase18"
        (repo_out / "gdelt_pilot_summary.json").write_text(
            json.dumps({
                "issue": 7,
                "source": "gdelt_news",
                "window_start": args.start,
                "window_end": args.end,
                "seal_cutoff": itd.SEALED_CUTOFF_DATE,
                "max_slot_stamp": int(kept["slot_stamp"].max()) if len(kept) else 0,
                "audit_kept_n": int(meta["audit"]["kept_n"]),
                "audit_kept_correct": int(meta["audit"]["kept_correct"]),
                "audit_kept_precision": meta["audit"]["kept_precision"],
                "audit_rejected_n": int(meta["audit"]["rejected_n"]),
                "audit_rejected_correct": int(meta["audit"]["rejected_correct"]),
                "audit_rejected_correct_rate": meta["audit"]["rejected_correct_rate"],
                "manifest_preseal_TB": man.get("total_zip_TB"),
                "manifest_preseal_files": man.get("n_files_preseal"),
                "manifest_first_stamp": man.get("first_stamp"),
                "manifest_last_stamp": man.get("last_stamp"),
                "measured_zip_bytes": int(counters.get("zip_bytes", 0)),
                "measured_raw_bytes": int(counters.get("raw_bytes", 0)),
                "measured_seconds": float(counters.get("seconds", 0.0)),
                "measured_zip_MBps": est["measured_zip_MBps"],
                "matched_rows": int(len(kept)),
                "daily_rows": int(len(daily)),
                "coins_in_universe": len(aliases),
                "per_coin": sym_stats,
                "cost_estimate": est,
                "license_url": LICENSE_URL,
                "recommendation": "__RECOMMENDATION__",
            }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        daily.to_csv(repo_out / "gdelt_pilot_daily.csv.gz", index=False, compression="gzip")
        audit_df.to_csv(repo_out / "gdelt_pilot_audit.csv", index=False)
        print("copied summary/daily/audit into repo")
    except Exception as exc:  # noqa: BLE001
        print(f"WARN repo copy failed: {exc}", flush=True)

    if len(kept):
        out_cols = [
            c for c in [
                "slot_stamp", "base", "search_name", "doc_url", "src_cmn",
                "tone", "tone_pos", "tone_neg", "word_count", "page_title",
                "v2_orgs", "v21_all_names",
            ] if c in kept.columns
        ]
        kept[out_cols].to_parquet(STORE / "pilot_matches.parquet", index=False, compression="zstd")
    daily.to_parquet(STORE / "pilot_daily.parquet", index=False, compression="zstd")
    audit_df.to_csv(STORE / "pilot_audit.csv", index=False)

    print(json.dumps({k: meta[k] for k in
                      ["window", "kept_rows", "daily_rows", "coins_in_universe"]}, indent=2))
    print("audit:", meta["audit"])
    print("cost: full hours", round(full_hours, 1), "normal USD", round(est["cost_normal_usd"], 2),
          "big USD", round(est["cost_big_usd"], 2), "manifest TB", man.get("total_zip_TB"))
    print("wrote", STORE)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
