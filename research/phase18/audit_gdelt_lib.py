"""Rejected-match audit sample for the GDELT pilot (issue #7).

Classifies 100 kept matches (article really about the coin?) and 100 rejected
near-matches (article really not about the coin, rejected correctly?) by
hand rules on the article title + URL.  This is a *string* audit, not a
human reading: it needs no network and no sealed data.  The verdict of this
script is reproducible and the 200 quoted cases ship in the pilot corpus so
a human can re-judge them.

Matching rules under audit (see trade.data.gdelt_news):
  * token match: the coin's search name (or alias) as a whole word, on a
    word boundary, in title+url+orgs+allnames (case-insensitive);
  * plus a crypto-context check: ``cryptocurrency|crypto|bitcoin|blockchain|
    token|coin|defi|nft|web3|exchange`` somewhere in the same text fields,
    unless the coin is in the unambiguous name set (bitcoin, ethereum, ...).

Hand rule for "really about the coin" (audit label), round 2: the
title/URL must attribute the article to **this** coin -- its ticker,
its ``$TICKER`` form, ``(TICKER)`` parenthetical, or its full project
name as a whole phrase -- with a coin-context signal where the name
alone is ambiguous.  A bare English word (link, near, one, hot, dash,
sand, atom, bat, ...) with no crypto context is NOT about the coin,
and neither is an article about a *different* coin or an unrelated
subject that merely shares the English word (Alice Cooper is not
ALICE; "Ripple Road" is not XRP).

Round 1 bug, fixed here: the old rule credited any ecosystem word
anywhere in title+URL+orgs+all-names, without checking that the word
belonged to the matched coin, and it did not count the matched coin's
own name/ticker in the title unless a generic ecosystem word also
appeared.  Both directions were wrong: syndicated price boilerplate
about the matched coin ("GMX Trading Down 14.7% This Week (GMX)") was
labelled False for want of "trading/volume" in the ecosystem list,
while articles about other coins (or people) were labelled True
because any crypto word anywhere passed.  The rule below is
symmetric: it credits only attribution *to the matched coin*.

Attribution rules, in order (all on lower-cased title/URL text):

1. ``$TICKER`` in the title/URL: about the coin (cashtag is unambiguous).
2. ``(TICKER)`` parenthetical in the title naming the matched coin
   (the syndicated price-update template's priced-asset tag), or the
   coin's own name/ticker in the title with coin context (price /
   trading / volume / market-cap boilerplate, or ``PROJECT_NEWS_RE``
   project-news words): about the coin.
3. The coin's full project name as a whole phrase in the title
   (``search_name`` plus the known ``PROJECT_NAMES`` aliases from
   ``trade.data.gdelt_news``, matched with an optional parenthetical
   ticker): about the coin, even without boilerplate words -- this is
   the coin's own name in its own title.  Names that are bare English
   words still need rule-2 context.
4. Everything else is not about the coin: English-word collisions
   with no context, other coins' articles, generic crypto market
   roundups that name no coin in title/URL, and ecosystem boilerplate
   that names a *different* asset.

Credit is title-first (the URL corroborates): a name that appears
only buried in orgs/all-names fields -- exactly how other coins' names
leak into a row -- does not count.  This is a written rule, still not
a human reading; the 200 committed cases let a human re-judge, and the
rule's own blind spots are listed in DATA_GDELT.md section 4.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from trade.data.gdelt_news import PROJECT_NAMES, UNAMBIGUOUS_NAMES  # noqa: E402

ECOSYSTEM_RE = re.compile(
    r"cryptocurrenc|bitcoin|\bbtc\b|ethereum|\beth\b|blockchain|\bcrypto\b|"
    r"defi\b|\bnft\b|web3|token|stablecoin|altcoin|coinbase|binance|kraken|"
    r"mainnet|testnet|staking|airdrops?|fork\b|halving|memecoin|"
    r"ledger|metamask|uniswap|chainlink|solana|cardano|polkadot|apecoin|"
    r"ripple|\bxrp\b|litecoin|\bltc\b|dogecoin|\bdoge\b|tether|\busdt\b|"
    r"\busdc\b|avalanche|\bavax\b|cosmos|\batom\b|near protocol|polygon|"
    r"\bmatic\b|arbitrum|\barb\b|optimism|\bop\b|fantom|\bftm\b|"
    r"sei network|\bsei\b|sui network|\bsui\b|celestia|\btia\b|"
    r"worldcoin|\bwld\b|maker|\bmkr\b|aave|\buni(swap)?\b|"
    r"filecoin|\bfil\b|theta|\btheta\b|hedera|\bhbar\b|"
    r"cosmos hub|internet computer|\bicp\b|cardano|\bada\b|ontology|\bont\b|"
    r"binance coin|\bbnb\b|tron|\btrx\b|eos network",
    re.I,
)

PROJECT_NEWS_RE = re.compile(
    r"mainnet|testnet|staking|listing|delist|fork\b|upgrade|halving|"
    r"airdrop|hack|exploit|rug\b|locked|unlock|supply|burn|"
    r"exchange|wallet|bridge|validator|governance|dao\b|"
    r"\bprice\b|rally|surge|plunge|soar|tumble|"
    r"investors?|holders?|whales?\b|ETF\b|SEC\b|futures?\b",
    re.I,
)

# Syndicated price-update boilerplate (TickerReport / TheMarketsDaily /
# Modern Readers / ... templates): the title prices exactly one asset.
PRICE_BOILERPLATE_RE = re.compile(
    r"trading|volume|market\s*cap|capitalization|hits?\s+\$|reaches\s+\$|"
    r"tops\s+\$|price\s+(?:hits|tops|reaches|down|up)|achieves|self\s+reported|"
    r"24[-\s]?hour|one\s+day|1-day|hits?\s+24|hits?\s+one",
    re.I,
)

# Generic ecosystem words: a bare ticker next to one of these in the
# title is a crypto mention ("YGG ... Web3 ...", "crypto HFT firm").
COIN_CONTEXT_RE = re.compile(
    r"cryptocurrenc|\bcrypto\b|bitcoin|\bbtc\b|ethereum|blockchain|"
    r"\bdefi\b|\bnft\b|web3|\btoken\b|stablecoin|altcoin|coinbase|binance",
    re.I,
)

AMBIGUOUS_ENGLISH = {
    "LINK", "NEAR", "ONE", "HOT", "DASH", "SAND", "ATOM", "BAT", "KEY",
    "HIGH", "LOW", "LONG", "SHORT", "T", "ID", "AI", "OP", "AR", "ON",
    "INJ", "JOE", "RAD", "REN", "RUNE", "SOL", "SPELL", "STX", "SUI",
    "TIA", "UMA", "UNI", "WOO", "ZEC", "ZEN", "ZIL", "XLM", "XMR", "EOS",
    "ETC", "ICP", "MATIC", "OCEAN", "PERP", "LIT", "LINA", "KEEP",
    "BAND", "BAKE", "BEL", "ALPHA", "ANKR", "COMP", "COTI", "CRV", "CTK",
    "CVC", "DGB", "DGS", "FIL", "FLM", "GRT", "GTC", "HBAR", "HNT", "ICX",
    "IOST", "IOTA", "IOTX", "KAVA", "KNC", "KSM", "LEND", "LRC", "LUNA",
    "MANA", "MASK", "MKR", "MTL", "NEO", "NKN", "OGN", "OMG", "ONT",
    "QTUM", "RAY", "REEF", "RLC", "RSR", "RVN", "SC", "SFP", "SKL", "SNX",
    "SRM", "STMX", "STORJ", "SUSHI", "SXP", "THETA", "TLM", "TOMO", "TRB",
    "TRX", "UNFI", "VET", "WAVES", "XEM", "XRP", "XTZ", "YFI", "YFII",
    "RIPPLE",
    "ZRX", "ACH", "ADA", "AGLD", "ALGO", "ALICE", "AMB", "ANT", "APE",
    "API3", "APT", "ARPA", "ASTR", "ATA", "AUDIO", "AVAX", "AXS", "BAL",
    "BCH", "BICO", "BLZ", "BNT", "BNX", "BOND", "BSV", "C98", "CAKE",
    "CELO", "CELR", "CFX", "CHR", "CHZ", "CKB", "COMBO", "CVX", "CYBER",
    "DAR", "DENT", "DODO", "DODOX", "DYDX", "EDU", "EGLD", "ENJ", "ENS",
    "EXPR", "FET", "FLOW", "FRONT", "FXS", "GAL", "GALA", "GMT", "GMX", "HFT",
    "HIFI", "HOOK", "IDEX", "IMX", "LDO", "LEVER", "LOOM", "LPT", "LQTY",
    "MAGIC", "MAV", "MDT", "MINA", "NMR", "ORBS", "OXT", "PENDLE",
    "PEOPLE", "PHB", "POLYX", "POWR", "QNT", "RDNT", "ROSE", "RIF", "SLP",
    "SNT", "SSV", "STG", "STPT", "STRAX", "WAXP", "WLD", "XVG", "XVS",
    "YGG",
}


def title_of(row: pd.Series) -> str:
    t = str(row.get("page_title", "") or "")
    if t.strip():
        return t
    u = str(row.get("doc_url", "") or "")
    # last path segment, unquoted-ish, dashes to spaces
    seg = u.rstrip("/").rsplit("/", 1)[-1]
    seg = re.sub(r"\.(html?|php|aspx?|shtml)$", "", seg, flags=re.I)
    seg = re.sub(r"[-_]+", " ", seg)
    return seg[:300]


def _names_for(base: str, search_name: str) -> list[str]:
    """This coin's own names: search_name + known project aliases."""
    out: list[str] = []
    for cand in [str(search_name or "").lower(), base.lower(),
                 *(n.lower() for n in PROJECT_NAMES.get(base.upper(), ()))]:
        if cand and cand not in out:
            out.append(cand)
    return out


def _whole_word(needle: str, text: str) -> bool:
    return bool(re.search(r"(?<![a-z0-9$])" + re.escape(needle) + r"(?![a-z0-9])", text))


def _phrase_in_title(name: str, base_u: str, title: str) -> bool:
    """Full project name as a whole phrase, allowing an optional
    ``(TICKER)`` right after it ("Lido DAO (LDO) ...", "Synthetix (SNX)")."""
    needle = re.escape(name)
    tick = re.escape(base_u.lower())
    if re.search(r"(?<![a-z0-9$])" + needle + r"(?:\s*\(?\s*" + tick + r"\s*\)?)?(?![a-z0-9])", title):
        return True
    return _whole_word(name, title)


def about_coin(row: pd.Series, base: str, search_name: str) -> bool:
    """Hand rule: is this article really about the named coin/project?

    Attribution is to the *matched* coin only, judged on title+URL
    (orgs/all-names fields are ignored -- they are where other coins'
    names leak in).  See the module docstring for the four rules.
    """
    base_u = str(base).upper()
    title = title_of(row).lower()
    url = str(row.get("doc_url", "") or "").lower()
    text = title + " " + url
    names = _names_for(base_u, search_name)
    tick_low = base_u.lower()

    # 1. Cashtag $TICKER anywhere in title/URL.
    if re.search(r"\$" + re.escape(tick_low) + r"(?![a-z0-9])", text):
        return True

    # 2a. (TICKER) parenthetical in the title: the priced asset of the
    #     syndicated template.  Must be the matched coin, not another.
    if re.search(r"\(" + re.escape(tick_low) + r"\)", title):
        return True

    coin_context = bool(
        PRICE_BOILERPLATE_RE.search(title) or PROJECT_NEWS_RE.search(title)
        or COIN_CONTEXT_RE.search(title)
    )

    # 2b/3. The coin's own name (project phrase or ticker) in the title.
    #     A full project phrase counts on its own; a bare ticker (or a
    #     bare-English coin name) counts only with coin context.  A
    #     *search name* that is itself a bare English word (the
    #     "alice" in Alice Cooper, "ripple" in Ripple Road) goes
    #     through the coin-context gate like the ticker does.
    for n in names:
        if not _phrase_in_title(n, base_u, title):
            continue
        if " " in n or (n != tick_low and n.upper() not in AMBIGUOUS_ENGLISH):
            return True
        if coin_context:
            return True
    return False


def audit(kept: pd.DataFrame, rejected: pd.DataFrame) -> dict:
    """kept/rejected frames need columns: base, search_name, doc_url, tone,
    page_title, v2_orgs, v21_all_names."""
    correct_kept = 0
    kept_rows = []
    for _, r in kept.iterrows():
        ok = about_coin(r, str(r["base"]), str(r["search_name"]))
        correct_kept += int(ok)
        kept_rows.append(
            {
                "verdict": "kept",
                "base": str(r["base"]),
                "search_name": str(r["search_name"]),
                "label_about_coin": bool(ok),
                "title": title_of(r)[:200],
                "url": str(r["doc_url"])[:200],
                "tone": float(r["tone"]) if pd.notna(r.get("tone")) else None,
            }
        )
    correct_rej = 0
    rej_rows = []
    for _, r in rejected.iterrows():
        ok = not about_coin(r, str(r["base"]), str(r["search_name"]))
        correct_rej += int(ok)
        rej_rows.append(
            {
                "verdict": "rejected",
                "base": str(r["base"]) if "base" in r else "",
                "search_name": str(r["search_name"]) if "search_name" in r else "",
                "label_about_coin": bool(not ok),
                "title": title_of(r)[:200],
                "url": str(r["doc_url"])[:200],
                "tone": float(r["tone"]) if pd.notna(r.get("tone")) else None,
            }
        )
    n_k, n_r = len(kept_rows), len(rej_rows)
    return {
        "kept_n": int(n_k),
        "kept_correct": int(correct_kept),
        "kept_precision": (correct_kept / n_k) if n_k else None,
        "rejected_n": int(n_r),
        "rejected_correct": int(correct_rej),
        "rejected_correct_rate": (correct_rej / n_r) if n_r else None,
        "audit_rows": kept_rows + rej_rows,
    }


if __name__ == "__main__":
    print("run via pilot_gdelt.py; import audit() instead")
