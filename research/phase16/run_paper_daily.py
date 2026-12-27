"""Daily read-only paper-trading runner for K1 2x and K1 v2 2x side-by-side (Phase 16).

Safety invariants:
- LIVE_ORDERS_DISABLED=True (never places live orders, public endpoints only).
- Enforces seal gate: rejects any live execution before 2027-01-04 01:05 UTC.
- Pins ref_ms to 01:00 UTC (close of 00:00 UTC bar) and limits queries to startTime >= 2026-12-01 00:00 UTC.
- Runs K1 2x (k1_c3_house_static_2x) and K1 v2 2x (k1v2_adaptive_carry_2x) with separate state/ledger files from $10,000.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from trade.config import AccountConfig, CostConfig, DEFAULT_PAPER_DIR, LIVE_ORDERS_DISABLED, get_strategy_preset
from trade.engine.paper import PaperTradingEngine

STRATEGIES: tuple[str, ...] = ("k1_c3_house_static_2x", "k1v2_adaptive_carry_2x")


def run_daily_side_by_side(*, dry_run: bool = False, state_dir: Path = DEFAULT_PAPER_DIR, now_ms: int | None = None, client=None) -> list[dict]:
    assert LIVE_ORDERS_DISABLED is True
    events: list[dict] = []
    for preset in STRATEGIES:
        eng = PaperTradingEngine(
            strategy=get_strategy_preset(preset),
            account=AccountConfig(account_size_usdt=10_000.0, universe="top30_pit"),
            cost=CostConfig(cost_mult=1.0),
            client=client,
            state_dir=state_dir,
        )
        ev = eng.step(dry_run=dry_run, now_ms=now_ms, allow_historical=False, pin_daily_0100_utc=True)
        events.append(ev)
    return events


if __name__ == "__main__":
    dry = "--dry-run" in sys.argv
    out = run_daily_side_by_side(dry_run=dry)
    print(json.dumps(out, indent=2))
