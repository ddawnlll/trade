"""Daily plain-text paper-trading report (Turkish), printed to stdout for Telegram delivery.

Reads only the local state/ledger files: no network, no LLM, standard library only.
Problems are listed first so a broken run is never hidden behind a normal-looking balance.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

PAPER_DIR = Path(__file__).resolve().parents[1] / "data" / "paper"
START_EQUITY = 10_000.0
FIRST_DAY = datetime(2027, 1, 4, tzinfo=timezone.utc)
RUN_DUE = timedelta(hours=1, minutes=30)  # the 01:05 UTC step should be finished by 01:30 UTC
STRATEGIES = {"K1": "k1_c3_house_static_2x", "K1 v2": "k1v2_adaptive_carry_2x"}


def _read(paper_dir: Path, preset: str) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    base = f"{preset}_top30_pit_10000"
    state_path, ledger_path = paper_dir / f"{base}_state.json", paper_dir / f"{base}_ledger.jsonl"
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else None
    lines = ledger_path.read_text(encoding="utf-8").splitlines() if ledger_path.exists() else []
    return state, [json.loads(x) for x in lines if x.strip()]


def _strategy(label: str, state: dict[str, Any] | None, events: list[dict[str, Any]], due_day: str) -> tuple[list[str], list[str]]:
    if state is None or state.get("last_step_ms") is None:
        return [], [f"{label}: hiç kayıt yok, günlük adım çalışmamış"]
    problems: list[str] = []
    last_day = datetime.fromtimestamp(state["last_step_ms"] / 1000, tz=timezone.utc).strftime("%Y-%m-%d")
    if last_day < due_day:
        problems.append(f"{label}: son adım {last_day}, beklenen {due_day}")
    equity = float(state["equity_usdt"])
    peak = max(float(state.get("peak_equity_usdt") or equity), equity)
    drawdown = 100.0 * (1.0 - equity / peak) if peak > 0 else 100.0
    last = events[-1] if events else {}
    day_change = equity - float(last.get("equity_before_usdt", equity))
    if last.get("liquidated"):
        problems.append(f"{label}: LİKİDASYON")
    if last.get("breaker_halted"):
        problems.append(f"{label}: günlük zarar freni devrede, pozisyonlar kapatıldı")
    if last.get("skipped_missing_late_price"):
        problems.append(f"{label}: geç çalıştı, fiyat bulunamadığı için gün atlandı")
    if errors := last.get("fetch_errors"):
        problems.append(f"{label}: {len(errors)} veri hatası ({', '.join(sorted(errors)[:3])})")
    if missed := state.get("missed_days_history"):
        problems.append(f"{label}: toplam {len(missed)} eksik gün (son: {missed[-1]})")
    text = [
        f"{label}: {equity:,.2f} USDT ({100 * (equity / START_EQUITY - 1):+.2f}%)",
        f"  Bugün {day_change:+,.2f} USDT, tepeden düşüş %{drawdown:.2f}, {len(state.get('positions') or {})} pozisyon",
    ]
    return text, problems


def build_report(paper_dir: Path, now: datetime) -> str:
    head = f"Paper raporu {now:%Y-%m-%d} (sanal para)"
    if now < FIRST_DAY + RUN_DUE:
        days = (FIRST_DAY.date() - now.date()).days
        return f"{head}\nHenüz başlamadı. İlk adım 4 Ocak 2027, {days} gün kaldı."
    due_day = (now - RUN_DUE).strftime("%Y-%m-%d")
    body: list[str] = []
    problems: list[str] = []
    for label, preset in STRATEGIES.items():
        try:
            text, bad = _strategy(label, *_read(paper_dir, preset), due_day)
        except (ValueError, KeyError, TypeError) as exc:
            text, bad = [], [f"{label}: kayıt okunamadı ({type(exc).__name__})"]
        body += text
        problems += bad
    status = ["SORUN VAR:", *(f"- {p}" for p in problems)] if problems else ["Sorun yok."]
    return "\n".join([head, *status, "", *body]).rstrip()


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    print(build_report(PAPER_DIR, datetime.now(timezone.utc)))
