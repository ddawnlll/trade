"""The daily report must show balances correctly and never hide a missed or broken run."""

from __future__ import annotations

import importlib.util
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

_SPEC = importlib.util.spec_from_file_location("paper_report", Path(__file__).resolve().parents[1] / "scripts" / "paper_report.py")
assert _SPEC and _SPEC.loader
report = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(report)

NOW = datetime(2027, 1, 10, 6, 0, tzinfo=timezone.utc)


def _write(d: Path, preset: str, *, day: int = 10, equity: float = 10_300.0, state: dict[str, Any] | None = None, **event: Any) -> None:
    step = int(datetime(2027, 1, day, 1, 0, tzinfo=timezone.utc).timestamp() * 1000)
    s = {"equity_usdt": equity, "peak_equity_usdt": 10_500.0, "last_step_ms": step, "positions": {"A": 1.0, "B": -1.0}, **(state or {})}
    e = {"equity_before_usdt": 10_250.0, "fetch_errors": {}, **event}
    (d / f"{preset}_top30_pit_10000_state.json").write_text(json.dumps(s))
    (d / f"{preset}_top30_pit_10000_ledger.jsonl").write_text(json.dumps({"equity_before_usdt": 1.0}) + "\n" + json.dumps(e) + "\n")


def _both(d: Path, **kw: Any) -> str:
    for p in report.STRATEGIES.values():
        _write(d, p, **kw)
    return report.build_report(d, NOW)


def test_before_start(tmp_path: Path) -> None:
    out = report.build_report(tmp_path, datetime(2026, 12, 27, 18, 0, tzinfo=timezone.utc))
    assert "Henüz başlamadı" in out and "8 gün kaldı" in out


def test_healthy_day(tmp_path: Path) -> None:
    out = _both(tmp_path)
    assert "Sorun yok." in out
    assert "K1: 10,300.00 USDT (+3.00%)" in out
    assert "Bugün +50.00 USDT, tepeden düşüş %1.90, 2 pozisyon" in out
    assert "K1 v2: " in out


@pytest.mark.parametrize(
    ("kw", "expected"),
    [
        ({"day": 9}, "son adım 2027-01-09, beklenen 2027-01-10"),
        ({"liquidated": True}, "LİKİDASYON"),
        ({"breaker_halted": True}, "zarar freni"),
        ({"skipped_missing_late_price": True}, "gün atlandı"),
        ({"fetch_errors": {"SOLUSDT": "Timeout"}}, "1 veri hatası (SOLUSDT)"),
        ({"state": {"missed_days_history": ["2027-01-06", "2027-01-07"]}}, "toplam 2 eksik gün (son: 2027-01-07)"),
    ],
)
def test_problems_are_reported_first(tmp_path: Path, kw: dict[str, Any], expected: str) -> None:
    out = _both(tmp_path, **kw)
    assert "Sorun yok" not in out
    assert expected in out
    assert out.index("SORUN VAR") < out.index("USDT (")


def test_missing_and_corrupt_files_are_problems(tmp_path: Path) -> None:
    assert report.build_report(tmp_path, NOW).count("hiç kayıt yok") == 2
    _both(tmp_path)
    (tmp_path / "k1_c3_house_static_2x_top30_pit_10000_state.json").write_text("{broken")
    out = report.build_report(tmp_path, NOW)
    assert "K1: kayıt okunamadı" in out and "K1 v2: 10,300.00" in out
