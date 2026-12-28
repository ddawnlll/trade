"""The Modal runner outside the sandbox. Modal itself is replaced; the folder shared with Hermes is real."""

from __future__ import annotations

import importlib.util
import json
import sys
import time
import types
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest


@pytest.fixture
def mr(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    fake = types.ModuleType("modal")
    for name in ("App", "Volume", "Image", "Function", "FunctionCall"):
        setattr(fake, name, MagicMock())
    monkeypatch.setitem(sys.modules, "modal", fake)
    spec = importlib.util.spec_from_file_location("modal_run", Path(__file__).resolve().parents[1] / "scripts/modal_run.py")
    assert spec and spec.loader
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    for name, path in (("RUN", "run"), ("CALLS", "calls"), ("SPEND", "spend.json")):
        monkeypatch.setattr(m, name, tmp_path / path)
    m.RUN.mkdir()
    m.CALLS.mkdir()
    return m


class Modal:
    """Starts are recorded; `answer` is what the container returns (None: still running)."""

    def __init__(self) -> None:
        self.started: list[Any] = []
        self.answer: Any = None
        self.cancelled = 0

    def find(self, size: str) -> Any:
        return types.SimpleNamespace(spawn=lambda *a: self.started.append((size, *a)) or types.SimpleNamespace(object_id="fc-1"))

    def resume(self, _: str) -> Any:
        def get(timeout: float) -> Any:
            if self.answer is None:
                raise TimeoutError
            if isinstance(self.answer, Exception):
                raise self.answer
            return self.answer

        def cancel(**_: Any) -> None:
            self.cancelled += 1

        return types.SimpleNamespace(get=get, cancel=cancel)


def _ask(mr: Any, job: str = "1", **change: Any) -> None:
    (mr.RUN / f"{job}.tar.gz").write_bytes(b"tar")
    (mr.RUN / f"{job}.req").write_text(json.dumps({"name": "issue-9", "cmd": ["python", "x.py"], "size": "normal", "minutes": 60} | change))


def _said(mr: Any, job: str = "1") -> dict[str, Any]:
    return json.loads((mr.RUN / f"{job}.res").read_text())


def test_command_runs_and_comes_back_with_files_and_cost(mr: Any) -> None:
    m = Modal()
    _ask(mr)
    mr.step(m.find, m.resume)
    mr.step(m.find, m.resume)
    assert m.started == [("normal", b"tar", "issue-9", ["python", "x.py"], 60)] and not (mr.RUN / "1.res").exists()
    call = next(mr.CALLS.glob("*.json"))
    call.write_text(json.dumps(json.loads(call.read_text()) | {"at": time.time() - 3600}))  # an hour passed
    m.answer = {"code": 3, "text": "çıktı".encode(), "files": b"tgz", "changed": ["a.json"], "note": ""}
    mr.step(m.find, m.resume)
    got = _said(mr)
    assert got["code"] == 3 and got["text"] == "çıktı" and (mr.RUN / "1.back").read_bytes() == b"tgz"
    assert got["usd"] == pytest.approx(3600 * (4 * 0.0000131 + 16 * 0.00000222), rel=0.01) and mr.spent()[mr.today()] == pytest.approx(got["usd"], abs=1e-3)
    assert not list(mr.CALLS.glob("*")) and sorted(p.name for p in mr.RUN.iterdir()) == ["1.back", "1.res"]


def test_dead_container_and_stop_are_answered(mr: Any) -> None:
    m = Modal()
    _ask(mr)
    mr.step(m.find, m.resume)
    m.answer = RuntimeError("out of memory")
    mr.step(m.find, m.resume)
    assert _said(mr)["code"] == 137 and "--big" in _said(mr)["text"]
    m.answer = None
    _ask(mr, "2")
    mr.step(m.find, m.resume)
    (mr.RUN / "2.stop").touch()
    mr.step(m.find, m.resume)
    assert m.cancelled == 1 and _said(mr, "2")["code"] == 130 and not list(mr.CALLS.glob("*"))


def test_daily_limit_and_number_at_once(mr: Any) -> None:
    m = Modal()
    for i in range(mr.MAX_AT_ONCE + 2):
        _ask(mr, str(i))
    mr.step(m.find, m.resume)
    assert len(m.started) == mr.MAX_AT_ONCE and len(list(mr.RUN.glob("*.req"))) == 2  # the rest wait
    for f in [*mr.CALLS.glob("*"), *mr.RUN.glob("*")]:
        f.unlink()
    mr.SPEND.write_text(json.dumps({mr.today(): mr.MAX_USD_PER_DAY}))
    _ask(mr, "77")
    mr.step(m.find, m.resume)
    assert "limit" in _said(mr, "77")["text"] and len(m.started) == mr.MAX_AT_ONCE


@pytest.mark.parametrize("change", [{"name": "../x"}, {"size": "gpu"}, {"minutes": 9999}, {"cmd": []}, {"cmd": "rm"}, {"cmd": [1]}])
def test_bad_requests_start_nothing(mr: Any, change: dict[str, Any]) -> None:
    m = Modal()
    _ask(mr, **change)
    mr.step(m.find, m.resume)
    assert not m.started and _said(mr)["code"] == 2


def test_planted_links_are_neither_sent_nor_written_through(mr: Any, tmp_path: Path) -> None:
    m, secret = Modal(), tmp_path / "secret"
    secret.write_text("key")
    _ask(mr)
    (mr.RUN / "1.tar.gz").unlink()
    (mr.RUN / "1.tar.gz").symlink_to(secret)
    (mr.RUN / "1.res").symlink_to(secret)
    mr.step(m.find, m.resume)
    assert not m.started and secret.read_text() == "key" and not (mr.RUN / "1.res").is_symlink()
    moved = tmp_path / "elsewhere"
    mr.RUN.rename(moved)
    mr.RUN.symlink_to(moved)
    with pytest.raises(OSError):
        mr.step(m.find, m.resume)
