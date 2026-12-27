"""Safety rules of the agent loop: who it listens to, what it may change, what it may publish."""

from __future__ import annotations

import importlib.util
import subprocess
from pathlib import Path
from typing import Any

import pytest

_SPEC = importlib.util.spec_from_file_location("agent_loop", Path(__file__).resolve().parents[1] / "scripts" / "agent_loop.py")
assert _SPEC and _SPEC.loader
al = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(al)


def _issue(n: int, *labels: str, author: str = al.OWNER, state: str = "OPEN", deps: str = "yok") -> dict[str, Any]:
    return {"number": n, "title": f"t{n}", "state": state, "author": {"login": author}, "labels": [{"name": x} for x in labels], "body": f"x\n\n**Bağımlılık:** {deps}\n\n#99"}


def test_pick_order_and_dependencies() -> None:
    issues = [_issue(1, state="CLOSED"), _issue(5, "agent-ready", "P1", deps="#1"), _issue(7, "agent-ready", "P0", deps="#1"), _issue(6, "agent-ready", "P0", deps="#1, #5")]
    assert al.pick(issues, set(), {}, 0)["number"] == 7
    assert al.pick(issues, {"agent/issue-7"}, {}, 0)["number"] == 5
    assert al.pick(issues, {"agent/issue-7"}, {"5": 10.0}, 0) is None


@pytest.mark.parametrize("bad", [_issue(2, "agent-ready", "P0", author="stranger"), _issue(2, "P0"), _issue(2, "agent-ready", "needs-owner"), _issue(2, "agent-ready", deps="#404")])
def test_pick_ignores_outsiders_unlabelled_owner_only_and_blocked(bad: dict[str, Any]) -> None:
    assert al.pick([bad], set(), {}, 0) is None


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    r = tmp_path / "r"
    (r / "tests").mkdir(parents=True)
    (r / "tests/test_a.py").write_text("x = 1\n")
    for a in (["init", "-q"], ["add", "-A"], ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "x"]):
        subprocess.run(["git", *a], cwd=r, check=True)
    return r


def test_ordinary_change_is_allowed_and_empty_change_is_not(repo: Path) -> None:
    assert al.diff_problems(repo) == ["no change was made"]
    (repo / "src.py").write_text("LIVE_ORDERS_DISABLED: bool = True\n")
    assert al.diff_problems(repo) == []


@pytest.mark.parametrize("path", [".github/workflows/x.yml", ".gitattributes", "ops/a.service", "scripts/agent_loop.py", "tests/conftest.py", "data/x.json", "research/phase17/a.md", "research/phase4b/a.md", "research/phase18/p.sha256", ".env"])
def test_protected_paths(repo: Path, path: str) -> None:
    (repo / path).parent.mkdir(parents=True, exist_ok=True)
    (repo / path).write_text("x\n")
    assert any("protected" in p for p in al.diff_problems(repo))


def test_dangerous_content_is_rejected(repo: Path) -> None:
    (repo / "tests/test_a.py").unlink()
    (repo / "a.py").write_text("LIVE_ORDERS_DISABLED: bool = False\n")
    (repo / "b.txt").write_text("ghp_" + "a" * 36 + "\n")
    (repo / "c").symlink_to("/etc/passwd")
    text = " ".join(al.diff_problems(repo))
    for part in ("test file deleted", "LIVE_ORDERS_DISABLED", "secret", "symlink"):
        assert part in text


def test_phase18_docs_may_change(repo: Path) -> None:
    (repo / "research/phase18").mkdir(parents=True)
    (repo / "research/phase18/a.md").write_text("x\n")
    assert al.diff_problems(repo) == []


def test_missing_or_ambiguous_verdict_fails_closed() -> None:
    assert al.verdict("looks fine") == "FAIL"
    assert al.verdict("VERDICT: PASS\nVERDICT: FAIL") == "FAIL"
    assert al.verdict("ok\n**VERDICT: PASS**\nsession_id: x") == "PASS"
    assert al.report_status("no status") == "PARTIAL"


def test_public_text_cannot_ping_close_or_leak() -> None:
    out = al.public_text("@bob closes #5, Fixes ddawnlll/trade#6 " + "ghp_" + "a" * 36)
    assert "@bob" not in out and "closes #5" not in out and "Fixes ddawnlll/trade#6" not in out and "ghp_" not in out


def test_telegram_pairs_once_and_ignores_strangers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("CHAT", "CODE", "PAUSE"):
        monkeypatch.setattr(al, name, tmp_path / name)
    al.CODE.write_text("secret-code")
    assert al.handle(1, "/start") is None and al.handle(1, "/start wrong") is None
    assert "Bağlandı" in al.handle(7, "/start secret-code")
    assert al.handle(1, "/start secret-code") is None and al.handle(1, "/dur") is None and not al.PAUSE.exists()
    al.handle(7, "/dur")
    assert al.PAUSE.exists()
    al.handle(7, "/devam")
    assert not al.PAUSE.exists()


def test_free_text_goes_to_the_model_only_for_the_owner(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(al, "CHAT", tmp_path / "CHAT")
    al.CHAT.write_text("7")
    monkeypatch.setattr(al, "converse", lambda t: f"model:{t}")
    monkeypatch.setattr(al, "status_text", lambda: "durum")
    assert al.handle(7, "nasıl gidiyor") == "model:nasıl gidiyor"
    assert al.handle(7, "/durum") == "durum"
    assert al.handle(8, "nasıl gidiyor") is None


@pytest.mark.parametrize(("quip", "kept"), [("allah yok xD", True), ("Sharpe 9 oldu xD", False), ("", False)])
def test_progress_facts_are_verbatim_and_jokes_carry_no_numbers(monkeypatch: pytest.MonkeyPatch, quip: str, kept: bool) -> None:
    sent: list[str] = []
    monkeypatch.setattr(al, "notify", sent.append)
    monkeypatch.setattr(al, "llm", lambda *a, **k: quip)
    al.tell("289 geçti, 0 hata")
    assert sent[0].startswith("289 geçti, 0 hata") and (len(sent[0]) > 17) is kept


def test_progress_is_sent_even_when_the_model_is_down(monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[str] = []
    monkeypatch.setattr(al, "notify", sent.append)

    def down(*a: Any, **k: Any) -> str:
        raise RuntimeError("model: HTTPError 500")

    monkeypatch.setattr(al, "llm", down)
    al.tell("x")
    assert sent == ["x"]
