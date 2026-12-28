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
    for name in ("CHAT", "CODE", "PAUSE", "WAKE"):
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
    monkeypatch.setattr(al, "notify", lambda text, buttons=None: sent.append(text))
    monkeypatch.setattr(al, "llm", lambda *a, **k: quip)
    al.tell("289 geçti, 0 hata")
    assert sent[0].startswith("289 geçti, 0 hata") and (len(sent[0]) > 17) is kept


def test_progress_is_sent_even_when_the_model_is_down(monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[str] = []
    monkeypatch.setattr(al, "notify", lambda text, buttons=None: sent.append(text))

    def down(*a: Any, **k: Any) -> str:
        raise RuntimeError("model: HTTPError 500")

    monkeypatch.setattr(al, "llm", down)
    al.tell("x")
    assert sent == ["x"]


# ---------------------------------------------------------------- managing from Telegram


@pytest.fixture
def office(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[tuple[list[str], str | None]]:
    """State in a temporary folder and a fake GitHub that records every command."""
    for name in ("RULES_FILE", "ASKED", "REVISE", "WAKE", "LIMIT", "PAUSE", "CHAT"):
        monkeypatch.setattr(al, name, tmp_path / name)
    calls: list[tuple[list[str], str | None]] = []
    pr = {"number": 25, "title": "Data", "state": "OPEN", "url": "u/pull/25", "headRefName": "agent/issue-3", "headRefOid": "abc", "isCrossRepository": False, "mergeable": "MERGEABLE", "statusCheckRollup": [], "author": {"login": al.OWNER}}
    issue = {"number": 5, "title": "t", "state": "OPEN", "body": "b", "labels": [{"name": "agent-ready"}, {"name": "P1"}], "author": {"login": al.OWNER}, "url": "u/issues/5"}
    monkeypatch.setattr(al, "PR", pr, raising=False)
    monkeypatch.setattr(al, "ISSUE", issue, raising=False)

    def fake_sh(cmd: list[str], *, inp: str | None = None, **kw: Any) -> str:
        calls.append((cmd, inp))
        if cmd[1:3] == ["pr", "merge"]:
            pr.update(state="MERGED", mergeCommit={"oid": "fff"})
        if cmd[1:3] == ["api", f"repos/{al.REPO}/git/matching-refs/tags/{al.VERSION}"]:
            return "refs/tags/v0.18.2\nrefs/tags/v0.18.10\n"
        if cmd[2] == "view":
            return al.json.dumps(pr if cmd[1] == "pr" else issue)
        return "https://github.com/x/issues/30\n"

    monkeypatch.setattr(al, "sh", fake_sh)
    return calls


def _did(calls: list[tuple[list[str], str | None]], *words: str) -> bool:
    return any(list(words) == c[1 : 1 + len(words)] for c, _ in calls)


def test_chat_can_open_an_issue_that_the_agent_will_pick(office: Any) -> None:
    text, _ = al.carry_out('Tamam hocam\nEYLEM: {"do":"issue_create","title":"T","body":"B","priority":"P0","deps":[3]}')
    assert text.startswith("Tamam hocam") and "EYLEM" not in text and "Issue açıldı (P0)" in text
    cmd, body = office[-1]
    assert "agent-ready,P0" in cmd and al.dependencies(body) == [3]


def test_chat_never_merges_or_closes_by_itself(office: Any) -> None:
    text, buttons = al.carry_out('EYLEM: {"do":"pr_merge","number":25}\nEYLEM: {"do":"pr_close","number":25}\nEYLEM: {"do":"issue_close","number":5}')
    assert [b["callback_data"] for b in buttons] == ["merge:25:abc", "close_pr:25:abc", "close_issue:5"] and text.count("onay senin") == 3
    assert not _did(office, "pr", "merge") and not _did(office, "pr", "close") and not _did(office, "issue", "close")


def test_button_merges_exactly_the_shown_commit_and_numbers_the_version(office: Any) -> None:
    assert "değişti" in al.press("merge:25:old") and not _did(office, "pr", "merge")
    assert "v0.18.11" in al.press("merge:25:abc")
    merged = next(c for c, _ in office if c[1:3] == ["pr", "merge"])
    assert merged[merged.index("--match-head-commit") + 1] == "abc" and al.WAKE.exists()


@pytest.mark.parametrize("change", [{"mergeable": "CONFLICTING"}, {"statusCheckRollup": [{"conclusion": "FAILURE"}]}, {"statusCheckRollup": [{"conclusion": "", "status": "IN_PROGRESS"}]}])
def test_button_refuses_conflicts_and_unfinished_or_failed_checks(office: Any, change: dict[str, Any]) -> None:
    al.PR.update(change)
    assert "birleştirmedim" in al.press("merge:25:abc") and not _did(office, "pr", "merge")


@pytest.mark.parametrize("change", [{"isCrossRepository": True}, {"state": "CLOSED"}, {"author": {"login": "stranger"}}])
def test_button_refuses_foreign_or_closed_prs(office: Any, change: dict[str, Any]) -> None:
    al.PR.update(change)
    with pytest.raises(ValueError):
        al.press("merge:25:abc")


def test_rules_limit_queue_and_revision_are_stored(office: Any) -> None:
    al.carry_out('EYLEM: {"do":"rule_add","text":"PR metni İngilizce"}\nEYLEM: {"do":"max_open_prs","value":4}\nEYLEM: {"do":"work_next","number":5}\nEYLEM: {"do":"pr_revise","number":25,"text":"grafik ekle"}')
    assert "PR metni İngilizce" in al.owner_rules() and al.max_open_prs() == 4 and "5" in al.read_json(al.ASKED, {})
    assert al.read_json(al.REVISE / "3.json", []) == ["grafik ekle"]
    al.carry_out('EYLEM: {"do":"rule_remove","index":1}')
    assert al.owner_rules() == ""


@pytest.mark.parametrize("raw", ["{bozuk", "[1]", '{"do":"rm -rf"}', '{"do":"max_open_prs","value":99}', '{"do":"issue_note"}', '{"do":"rule_add","text":"ghp_' + "a" * 36 + '"}'])
def test_bad_actions_change_nothing(office: Any, raw: str) -> None:
    text, buttons = al.carry_out("EYLEM: " + raw)
    assert "✅" not in text and not buttons and al.max_open_prs() == al.MAX_OPEN_PRS and al.owner_rules() == ""


def test_request_beats_priority_and_lifts_only_an_older_cooldown() -> None:
    issues, now = [_issue(5, "agent-ready", "P0"), _issue(6, "agent-ready", "P2")], 1_000_000.0
    cool = {"6": now + al.COOLDOWN_S - 100}  # #6 failed 100 s ago
    assert al.pick(issues, set(), cool, now, {"6": now})["number"] == 6
    assert al.pick(issues, set(), cool, now, {"6": now - 200})["number"] == 5


def test_failed_work_is_restored_on_top_of_new_main(repo: Path) -> None:
    (repo / "new.py").write_text("y = 2\n")
    al.git(repo, "add", "-A")
    patch = al.git(repo, "diff", "--cached", "--binary")
    al.git(repo, "reset", "-q", "--hard")
    assert not (repo / "new.py").exists() and al.restore(repo, patch) and (repo / "new.py").read_text() == "y = 2\n"
    assert al.restore(repo, "") is False


def test_pr_page_is_english_visual_and_takes_facts_from_the_runner() -> None:
    fig = "research/phase18/figures/issue-3-a.png"
    page = f"# Minute data\n## Summary\nGood.\n![rows]({fig})\n![spy](https://evil.example/x.png)\n```mermaid\nflowchart LR\nA-->B\n```\n"
    title, body = al.pr_page(3, False, page, "- ok", "306 geçti, 5 atlandı, 0 dosyada hata", 2, [("-", "-", fig), ("9", "1", "a.py")], "f00")
    assert title == "Minute data" and "306 passed · 5 skipped · 0 files failed" in body and "Part of #3" in body
    assert f"blob/f00/{fig}?raw=true" in body and "evil.example" not in body and "```mermaid" in body and "| `a.py` | +9 | −1 |" in body
    assert al.good_pr_text(page) and not al.good_pr_text("# Dakikalık veri\nçok güzel ğğğ üüü şşş ııı\n```mermaid") and not al.good_pr_text("# Title\nonly text")


def test_timeout_kills_grandchildren_in_other_sessions() -> None:
    code = "import subprocess,sys;p=subprocess.Popen(['sleep','60'],start_new_session=True);print(p.pid,flush=True);p.wait()"
    p = subprocess.Popen([al.sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
    assert p.stdout
    child = int(p.stdout.readline())
    al.kill_tree(p.pid)
    p.wait(timeout=10)
    for _ in range(50):
        state = subprocess.run(["ps", "-o", "stat=", "-p", str(child)], capture_output=True, text=True).stdout.strip()
        if not state or state.startswith("Z"):
            return
        al.time.sleep(0.1)
    raise AssertionError("grandchild survived")


def test_planted_links_are_neither_read_nor_written_through(tmp_path: Path) -> None:
    secret = tmp_path / "secret"
    secret.write_text("key")
    (tmp_path / "report.md").symlink_to(secret)
    assert al.read_out(tmp_path / "report.md") == ""
    al.put(tmp_path / "report.md", "new")
    assert secret.read_text() == "key" and al.read_out(tmp_path / "report.md") == "new"


def test_chat_answer_is_cleaned_and_actions_are_checked(monkeypatch: pytest.MonkeyPatch, office: Any) -> None:
    monkeypatch.setattr(al, "hermes_reply", lambda text: 'Olur hocam.\nEYLEM: {"do":"pr_merge","number":25}')
    text, buttons = al.converse("25 birleştir")
    assert text.startswith("Olur hocam.") and buttons[0]["callback_data"] == "merge:25:abc" and not _did(office, "pr", "merge")

    def down(text: str) -> str:
        raise RuntimeError("chat: x")

    monkeypatch.setattr(al, "hermes_reply", down)
    assert "cevap veremedim" in al.converse("selam")
