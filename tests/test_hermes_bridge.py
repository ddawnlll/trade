"""Safety rules of the Hermes bridge: who it listens to, what may be changed, published and merged."""

from __future__ import annotations

import importlib.util
import subprocess
from pathlib import Path
from typing import Any

import pytest

_SPEC = importlib.util.spec_from_file_location("hermes_bridge", Path(__file__).resolve().parents[1] / "scripts" / "hermes_bridge.py")
assert _SPEC and _SPEC.loader
al = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(al)


def _issue(n: int, *labels: str, author: str = al.OWNER, state: str = "OPEN", deps: str = "yok") -> dict[str, Any]:
    return {"number": n, "title": f"t{n}", "state": state, "author": {"login": author}, "labels": [{"name": x} for x in labels], "body": f"x\n\n**Bağımlılık:** {deps}\n\n#99"}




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


@pytest.mark.parametrize("path", [".github/workflows/x.yml", ".gitattributes", "ops/a.service", "scripts/hermes_bridge.py", "tests/conftest.py", "data/x.json", "research/phase17/a.md", "research/phase4b/a.md", "research/phase18/p.sha256", ".env"])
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



def test_public_text_cannot_ping_close_or_leak() -> None:
    out = al.public_text("@bob closes #5, Fixes ddawnlll/trade#6 " + "ghp_" + "a" * 36)
    assert "@bob" not in out and "closes #5" not in out and "Fixes ddawnlll/trade#6" not in out and "ghp_" not in out


def test_telegram_pairs_once_and_ignores_strangers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("CHAT", "CODE", "PAUSE", "JOBS"):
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
    for name in ("RULES_FILE", "PAUSE", "CHAT", "TOOLS", "JOBS", "OUT", "BOARD", "GATE", "OUTBOX", "APPROVED", "NO_AUTO"):
        monkeypatch.setattr(al, name, tmp_path / name)
    for folder in (al.TOOLS, al.JOBS, al.OUT):
        folder.mkdir()
    al.WAKE.clear()
    calls: list[tuple[list[str], str | None]] = []
    pr = {"number": 25, "title": "Data", "state": "OPEN", "url": "u/pull/25", "headRefName": "agent/issue-3", "headRefOid": "abc", "isCrossRepository": False, "isDraft": False, "mergeable": "MERGEABLE", "statusCheckRollup": [], "author": {"login": al.OWNER}}
    issue = {"number": 5, "title": "t", "state": "OPEN", "body": "b", "labels": [{"name": "agent-ready"}, {"name": "P1"}], "author": {"login": al.OWNER}, "url": "u/issues/5"}
    monkeypatch.setattr(al, "PR", pr, raising=False)
    monkeypatch.setattr(al, "MAIN", "success", raising=False)
    monkeypatch.setattr(al, "ISSUE", issue, raising=False)

    def fake_sh(cmd: list[str], *, inp: str | None = None, **kw: Any) -> str:
        calls.append((cmd, inp))
        if cmd[1:3] == ["run", "list"]:
            return al.json.dumps([{"conclusion": al.MAIN}])
        if cmd[1:3] == ["pr", "merge"]:
            pr.update(state="MERGED", mergeCommit={"oid": "fff"})
        if cmd[1:3] == ["api", f"repos/{al.REPO}/git/matching-refs/tags/{al.VERSION}"]:
            return "refs/tags/v0.18.2\nrefs/tags/v0.18.10\n"
        if cmd[2] == "view":
            return al.json.dumps(pr if cmd[1] == "pr" else issue)
        return "https://github.com/x/issues/30\n"

    monkeypatch.setattr(al, "sh", fake_sh)
    monkeypatch.setattr(al, "tell", lambda text, buttons=None: None)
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
    assert merged[merged.index("--match-head-commit") + 1] == "abc" and al.WAKE.is_set()


@pytest.mark.parametrize("change", [{"isDraft": True}, {"mergeable": "CONFLICTING"}, {"statusCheckRollup": [{"conclusion": "FAILURE"}]}, {"statusCheckRollup": [{"conclusion": "", "status": "IN_PROGRESS"}]}])
def test_button_refuses_conflicts_and_unfinished_or_failed_checks(office: Any, change: dict[str, Any]) -> None:
    al.PR.update(change)
    assert "birleştirmedim" in al.press("merge:25:abc") and not _did(office, "pr", "merge")


@pytest.mark.parametrize("change", [{"isCrossRepository": True}, {"state": "CLOSED"}, {"author": {"login": "stranger"}}])
def test_button_refuses_foreign_or_closed_prs(office: Any, change: dict[str, Any]) -> None:
    al.PR.update(change)
    with pytest.raises(ValueError):
        al.press("merge:25:abc")



@pytest.mark.parametrize("raw", ["{bozuk", "[1]", '{"do":"rm -rf"}', '{"do":"rule_remove","index":9}', '{"do":"issue_note"}', '{"do":"rule_add","text":"ghp_' + "a" * 36 + '"}'])
def test_bad_actions_change_nothing(office: Any, raw: str) -> None:
    text, buttons = al.carry_out("EYLEM: " + raw)
    assert "✅" not in text and not buttons and al.owner_rules() == ""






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


def test_standing_rule_reaches_the_workers(office: Any) -> None:
    al.carry_out('EYLEM: {"do":"rule_add","text":"PR metni İngilizce"}')
    assert "PR metni İngilizce" in (al.TOOLS / "RULES.md").read_text(encoding="utf-8")
    al.carry_out('EYLEM: {"do":"rule_remove","index":1}')
    assert "PR metni İngilizce" not in (al.TOOLS / "RULES.md").read_text(encoding="utf-8")


BODY = "x\n\n## Bitti sayılması\n- [ ] Birinci madde\n- [ ] İkinci madde\n\n**Bağımlılık:** #1"
PAGE = "# Minute data\n## Summary\nGood.\n```mermaid\nflowchart LR\nA-->B\n```\n"


@pytest.fixture
def desk(office: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """A real origin, a real Hermes copy with one commit, and the real gate; only GitHub itself is fake."""
    run = lambda cwd, *a: subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *a], cwd=cwd, check=True, capture_output=True, text=True).stdout  # noqa: E731
    origin, work = tmp_path / "origin", tmp_path / "work"
    (origin / "tests").mkdir(parents=True)
    (origin / "tests/test_a.py").write_text("x = 1\n")
    run(origin, "init", "-q", "-b", "main")
    run(origin, "add", "-A")
    run(origin, "commit", "-qm", "x")
    run(tmp_path, "clone", "-q", str(origin), str(work))
    run(tmp_path, "clone", "-q", str(origin), str(al.GATE))  # stands in for GATE/repo
    (tmp_path / "g").mkdir()
    al.GATE.rename(tmp_path / "g/repo")
    monkeypatch.setattr(al, "GATE", tmp_path / "g")
    run(work, "checkout", "-q", "-b", "is-5")
    al.ISSUE["body"] = BODY
    fake, github, said = al.sh, [], []

    def mixed(cmd: list[str], *, inp: str | None = None, cwd: Path | None = None, **kw: Any) -> str:
        if cmd[0] == "git":
            cmd = [str(origin) if x == f"https://github.com/{al.REPO}.git" else x for x in cmd]
            r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
            if r.returncode:
                raise RuntimeError(r.stderr)
            return r.stdout
        github.append((cmd, inp))
        if cmd[1:3] == ["pr", "list"]:
            return "[]"
        if cmd[1:3] == ["pr", "create"]:
            return "https://github.com/ddawnlll/trade/pull/40\n"
        return '[{"state":"CLOSED"},{"state":"OPEN"}]' if cmd[1:3] == ["issue", "list"] else fake(cmd, inp=inp)

    monkeypatch.setattr(al, "sh", mixed)
    monkeypatch.setattr(al, "tell", lambda text, buttons=None: said.append((text, buttons)))

    def hand_over(files: dict[str, str], proof: Any, page: str = PAGE) -> str:
        for name, text in files.items():
            (work / name).parent.mkdir(parents=True, exist_ok=True)
            (work / name).write_text(text)
        run(work, "add", "-A")
        run(work, "commit", "-qm", "w")
        for d in ("pr", "is/5"):
            (al.OUT / d).mkdir(parents=True, exist_ok=True)
        run(work, "bundle", "create", "-q", str(al.OUT / "pr/5.bundle"), "is-5", "^origin/main")
        (al.OUT / "is/5/pr.md").write_text(page)
        (al.OUT / "is/5/items.json").write_text(al.json.dumps(proof))
        (al.OUT / "pr/5.req").write_text("5")
        al.gate()
        return (al.OUT / "pr/5.res").read_text()

    return hand_over, github, said


def _proof(*done: bool) -> list[dict[str, Any]]:
    return [{"item": f"Item {k}", "done": d, "proof": f"measured {k}"} for k, d in enumerate(done, 1)]


def test_finished_issue_gets_a_ready_pr_that_names_the_issue_and_every_item(desk: Any) -> None:
    hand_over, github, said = desk
    assert hand_over({"a.py": "y = 2\n"}, _proof(True, True)).startswith("OK https://")
    cmd, body = next(x for x in github if x[0][1:3] == ["pr", "create"])
    assert "--draft" not in cmd and "Minute data (#5)" in cmd
    for part in ("Solves issue #5", "Closes #5", "2 of 2 acceptance items done", "1 of 2 issues closed", "| ✅ | Item 1 | measured 1 |", "`a.py`"):
        assert part in body
    assert list(al.read_json(al.APPROVED, {})) == ["40"]
    assert "2/2 madde" in said[0][0] and "✅ Birinci madde" in said[0][0] and said[0][1]


def test_unfinished_issue_is_only_a_draft_without_a_merge_button(desk: Any) -> None:
    hand_over, github, said = desk
    hand_over({"a.py": "y = 2\n"}, _proof(True, False))
    cmd, body = next(x for x in github if x[0][1:3] == ["pr", "create"])
    assert "--draft" in cmd and "Closes #5" not in body and "1 of 2 acceptance items done" in body
    assert not al.APPROVED.exists()
    assert "⬜ İkinci madde" in said[0][0] and said[0][1] is None


@pytest.mark.parametrize(("files", "proof", "page"), [
    ({"a.py": "1\n"}, _proof(True), PAGE),
    ({"a.py": "1\n"}, [{"item": "a", "done": True, "proof": " "}, {"item": "b", "done": True, "proof": "x"}], PAGE),
    ({"a.py": "1\n"}, "all done", PAGE),
    ({"a.py": "1\n"}, _proof(True, True), "# Title\nonly text"),
    ({"ops/x.service": "1\n"}, _proof(True, True), PAGE),
    ({"a.py": "LIVE_ORDERS_DISABLED = False\n"}, _proof(True, True), PAGE),
    ({"a.py": "k = 'ghp_" + "a" * 36 + "'\n"}, _proof(True, True), PAGE),
])
def test_gate_refuses_missing_proof_and_forbidden_changes(desk: Any, files: dict[str, str], proof: Any, page: str) -> None:
    hand_over, github, said = desk
    assert hand_over(files, proof, page).startswith("REFUSED") and not said
    assert not any(c[1:3] in (["pr", "create"], ["pr", "edit"]) for c, _ in github)


def test_cards_follow_issues_dependencies_and_closing(office: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    db = al.sqlite3.connect(al.BOARD)
    db.execute("create table tasks (id text, title text, status text, idempotency_key text, started_at int, created_at int)")
    db.execute("insert into tasks values ('t_1', '#1 x', 'blocked', 'issue-1', 0, 0)")
    db.commit()
    rows = [_issue(1, state="CLOSED"), _issue(2, "agent-ready", "P0", deps="#1"), _issue(3, "agent-ready", deps="#2"), _issue(4, "needs-owner"), _issue(6), _issue(21, "agent-ready")]
    prs = [{"headRefName": "tool", "isCrossRepository": False, "body": "Closes #21\nCloses #22"}]
    monkeypatch.setattr(al, "sh", lambda cmd, **k: al.json.dumps(rows if cmd[1] == "issue" else prs))
    al.reconcile()
    script = next(al.JOBS.glob("sync-*.sh")).read_text(encoding="utf-8")
    assert "kanban complete t_1" in script and script.index("issue-2 ") < script.index("issue-3 ")
    lines = {n: next((x for x in script.splitlines() if f"--idempotency-key issue-{n} " in x), "") for n in (2, 3, 4, 6, 21)}
    assert "--parent" not in lines[2] and "jobs/card-2" in lines[3] and "--initial-status blocked" in lines[4] and not lines[6] and not lines[21]
    assert "--goal" in lines[2] and "--priority 30" in lines[2]


def test_hostile_issue_title_cannot_run_a_command(office: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bad = _issue(2, "agent-ready") | {"title": f"x'; touch {tmp_path}/owned; $(touch {tmp_path}/owned) '"}
    monkeypatch.setattr(al, "sh", lambda cmd, **k: al.json.dumps([bad] if cmd[1] == "issue" else []))
    al.reconcile()
    script = next(al.JOBS.glob("sync-*.sh"))
    subprocess.run(["sh", str(script), "true"], capture_output=True)
    assert not (tmp_path / "owned").exists()


GREEN = [{"conclusion": "SUCCESS"}]


def test_finished_green_pr_merges_by_itself_once(office: Any) -> None:
    al.APPROVED.write_text('{"25": "abc"}')
    al.auto_merge()
    assert not _did(office, "pr", "merge") and al.read_json(al.APPROVED, {})  # no test result yet: wait
    al.PR.update(statusCheckRollup=GREEN)
    al.auto_merge()
    al.auto_merge()
    assert sum(c[1:3] == ["pr", "merge"] for c, _ in office) == 1 and al.read_json(al.APPROVED, {}) == {}


@pytest.mark.parametrize("change", [{"isDraft": True}, {"headRefOid": "new"}, {"state": "CLOSED"}, {"mergeable": "CONFLICTING"}, {"mergeable": "UNKNOWN"},
                                    {"statusCheckRollup": [{"conclusion": "FAILURE"}]}, {"statusCheckRollup": [{"conclusion": "", "status": "IN_PROGRESS"}]}, {"headRefName": "tool"}])
def test_auto_merge_never_takes_anything_unfinished(office: Any, change: dict[str, Any]) -> None:
    al.APPROVED.write_text('{"25": "abc"}')
    al.PR.update({"statusCheckRollup": GREEN} | change)
    al.auto_merge()
    assert not _did(office, "pr", "merge")


def test_auto_merge_stops_for_the_owner_and_for_a_broken_main(office: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    al.APPROVED.write_text('{"25": "abc"}')
    al.PR.update(statusCheckRollup=GREEN)
    al.carry_out('EYLEM: {"do":"auto_merge","on":false}')
    al.auto_merge()
    al.carry_out('EYLEM: {"do":"auto_merge","on":true}')
    al.PAUSE.touch()
    al.auto_merge()
    assert not office
    al.PAUSE.unlink()
    monkeypatch.setattr(al, "MAIN", "failure")
    al.auto_merge()
    assert not _did(office, "pr", "merge")


def test_failed_pr_goes_back_to_its_card(office: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    al.APPROVED.write_text('{"25": "abc"}')
    al.PR.update(statusCheckRollup=[{"conclusion": "FAILURE"}])
    card = {"id": "t_3", "key": "issue-3", "status": "review"}
    monkeypatch.setattr(al, "cards", lambda: [card])
    al.auto_merge()
    assert not list(al.JOBS.glob("back-*")) and al.read_json(al.APPROVED, {})
    card["status"] = "blocked"
    al.auto_merge()
    assert "kanban unblock t_3" in next(al.JOBS.glob("back-*")).read_text(encoding="utf-8") and al.read_json(al.APPROVED, {}) == {}
