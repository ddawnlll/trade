"""Safety rules of the Hermes bridge: who it listens to, what may be changed, published and merged."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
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


# ---------------------------------------------------------------- managing from Telegram


@pytest.fixture
def office(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[tuple[list[str], str | None]]:
    """State in a temporary folder and a fake GitHub that records every command."""
    for name in ("RULES_FILE", "PAUSE", "CHAT", "TOOLS", "JOBS", "OUT", "BOARD", "GATE", "OUTBOX", "APPROVED", "NO_AUTO"):
        monkeypatch.setattr(al, name, tmp_path / name)
    for folder in (al.TOOLS, al.JOBS, al.OUT, al.OUT / "act"):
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
    monkeypatch.setattr(al, "tell", lambda text: None)
    return calls


def _ask(raw: str) -> str:
    """What Hermes gets back from tools/yonet."""
    (al.OUT / "act/1.req").write_text(raw, encoding="utf-8")
    al.requests()
    return (al.OUT / "act/1.res").read_text(encoding="utf-8")


def _did(calls: list[tuple[list[str], str | None]], *words: str) -> bool:
    return any(list(words) == c[1 : 1 + len(words)] for c, _ in calls)




def test_merges_exactly_the_shown_commit_and_numbers_the_version(office: Any) -> None:
    assert "değişti" in al.merge(25, "old") and not _did(office, "pr", "merge")
    assert "v0.18.11" in al.merge(25, "abc")
    merged = next(c for c, _ in office if c[1:3] == ["pr", "merge"])
    assert merged[merged.index("--match-head-commit") + 1] == "abc" and al.WAKE.is_set()


@pytest.mark.parametrize("change", [{"isDraft": True}, {"mergeable": "CONFLICTING"}, {"statusCheckRollup": [{"conclusion": "FAILURE"}]}, {"statusCheckRollup": [{"conclusion": "", "status": "IN_PROGRESS"}]}])
def test_merge_refuses_conflicts_and_unfinished_or_failed_checks(office: Any, change: dict[str, Any]) -> None:
    al.PR.update(change)
    assert "birleştirmedim" in al.merge(25, "abc") and not _did(office, "pr", "merge")


@pytest.mark.parametrize("change", [{"isCrossRepository": True}, {"state": "CLOSED"}, {"author": {"login": "stranger"}}])
def test_merge_refuses_foreign_or_closed_prs(office: Any, change: dict[str, Any]) -> None:
    al.PR.update(change)
    with pytest.raises(ValueError):
        al.merge(25, "abc")








def test_planted_links_are_neither_read_nor_written_through(tmp_path: Path) -> None:
    secret = tmp_path / "secret"
    secret.write_text("key")
    (tmp_path / "report.md").symlink_to(secret)
    assert al.read_out(tmp_path / "report.md") == ""
    al.put(tmp_path / "report.md", "new")
    assert secret.read_text() == "key" and al.read_out(tmp_path / "report.md") == "new"



def test_standing_rule_reaches_the_workers(office: Any) -> None:
    _ask('{"do":"rule_add","text":"PR metni İngilizce"}')
    assert "PR metni İngilizce" in (al.TOOLS / "RULES.md").read_text(encoding="utf-8")
    _ask('{"do":"rule_remove","index":1}')
    assert "PR metni İngilizce" not in (al.TOOLS / "RULES.md").read_text(encoding="utf-8")


BODY = "x\n\n## Bitti sayılması\n- [ ] Birinci madde\n- [ ] İkinci madde\n\n**Bağımlılık:** #1"
PAGE = "# Minute data\n## Summary\nGood.\n```mermaid\nflowchart LR\nA-->B\n```\n"


def _claim(n: int, source: str) -> None:
    """The board as Hermes writes it when a worker takes the card of issue n."""
    with al.contextlib.closing(al.sqlite3.connect(al.BOARD)) as db:
        db.execute("create table if not exists tasks (id text, title text, status text, idempotency_key text, started_at int, created_at int)")
        db.execute("create table if not exists task_events (id integer primary key, task_id text, kind text, payload text)")
        db.execute("insert into tasks values (?, 'x', 'running', ?, 0, 0)", (f"t_{n}", f"issue-{n}"))
        db.execute("insert into task_events (task_id, kind, payload) values (?, 'claimed', ?)", (f"t_{n}", al.json.dumps({"source_status": source} if source else {})))
        db.commit()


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
    (origin / "b.txt").write_text("main moved on\n")  # like the server: main is ahead and git has no name configured
    run(origin, "add", "-A")
    run(origin, "commit", "-qm", "later")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", "/dev/null")
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
    monkeypatch.setenv("GIT_CONFIG_KEY_0", "user.useConfigOnly")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", "true")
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
    monkeypatch.setattr(al, "tell", said.append)
    _claim(5, "review")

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
    assert "2/2 madde" in said[0] and "✅ Birinci madde" in said[0]


def test_unfinished_issue_is_only_a_draft(desk: Any) -> None:
    hand_over, github, said = desk
    hand_over({"a.py": "y = 2\n"}, _proof(True, False))
    cmd, body = next(x for x in github if x[0][1:3] == ["pr", "create"])
    assert "--draft" in cmd and "Closes #5" not in body and "1 of 2 acceptance items done" in body
    assert not al.APPROVED.exists()
    assert "⬜ İkinci madde" in said[0]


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


def test_finished_work_is_taken_only_from_the_reviewer(desk: Any) -> None:
    hand_over, github, _ = desk
    _claim(5, "")  # the developer has the card again
    assert "only the reviewer" in hand_over({"src/a.py": "x = 2\n"}, _proof(True, True)) and not any(c[1:3] == ["pr", "create"] for c, _ in github)
    assert hand_over({"src/a.py": "x = 3\n"}, _proof(True, False)).startswith("OK")  # a draft is never merged


def test_open_pull_request_is_updated(desk: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    hand_over, github, _ = desk
    before = al.sh
    monkeypatch.setattr(al, "sh", lambda cmd, **k: '[{"url":"https://github.com/ddawnlll/trade/pull/26","isCrossRepository":false,"isDraft":true}]' if cmd[1:3] == ["pr", "list"] else before(cmd, **k))
    assert hand_over({"src/a.py": "x = 2\n"}, _proof(True, True)).startswith("OK https://github.com/ddawnlll/trade/pull/26")
    body = next(al.json.loads(i) for c, i in github if c[1:4] == ["api", "-X", "PATCH"] and c[4].endswith("/pulls/26"))
    assert "#5" in body["title"] and "Closes #5" in body["body"] and any(c[1:3] == ["pr", "ready"] for c, _ in github)


def test_closed_issue_ends_its_worker_and_lost_work_gets_a_card(office: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    _claim(1, "")
    _claim(2, "")
    with al.contextlib.closing(al.sqlite3.connect(al.BOARD)) as db:
        db.execute("update tasks set status = 'done' where id = 't_2'")
        db.commit()
    rows = [_issue(1, "agent-ready", state="CLOSED"), _issue(2, "agent-ready")]
    (al.OUT / "is/1").mkdir(parents=True)
    (al.OUT / "is/1/items.json").write_text(al.json.dumps(_proof(True)))
    monkeypatch.setattr(al, "sh", lambda cmd, **k: al.json.dumps(rows if cmd[1] == "issue" else []))
    al.reconcile()
    script = next(al.JOBS.glob("sync-*.sh")).read_text(encoding="utf-8")
    assert "Item 1: done. measured 1" in script and script.index("reclaim t_1") < script.index("complete t_1") and "--idempotency-key issue-2-pr" in script and "tools/pr 2" in (al.TOOLS / "issue-2.md").read_text(encoding="utf-8")


def test_workers_python_sends_work_to_modal_and_keeps_snippets_here(tmp_path: Path) -> None:
    kod = tmp_path / "kod/issue-7"
    kod.mkdir(parents=True)
    script = al.PYTHON.replace("/home/quant/kod/", f"{tmp_path}/kod/").replace("/home/quant/tools/kos", "echo MODAL").replace(f"{al.VENV}/bin/python", "echo HERE").replace("ulimit -v 3000000; ", "")
    def where(cwd: Path, *a: str) -> str:
        return subprocess.run(["sh", "-c", script.replace("exec echo", "echo"), "python", *a], cwd=cwd, capture_output=True, text=True).stdout.split()[0]
    for a in (["-m", "pytest", "-q"], ["scripts/x.py"], ["-u", "x.py", "-c"], [f"{tmp_path}/kod/issue-7/x.py"], ["-X", "dev", "x.py"]):
        assert where(kod, *a) == "MODAL", a
    assert where(tmp_path, "x.py") == "HERE"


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
    _ask('{"do":"auto_merge","on":false}')
    al.auto_merge()
    _ask('{"do":"auto_merge","on":true}')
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


def test_real_conflict_is_reported_as_one_and_other_errors_are_not(desk: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    hand_over, _, _ = desk
    assert "conflicts with main" in hand_over({"b.txt": "other\n"}, _proof(True, True))
    real = al.git
    monkeypatch.setattr(al, "git", lambda repo, *a, **k: (_ for _ in ()).throw(RuntimeError("disk")) if a[:1] == ("merge",) else real(repo, *a, **k))
    assert "conflicts" not in hand_over({"c.txt": "x\n"}, _proof(True, True))


def test_hermes_can_open_an_issue_and_the_owner_is_told(office: Any) -> None:
    assert "Issue açıldı (P0)" in _ask('{"do":"issue_create","title":"T","body":"B","priority":"P0","deps":[3]}')
    cmd, body = office[-1]
    assert "agent-ready,P0" in cmd and al.dependencies(body) == [3]
    assert any("Issue açıldı" in f.read_text(encoding="utf-8") for f in al.OUTBOX.glob("*.txt"))


@pytest.mark.parametrize("raw", ["{bozuk", "[1]", '{"do":"rm -rf"}', '{"do":"rule_remove","index":9}', '{"do":"issue_note"}', '{"do":"rule_add","text":"ghp_' + "a" * 36 + '"}', '{"do":"pr_close","number":25}'])
def test_bad_requests_change_nothing(office: Any, raw: str) -> None:
    assert "✅" not in _ask(raw) and al.owner_rules() == "" and not al.OUTBOX.exists() and not _did(office, "pr", "close")


def test_hermes_can_merge_only_a_reviewed_commit(office: Any) -> None:
    assert "denetimden" in _ask('{"do":"pr_merge","number":25}') and not _did(office, "pr", "merge")
    al.APPROVED.write_text('{"25": "abc"}')
    assert "birleşti" in _ask('{"do":"pr_merge","number":25}')


def test_workers_follow_the_model_chosen_in_the_chat(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(al, "HOME_DIR", tmp_path)
    work = tmp_path / "profiles/muhendis/config.yaml"
    work.parent.mkdir(parents=True)
    work.write_text(al.CHAT_CONFIG.replace("MAXTURNS", "250"))
    (tmp_path / "config.yaml").write_text("agent:\n  reasoning_effort: high\n  max_turns: 40\nmodel:\n  default: glm-5.3\n  provider: opencode-go\nmemory:\n  x: 1\n")
    al.follow_model()
    got = work.read_text()
    assert "default: glm-5.3" in got and "muse" not in got and "reasoning_effort: high" in got and "max_turns: 250" in got and got.count("model:") == 1


def test_helper_scripts_are_valid_shell(tmp_path: Path) -> None:
    for text in (al.BASLA, al.PR, al.YONET, al.PYTHON, al.SANDBOX_MAIN):
        assert subprocess.run(["sh", "-n", "-c", text], capture_output=True).returncode == 0
    compile(al.KOS, "kos", "exec")
    script = al.YONET.replace("/home/quant/out/act", str(tmp_path)).replace("-gt 28", "-gt 0")
    for arg, want in (("isler", {"do": "isler"}), ('{"do":"pr_merge","number":2}', {"do": "pr_merge", "number": 2})):
        subprocess.run(["sh", "-c", script, "yonet", arg], capture_output=True)
        req = next(tmp_path.glob("*.req"))
        assert al.json.loads(req.read_text()) == want
        req.unlink()


def test_kos_sends_the_work_folder_and_brings_changes_back(tmp_path: Path) -> None:
    import io
    import tarfile
    import threading
    import time

    root = str(tmp_path.resolve())
    repo, run = Path(root, "kod/issue-7"), Path(root, "run")
    (repo / "sub").mkdir(parents=True)
    run.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    for name in ("a.py", "sub/ü b.py", "x.log", ".gitignore"):
        (repo / name).write_text("*.log" if name == ".gitignore" else "1")
    depth = len(root.split("/"))
    script = al.KOS.replace("/home/quant/out/run", str(run)).replace("part[:4] != [\"\", \"home\", \"quant\", \"kod\"]", "False")
    script = script.replace("len(part) < 5", "False").replace("part[:5]", f"part[:{depth + 2}]").replace("part[5:]", f"part[{depth + 2}:]").replace("part[4]", f"part[{depth + 1}]")
    seen: dict[str, Any] = {}

    def container() -> None:
        while not (req := next(run.glob("*.req"), None)):
            time.sleep(0.05)
        seen.update(al.json.loads(req.read_text()))
        with tarfile.open(req.with_suffix(".tar.gz")) as t:
            seen["files"] = sorted(t.getnames())
        with tarfile.open(req.with_suffix(".back"), "w:gz") as t:
            info = tarfile.TarInfo("out.json")
            info.size = 2
            t.addfile(info, io.BytesIO(b"{}"))
        req.with_suffix(".res").write_text(al.json.dumps({"code": 3, "text": "done", "changed": ["out.json"], "note": "", "seconds": 1, "usd": 0.001}))

    thread = threading.Thread(target=container, daemon=True)
    thread.start()
    r = subprocess.run([sys.executable, "-c", script, "--big", "python", "a.py"], cwd=repo, capture_output=True, text=True, timeout=30)
    assert r.returncode == 3 and r.stdout == "done\n" and (repo / "out.json").read_text() == "{}"
    assert seen["files"] == [".gitignore", "a.py", "sub/ü b.py"] and (seen["name"], seen["cmd"], seen["size"]) == ("issue-7", ["python", "a.py"], "big")
