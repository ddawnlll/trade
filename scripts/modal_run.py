"""Runs the agents' tests and calculations on Modal (CPU only), so the project server only hosts Hermes itself.

Inside Hermes's sandbox `python script.py` and `python -m pytest` go through tools/kos, which leaves the work folder and the
command in out/run. This program, outside the sandbox, holds the Modal login: it runs the command in a Modal container that
has no secrets and no access to the Modal account, and puts the output and the changed files back.

    modal deploy scripts/modal_run.py          # once, and after a change of this file
    python scripts/modal_run.py serve          # the service trade-modal
"""

from __future__ import annotations

import json
import os
import re
import stat
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import modal

STATE = Path.home() / ".local/state/trade-agent"
RUN, CALLS, SPEND = STATE / "hermes/out/run", STATE / "modal_calls", STATE / "modal_spend.json"
SIZES = {"normal": (4.0, 16), "big": (8.0, 64)}  # physical cores, GiB
CORE_SECOND, GIB_SECOND = 0.0000131, 0.00000222  # USD, modal.com/pricing, 2026-12-28
MAX_USD_PER_DAY, MAX_AT_ONCE, MAX_MINUTES = 5.0, 8, 180
MAX_IN, MAX_BACK, MAX_TEXT = 60_000_000, 40_000_000, 200_000
JOB = re.compile(r"^\d{1,30}$")

app = modal.App("trade-run")
data = modal.Volume.from_name("trade-phase18-data", version=2)
work = modal.Volume.from_name("trade-work", create_if_missing=True, version=2)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "libgomp1", "procps")
    .pip_install("torch==2.16.0", index_url="https://download.pytorch.org/whl/cpu")
    .pip_install("numpy==2.5.5", "pandas==3.1.2", "pyarrow==27.0.0", "scipy==1.18.1", "lightgbm==4.7.0", "matplotlib==3.11.2",
                 "requests==2.34.2", "pytest==9.2.0", "coverage==7.18.1", "pytest-xdist")
    .env({"PYTHONPATH": "src:.", "PYTHONDONTWRITEBYTECODE": "1", "LANG": "C.UTF-8", "OMP_NUM_THREADS": "4"})
)


def _run(tar: bytes, name: str, cmd: list[str], minutes: int) -> dict[str, Any]:
    """In the container: rebuild the folders of the sandbox, run the command, return its output and the files it changed."""
    import io
    import shutil
    import tarfile

    home, repo = Path("/home/quant"), Path("/home/quant/kod") / name
    for d in (repo, home / "data", home / "venv/bin", home / "out"):
        d.mkdir(parents=True, exist_ok=True)
    links = {home / "panel": "/mnt/data/panel", home / "work": "/mnt/work", home / "venv/bin/python": sys.executable}
    links |= {home / "data" / p.name: str(p) for p in Path("/mnt/data").iterdir() if p.name != "panel"}
    for a, b in links.items():
        if not a.is_symlink():
            a.symlink_to(b)
    with tarfile.open(fileobj=io.BytesIO(tar)) as t:
        t.extractall(repo, filter="tar")
    for f in (home / "panel").glob("*/*.parquet"):
        (repo / "data" / f.parent.name).mkdir(parents=True, exist_ok=True)
        if not (to := repo / "data" / f.parent.name / f.name).exists():
            to.symlink_to(f)

    def git(*a: str) -> str:
        return subprocess.run(["git", "-c", "user.name=run", "-c", "user.email=run@localhost", *a], cwd=repo, capture_output=True, text=True).stdout

    for a in (("init", "-q"), ("add", "-A"), ("commit", "-q", "-m", "start")):
        git(*a)
    started = time.time()
    with open("/tmp/output", "wb") as out:
        p = subprocess.Popen(cmd, cwd=repo, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = p.wait(timeout=minutes * 60)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, 9)
            code = 124
    text = Path("/tmp/output").read_bytes()
    if len(text) > 200_000:
        text = text[:60_000] + b"\n... (middle left out) ...\n" + text[-140_000:]
    git("add", "-A")
    changed, buf, note = [x for x in git("diff", "--cached", "--name-only", "--diff-filter=AM", "-z").split("\0") if x], io.BytesIO(), ""
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        for x in changed:
            if (repo / x).is_file() and not (repo / x).is_symlink():
                t.add(repo / x, x)
    if buf.tell() > 40_000_000:
        buf, note = io.BytesIO(), "Changed files were larger than 40 MB and were NOT copied back; write large results to /home/quant/work."
    shutil.rmtree(repo, ignore_errors=True)
    return {"code": code, "text": text, "files": buf.getvalue() if changed and not note else b"", "changed": changed[:50], "note": note, "seconds": time.time() - started}


def options(size: str) -> dict[str, Any]:
    """The containers get no secrets and cannot use the Modal account; results are plain data, never pickles."""
    return {"image": image, "cpu": SIZES[size][0], "memory": SIZES[size][1] * 1024, "timeout": (MAX_MINUTES + 10) * 60, "max_containers": MAX_AT_ONCE, "single_use_containers": True,
            "volumes": {"/mnt/data": data.with_mount_options(read_only=True), "/mnt/work": work}, "restrict_modal_access": True, "allow_pickle": False}


@app.function(**options("normal"))
def normal(tar: bytes, name: str, cmd: list[str], minutes: int) -> dict[str, Any]:
    return _run(tar, name, cmd, minutes)


@app.function(**options("big"))
def big(tar: bytes, name: str, cmd: list[str], minutes: int) -> dict[str, Any]:
    return _run(tar, name, cmd, minutes)


# ---------------------------------------------------------------- outside the sandbox


def folder() -> int:
    """Hermes can write to this folder, so it is opened without following links and only used through this handle."""
    return os.open(RUN, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)


def take(at: int, name: str, limit: int) -> bytes:
    with os.fdopen(os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=at), "rb") as f:
        info = os.fstat(f.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size > limit:
            raise ValueError(f"{name}: not a normal file, or larger than {limit // 1_000_000} MB")
        return f.read(limit)


def give(at: int, name: str, content: bytes) -> None:
    drop(at, f"{name}.part")
    with os.fdopen(os.open(f"{name}.part", os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=at), "wb") as f:
        f.write(content)
    os.rename(f"{name}.part", name, src_dir_fd=at, dst_dir_fd=at)


def drop(at: int, *names: str) -> None:
    for n in names:
        try:
            os.unlink(n, dir_fd=at)
        except FileNotFoundError:
            pass


def usd(size: str, seconds: float) -> float:
    return seconds * (SIZES[size][0] * CORE_SECOND + SIZES[size][1] * GIB_SECOND)


def today() -> str:
    return time.strftime("%Y-%m-%d", time.gmtime())


def spent() -> dict[str, float]:
    try:
        return json.loads(SPEND.read_text())
    except (OSError, ValueError):
        return {}


def book(size: str, seconds: float) -> None:
    s = spent()
    s[today()] = round(s.get(today(), 0.0) + usd(size, seconds), 5)
    SPEND.write_text(json.dumps(s))


def request(raw: bytes) -> tuple[str, list[str], str, int]:
    r = json.loads(raw)
    name, cmd, size, minutes = r["name"], r["cmd"], r.get("size", "normal"), int(r.get("minutes", 60))
    if not re.fullmatch(r"trade|issue-\d{1,6}", name) or size not in SIZES or not 1 <= minutes <= MAX_MINUTES or not isinstance(cmd, list) or not cmd or not all(isinstance(x, str) for x in cmd):
        raise ValueError(f"size is normal or big, minutes 1 to {MAX_MINUTES}, started from a work folder")
    return name, cmd, size, minutes


def step(find: Any, resume: Any) -> None:
    """One look at the folder: start new commands, hand back finished ones. State is on disk, so a restart loses nothing."""
    at = folder()
    try:
        names = set(os.listdir(at))
        active = {f.stem: json.loads(f.read_text()) for f in CALLS.glob("*.json")}
        for job, c in active.items():
            if f"{job}.stop" in names:
                resume(c["call"]).cancel(terminate_containers=True)
                answer = {"code": 130, "text": "stopped", "changed": [], "note": ""}
            else:
                try:
                    got = resume(c["call"]).get(timeout=0)
                except TimeoutError:
                    if time.time() - c["at"] < (c["minutes"] + 20) * 60:
                        continue
                    got = {"code": 124, "text": b"no answer from Modal in time", "files": b"", "changed": [], "note": ""}
                except Exception as exc:  # noqa: BLE001 - the container died (memory, preemption): say so instead of waiting for ever
                    got = {"code": 137, "text": f"Modal: {type(exc).__name__}: {str(exc)[:500]}. If memory ran out, use: kos --big".encode(), "files": b"", "changed": [], "note": ""}
                if got["files"] and len(got["files"]) <= MAX_BACK:
                    give(at, f"{job}.back", got["files"])
                answer = {"code": int(got["code"]), "text": bytes(got["text"])[-MAX_TEXT * 2:].decode(errors="replace"), "changed": got["changed"], "note": got["note"]}
            seconds = time.time() - c["at"]
            book(c["size"], seconds)
            give(at, f"{job}.res", json.dumps(answer | {"seconds": round(seconds), "usd": round(usd(c["size"], seconds), 4)}).encode())
            drop(at, f"{job}.stop")
            (CALLS / f"{job}.json").unlink()
            active[job] = {}
            print(f"{job} {c['name']} exit={answer['code']} {seconds:.0f}s", flush=True)
        running = sum(bool(c) for c in active.values())
        held = sum(usd(c["size"], time.time() - c["at"]) for c in active.values() if c)
        for job in sorted(x[:-4] for x in names if x.endswith(".req") and JOB.match(x[:-4])):
            if running >= MAX_AT_ONCE:
                break
            try:
                name, cmd, size, minutes = request(take(at, f"{job}.req", 200_000))
                if spent().get(today(), 0.0) + held >= MAX_USD_PER_DAY:
                    raise ValueError(f"today's Modal limit of {MAX_USD_PER_DAY:.0f} USD is used up; it opens again at 00:00 UTC. Block the card and tell the owner")
                call = find(size).spawn(take(at, f"{job}.tar.gz", MAX_IN), name, cmd, minutes)
                (CALLS / f"{job}.json").write_text(json.dumps({"call": call.object_id, "name": name, "size": size, "minutes": minutes, "at": time.time()}))
                running += 1
            except (ValueError, KeyError, TypeError, OSError) as exc:
                give(at, f"{job}.res", json.dumps({"code": 2, "text": f"REFUSED: {exc}", "changed": [], "note": "", "seconds": 0, "usd": 0}).encode())
            drop(at, f"{job}.req", f"{job}.tar.gz")
    finally:
        os.close(at)


def serve() -> None:
    CALLS.mkdir(parents=True, exist_ok=True)
    known: dict[str, Any] = {}

    def find(size: str) -> Any:
        return known.setdefault(size, modal.Function.from_name("trade-run", size))

    while True:
        try:
            step(find, modal.FunctionCall.from_id)
        except Exception as exc:  # noqa: BLE001 - network hiccups must not stop the service
            print(f"{type(exc).__name__}: {str(exc)[:200]}", flush=True)
            time.sleep(5)
        time.sleep(0.5)


if __name__ == "__main__" and sys.argv[1:] == ["serve"]:
    serve()
