"""Phase 18 K2 Modal training pipeline (issue #11): smoke test + resumable pretrain.

OWNER APPROVAL REQUIRED before any GPU run. This file is the pipeline the
owner approves; the agent never runs it against Modal on its own
(RULES.md: "No GPU, no paid service, no Modal run. If the issue needs one,
write and test the code and say the run needs the owner.").

Run modes (after owner approval, from the repo root)::

    modal run research/phase18/modal_k2.py --stage smoke --size 100m --max-spend-usd 50
    modal run research/phase18/modal_k2.py --stage train --size 100m --max-spend-usd 50

Guarantees coded here, not just documented:

* fixed seed (``--seed``, default 11); every run is resume-safe: checkpoints
  with model+optimizer+scheduler+RNG state live on the persistent Volume and
  a resumed run reproduces the uninterrupted trajectory (proven in
  ``tests/test_phase18_k2_training.py`` on CPU);
* spend ceiling: ``--max-spend-usd`` is mandatory for ``train``; the loop
  records measured GPU-seconds per checkpoint interval into a ledger on the
  Volume and stops itself (``stop_reason="spend_ceiling"``) before the next
  step would cross 90% of the ceiling;
* the app is ephemeral (``modal run``): each function has a timeout, and the
  ``cleanup_check`` stage lists apps and reports any still open;
* sealed data (>= 2025-01-01) is refused by ``TrainConfig`` (train_end_ms
  wall) and by the dataset's decision-day check.

Data staging note: the 1-minute futures corpus (issue #3) is ~13 GB of
parquet under /home/quant/data/phase18_1m on the owner's machine. ``train``
expects a pre-built tensor cache on the Volume (built once by the owner or
by a follow-up data stage); ``smoke`` uses synthetic tensors of the real
window shapes so throughput can be measured before any data staging.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import modal

app = modal.App("trade-phase18-k2")
vol = modal.Volume.from_name("trade-phase18-k2", create_if_missing=True)

GPU_HOURLY_USD = {"A100": 2.69, "H100": 4.29}  # DESIGN.md sec. 8 (2026-12-27)
SPEND_STOP_FRACTION = 0.90

try:
    _REPO_ROOT = Path(__file__).resolve().parents[2]
except IndexError:  # container re-import
    _REPO_ROOT = Path("/root/repo")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.5.1", "numpy>=1.26", "pandas>=2.2", "pyarrow>=16.0")
    .add_local_dir(str(_REPO_ROOT / "src"), remote_path="/root/repo/src")
)

VOL_ROOT = "/root/vol"
CKPT_DIR = f"{VOL_ROOT}/checkpoints"
LEDGER_PATH = f"{VOL_ROOT}/spent_ledger.json"


def _synthetic_dataset(cfg, seed: int):
    """Real-window synthetic tensors (smoke only; never used for real training)."""
    import torch

    from trade.training.pretrain import TensorPretrainDataset

    g = torch.Generator().manual_seed(seed)
    rows, N = 64, 32
    return TensorPretrainDataset(
        seed=seed,
        chunk_x=torch.randn(rows, N, 14, 96, 16, generator=g),
        chunk_obs=torch.ones(rows, N, 14, 96, dtype=torch.bool),
        day_x=torch.randn(rows, N, 128, 12, generator=g),
        day_obs=torch.ones(rows, N, 128, dtype=torch.bool),
        event_x=torch.randn(rows, 128, 8, generator=g),
        event_obs=torch.ones(rows, 128, dtype=torch.bool),
        target=torch.randn(rows, 128, N, 6, 4, generator=g) * 0.01,
        batch_days=cfg.batch_days,
    )


@app.function(image=image, gpu="A100-80GB", timeout=1800, volumes={"/root/vol": vol})
def smoke(
    size: str = "100m", seed: int = 11, steps: int = 3,
    max_spend_usd: float | None = None, gpu: str = "A100",
) -> str:
    """Timed smoke: real-window forward/backward steps, peak VRAM, chunks/h.

    The spend ceiling is mandatory here too (fail-closed): the run records its
    measured GPU-seconds in the same Volume ledger as ``train`` and reports the
    ledger status against the ceiling in the result.
    """
    import sys

    sys.path.insert(0, "/root/repo/src")
    import torch

    from trade.signals.k2_100m import build_k2_model, parameter_report
    from trade.training.checkpoint import TrainConfig
    from trade.training.cost import SpentLedger, require_spend_ceiling
    from trade.training.pretrain import run_smoke

    cap = require_spend_ceiling(max_spend_usd)  # fail closed without a ceiling
    hourly = GPU_HOURLY_USD[str(gpu).upper()]
    cfg = TrainConfig(size=size, seed=seed, max_steps=1000)
    model = build_k2_model(size)
    dataset = _synthetic_dataset(cfg, seed)
    device = torch.device("cuda")
    ledger = SpentLedger.load(LEDGER_PATH)
    before = ledger.spent_usd
    t0 = time.perf_counter()
    rep = run_smoke(model, dataset, cfg, n_steps=steps, device=device)
    secs = time.perf_counter() - t0
    # run_smoke already times only the timed steps; bill its measured seconds so
    # the smoke's own cost lands on the same ledger as training.
    ledger.record(gpu=gpu, gpu_seconds=rep.seconds, label=f"smoke {size} seed{seed}")
    status = ledger.status(cap_usd=cap)
    out = {
        **rep.to_dict(),
        "params_report": parameter_report(model),
        "gpu_name": torch.cuda.get_device_name(0),
        "hourly_usd": hourly,
        "smoke_wall_seconds": secs,
        "smoke_spent_usd": round(ledger.spent_usd - before, 6),
        "spend_status": status,
        "policy": {"stage": "smoke", "app": "trade-phase18-k2"},
    }
    Path(f"{VOL_ROOT}/smoke_{size}_seed{seed}.json").write_text(json.dumps(out, indent=1))
    try:
        vol.commit()
    except Exception:
        pass
    print("SMOKE_DONE " + json.dumps(out), flush=True)
    return json.dumps(out)


@app.function(image=image, gpu="A100-80GB", timeout=24 * 3600, volumes={"/root/vol": vol})
def train(
    size: str = "100m",
    seed: int = 11,
    max_spend_usd: float | None = None,
    max_steps: int = 1000,
    resume_from: str | None = None,
    gpu: str = "A100",
    cache_path: str = "/root/vol/k2_pretrain_cache.pt",
) -> str:
    """Resumable pretrain with a hard spend ceiling. Owner approval required."""
    import sys

    sys.path.insert(0, "/root/repo/src")
    import torch

    from trade.signals.k2_100m import build_k2_model
    from trade.training.checkpoint import (
        TrainConfig,
        load_checkpoint,
        save_checkpoint,
    )
    from trade.training.cost import SpentLedger, require_spend_ceiling
    from trade.training.pretrain import TensorPretrainDataset, make_state, train_steps

    cap = require_spend_ceiling(max_spend_usd)  # fail closed without a ceiling
    hourly = GPU_HOURLY_USD[str(gpu).upper()]
    cfg = TrainConfig(size=size, seed=seed, max_steps=max_steps)
    cache = Path(cache_path)
    if not cache.exists():
        raise FileNotFoundError(
            f"pretrain tensor cache missing at {cache_path}: stage the issue-#3 "
            "1-minute corpus into tensors first (owner-approved data stage)"
        )
    blob = torch.load(cache, map_location="cpu", weights_only=False)
    dataset = TensorPretrainDataset(**blob["dataset"], batch_days=cfg.batch_days)

    model = build_k2_model(size)
    st = make_state(model, cfg)
    ledger = SpentLedger.load(LEDGER_PATH)
    start_step = 0
    if resume_from:
        info = load_checkpoint(
            resume_from, model=model, optimizer=st.opt, scheduler=st.sched, config=cfg
        )
        st.step = int(info["step"])
        start_step = st.step
    device = torch.device("cuda")
    model.to(device)
    ckpt_path = f"{CKPT_DIR}/{size}_seed{seed}.pt"
    t_last = time.perf_counter()
    stop_reason = "max_steps"

    def _on_step(state) -> None:
        nonlocal t_last, stop_reason
        now = time.perf_counter()
        if state.step % 10 == 0:
            secs = now - t_last
            t_last = now
            ledger.record(gpu=gpu, gpu_seconds=secs * 10, label=f"steps {state.step - 10}-{state.step}")
            save_checkpoint(
                ckpt_path, model=model, optimizer=state.opt, scheduler=state.sched,
                config=cfg, step=state.step, extra={"losses_tail": state.losses[-5:]},
            )
            status = ledger.status(cap_usd=cap)
            if status["stop"]:
                stop_reason = "spend_ceiling"
                raise StopIteration("spend ceiling reached; training stops itself")

    try:
        train_steps(model, dataset, cfg, n_steps=max_steps - start_step, state=st,
                    device=device, on_step=_on_step)
    except StopIteration:
        pass
    save_checkpoint(
        ckpt_path, model=model, optimizer=st.opt, scheduler=st.sched,
        config=cfg, step=st.step, extra={"losses_tail": st.losses[-5:]},
    )
    info = {
        "size": size, "seed": seed, "steps_done": st.step, "stop_reason": stop_reason,
        "spent": ledger.status(cap_usd=cap), "checkpoint": ckpt_path,
        "last_losses": st.losses[-5:],
    }
    Path(f"{VOL_ROOT}/train_{size}_seed{seed}.json").write_text(json.dumps(info, indent=1))
    try:
        vol.commit()
    except Exception:
        pass
    print("TRAIN_DONE " + json.dumps(info), flush=True)
    return json.dumps(info)


def cleanup_check(exclude_app_id: str | None = None) -> str:
    """List Modal apps locally; clean only when no other trade-phase18-k2 app is open."""
    import subprocess

    out = subprocess.run(
        ["modal", "app", "list", "--json"], capture_output=True, text=True, timeout=120
    )
    listing = (out.stdout or "") + (out.stderr or "")
    open_apps: list[dict[str, str]] = []
    if out.returncode == 0:
        try:
            rows = json.loads(out.stdout)
            for row in rows:
                desc = str(row.get("description", row.get("Description", "")))
                state = str(row.get("state", row.get("State", ""))).lower()
                app_id = str(row.get("app_id", row.get("App ID", "")))
                if (
                    "trade-phase18-k2" in desc
                    and state != "stopped"
                    and (exclude_app_id is None or app_id != exclude_app_id)
                ):
                    open_apps.append({"app_id": app_id, "description": desc, "state": state})
        except json.JSONDecodeError:
            open_apps = [
                {"line": ln}
                for ln in listing.splitlines()
                if "trade-phase18-k2" in ln and (exclude_app_id is None or exclude_app_id not in ln)
            ]
    info = {
        "returncode": out.returncode,
        "excluded_app_id": exclude_app_id,
        "open_apps": open_apps,
        "count": len(open_apps),
        "listing_tail": listing[-2000:],
    }
    print("CLEANUP_CHECK " + json.dumps(info), flush=True)
    return json.dumps(info)


@app.local_entrypoint()
def main(
    stage: str = "smoke",
    size: str = "100m",
    seed: int = 11,
    steps: int = 3,
    max_spend_usd: float | None = None,
    max_steps: int = 1000,
    resume_from: str | None = None,
    gpu: str = "A100",
) -> None:
    if stage == "smoke":
        print(
            "SMOKE_RESULT "
            + smoke.remote(
                size=size, seed=seed, steps=steps,
                max_spend_usd=max_spend_usd, gpu=gpu,
            )
        )
    elif stage == "train":
        print(
            "TRAIN_RESULT "
            + train.remote(
                size=size, seed=seed, max_spend_usd=max_spend_usd,
                max_steps=max_steps, resume_from=resume_from, gpu=gpu,
            )
        )
    elif stage == "cleanup_check":
        print("CLEANUP_RESULT " + cleanup_check(exclude_app_id=app.app_id))
    else:
        raise ValueError(f"unknown stage {stage!r}: expected smoke | train | cleanup_check")
