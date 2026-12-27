"""Collect DONE-json lines from Modal app logs into research/phase14/modal_run_logs.json.

Reads `modal app list` (trade-phase14-looped / trade-phase13-14 apps), fetches each app's
logs via CLI, extracts lines containing PRETRAIN_SEED_DONE / SFT_SEED_DONE / RL_SEED_DONE /
ASSEMBLE_DONE / MODAL_SMOKE_RESULT / MODAL_SRC_CHECK_RESULT and parses their JSON payloads.
This is the authoritative transcription of Modal run histories (no manual copying).
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MARKERS = ["PRETRAIN_SEED_DONE", "SFT_SEED_DONE", "RL_SEED_DONE", "ASSEMBLE_DONE",
           "MODAL_SMOKE_RESULT", "MODAL_SRC_CHECK_RESULT"]


def run(cmd: list[str]) -> str:
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    return r.stdout + r.stderr


def main() -> None:
    listing = run(["modal", "app", "list"])
    app_ids = sorted(set(re.findall(r"ap-[A-Za-z0-9]+", listing)))
    print(f"apps_found={len(app_ids)}")
    records = []
    for aid in app_ids:
        logs = run(["modal", "app", "logs", aid])
        for line in logs.splitlines():
            for mk in MARKERS:
                if mk in line:
                    payload = line.split(mk, 1)[1].strip()
                    # payload may be `key=value {json}` (smoke result) or pure json
                    jstart = payload.find("{")
                    if jstart >= 0:
                        try:
                            obj = json.loads(payload[jstart:])
                            records.append({"app_id": aid, "marker": mk, "result": obj})
                        except Exception:
                            pass
                    break
    out = ROOT / "research/phase14/modal_run_logs.json"
    out.write_text(json.dumps(records, indent=1, default=str), encoding="utf-8")
    from collections import Counter
    print(Counter(r["marker"] for r in records))
    print(f"wrote {out} n={len(records)}")


if __name__ == "__main__":
    main()
