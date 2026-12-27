"""Independent verification for Phase 14A event study (prereg/amendment, gates, seal of sample)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
checks: list[tuple[str, bool, str]] = []


def chk(name: str, ok: bool, detail: str = "") -> None:
    checks.append((name, bool(ok), detail))


def main() -> int:
    pdir = ROOT / "research/phase14"
    prereg = pdir / "phase14_preregistration.md"
    locked = (pdir / "phase14_preregistration.sha256").read_text().split()[0]
    chk("prereg_sha256_match", hashlib.sha256(prereg.read_bytes()).hexdigest().upper() == locked)
    chk("amendment_exists", (pdir / "phase14_amendment_1.md").exists())
    res = json.loads((pdir / "phase14_results.json").read_text())
    chk("frames_120_no_missing", res["n_frames"] == 120 and sum(1 for c in res["coverage"] if c["status"] == "missing_file") == 0,
        f"frames={res['n_frames']}")
    # gate consistency: no hypothesis may be advance unless some horizon passes both IC CI>0 and net>0
    consistent = True
    for hyp, v in res["hypotheses"].items():
        any_pass = any(x["horizon_pass"] for x in v["horizons"].values())
        if bool(v["prelim_advance"]) != any_pass:
            consistent = False
        if v.get("advance"):
            consistent = False  # orthogonality never computed for non-prelim; none should advance
    chk("hypothesis_gates_consistent_all_kill", consistent and not any(v.get("advance") for v in res["hypotheses"].values()))
    h2 = res["h2_queue_subtest"]
    h2_any_pass = any((vv.get("ci_low") or -1) > 0 and (vv.get("tercile_net_bps") or -1) > 0
                      for vv in h2["horizons"].values() if isinstance(vv, dict))
    chk("h2_kill_consistent", bool(h2.get("advance")) == h2_any_pass and not h2.get("advance", True),
        f"advance={h2.get('advance')}")
    chk("elapsed_recorded", float(res.get("elapsed_s", 0)) > 0, f"{res.get('elapsed_s')}s")

    n_pass = sum(1 for _, ok, _ in checks if ok)
    lines = ["# Phase 14 Verification Report (14A event-study)", ""]
    for name, ok, detail in checks:
        lines.append(f"- {'PASS' if ok else 'FAIL'}  `{name}`  {detail}")
    lines += ["", f"**{n_pass}/{len(checks)} PASS**"]
    (pdir / "verification_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0 if n_pass == len(checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
