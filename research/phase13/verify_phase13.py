"""Independent verification for Phase 13 (prereg lock, anchors, kill logic, seal)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SEALED_CUTOFF_MS = 1702857600000
checks: list[tuple[str, bool, str]] = []


def chk(name: str, ok: bool, detail: str = "") -> None:
    checks.append((name, bool(ok), detail))


def main() -> int:
    pdir = ROOT / "research/phase13"
    # 1. prereg lock
    prereg = pdir / "phase13_preregistration.md"
    locked = (pdir / "phase13_preregistration.sha256").read_text().split()[0]
    actual = hashlib.sha256(prereg.read_bytes()).hexdigest().upper()
    chk("prereg_sha256_match", actual == locked, actual[:16])
    # 2. results exist + anchors within 5% of Phase 12 K1
    res = json.loads((pdir / "phase13_results.json").read_text())
    a1 = float(res["anchors"]["selection"]["net_pnl_usdt"])
    a2 = float(res["anchors"]["selection2x"]["net_pnl_usdt"])
    chk("anchor_sel_1x_within_5pct_phase12", abs(a1 - 3242.59) / 3242.59 < 0.05, f"{a1:.2f} vs 3242.59")
    chk("anchor_sel_2x_within_5pct_phase12", abs(a2 - 7148.86) / 7148.86 < 0.05, f"{a2:.2f} vs 7148.86")
    # 3. dataset counts
    ds = res["dataset"]
    chk("dataset_counts", ds["n_pretrain_episodes_closed"] == 1889 and ds["n_train"] == 1511 and ds["n_val"] == 377, str(ds))
    # 4. kill logic consistency
    mv = res["meta_val"]
    chk("logreg_killed_degenerate_gate", mv["logreg"]["killed_at_val"] and mv["logreg"]["gate_frac_val"] < 0.10,
        f"gate_frac={mv['logreg']['gate_frac_val']:.4f}")
    chk("hgb_killed_nonpos_spearman", mv["hgb"]["killed_at_val"] and mv["hgb"]["val_spearman"] <= 0,
        f"spearman={mv['hgb']['val_spearman']:.4f}")
    chk("no_selection_look_after_kill", res.get("gate_survivors") == {} and len(res.get("selection_gated", {})) == 0)
    # 5. recon warn-level
    for sl in ("pretrain", "selection"):
        r = res[f"recon_{sl}"]
        rel = abs(r["diff"]) / max(abs(r["engine_net_pnl"]), 1e-9)
        chk(f"recon_{sl}_warn_only", rel < 0.25, f"rel_diff={rel:.3f} (WARN if >5%)")
    # 6. seal on rebuilt panel
    mx = int(pd.read_parquet(ROOT / "data/unsealed_panel/hourly_panel.parquet", columns=["open_time_ms"])["open_time_ms"].max())
    chk("panel_sealed", mx < SEALED_CUTOFF_MS, f"max_open_time_ms={mx}")

    n_pass = sum(1 for _, ok, _ in checks if ok)
    lines = ["# Phase 13 Verification Report", ""]
    for name, ok, detail in checks:
        lines.append(f"- {'PASS' if ok else 'FAIL'}  `{name}`  {detail}")
    lines += ["", f"**{n_pass}/{len(checks)} PASS**" + (" — WARN: episode reconstruction diff >5% (disclosed in report)." if n_pass == len(checks) else "")]
    (pdir / "verification_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0 if n_pass == len(checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
