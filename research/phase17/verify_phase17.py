"""Phase 17 independent verifier: recomputes key numbers from raw hourly returns & checks timestamps/seals."""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from trade.config import LIVE_ORDERS_DISABLED
from trade.data.splits import (
    SEALED_CUTOFF_MS,
    V3_EXAM_2024_START_MS,
    V3_SEALED_CUTOFF_MS,
    SealedSliceError,
    assert_unsealed,
    to_utc_ms,
)

P17 = REPO_ROOT / "research" / "phase17"


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _sr_from_hourly(r: np.ndarray) -> float:
    x = np.where(np.isfinite(r), r, 0.0)
    s = float(np.std(x, ddof=1))
    return float(np.mean(x) / s * math.sqrt(8760.0)) if s > 1e-12 else 0.0


def _ret_pct(r: np.ndarray) -> float:
    return (float(np.prod(1.0 + np.where(np.isfinite(r), r, 0.0))) - 1.0) * 100.0


def _max_dd_pct(r: np.ndarray) -> float:
    eq = np.concatenate([[1.0], np.cumprod(1.0 + np.where(np.isfinite(r), r, 0.0))])
    pk = np.maximum.accumulate(eq)
    return float(np.max(1.0 - eq / np.maximum(pk, 1e-12)) * 100.0)


def main() -> int:
    checks: list[tuple[str, bool, str]] = []

    def add(name: str, ok: bool, detail: str) -> None:
        checks.append((name, bool(ok), detail))

    # 1. LIVE_ORDERS_DISABLED
    add("live_orders_disabled", LIVE_ORDERS_DISABLED is True, f"LIVE_ORDERS_DISABLED={LIVE_ORDERS_DISABLED}")

    # 2. Preregistration SHA-256 lock and timestamp strictly precedes 2024 data/exam
    prereg_md = P17 / "phase17_preregistration.md"
    prereg_sha = P17 / "phase17_preregistration.sha256"
    expected_sha = prereg_sha.read_text(encoding="utf-8").strip().split()[0].lower()
    actual_sha = _sha256(prereg_md)
    prereg_mtime = prereg_sha.stat().st_mtime
    exam_mtime = (P17 / "exam_2024_results.json").stat().st_mtime
    panel_mtime = (REPO_ROOT / "data" / "panel_v3" / "hourly_panel.parquet").stat().st_mtime
    add(
        "prereg_lock_before_2024_data",
        expected_sha == actual_sha and prereg_mtime < exam_mtime and prereg_mtime < panel_mtime,
        f"sha={actual_sha[:16]}..., dt_to_panel={panel_mtime-prereg_mtime:.0f}s, dt_to_exam={exam_mtime-prereg_mtime:.0f}s",
    )

    # 3. v3 panel seal & legacy panel untouched
    hp_v3 = pd.read_parquet(REPO_ROOT / "data" / "panel_v3" / "hourly_panel.parquet", columns=["open_time_ms"])
    wp_v3 = pd.read_parquet(REPO_ROOT / "data" / "panel_v3" / "warmup_2020_h1.parquet", columns=["open_time_ms"])
    assert_unsealed(hp_v3["open_time_ms"], "verify_p17.hp_v3", split_version="v3")
    assert_unsealed(wp_v3["open_time_ms"], "verify_p17.wp_v3", split_version="v3")
    blocked_2025 = False
    try:
        assert_unsealed(to_utc_ms("2025-01-01 00:00:00Z"), "verify_p17.block_2025", split_version="v3")
    except SealedSliceError:
        blocked_2025 = True
    hp_leg = pd.read_parquet(REPO_ROOT / "data" / "unsealed_panel" / "hourly_panel.parquet", columns=["open_time_ms"])
    add(
        "v3_and_v1_seals",
        int(hp_v3["open_time_ms"].max()) < V3_SEALED_CUTOFF_MS
        and int(hp_leg["open_time_ms"].max()) < SEALED_CUTOFF_MS
        and blocked_2025,
        f"v3_max={int(hp_v3['open_time_ms'].max())} < {V3_SEALED_CUTOFF_MS}, leg_max={int(hp_leg['open_time_ms'].max())} < {SEALED_CUTOFF_MS}, blocked_2025={blocked_2025}",
    )

    # 4. Smoke legacy targets
    smoke = json.loads((P17 / "smoke_results.json").read_text(encoding="utf-8"))
    k1_sm = float(smoke["legacy_results"]["k1_c3_house_static_2x"]["net_pnl_usdt"])
    v2_sm = float(smoke["legacy_results"]["k1v2_adaptive_carry_2x"]["net_pnl_usdt"])
    add(
        "legacy_smoke_targets",
        abs(k1_sm - 6967.85) <= 0.01 and abs(v2_sm - 6379.60) <= 0.01,
        f"K1={k1_sm:.4f}, v2={v2_sm:.4f}",
    )

    # 5. Recompute 2024 exam metrics from raw hourly_net_r_1x / 2x
    ex = json.loads((P17 / "exam_2024_results.json").read_text(encoding="utf-8"))
    ex_k1_r1 = np.asarray(ex["exam_2024_k1_2x"]["hourly_net_r_1x"], dtype=np.float64)
    ex_v2_r1 = np.asarray(ex["exam_2024_v2_2x"]["hourly_net_r_1x"], dtype=np.float64)
    ex_k1_sr = _sr_from_hourly(ex_k1_r1)
    ex_v2_sr = _sr_from_hourly(ex_v2_r1)
    ex_k1_ret = _ret_pct(ex_k1_r1)
    ex_v2_ret = _ret_pct(ex_v2_r1)
    add(
        "exam_2024_recomputed_from_hourly",
        abs(ex_k1_sr - float(ex["exam_2024_k1_2x"]["metrics_1x"]["net_sharpe"])) < 1e-4
        and abs(ex_v2_sr - float(ex["exam_2024_v2_2x"]["metrics_1x"]["net_sharpe"])) < 1e-4
        and abs(ex_k1_ret - float(ex["exam_2024_k1_2x"]["metrics_1x"]["net_return_pct"])) < 1e-3
        and abs(ex_v2_ret - float(ex["exam_2024_v2_2x"]["metrics_1x"]["net_return_pct"])) < 1e-3,
        f"K1 1x: Ret={ex_k1_ret:+.2f}% SR={ex_k1_sr:.3f} | v2 1x: Ret={ex_v2_ret:+.2f}% SR={ex_v2_sr:.3f}",
    )

    # 6. Recompute stitched 2022-2024 walk-forward Sharpes & verify KILL verdict
    wf_raw = json.loads((P17 / "walkforward_raw_results.json").read_text(encoding="utf-8"))
    by_wa = {(j["window_id"], j["arm"]): j for j in wf_raw["jobs"]}
    wf_sum = json.loads((P17 / "walkforward_summary.json").read_text(encoding="utf-8"))
    picks = wf_sum["picks_by_year"]

    v3_st = np.concatenate([np.asarray(by_wa[(f"test_{yr}", picks[yr]["arm"])]["hourly_net_r_1x"], dtype=np.float64) for yr in ("2022", "2023", "2024")])
    k1_st = np.concatenate([np.asarray(by_wa[(f"test_{yr}", "F_E1_off")]["hourly_net_r_1x"], dtype=np.float64) for yr in ("2022", "2023", "2024")])
    v2_st = np.concatenate([np.asarray(by_wa[(f"test_{yr}", "V2_E2_off")]["hourly_net_r_1x"], dtype=np.float64) for yr in ("2022", "2023", "2024")])
    sr_v3, sr_k1, sr_v2 = _sr_from_hourly(v3_st), _sr_from_hourly(k1_st), _sr_from_hourly(v2_st)
    gate1_pass = (sr_v3 > sr_k1) and (sr_v3 > sr_v2)
    ex_bc = json.loads((P17 / "ex_best_coin_results.json").read_text(encoding="utf-8"))
    add(
        "walkforward_recomputed_and_kill_verified",
        len(wf_raw["jobs"]) == 84
        and (not gate1_pass)
        and abs(sr_v3 - float(wf_sum["stitched_v3"]["1x"]["net_sharpe"])) < 1e-4
        and float(ex_bc["stitched_net_pnl_usdt"]) > 0.0,
        f"84 jobs; v3 SR={sr_v3:.4f}, K1 SR={sr_k1:.4f}, v2 SR={sr_v2:.4f} -> gate1_pass={gate1_pass} (KILL); ex-{ex_bc['excluded_symbol']}=${ex_bc['stitched_net_pnl_usdt']:+.2f}",
    )

    # 7. NautilusTrader 1.231.0 verification on K1 2x candidate
    nt = json.loads((P17 / "nautilus_candidate_results.json").read_text(encoding="utf-8"))
    rep = nt["replay"]
    rel = abs(float(rep["nautilus_reconciled_net_pnl_usdt"]) - float(rep["custom_net_pnl_usdt"])) / abs(float(rep["custom_net_pnl_usdt"])) * 100.0
    add(
        "nautilus_candidate_verified",
        nt.get("nautilus_version") == "1.231.0" and nt.get("pytest_passed_no_skips") is True and rel <= 0.1 and abs(float(rep["fee_diff_usdt"])) < 1e-6,
        f"ver={nt.get('nautilus_version')}, diff={rel:.4f}%, fee_diff={rep['fee_diff_usdt']}",
    )

    # 8. Paper launchd swap verified (old archived, ONLY com.trade.phase16.paper installed)
    old_plist = Path.home() / "Library" / "LaunchAgents" / "com.trade.paperdaily.plist"
    new_plist = Path.home() / "Library" / "LaunchAgents" / "com.trade.phase16.paper.plist"
    arch_plist = REPO_ROOT / "data" / "paper" / "archive_launchd" / "com.trade.paperdaily.plist"
    lctl = subprocess.run(["launchctl", "list"], capture_output=True, text=True).stdout
    add(
        "paper_launchd_swapped_cleanly",
        (not old_plist.exists()) and new_plist.exists() and arch_plist.exists() and ("com.trade.phase16.paper" in lctl) and ("com.trade.paperdaily" not in lctl),
        f"old_archived={arch_plist.exists()}, new_installed={new_plist.exists()}, in_launchctl={'com.trade.phase16.paper' in lctl}",
    )

    # 9. Deliverables present
    req = [
        "phase17_preregistration.md", "phase17_preregistration.sha256",
        "DATA_VERSION_V3.md", "exam_2024_report.md", "walkforward_report.md",
        "trial_ledger.md", "modal_cost_log.md", "FINAL_TEST_PACKAGE.md",
        "DECISION.md", "phase17_manifest.sha256",
    ]
    missing = [f for f in req if not (P17 / f).exists()]
    add("deliverables_present", len(missing) == 0, "all present" if not missing else f"missing={missing}")

    n_pass = sum(1 for _, ok, _ in checks if ok)
    lines = [
        "# Phase 17 Verification Report",
        "",
        f"**Tarih (UTC):** {datetime.now(timezone.utc).isoformat()} · **Sonuç:** **{n_pass}/{len(checks)} PASS**",
        "",
        "Tüm temel sayılar ham saatlik getirilerden yeniden hesaplanmıştır.",
        "",
        "| # | Kontrol | Durum | Detay |",
        "|---:|---|---|---|",
    ]
    for i, (name, ok, detail) in enumerate(checks, 1):
        lines.append(f"| {i} | `{name}` | **{'PASS' if ok else 'FAIL'}** | {detail} |")
    (P17 / "verification_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0 if n_pass == len(checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
