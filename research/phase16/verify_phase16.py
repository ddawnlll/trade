"""Phase 16 independent verifier: recomputes all gates from raw outputs (never trusts prose)."""

from __future__ import annotations

import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from trade.config import AccountConfig, LIVE_ORDERS_DISABLED, get_strategy_preset
from trade.data.splits import SEALED_CUTOFF_MS, assert_unsealed
from trade.engine.paper import FIRST_LIVE_STEP_MS, LIVE_MIN_START_MS, PAPER_SUPPORTED_FAMILIES, PaperTradingEngine

P16 = REPO_ROOT / "research" / "phase16"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _recompute_sharpe_from_daily(daily_rets: list[float]) -> float:
    r = np.asarray(daily_rets, dtype=np.float64)
    if len(r) < 2:
        return 0.0
    s = float(np.std(r, ddof=1))
    return float(np.mean(r) / s * math.sqrt(365.0)) if s > 1e-12 else 0.0


def main() -> int:
    checks: list[tuple[str, bool, str]] = []

    def add(name: str, ok: bool, detail: str) -> None:
        checks.append((name, bool(ok), detail))

    # 1. Safety constant & allowlist
    add(
        "live_orders_disabled_and_allowlist",
        LIVE_ORDERS_DISABLED is True
        and "k1_c3_house_static" in PAPER_SUPPORTED_FAMILIES
        and "k1v2_adaptive_carry" in PAPER_SUPPORTED_FAMILIES,
        f"LIVE_ORDERS_DISABLED={LIVE_ORDERS_DISABLED}, families={sorted(PAPER_SUPPORTED_FAMILIES)}",
    )

    # 2. Preregistration SHA-256 lock
    prereg_sha_line = (P16 / "cash_carry_preregistration.sha256").read_text(encoding="utf-8").strip().split()[0]
    prereg_actual = _sha256(P16 / "cash_carry_preregistration.md")
    add("cash_carry_prereg_sha256", prereg_sha_line == prereg_actual, f"sha256={prereg_actual[:16]}...")

    # 3. Unsealed spot parquet & manifest verification
    spot_df = pd.read_parquet(P16 / "spot_panel_unsealed.parquet")
    assert_unsealed(spot_df["open_time_ms"], "verify_phase16.spot_parquet")
    max_spot_ts = int(spot_df["open_time_ms"].max())
    manifest_lines = [ln.strip() for ln in (P16 / "spot_cache_manifest.sha256").read_text(encoding="utf-8").splitlines() if ln.strip()]
    add(
        "spot_unsealed_and_manifest",
        max_spot_ts < SEALED_CUTOFF_MS and len(manifest_lines) == 1050,
        f"rows={len(spot_df)}, max_ts={max_spot_ts} < {SEALED_CUTOFF_MS}, manifest_files={len(manifest_lines)}",
    )

    # 4. Smoke verification from raw smoke_results.json
    smoke = json.loads((P16 / "smoke_results.json").read_text(encoding="utf-8"))
    k1_pnl = float(smoke["results"]["k1_c3_house_static_2x"]["net_pnl_usdt"])
    v2_pnl = float(smoke["results"]["k1v2_adaptive_carry_2x"]["net_pnl_usdt"])
    add(
        "modal_smoke_pnl_reproduction",
        abs(k1_pnl - 6967.85) <= 0.01 and abs(v2_pnl - 6379.60) <= 0.01,
        f"K1={k1_pnl:.4f} (Δ={abs(k1_pnl-6967.85):.4f}), v2={v2_pnl:.4f} (Δ={abs(v2_pnl-6379.60):.4f})",
    )

    # 5. Full-period paper parity recomputed from chunk-level raw outputs
    parity = json.loads((P16 / "paper_parity_results.json").read_text(encoding="utf-8"))
    par_ok = True
    par_details = []
    for pname in ("k1_c3_house_static_2x", "k1v2_adaptive_carry_2x"):
        chunks = parity["by_preset"][pname]["chunks"]
        n_days = sum(int(c["n_days"]) for c in chunks)
        n_pairs = sum(int(c["n_pairs_checked"]) for c in chunks)
        max_w = max(float(c["max_w_diff"]) for c in chunks)
        max_q = max(float(c["max_q_steps_diff"]) for c in chunks)
        flips = sum(int(c["n_sign_flips"]) for c in chunks)
        single = sum(int(c["n_single_sided"]) for c in chunks)
        ok_p = n_days == 1078 and max_w <= 1e-6 and max_q <= 1.0 + 1e-9 and flips == 0 and single == 0
        if not ok_p:
            par_ok = False
        par_details.append(f"{pname}: days={n_days} pairs={n_pairs} max_w={max_w:.2e} max_q={max_q:.1f} flips={flips} single={single}")
    add("paper_parity_all_1078_days", par_ok, "; ".join(par_details))

    # 6. Paper seal gate rejects pre-2027-01-04 01:05 UTC & archive exists
    early_rejected = False
    try:
        eng = PaperTradingEngine(
            strategy=get_strategy_preset("k1_c3_house_static_2x"),
            account=AccountConfig(10_000.0, "top30_pit"),
            client=object(),  # type: ignore[arg-type]
        )
        eng.step(dry_run=True, now_ms=FIRST_LIVE_STEP_MS - 1_000)
    except ValueError:
        early_rejected = True
    arch_dir = REPO_ROOT / "data" / "paper" / "archive_2026-12-27"
    arch_ok = (
        (arch_dir / "k1v2_adaptive_carry_2x_top30_pit_10000_ledger.jsonl").exists()
        and (arch_dir / "k1v2_adaptive_carry_2x_top30_pit_10000_state.json").exists()
    )
    add(
        "paper_seal_gate_and_archive",
        early_rejected and arch_ok and LIVE_MIN_START_MS > SEALED_CUTOFF_MS,
        f"early_rejected={early_rejected}, archive_ok={arch_ok}, FIRST_LIVE_STEP_MS={FIRST_LIVE_STEP_MS}",
    )

    # 7. Binance geo-block evidence & local launchd plist prepared (not installed)
    bcheck = json.loads((P16 / "binance_access_check.json").read_text(encoding="utf-8"))
    plist_ok = (P16 / "com.trade.phase16.paper.plist").exists() and (P16 / "run_paper_daily.py").exists()
    launchd_not_installed = not (Path.home() / "Library" / "LaunchAgents" / "com.trade.phase16.paper.plist").exists()
    add(
        "scheduler_geoblock_evidence_and_launchd_staged",
        bcheck.get("http_status") == 451 and bcheck.get("geo_blocked") is True and plist_ok and launchd_not_installed,
        f"modal_http={bcheck.get('http_status')}, plist_staged={plist_ok}, installed={not launchd_not_installed}",
    )

    # 8. Cash-and-carry Pretrain & Selection recomputed from raw daily_returns
    cc_pre = json.loads((P16 / "cash_carry_pretrain_results.json").read_text(encoding="utf-8"))
    cc_sel = json.loads((P16 / "cash_carry_selection_results.json").read_text(encoding="utf-8"))
    h14_pre_1x = [r for r in cc_pre if r["arm_id"] == "H14_M10" and abs(r["cost_mult"] - 1.0) < 1e-9][0]
    h14_sel_1x = [r for r in cc_sel if abs(r["cost_mult"] - 1.0) < 1e-9][0]
    h14_sel_2x = [r for r in cc_sel if abs(r["cost_mult"] - 2.0) < 1e-9][0]

    sr_pre_re = _recompute_sharpe_from_daily(h14_pre_1x["daily_returns"])
    sr_sel_1x_re = _recompute_sharpe_from_daily(h14_sel_1x["daily_returns"])
    ret_sel_2x_re = (float(np.prod(1.0 + np.asarray(h14_sel_2x["daily_returns"], dtype=np.float64))) - 1.0) * 100.0
    max_cons_err = max(float(r["metrics"]["conservation_err_usdt"]) for r in cc_pre + cc_sel)
    kill_confirmed = (sr_sel_1x_re < 1.0) and (ret_sel_2x_re <= 0.0) and (max_cons_err < 1e-6)
    add(
        "cash_carry_recomputed_kill_and_conservation",
        kill_confirmed and abs(sr_pre_re - float(h14_pre_1x["metrics"]["net_sharpe"])) < 1e-4,
        f"Pretrain H14_M10 SR={sr_pre_re:.3f}; Selection 1x SR={sr_sel_1x_re:.3f} (<1.0), 2x Ret={ret_sel_2x_re:.2f}% (<=0); max_cons_err={max_cons_err:.2e}",
    )

    # 9. NautilusTrader 1.231.0 verification from raw nautilus_results.json
    nt = json.loads((P16 / "nautilus_results.json").read_text(encoding="utf-8"))
    nt_k1 = nt["replays"]["k1_c3_house_static_2x"]
    nt_v2 = nt["replays"]["k1v2_adaptive_carry_2x"]
    k1_rel = abs(float(nt_k1["nautilus_reconciled_net_pnl_usdt"]) - float(nt_k1["custom_net_pnl_usdt"])) / abs(float(nt_k1["custom_net_pnl_usdt"])) * 100.0
    v2_rel = abs(float(nt_v2["nautilus_reconciled_net_pnl_usdt"]) - float(nt_v2["custom_net_pnl_usdt"])) / abs(float(nt_v2["custom_net_pnl_usdt"])) * 100.0
    nt_ok = (
        nt.get("nautilus_version") == "1.231.0"
        and nt.get("pytest_passed_no_skips") is True
        and k1_rel <= 0.1
        and v2_rel <= 0.1
        and abs(float(nt_k1["fee_diff_usdt"])) < 1e-6
        and abs(float(nt_v2["fee_diff_usdt"])) < 1e-6
    )
    add(
        "nautilus_1_231_0_independent_engine",
        nt_ok,
        f"ver={nt.get('nautilus_version')}, pytest_no_skips={nt.get('pytest_passed_no_skips')}, K1_diff={k1_rel:.4f}%, v2_diff={v2_rel:.4f}%",
    )

    # 10. Required deliverables present
    req_files = [
        P16 / "cash_carry_preregistration.md",
        P16 / "cash_carry_preregistration.sha256",
        P16 / "modal_app.py",
        P16 / "modal_cost_log.md",
        P16 / "paper_parity_report.md",
        P16 / "cash_carry_report.md",
        P16 / "selection_ledger.md",
        P16 / "spot_cache_manifest.sha256",
        P16 / "DECISION.md",
    ]
    missing = [str(p.relative_to(REPO_ROOT)) for p in req_files if not p.exists()]
    add("deliverables_present", len(missing) == 0, "all present" if not missing else f"missing={missing}")

    n_pass = sum(1 for _, ok, _ in checks if ok)
    all_pass = n_pass == len(checks)
    lines = [
        "# Phase 16 Verification Report",
        "",
        f"**Tarih (UTC):** {datetime.now(timezone.utc).isoformat()} · **Sonuç:** **{n_pass}/{len(checks)} PASS**",
        "",
        "Tüm sayılar rapor metinlerinden değil, ham JSON/parquet çıktılarından yeniden hesaplanmıştır.",
        "",
        "| # | Kontrol | Durum | Detay |",
        "|---:|---|---|---|",
    ]
    for i, (name, ok, detail) in enumerate(checks, 1):
        lines.append(f"| {i} | `{name}` | **{'PASS' if ok else 'FAIL'}** | {detail} |")
    (P16 / "verification_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
