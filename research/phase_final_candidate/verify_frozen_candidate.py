"""Independent verification of the frozen C3/K1 candidate package.

Checks: freeze SHA-256 manifest integrity, sealed panel (< 2023-12-18), preset
construction, and deterministic Selection rerun PnL match (rel tol 0.1%) for all
4 frozen candidates vs frozen_candidate_results.json. Writes verification_report.md.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

SEALED_CUTOFF_MS = 1702857600000
CANDIDATES = ["c3_ortho_n4_carry", "c3_ortho_n4_carry_2x", "k1_c3_house_static", "k1_c3_house_static_2x"]
checks: list[tuple[str, bool, str]] = []


def chk(name: str, ok: bool, detail: str = "") -> None:
    checks.append((name, bool(ok), detail))


def main() -> int:
    pdir = ROOT / "research/phase_final_candidate"
    # 1. freeze manifest integrity
    manifest = pdir / "freeze_manifest.sha256"
    n_ok = n_tot = 0
    for line in manifest.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        expect, rel = line.split(None, 1)[0].upper(), line.split(None, 1)[1].strip()
        fpath = ROOT / rel
        n_tot += 1
        if fpath.exists() and hashlib.sha256(fpath.read_bytes()).hexdigest().upper() == expect:
            n_ok += 1
    chk("freeze_manifest_sha256", n_ok == n_tot and n_tot >= 10, f"{n_ok}/{n_tot} files match")
    # 2. seal
    mx = int(pd.read_parquet(ROOT / "data/unsealed_panel/hourly_panel.parquet", columns=["open_time_ms"])["open_time_ms"].max())
    chk("panel_sealed", mx < SEALED_CUTOFF_MS, f"max_open_time_ms={mx}")
    # 3. presets constructible
    from trade.config import AccountConfig, BacktestConfig, get_strategy_preset
    from trade.data.panel import load_unsealed_panel
    from trade.data.splits import assert_unsealed
    from trade.engine.backtest import BacktestEngine, build_signal_model

    panel = load_unsealed_panel()
    assert_unsealed(panel.ts_ms, "verify_frozen_candidate")
    acct = AccountConfig(10_000.0, "top30_pit")
    frozen = json.loads((pdir / "frozen_candidate_results.json").read_text())
    all_construct = True
    for name in CANDIDATES:
        try:
            build_signal_model(get_strategy_preset(name))
        except Exception:
            all_construct = False
    chk("presets_constructible", all_construct, ", ".join(CANDIDATES))
    # 4. deterministic rerun PnL match (rel tol 0.1%)
    eng = BacktestEngine(panel=panel)
    for name in CANDIDATES:
        cfg = BacktestConfig(strategy=get_strategy_preset(name), account=acct, slice_name="selection", skip_mc=True)
        res = eng.run(cfg)
        rerun = float(res.metrics["net_pnl_usdt"])
        stored = float(frozen["variants"][name]["net_pnl_usdt"])
        rel = abs(rerun - stored) / max(abs(stored), 1e-9)
        chk(f"rerun_pnl_{name}", rel <= 0.001, f"rerun={rerun:.2f} stored={stored:.2f} rel_diff={rel:.2e}")
    # 5. ledger appendix
    app_path = ROOT / "research/phase14/trials_phase13_14_appendix.parquet"
    try:
        app_df = pd.read_parquet(app_path)
        traded = int((app_df["status"] == "evaluated_gate_fail").sum())
        chk("ledger_appendix", len(app_df) == 6 and traded == 4, f"rows={len(app_df)} traded={traded} K=862")
    except Exception as e:  # noqa: BLE001
        chk("ledger_appendix", False, f"{type(e).__name__}: {e}")
    # 6. card integrity markers
    card = (pdir / "CANDIDATE_CARD.md").read_text(encoding="utf-8")
    chk("card_seal_statement", "Final AÇILMADI" in card and "c3_ortho_n4_carry" in card and "k1_c3_house_static" in card)

    n_pass = sum(1 for _, ok, _ in checks if ok)
    lines = ["# Frozen Candidate Verification Report", ""]
    for name, ok, detail in checks:
        lines.append(f"- {'PASS' if ok else 'FAIL'}  `{name}`  {detail}")
    lines += ["", f"**{n_pass}/{len(checks)} PASS**"]
    (pdir / "verification_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0 if n_pass == len(checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
