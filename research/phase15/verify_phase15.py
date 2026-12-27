"""Phase 15 (K1 v2) independent verification: prereg/data hashes, seal, final preset rerun, gates."""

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
checks: list[tuple[str, bool, str]] = []


def chk(name: str, ok: bool, detail: str = "") -> None:
    checks.append((name, bool(ok), detail))


def _sha_ok(rel: str, sha_file: Path) -> bool:
    locked = sha_file.read_text().split()[0].upper()
    return hashlib.sha256((ROOT / rel).read_bytes()).hexdigest().upper() == locked


def main() -> int:
    p15 = ROOT / "research/phase15"
    chk("step2_prereg_sha", _sha_ok("research/phase15/phase15_preregistration.md", p15 / "phase15_preregistration.sha256"))
    chk("step3_prereg_sha", _sha_ok("research/phase15/phase15_step3_preregistration.md", p15 / "phase15_step3_preregistration.sha256"))
    chk("step4_prereg_sha", _sha_ok("research/phase15/phase15_step4_preregistration.md", p15 / "phase15_step4_preregistration.sha256"))
    chk("step6_prereg_sha", _sha_ok("research/phase15/phase15_step6_preregistration.md", p15 / "phase15_step6_preregistration.sha256"))
    # data version manifest integrity
    n_ok = n_tot = 0
    for line in (p15 / "data_version_manifest.sha256").read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        expect, rel = line.split(None, 1)[0].upper(), line.split(None, 1)[1].strip()
        n_tot += 1
        fp = ROOT / rel
        if fp.exists() and hashlib.sha256(fp.read_bytes()).hexdigest().upper() == expect:
            n_ok += 1
    chk("data_version_manifest", n_ok == n_tot == 5, f"{n_ok}/{n_tot}")
    mx = int(pd.read_parquet(ROOT / "data/unsealed_panel/hourly_panel.parquet", columns=["open_time_ms"])["open_time_ms"].max())
    chk("panel_sealed", mx < SEALED_CUTOFF_MS, f"max={mx}")
    # step outcomes from result JSONs
    s2 = json.loads((p15 / "phase15_step2_results.json").read_text())
    chk("step2_chosen_2x_both_periods_p30",
        (s2["pretrain_screen"]["C_off_2.0x"]["p_dd30_12m"] or 1) < 0.05
        and (s2["selection_chosen"]["C_off_2.0x"]["p_dd30_12m"] or 1) < 0.05,
        f"pre={s2['pretrain_screen']['C_off_2.0x']['p_dd30_12m']} sel={s2['selection_chosen']['C_off_2.0x']['p_dd30_12m']}")
    s3 = json.loads((p15 / "phase15_step3_results.json").read_text())
    chk("step3_done_criteria", bool(s3.get("step3_done_criteria")), f"chosen={s3['chosen']}")
    s4 = json.loads((p15 / "phase15_step4_results.json").read_text())
    chk("step4_done_criteria", bool(s4.get("step4_done_criteria")), f"chosen={s4['chosen']}")
    s6 = json.loads((p15 / "phase15_step6_results.json").read_text())
    chk("step6_kill_documented", s6.get("advance") is False and s6["selection"]["sharpe_ann"] < 1.0,
        f"sel_sharpe={s6['selection']['sharpe_ann']:.2f} corr={s6['selection']['corr_with_k1v2_daily']:.3f}")
    # paper allowlist (src truth)
    from trade.engine.paper import PAPER_SUPPORTED_FAMILIES

    chk("paper_allowlist", PAPER_SUPPORTED_FAMILIES == frozenset({"e6", "n4_btcspill", "s1_e6_btc", "k1v2_adaptive_carry"}),
        str(sorted(PAPER_SUPPORTED_FAMILIES)))
    # final preset deterministic rerun vs Step 4 selection PnL
    from trade.config import AccountConfig, BacktestConfig, get_strategy_preset
    from trade.data.panel import load_unsealed_panel
    from trade.engine.backtest import BacktestEngine

    panel = load_unsealed_panel()
    cfg = BacktestConfig(strategy=get_strategy_preset("k1v2_adaptive_carry_2x"),
                         account=AccountConfig(10_000.0, "top30_pit"), slice_name="selection", skip_mc=True)
    res = BacktestEngine(panel=panel).run(cfg)
    rerun = float(res.metrics["net_pnl_usdt"])
    stored = float(s4["selection"][s4["chosen"]]["net_pnl_usdt"])
    rel = abs(rerun - stored) / max(abs(stored), 1e-9)
    chk("final_preset_rerun_pnl_match", rel <= 0.001, f"rerun={rerun:.2f} stored={stored:.2f} rel={rel:.2e}")
    chk("final_preset_monthly", abs(float(res.metrics["monthly_comp_return_pct"]) - 3.54) < 0.05,
        f"monthly={float(res.metrics['monthly_comp_return_pct']):.2f}%")

    n_pass = sum(1 for _, ok, _ in checks if ok)
    lines = ["# Phase 15 Verification Report (K1 v2)", ""]
    for name, ok, detail in checks:
        lines.append(f"- {'PASS' if ok else 'FAIL'}  `{name}`  {detail}")
    lines += ["", f"**{n_pass}/{len(checks)} PASS**"]
    (p15 / "verification_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0 if n_pass == len(checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
