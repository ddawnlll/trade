"""Independent verification for Phase 14 Looped-10M (gates, npz, backtest, seal, param counts)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SEALED_CUTOFF_MS = 1702857600000
checks: list[tuple[str, bool, str]] = []


def chk(name: str, ok: bool, detail: str = "") -> None:
    checks.append((name, bool(ok), detail))


def main() -> int:
    pdir = ROOT / "research/phase14"
    locked = (pdir / "phase14_preregistration.sha256").read_text().split()[0]
    actual = hashlib.sha256((pdir / "phase14_preregistration.md").read_bytes()).hexdigest().upper()
    chk("prereg_sha256_match", actual == locked, actual[:16])
    chk("amendment1_exists", (pdir / "phase14_amendment_1.md").exists())

    train = json.loads((pdir / "looped_training_results.json").read_text())
    chk("pretrain_gate_all_seeds", all(v["best_val_huber"] < 0.362 for v in train["pretrain"]["seeds"].values()),
        str({k: round(v["best_val_huber"], 4) for k, v in train["pretrain"]["seeds"].items()}))
    chk("sft_gate_all_seeds", all(v["best_val_llog"] <= -0.0008 and v["step0_err"] == 0.0 for v in train["sft"]["seeds"].values()),
        str({k: round(v["best_val_llog"], 6) for k, v in train["sft"]["seeds"].items()}))
    chk("param_counts_locked", train["assemble"]["n_params_mh"] == 9376390 and train["assemble"]["n_params_rl"] == 9425796)

    z = np.load(pdir / "checkpoints/signals_phase14.npz")
    chk("npz_keys", {"sig_L10a_sft", "sig_L10b_rl", "rm_L10b_rl", "day_ts_ms", "symbols"} <= set(z.files), str(z.files))
    chk("npz_shapes", z["sig_L10a_sft"].shape == (1112, 133) and z["rm_L10b_rl"].shape == (1112,))
    chk("npz_day_ts_monotonic_sealed", bool(np.all(np.diff(z["day_ts_ms"]) > 0)) and int(z["day_ts_ms"].max()) < SEALED_CUTOFF_MS,
        f"max_day_ts={int(z['day_ts_ms'].max())}")
    chk("npz_signal_range", float(np.nanmin(z["sig_L10a_sft"])) >= -1.0 and float(np.nanmax(z["sig_L10a_sft"])) <= 1.0)

    bt = json.loads((pdir / "looped_backtest_results.json").read_text())
    chk("backtest_variants_present", {"looped10m_sft", "looped10m_sft_2x", "looped10m_rl", "looped10m_rl_2x",
                                       "k1_c3_house_static", "k1_c3_house_static_2x"} <= set(bt["variants"]))
    chk("anchors_match_phase13", abs(bt["variants"]["k1_c3_house_static"]["net_pnl_usdt"] - 3214.54) < 1.0)
    gate_all_false = all(not v["gate_10pct_safe"] for v in bt["variants"].values())
    chk("gate_10pct_consistent", gate_all_false and not bt["any_gate_pass"],
        str({k: round(v["monthly_comp_return_pct"], 2) for k, v in bt["variants"].items()}))
    mx = int(pd.read_parquet(ROOT / "data/unsealed_panel/hourly_panel.parquet", columns=["open_time_ms"])["open_time_ms"].max())
    chk("panel_sealed", mx < SEALED_CUTOFF_MS, f"max={mx}")
    # Causality perturbation: changing FUTURE npz rows must not change past signals (delta=0)
    try:
        import tempfile
        from types import SimpleNamespace

        from trade.signals.daily_mtf import DailyMTFSignal

        T, N = 10, 3
        ts = (1_700_000_000_000 + np.arange(T) * 3_600_000).astype(np.int64)
        panel_fake = SimpleNamespace(
            ts_ms=ts, symbols=["AAAUSDT", "BBBUSDT", "CCCUSDT"],
            tradable=np.ones((T, N), dtype=bool), is_frozen=np.zeros((T, N), dtype=bool),
            sigma_ann=np.full((T, N), 0.5),
        )
        can = np.ones((T, N), dtype=bool)
        u = np.array([0, 1, 2])
        sig0 = (np.arange(T * N, dtype=np.float64).reshape(T, N) % 7 - 3) / 3.0
        with tempfile.TemporaryDirectory() as td:
            p1 = Path(td) / "sig.npz"
            np.savez(p1, sig=sig0, day_ts_ms=ts)
            m1 = DailyMTFSignal(name="pert", npz_path=str(p1), npz_key="sig")
            out_before = m1.signal_at(panel_fake, 3, u, can).signals.copy()
            sig_mod = sig0.copy(); sig_mod[4:] = -sig_mod[4:] * 3.0  # perturb ONLY future rows
            np.savez(p1, sig=sig_mod, day_ts_ms=ts)
            m2 = DailyMTFSignal(name="pert", npz_path=str(p1), npz_key="sig")
            out_after = m2.signal_at(panel_fake, 3, u, can).signals.copy()
            delta = float(np.max(np.abs(out_before - out_after)))
            # also: signal at t=3 uses row 3 exactly
            row_ok = bool(np.allclose(out_before, np.clip(sig0[3], -1, 1)))
        chk("causality_perturbation_delta0", delta == 0.0 and row_ok, f"delta={delta}")
    except Exception as e:  # noqa: BLE001
        chk("causality_perturbation_delta0", False, f"{type(e).__name__}: {e}")
    # Independent recomputation: rerun looped10m_sft selection (skip_mc=True deterministic PnL)
    try:
        import sys

        sys.path.insert(0, str(ROOT / "src"))
        from trade.config import AccountConfig, BacktestConfig, get_strategy_preset
        from trade.data.panel import load_unsealed_panel
        from trade.engine.backtest import BacktestEngine

        panel2 = load_unsealed_panel()
        cfg = BacktestConfig(strategy=get_strategy_preset("looped10m_sft"),
                             account=AccountConfig(10_000.0, "top30_pit"), slice_name="selection", skip_mc=True)
        res = BacktestEngine(panel=panel2).run(cfg)
        stored = float(bt["variants"]["looped10m_sft"]["net_pnl_usdt"])
        rerun = float(res.metrics["net_pnl_usdt"])
        chk("independent_rerun_looped_sft_pnl", abs(rerun - stored) <= max(1e-6 * abs(stored), 1e-6),
            f"rerun={rerun:.4f} stored={stored:.4f}")
    except Exception as e:  # noqa: BLE001
        chk("independent_rerun_looped_sft_pnl", False, f"{type(e).__name__}: {e}")

    n_pass = sum(1 for _, ok, _ in checks if ok)
    lines = ["# Phase 14 Looped-10M Verification Report", ""]
    for name, ok, detail in checks:
        lines.append(f"- {'PASS' if ok else 'FAIL'}  `{name}`  {detail}")
    lines += ["", f"**{n_pass}/{len(checks)} PASS**"]
    (pdir / "verification_report_looped.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0 if n_pass == len(checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
