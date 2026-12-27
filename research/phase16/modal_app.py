"""Phase 16 Modal CPU compute app: smoke, full-period paper parity, cash-and-carry, NautilusTrader, Binance access check.

App name: trade-phase16
Volume:   trade-phase16
CPU-only (NO GPU). Budget cap: 10 USD total.

Usage:
  modal run research/phase16/modal_app.py --stage smoke
  modal run research/phase16/modal_app.py --stage parity
  modal run research/phase16/modal_app.py --stage check_binance_access
  modal run research/phase16/modal_app.py --stage nautilus
  modal run research/phase16/modal_app.py --stage cash_carry_pretrain
  modal run research/phase16/modal_app.py --stage cash_carry_selection --arm <arm_id> --mix <ratio>
"""

from __future__ import annotations

import json
import resource
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import modal

app = modal.App("trade-phase16")
vol = modal.Volume.from_name("trade-phase16", create_if_missing=True)

try:
    _REPO_ROOT = Path(__file__).resolve().parents[2]
except IndexError:
    _REPO_ROOT = Path("/root/repo")

CPU_IMAGE = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.5.1",
        index_url="https://download.pytorch.org/whl/cpu",
    )
    .pip_install(
        "numpy==2.1.3",
        "pandas==2.2.3",
        "pyarrow==18.1.0",
        "requests==2.32.3",
        "scipy==1.14.1",
        "pytest==8.3.4",
    )
    .add_local_dir(str(_REPO_ROOT / "src"), remote_path="/root/repo/src")
    .add_local_dir(
        str(_REPO_ROOT / "research" / "phase16"),
        remote_path="/root/repo/research/phase16",
        ignore=["*.parquet", "*.json", "*.md", "*.sha256"],
    )
    .add_local_dir(str(_REPO_ROOT / "data" / "unsealed_panel"), remote_path="/root/repo/data/unsealed_panel")
)

NAUTILUS_IMAGE = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.5.1",
        index_url="https://download.pytorch.org/whl/cpu",
    )
    .pip_install(
        "nautilus_trader==1.231.0",
        "requests==2.32.3",
        "pytest==8.3.4",
    )
    .add_local_dir(str(_REPO_ROOT / "src"), remote_path="/root/repo/src")
    .add_local_file(str(_REPO_ROOT / "tests" / "test_nautilus_bridge.py"), remote_path="/root/repo/tests/test_nautilus_bridge.py")
    .add_local_dir(
        str(_REPO_ROOT / "research" / "phase16"),
        remote_path="/root/repo/research/phase16",
        ignore=["*.parquet", "*.json", "*.md", "*.sha256"],
    )
    .add_local_dir(str(_REPO_ROOT / "data" / "unsealed_panel"), remote_path="/root/repo/data/unsealed_panel")
)


def _peak_rss_mb() -> float:
    # On Linux, ru_maxrss is in KiB
    return round(float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0, 2)


@app.function(
    image=CPU_IMAGE,
    cpu=2,
    memory=8192,
    timeout=900,
    max_containers=20,
    retries=1,
    volumes={"/root/vol": vol},
)
def run_smoke_check() -> dict[str, Any]:
    """Reproduce frozen K1 2x (6967.85) and K1 v2 2x (6379.60) Selection PnLs within 0.01 USDT."""
    import sys

    sys.path.insert(0, "/root/repo/src")
    from trade.config import AccountConfig, BacktestConfig, CostConfig, get_strategy_preset
    from trade.data.panel import load_unsealed_panel
    from trade.engine.backtest import BacktestEngine

    t0 = time.time()
    panel = load_unsealed_panel(Path("/root/repo/data/unsealed_panel"))
    eng = BacktestEngine(panel=panel)
    targets = {
        "k1_c3_house_static_2x": 6967.85,
        "k1v2_adaptive_carry_2x": 6379.60,
    }
    results: dict[str, Any] = {}
    all_ok = True
    for pname, expected_pnl in targets.items():
        cfg = BacktestConfig(
            strategy=get_strategy_preset(pname),
            account=AccountConfig(10_000.0, "top30_pit"),
            slice_name="selection",
            cost=CostConfig(cost_mult=1.0),
            skip_mc=True,
        )
        res = eng.run(cfg)
        pnl = float(res.metrics["net_pnl_usdt"])
        diff = abs(pnl - expected_pnl)
        ok = diff <= 0.01 and abs(float(res.metrics["conservation_err_usdt"])) < 1e-6
        if not ok:
            all_ok = False
        results[pname] = {
            "net_pnl_usdt": round(pnl, 4),
            "expected_pnl_usdt": expected_pnl,
            "abs_diff_usdt": round(diff, 6),
            "conservation_err_usdt": float(res.metrics["conservation_err_usdt"]),
            "monthly_comp_return_pct": round(float(res.metrics["monthly_comp_return_pct"]), 4),
            "net_sharpe": round(float(res.metrics["net_sharpe"]), 4),
            "max_drawdown_pct": round(float(res.metrics["max_drawdown_pct"]), 4),
            "passed": ok,
        }

    out = {
        "ts_utc": datetime.now(timezone.utc).isoformat(),
        "stage": "smoke",
        "all_passed": all_ok,
        "elapsed_s": round(time.time() - t0, 2),
        "peak_rss_mb": _peak_rss_mb(),
        "results": results,
    }
    out_path = Path("/root/vol/smoke_results.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    vol.commit()
    return out


@app.function(
    image=CPU_IMAGE,
    cpu=2,
    memory=4096,
    timeout=120,
    max_containers=2,
    retries=1,
)
def get_parity_day_lists() -> dict[str, list[int]]:
    """Return all eligible 00:00 UTC bar indices for Pretrain and Selection."""
    import sys
    import numpy as np

    sys.path.insert(0, "/root/repo/src")
    from trade.data.panel import load_unsealed_panel

    panel = load_unsealed_panel(Path("/root/repo/data/unsealed_panel"))
    pre = (np.flatnonzero(panel.is_day_00[panel.pretrain_start_idx : panel.pretrain_end_idx + 1]) + panel.pretrain_start_idx).tolist()
    sel = (np.flatnonzero(panel.is_day_00[panel.sel_start_idx : panel.sel_end_idx + 1]) + panel.sel_start_idx).tolist()
    return {"pretrain": [int(x) for x in pre], "selection": [int(x) for x in sel]}


@app.function(
    image=CPU_IMAGE,
    cpu=2,
    memory=8192,
    timeout=900,
    max_containers=20,
    retries=1,
    volumes={"/root/vol": vol},
)
def run_parity_chunk(preset_name: str, slice_name: str, chunk_id: int, day_indices: list[int]) -> dict[str, Any]:
    """Run PaperTradingEngine vs BacktestEngine code parity on one chunk of 00:00 UTC days."""
    import sys

    sys.path.insert(0, "/root/repo/src")
    sys.path.insert(0, "/root/repo")
    out_path = Path(f"/root/vol/parity/{preset_name}_{slice_name}_chunk{chunk_id:03d}.json")
    if out_path.exists():
        return json.loads(out_path.read_text(encoding="utf-8"))

    from trade.data.panel import load_unsealed_panel
    from research.phase16.paper_parity_check import check_parity_on_days

    t0 = time.time()
    panel = load_unsealed_panel(Path("/root/repo/data/unsealed_panel"))
    res = check_parity_on_days(panel, preset_name, day_indices, seed_positions_from_prev_day=True)
    res["slice_name"] = slice_name
    res["chunk_id"] = int(chunk_id)
    res["elapsed_s"] = round(time.time() - t0, 2)
    res["peak_rss_mb"] = _peak_rss_mb()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    vol.commit()
    return res


@app.function(
    image=CPU_IMAGE,
    cpu=2,
    memory=4096,
    timeout=120,
    max_containers=1,
    retries=0,
    volumes={"/root/vol": vol},
)
def check_binance_exchange_info() -> dict[str, Any]:
    """Check ONLY GET /fapi/v1/exchangeInfo from Modal to detect HTTP 451/403 geo-block."""
    import requests

    t0 = time.time()
    url = "https://fapi.binance.com/fapi/v1/exchangeInfo"
    try:
        resp = requests.get(url, timeout=15.0, allow_redirects=False)
        status = int(resp.status_code)
        ok = status == 200
        body_snippet = resp.text[:250] if not ok else f"symbols_count={len(resp.json().get('symbols', []))}"
        out = {
            "ts_utc": datetime.now(timezone.utc).isoformat(),
            "url": url,
            "http_status": status,
            "accessible": ok,
            "geo_blocked": status in (451, 403),
            "detail": body_snippet,
            "elapsed_s": round(time.time() - t0, 2),
        }
    except Exception as exc:
        out = {
            "ts_utc": datetime.now(timezone.utc).isoformat(),
            "url": url,
            "http_status": None,
            "accessible": False,
            "geo_blocked": False,
            "detail": f"{type(exc).__name__}: {exc}",
            "elapsed_s": round(time.time() - t0, 2),
        }
    out_path = Path("/root/vol/binance_access_check.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    vol.commit()
    return out


@app.function(
    image=NAUTILUS_IMAGE,
    cpu=2,
    memory=8192,
    timeout=900,
    max_containers=4,
    retries=1,
    volumes={"/root/vol": vol},
)
def run_nautilus_verification() -> dict[str, Any]:
    """Run test_nautilus_bridge.py without skips and replay K1 2x + K1 v2 2x fills in NautilusTrader 1.231.0."""
    import subprocess
    import sys

    sys.path.insert(0, "/root/repo/src")
    import nautilus_trader

    t0 = time.time()
    pytest_res = subprocess.run(
        [sys.executable, "-m", "pytest", "-v", "/root/repo/tests/test_nautilus_bridge.py"],
        capture_output=True,
        text=True,
        env={"PYTHONPATH": "/root/repo/src", "PATH": "/usr/local/bin:/usr/bin:/bin"},
    )

    from trade.config import AccountConfig, BacktestConfig, CostConfig, get_strategy_preset
    from trade.data.panel import load_unsealed_panel
    from trade.engine.nautilus_bridge import run_nautilus_comparison

    panel = load_unsealed_panel(Path("/root/repo/data/unsealed_panel"))
    replays: dict[str, Any] = {}
    all_replays_ok = True
    for pname in ("k1_c3_house_static_2x", "k1v2_adaptive_carry_2x"):
        cfg = BacktestConfig(
            strategy=get_strategy_preset(pname),
            account=AccountConfig(10_000.0, "top30_pit"),
            slice_name="selection",
            cost=CostConfig(cost_mult=1.0),
            skip_mc=True,
        )
        rep = run_nautilus_comparison(cfg, panel=panel, fill_mode="p_fill")
        custom_pnl = float(rep["custom_net_pnl_usdt"])
        nt_pnl = float(rep["nautilus_reconciled_net_pnl_usdt"])
        rel_diff_pct = abs(nt_pnl - custom_pnl) / max(abs(custom_pnl), 1e-9) * 100.0
        rep["rel_pnl_diff_pct"] = round(rel_diff_pct, 6)
        rep["passed_0p1pct"] = bool(rel_diff_pct <= 0.1)
        if not rep["passed_0p1pct"]:
            all_replays_ok = False
        replays[pname] = rep

    out = {
        "ts_utc": datetime.now(timezone.utc).isoformat(),
        "stage": "nautilus",
        "nautilus_version": getattr(nautilus_trader, "__version__", "unknown"),
        "pytest_returncode": int(pytest_res.returncode),
        "pytest_stdout_tail": pytest_res.stdout[-2000:],
        "pytest_stderr_tail": pytest_res.stderr[-1000:],
        "pytest_passed_no_skips": (pytest_res.returncode == 0 and "skipped" not in pytest_res.stdout.lower()),
        "replays": replays,
        "all_replays_passed_0p1pct": all_replays_ok,
        "elapsed_s": round(time.time() - t0, 2),
        "peak_rss_mb": _peak_rss_mb(),
    }
    out_path = Path("/root/vol/nautilus_results.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    vol.commit()
    return out


@app.function(
    image=CPU_IMAGE,
    cpu=2,
    memory=8192,
    timeout=900,
    max_containers=20,
    retries=1,
    volumes={"/root/vol": vol},
)
def run_cash_carry_arm(arm_id: str, hold_days: int, cost_mult_m: float, slice_name: str, fee_mult: float) -> dict[str, Any]:
    """Run one funding cash-and-carry arm on Modal volume's unsealed spot+perp panel."""
    import sys

    sys.path.insert(0, "/root/repo/src")
    sys.path.insert(0, "/root/repo")
    out_path = Path(f"/root/vol/cash_carry/{slice_name}_{arm_id}_cm{fee_mult:.1f}.json")
    if out_path.exists():
        return json.loads(out_path.read_text(encoding="utf-8"))

    from trade.data.panel import load_unsealed_panel
    from research.phase16.cash_carry import CashCarryConfig, load_spot_panel, run_cash_carry_backtest

    t0 = time.time()
    panel = load_unsealed_panel(Path("/root/repo/data/unsealed_panel"))
    spot = load_spot_panel(Path("/root/vol/spot_panel_unsealed.parquet"), panel)
    cfg = CashCarryConfig(
        hold_days=int(hold_days),
        entry_cost_mult_m=float(cost_mult_m),
        cost_mult=float(fee_mult),
    )
    res = run_cash_carry_backtest(panel, spot, cfg, slice_name=slice_name)
    out = {
        "arm_id": arm_id,
        "slice_name": slice_name,
        "hold_days": int(hold_days),
        "entry_cost_mult_m": float(cost_mult_m),
        "cost_mult": float(fee_mult),
        "metrics": res["metrics"],
        "daily_returns": res["daily_returns"],
        "daily_ts_ms": res["daily_ts_ms"],
        "elapsed_s": round(time.time() - t0, 2),
        "peak_rss_mb": _peak_rss_mb(),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    vol.commit()
    return out


@app.local_entrypoint()
def main(stage: str = "smoke", arm: str = "", mix: float = 0.0) -> None:
    if stage == "smoke":
        res = run_smoke_check.remote()
        print(json.dumps(res, indent=2))
        if not res["all_passed"]:
            raise SystemExit(1)
    elif stage == "check_binance_access":
        res = check_binance_exchange_info.remote()
        print(json.dumps(res, indent=2))
    elif stage == "nautilus":
        res = run_nautilus_verification.remote()
        out_local = _REPO_ROOT / "research" / "phase16" / "nautilus_results.json"
        out_local.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(json.dumps(res, indent=2))
    elif stage == "parity":
        day_lists = get_parity_day_lists.remote()
        jobs: list[tuple[str, str, int, list[int]]] = []
        chunk_size = 60
        for pname in ("k1_c3_house_static_2x", "k1v2_adaptive_carry_2x"):
            for sname in ("pretrain", "selection"):
                days = day_lists[sname]
                for cid, start in enumerate(range(0, len(days), chunk_size)):
                    jobs.append((pname, sname, cid, days[start : start + chunk_size]))
        print(f"Dispatching {len(jobs)} parity chunks via .starmap()...", flush=True)
        t0 = time.time()
        chunk_results = list(run_parity_chunk.starmap(jobs))
        agg: dict[str, Any] = {"ts_utc": datetime.now(timezone.utc).isoformat(), "elapsed_s": round(time.time() - t0, 2), "by_preset": {}}
        for pname in ("k1_c3_house_static_2x", "k1v2_adaptive_carry_2x"):
            sub = [r for r in chunk_results if r["preset"] == pname]
            agg["by_preset"][pname] = {
                "n_days": sum(r["n_days"] for r in sub),
                "n_pairs_checked": sum(r["n_pairs_checked"] for r in sub),
                "max_sig_diff": max(r["max_sig_diff"] for r in sub),
                "max_w_diff": max(r["max_w_diff"] for r in sub),
                "max_q_steps_diff": max(r["max_q_steps_diff"] for r in sub),
                "n_sign_flips": sum(r["n_sign_flips"] for r in sub),
                "n_single_sided": sum(r["n_single_sided"] for r in sub),
                "n_weight_violations": sum(r["n_weight_violations"] for r in sub),
                "n_qty_violations": sum(r["n_qty_violations"] for r in sub),
                "passed": all(r["passed"] for r in sub),
                "chunks": sub,
            }
        out_local = _REPO_ROOT / "research" / "phase16" / "paper_parity_results.json"
        out_local.write_text(json.dumps(agg, indent=2), encoding="utf-8")
        print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "chunks"} for k, v in agg["by_preset"].items()}, indent=2))
    elif stage == "cash_carry_pretrain":
        arms = [
            ("H7_M10", 7, 1.0),
            ("H7_M15", 7, 1.5),
            ("H14_M10", 14, 1.0),
            ("H14_M15", 14, 1.5),
            ("H30_M10", 30, 1.0),
            ("H30_M15", 30, 1.5),
        ]
        jobs = [(aid, hd, m, "pretrain", fm) for aid, hd, m in arms for fm in (1.0, 2.0)]
        print(f"Dispatching {len(jobs)} Pretrain cash-and-carry jobs via .starmap()...", flush=True)
        res_list = list(run_cash_carry_arm.starmap(jobs))
        out_local = _REPO_ROOT / "research" / "phase16" / "cash_carry_pretrain_results.json"
        out_local.write_text(json.dumps(res_list, indent=2), encoding="utf-8")
        for r in res_list:
            m = r["metrics"]
            print(f"{r['arm_id']} cm={r['cost_mult']}x: Sharpe={m['net_sharpe']:.3f} NetRet={m['net_return_pct']:.2f}% MaxDD={m['max_drawdown_pct']:.2f}% Liq={m['liquidations']} ConsErr={m['conservation_err_usdt']:.2e}")
    elif stage == "cash_carry_selection":
        if not arm:
            raise ValueError("--arm is required for cash_carry_selection")
        parts = arm.split("_")
        hd = int(parts[0][1:])
        m_val = float(parts[1][1:]) / 10.0
        jobs = [(arm, hd, m_val, "selection", fm) for fm in (1.0, 2.0)]
        res_list = list(run_cash_carry_arm.starmap(jobs))
        out_local = _REPO_ROOT / "research" / "phase16" / "cash_carry_selection_results.json"
        out_local.write_text(json.dumps(res_list, indent=2), encoding="utf-8")
        for r in res_list:
            m = r["metrics"]
            print(f"SELECTION {r['arm_id']} cm={r['cost_mult']}x: Sharpe={m['net_sharpe']:.3f} NetRet={m['net_return_pct']:.2f}% MaxDD={m['max_drawdown_pct']:.2f}% Liq={m['liquidations']}")
    else:
        raise ValueError(f"Unknown stage: {stage!r}")
