"""CLI tests with fake engines and clients (no network, no panel, no files written)."""

from __future__ import annotations

import json
import runpy
import sys
from types import SimpleNamespace
from typing import Any

import pandas as pd
import pytest

from trade import cli
from trade.portfolio.rounding import SymbolSpec

METRIC_KEYS = (
    "equity_start_usdt", "equity_end_usdt", "net_pnl_usdt", "net_return_pct", "monthly_comp_return_pct",
    "ann_comp_return_pct", "ann_log_growth", "net_sharpe", "max_drawdown_pct", "p_dd30_12m", "turnover_rt_per_yr",
    "liquidations", "breaker_trips", "conservation_err_usdt",
)


def _fake_backtest(monkeypatch: pytest.MonkeyPatch, pnl: Any, cons_err: float = 0.0) -> list[Any]:
    seen: list[Any] = []

    class _Engine:
        def __init__(self, panel: Any = None) -> None:
            pass

        def run(self, cfg: Any) -> SimpleNamespace:
            seen.append(cfg)
            m = {**dict.fromkeys(METRIC_KEYS, 0.0), "net_pnl_usdt": pnl(cfg), "conservation_err_usdt": cons_err}
            return SimpleNamespace(
                strategy_name=cfg.strategy.name, slice_name=cfg.slice_name, universe=cfg.account.universe, metrics=m
            )

    monkeypatch.setattr(cli, "BacktestEngine", _Engine)
    monkeypatch.setattr(cli, "load_unsealed_panel", lambda: None)
    return seen


def test_backtest_passes_arguments_and_prints_json(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    seen = _fake_backtest(monkeypatch, lambda cfg: 12.345)
    argv = ["backtest", "--strategy", "k1_c3_house_static_2x", "--account", "10000", "--slice", "pretrain", "--cost-mult", "2", "--skip-mc"]
    assert cli.main(argv) == 0
    out = json.loads(capsys.readouterr().out)
    assert (out["strategy"], out["slice"], out["universe"], out["cost_mult"]) == ("k1_c3_house_static_2x", "pretrain", "top30_pit", 2.0)
    assert out["net_pnl_usdt"] == pytest.approx(12.345, abs=0.006) and out["p_dd30_12m"] is None
    assert seen[0].skip_mc is True


def test_small_account_defaults_to_alt5(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = _fake_backtest(monkeypatch, lambda cfg: 0.0)
    cli.main(["backtest", "--skip-mc"])
    assert seen[0].account.universe == "alt5_pit_nosurv"


@pytest.mark.parametrize(("offset", "cons_err", "code"), [(0.0, 0.0, 0), (5.0, 0.0, 1), (0.0, 1e-3, 1)])
def test_verify_parity_exit_code(monkeypatch: pytest.MonkeyPatch, offset: float, cons_err: float, code: int) -> None:
    targets = {name: pnl for name, _, _, pnl, _ in cli.PARITY_TARGETS}
    _fake_backtest(monkeypatch, lambda cfg: targets[cfg.strategy.name] + offset, cons_err)
    assert cli.main(["verify-parity"]) == code


@pytest.mark.parametrize(("ok", "code"), [(True, 0), (False, 1)])
def test_verify_nautilus_exit_code(monkeypatch: pytest.MonkeyPatch, ok: bool, code: int) -> None:
    fake = SimpleNamespace(run_nautilus_comparison=lambda cfg, fill_mode: {"parity_ok_5pct": ok, "fill_mode": fill_mode})
    monkeypatch.setitem(sys.modules, "trade.engine.nautilus_bridge", fake)  # type: ignore[arg-type]
    assert cli.main(["verify-nautilus", "--fill-mode", "bar_close"]) == code


def test_check_exchange_reports_minimum_orders(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    syms = ["BTCUSDT", "SOLUSDT", "GONEUSDT"]
    monkeypatch.setattr(cli, "BinancePublicClient", lambda: SimpleNamespace(
        fetch_exchange_info=lambda: {s: SymbolSpec(s, min_notional=5.0) for s in syms[:2]},
        fetch_24h_tickers=lambda: pd.DataFrame({"symbol": syms}),
        fetch_book_tickers=lambda: {s: (99.0, 101.0, 100.0) for s in syms},
    ))
    assert cli.main(["check-exchange", "--account", "100"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["live_orders_disabled"] is True and out["live_pure_crypto_perps"] == 2
    # $100 account uses alt5, which excludes BTC; delisted coins never appear
    assert out["sample_symbols"] == [{"symbol": "SOLUSDT", "mid_price": 100.0, "min_valid_order_usdt": 5.0, "pct_of_account": 5.0}]


def test_paper_step_runs_supported_strategy(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    made: dict[str, Any] = {}

    class _Paper:
        def __init__(self, **kw: Any) -> None:
            made.update(kw)

        def step(self, *, dry_run: bool) -> dict[str, Any]:
            return {"dry_run": dry_run}

    monkeypatch.setattr(cli, "PaperTradingEngine", _Paper)
    argv = ["paper-step", "--strategy", "k1v2_adaptive_carry_2x", "--account", "10000", "--dry-run"]
    assert cli.main(argv) == 0
    assert json.loads(capsys.readouterr().out) == {"dry_run": True}
    assert (made["strategy"].name, made["account"].universe) == ("k1v2_adaptive_carry_2x", "top30_pit")


def test_paper_step_refuses_unsupported_strategy(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "PaperTradingEngine", lambda **kw: pytest.fail("engine must not be created"))
    with pytest.raises(NotImplementedError, match="looped10m_sft"):
        cli.main(["paper-step", "--strategy", "looped10m_sft"])


@pytest.mark.parametrize("argv", [[], ["trade-live"], ["backtest", "--slice", "final"], ["backtest", "--strategy", "nope"]])
def test_invalid_commands_exit_with_usage_error(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        cli.main(argv)
    assert exc.value.code == 2


def test_python_dash_m_entrypoint(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(sys, "argv", ["trade", "--help"])
    with pytest.raises(SystemExit) as exc:
        runpy.run_module("trade", run_name="__main__")
    assert exc.value.code == 0
    assert "paper-step" in capsys.readouterr().out
