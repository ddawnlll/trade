"""Offline tests for PaperTradingEngine, Red Team regressions, and AST security checks."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from trade.config import AccountConfig, get_strategy_preset
from trade.data.binance_public import BinancePublicClient
from trade.engine.paper import PaperTradingEngine
from trade.portfolio.rounding import SymbolSpec


def _make_klines(n: int = 760, last_open_ms: int = 1_705_000_000_000 - 7_200_000, gap_at: int | None = None) -> pd.DataFrame:
    idx = np.arange(n, dtype=np.float64)
    base = 100.0 * np.exp(0.0008 * idx + 0.002 * np.sin(idx / 7.0))
    open_t = (last_open_ms - (n - 1 - np.arange(n)) * 3_600_000).astype(np.int64)
    if gap_at is not None:
        # 200-hour outage (>20% missing in 720h window) must be rejected by min_active_frac=0.80
        open_t[gap_at:] += 200 * 3_600_000
    return pd.DataFrame({
        "open_time": open_t,
        "close_time": open_t + 3_599_999,
        "open": base,
        "high": base * 1.005,
        "low": base * 0.995,
        "close": base,
        "volume": np.full(n, 1_000.0),
        "quote_volume": np.full(n, 100_000.0),
        "trades": np.full(n, 500.0),
        "taker_buy_volume": np.full(n, 500.0),
        "taker_buy_quote_volume": np.full(n, 50_000.0),
    })


class _FakePublicClient:
    def __init__(self, *, stale_sym: str | None = None, delist_sym: str | None = None, gap_sym: str | None = None) -> None:
        self._syms = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT", "BNBUSDT", "ADAUSDT"]
        self._stale_sym = stale_sym
        self._delist_sym = delist_sym
        self._gap_sym = gap_sym

    def fetch_exchange_info(self) -> dict[str, SymbolSpec]:
        return {
            s: SymbolSpec(symbol=s, min_notional=5.0, lot_step=0.001, mkt_lot_step=0.001, lot_min_qty=0.001, mkt_lot_min_qty=0.001)
            for s in self._syms
            if s != self._delist_sym
        }

    def fetch_24h_tickers(self) -> pd.DataFrame:
        return pd.DataFrame({"symbol": self._syms, "quoteVolume": [1e9, 8e8, 5e8, 4e8, 3e8, 2e8, 1e8]})

    def fetch_book_tickers(self) -> dict[str, tuple[float, float, float]]:
        return {s: (99.9, 100.1, 100.0) for s in self._syms if s != self._delist_sym}

    def fetch_klines(self, symbol: str, interval: str = "1h", limit: int = 800, *, drop_unclosed: bool = True, now_ms: int | None = None) -> pd.DataFrame:
        if symbol in (self._delist_sym, "NOMARKUSDT"):
            raise RuntimeError("Symbol unavailable")
        ref = 1_705_000_000_000 if now_ms is None else now_ms
        last_open = ref - 3_600_000
        if symbol == self._stale_sym:
            last_open = ref - 48 * 3_600_000
        return _make_klines(last_open_ms=last_open, gap_at=(400 if symbol == self._gap_sym else None))


def test_paper_engine_dry_run_and_persist(tmp_path: Path) -> None:
    eng = PaperTradingEngine(
        strategy=get_strategy_preset("p1_e6"),
        account=AccountConfig(account_size_usdt=100.0, universe="alt5_pit_nosurv"),
        client=_FakePublicClient(),  # type: ignore[arg-type]
        state_dir=tmp_path,
    )
    ev1 = eng.step(dry_run=True, now_ms=1_705_000_000_000, allow_historical=True)
    assert ev1["mode"] == "PAPER_DRY_RUN"
    assert ev1["live_orders_disabled"] is True
    assert not eng.state_path.exists()

    ev2 = eng.step(dry_run=False, now_ms=1_705_000_000_000, allow_historical=True)
    assert ev2["mode"] == "PAPER_LIVE"
    assert eng.state_path.exists()
    assert eng.ledger_path.exists()
    assert ev2["equity_after_usdt"] > 0.0
    # Trade-time gross <= 1.0x equity_before; post-fee ratio allows only ~10 bps taker fee drag
    gross_not = sum(abs(o["new_qty"]) * o["price"] for o in ev2["orders"])
    assert gross_not <= ev2["equity_before_usdt"] + 1e-6


def test_paper_engine_rt_src_01_02_03_04(tmp_path: Path) -> None:
    """Regressions for kept-position G_max, forced exit of delisted coins, stale/gap rejection, and missing mark fail-closed."""
    ref_ms = 1_705_000_000_000
    eng = PaperTradingEngine(
        strategy=get_strategy_preset("p1_e6"),
        account=AccountConfig(account_size_usdt=100.0, universe="alt5_pit_nosurv"),
        client=_FakePublicClient(stale_sym="XRPUSDT", gap_sym="DOGEUSDT", delist_sym="GHOSTUSDT"),  # type: ignore[arg-type]
        state_dir=tmp_path,
    )
    # Seed state holding GHOSTUSDT (dropped from exchangeInfo) and SOLUSDT
    eng.state_dir.mkdir(parents=True, exist_ok=True)
    eng.state_path.write_text(
        json.dumps({
            "profile": eng.profile,
            "equity_usdt": 100.0,
            "positions": {"GHOSTUSDT": 0.50, "SOLUSDT": 0.25},
            "last_marks": {"GHOSTUSDT": 100.0, "SOLUSDT": 100.0},
            "breaker": {"limit_frac": 0.25, "manual_reset_required": False},
            "last_step_ms": ref_ms - 3_600_000,
        }),
        encoding="utf-8",
    )
    ev = eng.step(dry_run=True, now_ms=ref_ms, allow_historical=True)
    # RT-SRC-03: stale XRPUSDT and gapped DOGEUSDT excluded cleanly
    assert "XRPUSDT" not in ev["universe_symbols"]
    assert "DOGEUSDT" not in ev["universe_symbols"]
    # RT-SRC-02: GHOSTUSDT force-closed without crash
    ghost_orders = [o for o in ev["orders"] if o["symbol"] == "GHOSTUSDT"]
    assert len(ghost_orders) == 1 and ghost_orders[0]["action"] == "FORCED_EXIT" and ghost_orders[0]["new_qty"] == 0.0
    # RT-SRC-01: total gross strictly <= 1.0x
    assert ev["gross_after_ratio"] <= 1.0 + 1e-4

    # RT-SRC-04: held coin with NO mark anywhere fails closed
    eng.state_path.write_text(
        json.dumps({
            "profile": eng.profile,
            "equity_usdt": 100.0,
            "positions": {"NOMARKUSDT": 1.0},
            "last_marks": {},
            "breaker": {"limit_frac": 0.25, "manual_reset_required": False},
            "last_step_ms": ref_ms - 3_600_000,
        }),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="missing valid mark price"):
        eng.step(dry_run=True, now_ms=ref_ms, allow_historical=True)


def test_binance_public_host_whitelist_rt_src_06() -> None:
    for bad_url in ("https://evil.example.com", "https://fapi.binance.com@evil.example.com", "http://fapi.binance.com"):
        with pytest.raises(ValueError):
            BinancePublicClient(base_url=bad_url)
    c = BinancePublicClient()
    assert c._session.trust_env is False


def test_static_ast_security_no_live_orders_no_keys_no_oi() -> None:
    """Real AST visitor verifying zero write HTTP calls, zero secrets/env reads, zero OI."""
    src_root = Path(__file__).resolve().parents[1] / "src" / "trade"
    forbidden_methods = {"post", "put", "delete", "patch"}
    forbidden_literals = ("X-MBX-APIKEY", "/fapi/v1/order", "/fapi/v1/batchOrders", "openInterest")
    found_live_disabled_true = False

    for py_file in sorted(src_root.rglob("*.py")):
        text = py_file.read_text(encoding="utf-8")
        tree = ast.parse(text, filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == "LIVE_ORDERS_DISABLED":
                if isinstance(node.value, ast.Constant) and node.value.value is True:
                    found_live_disabled_true = True
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if node.func.attr.lower() in forbidden_methods:
                    raise AssertionError(f"Forbidden HTTP write method .{node.func.attr}() in {py_file}:{node.lineno}")
                if node.func.attr == "getenv":
                    raise AssertionError(f"Forbidden getenv() call in {py_file}:{node.lineno}")
            if isinstance(node, ast.Attribute) and node.attr == "environ":
                raise AssertionError(f"Forbidden .environ access in {py_file}:{node.lineno}")
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                for tok in forbidden_literals:
                    assert tok not in node.value, f"Forbidden literal {tok!r} in {py_file}:{node.lineno}"

    assert found_live_disabled_true, "LIVE_ORDERS_DISABLED: bool = True not found in src/trade/"
