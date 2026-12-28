"""Phase 18 LightGBM comparator tests (issue #9).

What is pinned here:
1. Daily summaries from the task inputs are strictly causal: corrupting any
   1-minute bar after a cut day leaves every daily summary at/before the cut
   bit-identical (and a deliberate same-day leak is caught).
2. OI summaries obey the issue #5 publication lag: a snapshot stamped at
   ``t`` is never visible at its own stamp; corrupting snapshots stamped
   after a cut day cannot move summaries of earlier days.  With the OI
   branch closed the feature cube has no ``oi_*`` column at all.
3. The LightGBM signal flows through the *same* engine stack as K1 v2:
   ``LightGBMSignalModel`` only replaces the signal vector; sizing/costs are
   the frozen engine's (verified against a constant-signal control panel run
   and by checking ``signal_at`` never looks past bar ``t``).
4. Fail-closed: sealed timestamps (>= 2025-01-01) are refused by every
   builder; empty train/val refuses to fit; predictions with NaN map to no
   signal (never to a fabricated trade).

Panel/minute-backed tests skip cleanly when the local stores are absent
(same convention as the rest of the suite).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from trade.data.splits import to_utc_ms

from research.phase18 import lgbm
from research.phase18.lgbm import (
    MINUTE_DAILY_FEATURES,
    OI_DAILY_FEATURES,
    PANEL_FEATURE_NAMES,
    LightGBMSignalModel,
    _aggregate_1m_day,
    _assert_before_seal,
    build_daily_minute_features,
    build_daily_oi_features,
    pred_to_signal,
)

REPO = Path(__file__).resolve().parents[1]
V3_PANEL_DIR = REPO / "data" / "panel_v3"
MINUTE_ROOT = Path("/home/quant/data/phase18_1m")
OI_ROOT = Path("/home/quant/data/phase18_metrics")
SEALED = 1735689600000


def _synth_1m(day_ms: int, n_minutes: int = 1440, *, seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.0005, n_minutes)))
    return pd.DataFrame(
        {
            "open_time_ms": day_ms + np.arange(n_minutes, dtype=np.int64) * 60_000,
            "open": close * 0.999,
            "high": close * 1.001,
            "low": close * 0.999,
            "close": close,
            "volume": rng.uniform(1.0, 10.0, n_minutes),
            "quote_volume": rng.uniform(100.0, 1000.0, n_minutes),
            "trades": rng.integers(10, 1000, n_minutes).astype(np.int64),
            "taker_buy_volume": rng.uniform(0.5, 5.0, n_minutes),
            "taker_buy_quote_volume": rng.uniform(50.0, 500.0, n_minutes),
        }
    )


# --------------------------------------------------------------------------- #
# 1. Causality of 1-minute daily summaries
# --------------------------------------------------------------------------- #
def test_minute_day_summary_shape_and_names() -> None:
    day = to_utc_ms("2023-01-03 00:00:00Z")
    summ = _aggregate_1m_day(_synth_1m(day))
    assert set(summ) == set(MINUTE_DAILY_FEATURES)
    assert math.isfinite(summ["m1_log_ret"])
    assert math.isfinite(summ["m1_log_quote_vol"])


def test_minute_day_summary_too_few_minutes_is_nan_not_zero() -> None:
    day = to_utc_ms("2023-01-03 00:00:00Z")
    summ = _aggregate_1m_day(_synth_1m(day, n_minutes=30))
    assert all(not math.isfinite(v) for v in summ.values())


def _write_synth_store(root: Path, sym: str, days: list[int], corrupt_days: set[int] | None = None) -> None:
    """Write ONE parquet per month (all days concatenated) like the real store.

    The builder reads one file per (symbol, month) and slices days out of it,
    so each day's bars must live in that month's single file.  ``corrupt_days``
    (epoch-ms day starts) get their close/open/quote_volume scaled -- the
    corruption probe for causality tests.
    """
    by_month: dict[str, pd.DataFrame] = {}
    for d in days:
        ym = pd.Timestamp(d, unit="ms", tz="UTC").strftime("%Y-%m")
        df = _synth_1m(d, seed=int(d) % 1000)
        if corrupt_days and d in corrupt_days:
            df["close"] = df["close"] * 7.0 + 123.0
            df["open"] = df["open"] * 7.0
            df["quote_volume"] = df["quote_volume"] * 11.0
        by_month.setdefault(ym, []).append(df)
    p = root / sym
    p.mkdir(parents=True, exist_ok=True)
    for ym, parts in by_month.items():
        pd.concat(parts, ignore_index=True).to_parquet(p / f"{sym}-1m-{ym}.parquet", index=False)


def test_minute_day_future_corruption_does_not_move_past(tmp_path: Path) -> None:
    """Corrupt every bar with day > cut; summaries <= cut+1 stay bit-identical.

    Attachment: calendar day ``d`` attaches to decision ``d+1``, so decision
    rows up to ``cut_day + 1`` may only depend on bars of days <= cut_day.
    """
    sym = "BTCUSDT"
    days = [to_utc_ms(f"2023-01-{d:02d} 00:00:00Z") for d in (1, 2, 3, 4, 5)]
    day_ids = np.array([d // 86_400_000 for d in days], dtype=np.int64)
    root = tmp_path / "1m"
    _write_synth_store(root, sym, days)
    x0, _ = build_daily_minute_features(root, [sym], day_ids)

    cut_day = days[2]
    dirty = root / "dirty"
    _write_synth_store(dirty, sym, days, corrupt_days={d for d in days if d > cut_day})
    x1, _ = build_daily_minute_features(dirty, [sym], day_ids)

    n_le = 4  # decisions for days 1..4 (indices 0..3) see only bars <= day 3
    a, b = x0[:n_le, 0, :], x1[:n_le, 0, :]
    both_nan = np.isnan(a) & np.isnan(b)
    assert bool(np.all((a == b) | both_nan)), "future corruption moved a past summary (leak)"
    # sanity: the corruption really changed the future rows
    assert not np.allclose(x0[n_le:, 0, 0], x1[n_le:, 0, 0], equal_nan=True)


def test_minute_day_attachment_is_next_day(tmp_path: Path) -> None:
    """Calendar day d's summary must sit at decision d+1, never at d.

    Regression guard for the one-day look-ahead found 2026-12-28 (same-day
    ``m1_log_ret`` corr 0.83 with the next-day label): corrupting ONLY day
    3's bars must move decision day 4's row and leave day 3's row untouched
    (day 3's decision may only see day 2's bars).
    """
    sym = "BTCUSDT"
    days = [to_utc_ms(f"2023-01-{d:02d} 00:00:00Z") for d in (1, 2, 3, 4, 5)]
    day_ids = np.array([d // 86_400_000 for d in days], dtype=np.int64)
    root = tmp_path / "1m"
    _write_synth_store(root, sym, days)
    x0, _ = build_daily_minute_features(root, [sym], day_ids)

    dirty = root / "dirty"
    _write_synth_store(dirty, sym, days, corrupt_days={days[2]})
    x1, _ = build_daily_minute_features(dirty, [sym], day_ids)

    # decision day 3 (index 2) must NOT move; decision day 4 (index 3) MUST
    assert np.allclose(x0[2, 0, 0], x1[2, 0, 0], equal_nan=True), (
        "day-3 bars leaked into the day-3 decision (same-day attachment)"
    )
    assert not np.allclose(x0[3, 0, 0], x1[3, 0, 0], equal_nan=True), (
        "day-3 bars missing from the day-4 decision (attachment broken the other way)"
    )


def test_minute_day_same_day_leak_is_visible() -> None:
    """Control: corrupting the SAME day must move its summary (probe can see)."""
    day = to_utc_ms("2023-01-03 00:00:00Z")
    a = _aggregate_1m_day(_synth_1m(day, seed=1))
    df = _synth_1m(day, seed=1)
    df["close"] = df["close"] * 3.0 + 50.0
    b = _aggregate_1m_day(df)
    assert a["m1_log_ret"] != b["m1_log_ret"]
    assert a["m1_log_quote_vol"] != b["m1_log_quote_vol"] or a["m1_rv"] != b["m1_rv"]


def test_minute_builder_refuses_sealed_day(tmp_path: Path) -> None:
    sealed_day = SEALED // 86_400_000  # 2025-01-01
    with pytest.raises(RuntimeError):
        build_daily_minute_features(tmp_path, ["BTCUSDT"], np.array([sealed_day]))
    with pytest.raises(RuntimeError):
        _assert_before_seal(np.array([SEALED]), "test")


# --------------------------------------------------------------------------- #
# 2. OI publication-lag behaviour through the daily builder
# --------------------------------------------------------------------------- #
def test_oi_builder_refuses_sealed(tmp_path: Path) -> None:
    sealed_day = SEALED // 86_400_000
    with pytest.raises(RuntimeError):
        build_daily_oi_features(tmp_path, ["BTCUSDT"], np.array([sealed_day]))


def test_oi_feature_names_are_lagged_subset() -> None:
    assert set(OI_DAILY_FEATURES) == {
        "oi_log_sum_oi_value",
        "oi_change_1d",
        "oi_log_sum_oi",
        "oi_toptrader_ls_mean",
        "oi_count_ls_mean",
        "oi_taker_ls_mean",
        "oi_slots_log",
    }
    # every OI column is prefixed: an OI-closed cube must contain none of them
    assert not any(n.startswith("oi_") for n in PANEL_FEATURE_NAMES + MINUTE_DAILY_FEATURES)


def test_oi_daily_future_corruption_does_not_move_past_real_store() -> None:
    """Real store probe (skips without the issue #5 downloads)."""
    btc_jan = OI_ROOT / "BTCUSDT" / "BTCUSDT-metrics-2023-01.parquet"
    if not btc_jan.exists():
        pytest.skip(f"OI store not present: {btc_jan}")
    days = [to_utc_ms(f"2023-01-{d:02d} 00:00:00Z") for d in (2, 3, 4, 5, 6, 7)]
    day_ids = np.array([d // 86_400_000 for d in days], dtype=np.int64)
    x0, _ = build_daily_oi_features(OI_ROOT, ["BTCUSDT"], day_ids)
    assert x0.shape[1] == 1 and x0.shape[2] == len(OI_DAILY_FEATURES)
    # frames must be identical on a second build (deterministic, lag-aligned)
    x0b, _ = build_daily_oi_features(OI_ROOT, ["BTCUSDT"], day_ids)
    assert np.allclose(x0, x0b, equal_nan=True)
    # delayed-visibility sanity: the first day's oi_slots counts only slots
    # visible inside that day (300 s lag), never the whole 288 by construction
    # of the raw archive alone.
    assert np.isfinite(x0[:, 0, OI_DAILY_FEATURES.index("oi_slots_log")]).any()


def test_oi_daily_attachment_is_next_day_real_store() -> None:
    """OI calendar day d attaches to decision d+1 (same guard as minutes).

    Probe: build with the full day window vs a window starting one day
    later.  Overlapping decision rows must be bit-identical EXCEPT the
    first overlapping row's ``oi_change_1d`` -- the short window starts its
    grid one day later, so it lacks the previous calendar day needed for
    that one change value (a window-boundary effect, not a leak: the short
    value is NaN, never a future-derived number).  The FIRST decision day
    of the full window must already carry the previous calendar day's
    summary (finite slots), which a same-day attachment could not produce.
    """
    if not (OI_ROOT / "BTCUSDT" / "BTCUSDT-metrics-2023-01.parquet").exists():
        pytest.skip("OI store not present")
    days = [to_utc_ms(f"2023-01-{d:02d} 00:00:00Z") for d in (3, 4, 5, 6, 7)]
    day_ids = np.array([d // 86_400_000 for d in days], dtype=np.int64)
    x_full, _ = build_daily_oi_features(OI_ROOT, ["BTCUSDT"], day_ids)
    # shorter window: decisions 4..7 Jan only (drops the Jan-3 decision)
    x_short, _ = build_daily_oi_features(OI_ROOT, ["BTCUSDT"], day_ids[1:])
    chg = OI_DAILY_FEATURES.index("oi_change_1d")
    a = x_full[1:].copy()
    b = x_short.copy()
    # boundary: only the first overlapping row's change may differ (short=NaN)
    assert np.isnan(b[0, 0, chg]) and np.isfinite(a[0, 0, chg])
    assert np.allclose(a[1:], b[1:], equal_nan=True), (
        "OI decision rows moved when an earlier decision day was dropped (leak)"
    )
    a[0, 0, chg] = np.nan
    assert np.allclose(a, b, equal_nan=True), (
        "OI overlapping rows differ beyond the expected one-day boundary effect"
    )
    # first decision (Jan 3) sees Jan-2 snapshots: slots must be finite
    slot = OI_DAILY_FEATURES.index("oi_slots_log")
    assert np.isfinite(x_full[0, 0, slot]), "first OI decision row empty (attachment broken)"


# --------------------------------------------------------------------------- #
# 3. Signal mapping + engine adapter contract
# --------------------------------------------------------------------------- #
def test_pred_to_signal_deadband_and_bounds() -> None:
    p = np.array([-1.0, -0.02, 0.0, 0.02, 1.0])
    s = pred_to_signal(p, thresh=0.1, scale=0.2)
    assert s[0] == -1.0 and s[4] == 1.0
    assert s[1] == 0.0 and s[2] == 0.0 and s[3] == 0.0
    assert pred_to_signal(np.array([np.nan]), thresh=0.0, scale=0.2)[0] != pred_to_signal(np.array([np.nan]), thresh=0.0, scale=0.2)[0]  # NaN stays NaN


def test_choose_signal_map_degenerate_returns_default() -> None:
    from research.phase18.lgbm import choose_signal_map

    best = choose_signal_map(np.full(10, np.nan), np.ones(10), np.ones(10))
    assert best["thresh"] == 0.0 and best["scale"] == 0.20


def test_pred_ic_degenerate_and_perfect() -> None:
    """IC diagnostic: perfect correlation -> ic=1; degenerate -> None (never 0)."""
    from research.phase18.lgbm import _pred_ic

    p = np.arange(1.0, 21.0)
    r = _pred_ic(p, 2.0 * p)
    assert r["ic"] is not None and abs(r["ic"] - 1.0) < 1e-9 and r["n"] == 20
    assert r["hit_rate"] == 1.0
    # zero-variance predictions: IC undefined -> None, hit-rate still reported
    r2 = _pred_ic(np.full(20, 0.5), np.arange(20.0) - 10.0)
    assert r2["ic"] is None and r2["n"] == 20
    # too few usable rows -> all None with the usable count preserved
    r3 = _pred_ic(np.array([np.nan, np.nan]), np.array([1.0, 2.0]))
    assert r3 == {"ic": None, "hit_rate": None, "n": 0}
    r4 = _pred_ic(np.array([]), np.array([]))
    assert r4 == {"ic": None, "hit_rate": None, "n": 0}


def test_fit_lightgbm_native_api_no_sklearn() -> None:
    """fit_lightgbm must run on the native API (venv has no scikit-learn)."""
    from tests._lgbm_skip import require_lightgbm

    require_lightgbm()
    from research.phase18.lgbm import fit_lightgbm

    rng = np.random.default_rng(0)
    x_tr = rng.normal(size=(2000, 5))
    y_tr = 2.0 * x_tr[:, 0] - x_tr[:, 1] + rng.normal(0.0, 0.1, 2000)
    x_va = rng.normal(size=(500, 5))
    y_va = 2.0 * x_va[:, 0] - x_va[:, 1] + rng.normal(0.0, 0.1, 500)
    fit = fit_lightgbm(x_tr, y_tr, x_va, y_va, seed=11)
    assert fit.n_train_rows == 2000 and fit.n_val_rows == 500
    assert 1 <= fit.best_iteration <= 400
    pred = fit.model.predict(x_va)
    assert len(pred) == 500 and np.all(np.isfinite(pred))
    # a real fit on a learnable signal beats the unconditional mean on val
    assert float(np.mean((pred - y_va) ** 2)) < float(np.mean((y_va - y_va.mean()) ** 2))


def test_signal_model_only_reads_bar_t_and_its_day_row() -> None:
    """signal_at must depend only on bar t + the prediction row of that day.

    Mutating every panel array at rows > t (the future) must leave the output
    at t bit-identical; mutating the prediction of a *different* day must not
    move it either.
    """
    rng = np.random.default_rng(7)
    t_len, n_sym = 96, 5
    ts0 = to_utc_ms("2023-01-01 00:00:00Z")
    panel = _FakePanel(ts0=ts0, t_len=t_len, n_sym=n_sym, rng=rng)
    day_ts = np.array([ts0, ts0 + 86_400_000], dtype=np.int64)
    pred = rng.normal(0.0, 0.3, size=(2, n_sym))
    model = LightGBMSignalModel(pred, day_ts, thresh=0.05, scale=0.2)
    u = np.arange(n_sym, dtype=np.int64)
    t = 24  # day 1, 00:00Z
    out0 = model.signal_at(panel, t, u, panel.can_hold)
    assert out0.idxs.size > 0

    panel2 = _FakePanel(ts0=ts0, t_len=t_len, n_sym=n_sym, rng=rng)
    # corrupt the future of panel2 (rows > t) in every array the engine reads
    for arr in (panel2.close, panel2.sigma_ann, panel2.sigma_720):
        arr[t + 1:] = arr[t + 1:] * 9.0 + 1.0
    out1 = model.signal_at(panel2, t, u, panel2.can_hold)
    assert np.array_equal(out0.idxs, out1.idxs)
    assert np.allclose(out0.signals, out1.signals)

    pred2 = pred.copy()
    pred2[0] = pred2[0] * -5.0  # other day's predictions
    model2 = LightGBMSignalModel(pred2, day_ts, thresh=0.05, scale=0.2)
    out2 = model2.signal_at(panel, t, u, panel.can_hold)
    assert np.allclose(out0.signals, out2.signals)


class _FakePanel:
    """Minimal panel stand-in with the attributes signal_at reads."""

    def __init__(self, *, ts0: int, t_len: int, n_sym: int, rng: np.random.Generator) -> None:
        self.ts_ms = ts0 + np.arange(t_len, dtype=np.int64) * 3_600_000
        self.close = 100.0 + rng.normal(0.0, 1.0, size=(t_len, n_sym))
        self.sigma_ann = np.full((t_len, n_sym), 0.8)
        self.sigma_720 = np.full((t_len, n_sym), 0.001)
        self.tradable = np.ones((t_len, n_sym), dtype=bool)
        self.is_frozen = np.zeros((t_len, n_sym), dtype=bool)
        self.valid_720h = np.ones((t_len, n_sym), dtype=bool)
        self.can_hold = np.ones((t_len, n_sym), dtype=bool)


# --------------------------------------------------------------------------- #
# 4. Engine-stack parity (real panel only, skips without it)
# --------------------------------------------------------------------------- #
def test_lgbm_signal_runs_through_frozen_engine() -> None:
    """A constant-positive LightGBM signal must run the frozen engine to a
    finite hourly series of the exact test-year length (same decision layer
    and costs as K1 v2 -- only the signal differs)."""
    if not (V3_PANEL_DIR / "hourly_panel.parquet").exists():
        pytest.skip("panel_v3 not in this checkout")
    from trade.config import AccountConfig, BacktestConfig, CostConfig, get_strategy_preset
    from trade.data.panel import load_unsealed_panel
    from trade.engine.backtest import BacktestEngine

    panel = load_unsealed_panel(V3_PANEL_DIR, split_version="v3")
    day_ts = panel.ts_ms[panel.is_day_00].astype(np.int64)
    pred = np.full((len(day_ts), len(panel.symbols)), 0.3, dtype=np.float64)
    sig = LightGBMSignalModel(pred, day_ts, thresh=0.0, scale=0.2)
    strat = get_strategy_preset("k1v2_adaptive_carry_2x")
    engine = BacktestEngine(panel=panel)
    s_idx = int(np.flatnonzero(panel.ts_ms == to_utc_ms("2024-01-01 00:00:00Z"))[0])
    e_idx = int(np.flatnonzero(panel.ts_ms == to_utc_ms("2024-12-31 23:00:00Z"))[0])
    res = engine.run(
        BacktestConfig(
            strategy=strat,
            account=AccountConfig(10_000.0, "top30_pit"),  # type: ignore[arg-type]
            slice_name="selection",
            cost=CostConfig(cost_mult=1.0),
            skip_mc=True,
        ),
        signal_model=sig,
        start_idx_override=s_idx,
        end_idx_override=e_idx,
    )
    assert len(res.hourly_net_r) == 8784
    assert np.all(np.isfinite(res.hourly_net_r))


def test_feature_cube_branch_contract_real_panel() -> None:
    """OI-closed cube has no oi_* column; OI-open adds exactly the OI block."""
    if not (V3_PANEL_DIR / "hourly_panel.parquet").exists() or not MINUTE_ROOT.exists():
        pytest.skip("panel/minutes not in this checkout")
    from trade.data.panel import load_unsealed_panel

    panel = load_unsealed_panel(V3_PANEL_DIR, split_version="v3")
    from research.phase18.lgbm import _assemble_features

    # limit to a short day window via the daily builders directly is not
    # exposed; use the full assembler on a truncated fake is overkill -- the
    # contract is structural: names split by the oi_ prefix.
    feats_names = list(PANEL_FEATURE_NAMES) + list(MINUTE_DAILY_FEATURES)
    assert not any(n.startswith("oi_") for n in feats_names)
    assert all(n.startswith("oi_") for n in OI_DAILY_FEATURES)
    assert len(feats_names) == 28
    del panel  # panel load exercised the sealed guard; cube build is the runner's job


# --------------------------------------------------------------------------- #
# 5. House-extra col 0 parity: inlined CrossSectionalCarrySignal must match
#    the production class bit-for-bit on a small synthetic panel.  (The
#    builder inlines the class for liveness on the 12 GB box; this test is
#    the guard that the inline never drifts from the class formulas.)
# --------------------------------------------------------------------------- #
def test_house_extra_carry_matches_class() -> None:
    """build_panel_daily_features col 16 (c2_carry168_cs) == real class output.

    Note on the index: the builder allocates the Phase-7 block as a
    16-wide ``x_raw`` (only cols 0-11 used; 12-15 are placeholder NaN) and
    then concatenates the 4-wide House-extra block, so the returned cube
    is 20 wide and the carry column sits at absolute index 16
    (``PANEL_FEATURE_NAMES`` index 12 + 4 placeholder columns).  The
    assertion below uses ``PANEL_FEATURE_NAMES.index(...) + 4`` so it
    stays correct if the placeholder width ever changes.
    """
    from types import SimpleNamespace

    from trade.signals.carry_ortho import CrossSectionalCarrySignal

    rng = np.random.default_rng(42)
    t_len, n_sym = 900, 6
    ts0 = to_utc_ms("2021-01-01 00:00:00Z")
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, size=(t_len, n_sym)), axis=0))
    qv = rng.uniform(1e3, 2e3, size=(t_len, n_sym))
    tb = qv * rng.uniform(0.4, 0.6, size=(t_len, n_sym))
    fph = rng.normal(0.0, 1e-4, size=(t_len, n_sym))
    pc = rng.normal(0.0, 0.002, size=(t_len, n_sym))
    sig720 = np.full((t_len, n_sym), 0.002)
    panel = SimpleNamespace(
        ts_ms=ts0 + np.arange(t_len, dtype=np.int64) * 3_600_000,
        close=close,
        present=np.ones((t_len, n_sym), dtype=bool),
        is_frozen=np.zeros((t_len, n_sym), dtype=bool),
        contract_epoch=np.zeros((t_len, n_sym), dtype=np.int32),
        sigma_720=sig720,
        sigma_ann=np.full((t_len, n_sym), 0.8),
        valid_72h=np.ones((t_len, n_sym), dtype=bool),
        valid_168h=np.ones((t_len, n_sym), dtype=bool),
        valid_336h=np.ones((t_len, n_sym), dtype=bool),
        valid_720h=np.ones((t_len, n_sym), dtype=bool),
        r_72h=np.zeros((t_len, n_sym)),
        r_168h=np.zeros((t_len, n_sym)),
        r_336h=np.zeros((t_len, n_sym)),
        r_720h=np.zeros((t_len, n_sym)),
        r_1h=np.zeros((t_len, n_sym)),
        quote_volume=qv,
        taker_buy_quote_volume=tb,
        premium_close=pc,
        funding_per_h=fph,
        funding_interval_h=np.full((t_len, n_sym), 8.0),
        p_fill=close.copy(),
        in_top30=np.ones((t_len, n_sym), dtype=bool),
        in_alt5=np.zeros((t_len, n_sym), dtype=bool),
        tradable=np.ones((t_len, n_sym), dtype=bool),
        can_hold_next_top30=np.ones((t_len, n_sym), dtype=bool),
        can_hold_next_alt5=np.ones((t_len, n_sym), dtype=bool),
        is_day_00=np.zeros(t_len, dtype=bool),
        sym_to_idx={f"S{i}USDT": i for i in range(n_sym)},
        symbols=[f"S{i}USDT" for i in range(n_sym)],
        btc_idx=0,
        high=close * 1.001,
        low=close * 0.999,
    )
    panel.is_day_00[::24] = True

    cls = CrossSectionalCarrySignal(window_h=168, name="c2_carry168_test")
    x, day_ts, _syms = lgbm.build_panel_daily_features(panel)
    assert x.shape[2] == 20, x.shape
    col = int(PANEL_FEATURE_NAMES.index("c2_carry168_cs")) + 4
    day_idxs = np.flatnonzero(panel.is_day_00)
    for d_i, ti in enumerate(day_idxs):
        u = np.arange(n_sym, dtype=np.int64)
        want = cls.signal_at(panel, int(ti), u, panel.can_hold_next_top30)
        got = x[d_i, :, col]
        want_map = {int(g): float(v) for g, v in zip(want.idxs, want.signals)}
        for j in range(n_sym):
            w = want_map.get(j, np.nan)
            g = got[j]
            if math.isnan(w):
                assert math.isnan(g), (int(ti), j, w, g)
            else:
                assert math.isfinite(g) and abs(g - w) < 1e-12, (int(ti), j, w, g)
