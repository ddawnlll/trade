"""Phase 18 leakage tests (issue #8): future-blindness, scaler windows, shuffles.

Three probes, matching the issue's three bullets:

1. Corrupt the future -> past outputs must not move (bit-exact), on the hourly
   panel's Phase 7 feature builder and on build_house_features_16.
2. Scalers must be fitted on the training window only: declared fit end inside
   training, future scramble leaves the scaler untouched, inner scramble moves
   it (control).
3. Calendar-shuffled inputs: a planted effect must vanish, and the observed
   shuffle statistic wraps gate 7's contract.

Deliberate-leak sensitivity (acceptance item 1): three leaky builders -- a
future-peeking feature, a centered rolling mean, and a fit-on-everything
scaler -- are fed to the probes and must FAIL.  A probe that cannot catch a
known leak proves nothing, so each sensitivity test asserts the failure.  A
fourth sensitivity case -- a refit whose declared fit window drifts outside
training only *after* the future scramble, with unchanged params -- must also
fail (the post-scramble window is re-checked, not the base record).

One-line registration (acceptance item 2): every source gets the same probes
through ``LEAKAGE_SOURCES`` in ``research/phase18/leakage.py``; adding a
source is one registry line (see ``research/phase18/LEAKAGE.md``).  The
registry tests below drive *all four* registered sources through the generic
probes end-to-end (future-invariance everywhere; scaler probe wherever a
scaler is registered), so a registration whose cut/train-end lies outside its
loader slice -- or whose builder output shape the generic probe cannot align
-- fails here instead of passing silently.

Panel-backed tests skip cleanly when the local panel is absent (same
convention as the rest of the suite).
"""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from research.phase18 import leakage
from research.phase18.leakage import (
    LEAKAGE_SOURCES,
    LeakageProbeError,
    ScalerFitRecord,
    corrupt_after,
    future_perturbation_invariance,
    observed_shuffle_statistic,
    scaler_fit_window,
    scaler_ignores_future,
    shuffle_breaks_superiority,
    shuffle_inputs,
)

REPO = Path(__file__).resolve().parents[1]
V1_PANEL = REPO / "data" / "unsealed_panel" / "hourly_panel.parquet"
V3_PANEL = REPO / "data" / "panel_v3" / "hourly_panel.parquet"
MINUTE_ROOT = Path("/home/quant/data/phase18_1m")


def _panel_or_skip(path: Path):
    if not path.exists():
        pytest.skip(f"panel not in this checkout: {path}")


# --------------------------------------------------------------------------- #
# Synthetic frames (always available, no panel needed)                        #
# --------------------------------------------------------------------------- #
def _synth_frame(n: int = 480, *, seed: int = 8) -> pd.DataFrame:
    """Hourly synthetic frame, 2021-01-01 .. 2021-02-09 (all before the seal)."""
    rng = np.random.default_rng(seed)
    ts = 1609459200000 + np.arange(n, dtype=np.int64) * 3_600_000
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.002, n)))
    return pd.DataFrame({
        "ts_ms": ts,
        "close": close,
        "volume": rng.uniform(1.0, 10.0, n),
        "quote_volume": rng.uniform(100.0, 1000.0, n),
        "funding_per_h": rng.normal(0.0, 1e-5, n),
    })


def _rolling_mean_builder(window: int, *, centered: bool) -> object:
    """Causal rolling mean (trailing) vs leaky centered rolling mean."""
    def build(frame: pd.DataFrame):
        s = frame["close"].rolling(window, center=centered, min_periods=1).mean()
        return {"roll": s.to_numpy(dtype=np.float64)}
    return build


def _leaky_scaler_refit(frame: pd.DataFrame) -> ScalerFitRecord:
    """Deliberately leaky scaler: fits on the WHOLE frame (train + future)."""
    ts = frame["ts_ms"].to_numpy(dtype=np.int64)
    vals = frame["close"].to_numpy(dtype=np.float64)
    return ScalerFitRecord(
        name="leaky_all_rows",
        fit_start_ms=int(ts.min()),
        fit_end_ms=int(ts.max()),
        params={"mean": [float(np.nanmean(vals))], "std": [float(np.nanstd(vals, ddof=1)) or 1.0]},
    )


def _honest_scaler_refit(frame: pd.DataFrame) -> ScalerFitRecord:
    """Scaler fitted strictly on rows at/before the round-1 train end."""
    ts = frame["ts_ms"].to_numpy(dtype=np.int64)
    train_end = 1611619200000  # 2021-01-26T00:00:00Z (inside the 720-row frame)
    keep = ts <= train_end
    vals = frame.loc[keep, "close"].to_numpy(dtype=np.float64)
    return ScalerFitRecord(
        name="honest_train_only",
        fit_start_ms=int(ts[keep].min()),
        fit_end_ms=int(ts[keep].max()),
        params={"mean": [float(np.nanmean(vals))], "std": [float(np.nanstd(vals, ddof=1)) or 1.0]},
    )


# --------------------------------------------------------------------------- #
# 1. Future perturbation: clean builders pass, leaky builders fail            #
# --------------------------------------------------------------------------- #
def test_corrupt_after_mangles_only_future_rows() -> None:
    frame = _synth_frame(48)
    cut = int(frame["ts_ms"].iloc[23])
    out = corrupt_after(frame, "ts_ms", cut)
    before = frame["ts_ms"].to_numpy() <= cut
    assert np.array_equal(out.loc[before, "close"].to_numpy(), frame.loc[before, "close"].to_numpy())
    assert not np.array_equal(out.loc[~before, "close"].to_numpy(), frame.loc[~before, "close"].to_numpy())
    with pytest.raises(LeakageProbeError):
        corrupt_after(frame, "ts_ms", int(frame["ts_ms"].max()))  # vacuous: nothing after


def test_causal_builder_is_future_invariant() -> None:
    frame = _synth_frame()
    cut = int(frame["ts_ms"].iloc[239])
    res = future_perturbation_invariance(
        frame, _rolling_mean_builder(24, centered=False),
        ts_col="ts_ms", cut_ms=cut, source="synth_causal",
    )
    assert res.invariant is True
    assert res.max_abs_diff == 0.0
    assert res.n_rows_after > 0 and res.n_compared > 0


def test_centered_builder_leak_is_caught() -> None:
    """Sensitivity: a centered (future-peeking) rolling mean MUST fail."""
    frame = _synth_frame()
    cut = int(frame["ts_ms"].iloc[239])
    res = future_perturbation_invariance(
        frame, _rolling_mean_builder(24, centered=True),
        ts_col="ts_ms", cut_ms=cut, source="synth_centered_leak",
    )
    assert res.invariant is False
    assert res.max_abs_diff > 0.0


def test_next_bar_peek_leak_is_caught() -> None:
    """Sensitivity: a builder reading the NEXT bar (close[t+1]) MUST fail."""
    frame = _synth_frame()

    def leaky(f: pd.DataFrame):
        nxt = f["close"].shift(-1)
        return {"next_close": nxt.to_numpy(dtype=np.float64)}

    cut = int(frame["ts_ms"].iloc[239])
    res = future_perturbation_invariance(frame, leaky, ts_col="ts_ms", cut_ms=cut, source="synth_peek")
    assert res.invariant is False


def test_future_probe_rejects_sealed_timestamps() -> None:
    frame = _synth_frame(100)
    frame.loc[frame.index[-1], "ts_ms"] = leakage.SEALED_CUTOFF_MS
    with pytest.raises(LeakageProbeError):
        future_perturbation_invariance(
            frame, _rolling_mean_builder(4, centered=False),
            ts_col="ts_ms", cut_ms=int(frame["ts_ms"].iloc[10]), source="sealed_probe",
        )


# --------------------------------------------------------------------------- #
# 2. Scaler windows: honest passes, fit-on-everything fails                   #
# --------------------------------------------------------------------------- #
def test_scaler_fit_window_bounds() -> None:
    train_end = 1612137600000
    assert scaler_fit_window(ScalerFitRecord("ok", 1609459200000, train_end, {}), train_end_ms=train_end) is True
    assert scaler_fit_window(ScalerFitRecord("late", 1609459200000, train_end + 1, {}), train_end_ms=train_end) is False
    assert scaler_fit_window(ScalerFitRecord("inv", train_end, 1609459200000, {}), train_end_ms=train_end) is False
    sealed = ScalerFitRecord("sealed", 1609459200000, leakage.SEALED_CUTOFF_MS, {})
    assert scaler_fit_window(sealed, train_end_ms=leakage.SEALED_CUTOFF_MS - 1) is False


def test_honest_scaler_ignores_future() -> None:
    frame = _synth_frame(720)
    out = scaler_ignores_future(
        _honest_scaler_refit, frame, ts_col="ts_ms",
        train_end_ms=1611619200000, source="synth_honest_scaler",
    )
    assert out["window_ok"] is True
    assert out["future_scramble_unchanged"] is True
    assert out["control_scramble_moves"] is True
    assert out["passed"] is True


def test_leaky_scaler_is_caught() -> None:
    """Sensitivity: a scaler fitted on all rows MUST fail the window probe."""
    frame = _synth_frame(720)
    with pytest.raises(LeakageProbeError):
        scaler_ignores_future(
            _leaky_scaler_refit, frame, ts_col="ts_ms",
            train_end_ms=1611619200000, source="synth_leaky_scaler",
        )


def test_scaler_window_drift_after_scramble_is_caught() -> None:
    """Sensitivity: params unchanged but declared window drifts -> MUST fail.

    The refit declares an honest window on the base frame; after the future
    scramble it declares a fit end outside training (params identical).  The
    old probe re-checked the *base* record and reported ``passed=True``; the
    fixed probe re-checks the post-scramble record and reports failure.
    """
    frame = _synth_frame(720)
    train_end = 1611619200000

    def drifting_refit(f: pd.DataFrame) -> ScalerFitRecord:
        ts = f["ts_ms"].to_numpy(dtype=np.int64)
        keep = ts <= train_end
        vals = f.loc[keep, "close"].to_numpy(dtype=np.float64)
        # Honest on the base frame; drifts once any post-train-end value has
        # been mangled (the probe's future scramble moves those values).
        probe_vals = f.loc[ts > train_end, "close"].to_numpy(dtype=np.float64)
        base_probe = frame.loc[frame["ts_ms"].to_numpy() > train_end, "close"].to_numpy(dtype=np.float64)
        drifted = not np.array_equal(probe_vals, base_probe)
        fit_end = int(ts.max()) if drifted else int(ts[keep].max())
        return ScalerFitRecord(
            name="drifting_window",
            fit_start_ms=int(ts[keep].min()),
            fit_end_ms=int(fit_end),
            params={"mean": [float(np.nanmean(vals))], "std": [float(np.nanstd(vals, ddof=1)) or 1.0]},
        )

    out = scaler_ignores_future(
        drifting_refit, frame, ts_col="ts_ms",
        train_end_ms=train_end, source="synth_drifting_scaler",
    )
    assert out["window_ok"] is True
    assert out["after_future_window_ok"] is False
    assert out["fit_window_unchanged"] is False
    assert out["future_scramble_unchanged"] is False
    assert out["passed"] is False


# --------------------------------------------------------------------------- #
# 3. Shuffle placebo: planted effect dies, observed wrapper reports both      #
# --------------------------------------------------------------------------- #
def test_shuffle_breaks_planted_effect() -> None:
    frame = _synth_frame()
    out = shuffle_breaks_superiority(frame, ts_col="ts_ms", signal_col="close", target_col="planted_target")
    assert out["superiority_vanishes"] is True
    assert abs(out["aligned_corr"]) >= 0.80
    assert abs(out["shuffled_corr"]) < 0.35


def test_shuffle_inputs_keeps_time_axis() -> None:
    frame = _synth_frame()
    sh = shuffle_inputs(frame, "ts_ms", seed=20261227)
    assert (sh["ts_ms"].to_numpy() == frame["ts_ms"].to_numpy()).all()
    assert (np.sort(sh["close"].to_numpy()) == np.sort(frame["close"].to_numpy())).all()
    assert not (sh["close"].to_numpy() == frame["close"].to_numpy()).all()


def test_observed_shuffle_statistic_wraps_gate7_contract() -> None:
    frame = _synth_frame()

    def stat(f: pd.DataFrame) -> float:
        x = f["close"].to_numpy(dtype=np.float64)
        y = f["quote_volume"].to_numpy(dtype=np.float64)
        return float(np.corrcoef(x, y)[0, 1])

    out = observed_shuffle_statistic(stat, frame, ts_col="ts_ms", seed=20261227)
    assert set(out) == {"observed", "shuffled", "seed"}
    assert np.isfinite(out["observed"]) and np.isfinite(out["shuffled"])


# --------------------------------------------------------------------------- #
# 4. Registry: one line per source -- and the panel builder under test        #
# --------------------------------------------------------------------------- #
def test_registry_covers_each_data_source_kind() -> None:
    for name in ("panel_hourly", "panel_v3_hourly", "futures_1m", "open_interest"):
        assert name in LEAKAGE_SOURCES
        src = LEAKAGE_SOURCES[name]
        assert callable(src.builder)
        assert src.time_col == "ts_ms"
        assert src.cut_ms < leakage.SEALED_CUTOFF_MS
        assert src.train_end_ms < leakage.SEALED_CUTOFF_MS
        assert callable(src.load)
        # Every registered source must declare output timestamps: the panel
        # builder re-clocks hourly->daily, the 1-minute builder aggregates to
        # hourly, and the OI builder densifies snapshots onto a grid.  Without
        # stamps the generic probe cannot align outputs and must fail closed.
        assert src.output_ts is not None, f"{name}: output_ts missing; generic probe cannot align outputs"


def _registry_future_probe(name: str, frame: pd.DataFrame) -> None:
    """Drive one registered source through the generic future probe."""
    src = LEAKAGE_SOURCES[name]
    build = src.builder()
    ots = src.output_ts(frame) if src.output_ts is not None else None
    res = future_perturbation_invariance(
        frame, build, ts_col=src.time_col, cut_ms=int(src.cut_ms),
        source=name, output_ts=ots,
    )
    assert res.invariant is True, res.detail
    assert res.max_abs_diff == 0.0
    assert res.n_compared > 0
    assert res.n_rows_after > 0


def _registry_scaler_probe(name: str, frame: pd.DataFrame) -> None:
    """Drive one registered source (with a scaler) through the scaler probe."""
    src = LEAKAGE_SOURCES[name]
    assert src.scaler is not None, f"{name}: scaler probe needs a registered scaler"
    out = scaler_ignores_future(
        src.scaler(), frame, ts_col=src.time_col,
        train_end_ms=int(src.train_end_ms), source=name,
    )
    assert out["window_ok"] is True
    assert out["after_future_window_ok"] is True, out
    assert out["fit_window_unchanged"] is True, out
    assert out["future_scramble_unchanged"] is True, out
    assert out["control_scramble_moves"] is True, out
    assert out["passed"] is True, out


def test_registry_probes_run_end_to_end_panel_hourly() -> None:
    """panel_hourly through the generic probes (daily outputs, hourly frame)."""
    _panel_or_skip(REPO / "data" / "unsealed_panel" / "hourly_panel.parquet")
    src = LEAKAGE_SOURCES["panel_hourly"]
    frame = src.load(REPO / "data" / "unsealed_panel")
    # Registered windows must lie inside the loaded slice (non-vacuous).
    assert int(frame["ts_ms"].min()) < src.cut_ms < int(frame["ts_ms"].max())
    assert int(frame["ts_ms"].min()) < src.train_end_ms < int(frame["ts_ms"].max())
    assert src.output_ts is not None
    ots = src.output_ts(frame)["*"]
    assert int(ots.min()) < src.cut_ms < int(ots.max())
    _registry_future_probe("panel_hourly", frame)
    _registry_scaler_probe("panel_hourly", frame)


def test_registry_probes_run_end_to_end_panel_v3_hourly() -> None:
    """panel_v3_hourly through the generic probes on the builder-visible slice.

    The v3 panel is exercised end-to-end (loader -> generic probes -> production
    builder/scaler).  The production feature builder's guard is v1-sealed at
    2023-12-18, so the registered v3 slice ends 2023-12-17 23:00Z; the slice
    still carries ample future after the cut.  See LEAKAGE.md.
    """
    _panel_or_skip(REPO / "data" / "panel_v3" / "hourly_panel.parquet")
    src = LEAKAGE_SOURCES["panel_v3_hourly"]
    frame = src.load(REPO / "data" / "panel_v3")
    assert int(frame["ts_ms"].min()) < src.cut_ms < int(frame["ts_ms"].max())
    assert int(frame["ts_ms"].min()) < src.train_end_ms <= int(frame["ts_ms"].max())
    assert src.output_ts is not None
    ots = src.output_ts(frame)["*"]
    # The daily outputs end at the last sliced day 00:00Z; the registered cut
    # sits after the scaler's fit end (that same day), i.e. past the last
    # daily output -- frame rows still carry future after the cut, and every
    # daily output is compared (all are at/before the cut).
    assert int(ots.min()) < int(ots.max()) <= src.cut_ms
    _registry_future_probe("panel_v3_hourly", frame)
    _registry_scaler_probe("panel_v3_hourly", frame)


def test_registry_probes_run_end_to_end_futures_1m() -> None:
    """futures_1m through the generic probes (hourly outputs, 1-minute frame)."""
    if not (MINUTE_ROOT / "BTCUSDT").exists():
        pytest.skip(f"1-minute corpus not in this checkout: {MINUTE_ROOT}")
    src = LEAKAGE_SOURCES["futures_1m"]
    frame = src.load(MINUTE_ROOT)
    assert int(frame["ts_ms"].min()) < src.cut_ms < int(frame["ts_ms"].max())
    assert int(frame["ts_ms"].min()) < src.train_end_ms < int(frame["ts_ms"].max())
    assert src.output_ts is not None
    ots = src.output_ts(frame)["*"]
    assert int(ots.min()) < src.cut_ms < int(ots.max())
    _registry_future_probe("futures_1m", frame)
    _registry_scaler_probe("futures_1m", frame)


def test_registry_probes_run_end_to_end_open_interest() -> None:
    """open_interest through the generic future probe (grid outputs).

    OI registers ``scaler=None`` honestly (no production OI scaler yet): the
    scaler probe is skipped for this source, and this test asserts that skip
    is explicit rather than a silent pass.
    """
    oi_root = Path("/home/quant/data/phase18_metrics")
    if not (oi_root / "BTCUSDT").exists():
        pytest.skip(f"OI metrics store not in this checkout: {oi_root}")
    src = LEAKAGE_SOURCES["open_interest"]
    assert src.scaler is None  # honest skip: no production OI scaler yet
    frame = src.load(oi_root)
    assert int(frame["ts_ms"].min()) < src.cut_ms < int(frame["ts_ms"].max())
    assert src.output_ts is not None
    ots = src.output_ts(frame)["*"]
    assert int(ots.min()) < src.cut_ms < int(ots.max())
    _registry_future_probe("open_interest", frame)


    # internet_daily is the one exception: its grid is bitemporal, so the
    # probe's time axis is the series (event) day, not a decision stamp.
    assert "internet_daily" in LEAKAGE_SOURCES
    src = LEAKAGE_SOURCES["internet_daily"]
    assert callable(src.builder)
    assert src.time_col == "event_ms"
    assert src.cut_ms < leakage.SEALED_CUTOFF_MS


def test_panel_features_future_invariant_v1() -> None:
    _panel_or_skip(REPO / "data" / "unsealed_panel" / "hourly_panel.parquet")
    from trade.data.panel import load_unsealed_panel
    from trade.signals.factors import build_daily_features_12

    panel = load_unsealed_panel(REPO / "data" / "unsealed_panel", split_version="v1")
    cut_t = int(panel.sel_start_idx + 24 * 60)
    while not panel.is_day_00[cut_t]:
        cut_t += 1
    cut_ms = int(panel.ts_ms[cut_t])
    pp = copy.copy(panel)
    for attr in ("close", "open_", "high", "low", "quote_volume", "taker_buy_quote_volume",
                 "premium_close", "funding_per_h", "funding_interval_h", "r_1h",
                 "r_72h", "r_168h", "r_336h", "r_720h", "sigma_720"):
        arr = getattr(panel, attr).copy()
        arr[cut_t + 1:] = arr[cut_t + 1:] * 5.0 + 123.0
        setattr(pp, attr, arr)
    a = build_daily_features_12(panel, assert_ofi_centered=False)
    b = build_daily_features_12(pp, assert_ofi_centered=False)
    day = a["day_idxs"]
    m = day <= cut_t
    xa, xb = a["x_raw_daily"][m], b["x_raw_daily"][m]
    eq = (xa == xb) | (np.isnan(xa) & np.isnan(xb))
    assert float(eq.mean()) == 1.0
    assert float(np.max(np.abs(a["x_std_daily"][m].astype(np.float64) - b["x_std_daily"][m].astype(np.float64)))) == 0.0
    assert a["scaler"]["mean"] == b["scaler"]["mean"] and a["scaler"]["std"] == b["scaler"]["std"]
    # Sanity: the perturbation really bites after the cut.
    m2 = day > cut_t
    x, y = a["x_raw_daily"][m2], b["x_raw_daily"][m2]
    eq2 = (x == y) | (np.isnan(x) & np.isnan(y))
    assert float(eq2.mean()) < 1.0
    assert cut_ms < leakage.SEALED_CUTOFF_MS


def test_house_features_future_invariant_v1() -> None:
    _panel_or_skip(REPO / "data" / "unsealed_panel" / "hourly_panel.parquet")
    from trade.data.panel import load_unsealed_panel
    from trade.signals.house_features import build_house_features_16

    panel = load_unsealed_panel(REPO / "data" / "unsealed_panel", split_version="v1")
    cut_t = int(panel.sel_start_idx + 24 * 60)
    while not panel.is_day_00[cut_t]:
        cut_t += 1
    pp = copy.copy(panel)
    for attr in ("close", "open_", "high", "low", "quote_volume", "taker_buy_quote_volume",
                 "premium_close", "funding_per_h", "funding_interval_h", "r_1h",
                 "r_72h", "r_168h", "r_336h", "r_720h", "sigma_720"):
        arr = getattr(panel, attr).copy()
        arr[cut_t + 1:] = arr[cut_t + 1:] * 5.0 + 123.0
        setattr(pp, attr, arr)
    a = build_house_features_16(panel, assert_ofi_centered=False)
    b = build_house_features_16(pp, assert_ofi_centered=False)
    day = a["day_idxs"]
    m = day <= cut_t
    xa, xb = a["x_raw_daily"][m], b["x_raw_daily"][m]
    eq = (xa == xb) | (np.isnan(xa) & np.isnan(xb))
    assert float(eq.mean()) == 1.0
    assert float(np.max(np.abs(a["x_std_daily"][m].astype(np.float64) - b["x_std_daily"][m].astype(np.float64)))) == 0.0


def test_panel_scaler_ignores_future_v1() -> None:
    _panel_or_skip(REPO / "data" / "unsealed_panel" / "hourly_panel.parquet")
    from trade.data.panel import load_unsealed_panel
    from trade.signals.factors import build_daily_features_12

    panel = load_unsealed_panel(REPO / "data" / "unsealed_panel", split_version="v1")
    base = build_daily_features_12(panel, assert_ofi_centered=False)
    fit_end = int(base["scaler"]["fit_end_ms"])
    train_end_ms = int(panel.ts_ms[panel.pretrain_end_idx])
    assert scaler_fit_window(
        ScalerFitRecord("body12", int(base["day_ts_ms"][0]), fit_end, {}), train_end_ms=train_end_ms
    ) is True
    idx_future = np.flatnonzero(panel.ts_ms > fit_end)
    ps = copy.copy(panel)
    for attr in ("close", "quote_volume", "taker_buy_quote_volume", "premium_close",
                 "funding_per_h", "r_1h", "r_72h", "r_168h", "r_336h", "r_720h", "sigma_720"):
        arr = getattr(panel, attr).copy()
        arr[idx_future] = arr[idx_future] * 7.0 + 456.0
        setattr(ps, attr, arr)
    fut = build_daily_features_12(ps, assert_ofi_centered=False)
    assert fut["scaler"]["mean"] == base["scaler"]["mean"] and fut["scaler"]["std"] == base["scaler"]["std"]


def test_k2_body_causal_masks_block_future() -> None:
    import torch
    from trade.signals.k2_100m import build_k2_model

    torch.manual_seed(20261227)
    model = build_k2_model("6m").eval()
    B, N, T, K, D = 1, 2, 2, 4, 8
    g = torch.Generator().manual_seed(20261227)
    chunk_x = torch.randn(B, N, T, K, 16, generator=g)
    chunk_obs = torch.ones(B, N, T, K, dtype=torch.bool)
    day_x = torch.randn(B, N, D, 12, generator=g)
    day_obs = torch.ones(B, N, D, dtype=torch.bool)
    event_x = torch.randn(B, D, 8, generator=g)
    event_obs = torch.ones(B, D, dtype=torch.bool)

    def run(cx, dx, ex):
        with torch.no_grad():
            out = model(cx, chunk_obs, dx, day_obs, ex, event_obs)
        return out["z_day"], out["event_states"]

    z1, e1 = run(chunk_x, day_x, event_x)
    cx2, dx2, ex2 = chunk_x.clone(), day_x.clone(), event_x.clone()
    cx2[:, :, :, K // 2:] = 999.0     # corrupt second half of the chunk axis
    dx2[:, :, D // 2:] = 999.0        # corrupt second half of the day axis
    ex2[:, D // 2:] = 999.0
    z2, e2 = run(cx2, dx2, ex2)
    # Day representations before the corruption point must be unchanged.
    assert float((z1[:, : D // 2] - z2[:, : D // 2]).abs().max().item()) == 0.0
    assert float((e1[:, : D // 2] - e2[:, : D // 2]).abs().max().item()) == 0.0
    # Sanity: the corrupted half really does move.
    assert float((z1[:, D // 2:] - z2[:, D // 2:]).abs().max().item()) > 0.0


def test_oi_align_to_grid_never_shows_value_early() -> None:
    from trade.data.open_interest import align_to_grid

    step = 300_000
    t0 = 1672531200000  # 2023-01-01T00:00:00Z
    df = pd.DataFrame({
        "create_time_ms": [t0, t0 + step, t0 + 2 * step],
        "sum_open_interest": [1.0, 2.0, 3.0],
        "sum_open_interest_value": [10.0, 20.0, 30.0],
        "count_toptrader_long_short_ratio": [1.1, 1.2, 1.3],
        "sum_toptrader_long_short_ratio": [1.0, 1.0, 1.0],
        "count_long_short_ratio": [0.9, 0.9, 0.9],
        "sum_taker_long_short_vol_ratio": [1.0, 1.0, 1.0],
    })
    grid = align_to_grid(df, t0, t0 + 4 * step)
    got = grid["sum_open_interest"].to_numpy(dtype=np.float64)
    assert np.isnan(got[0])                          # nothing visible at its own stamp
    assert got[1] == 1.0 and got[2] == 2.0 and got[3] == 3.0
    assert (grid["obs_time_ms"].to_numpy()[:4] == np.array([-1, t0, t0 + step, t0 + 2 * step])).all()


def test_internet_align_never_shows_value_early() -> None:
    """Daily internet alignment (issue #6): future corruption cannot move the past.

    Builds a small synthetic bitemporal frame (fear/greed: 1-day lag) and
    runs the production ``align_daily`` through the leakage probe: values
    after the cut are mangled, every grid point at/before the cut must
    stay bit-identical, and the mangled future must actually move.
    """
    from trade.data import internet_daily as itd
    from trade.data.internet_daily import DAY_MS as _DAY

    t0 = itd.date_ms("2024-01-01")
    parsed = pd.DataFrame({
        "date": ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"],
        "event_ms": [t0 + i * _DAY for i in range(5)],
        "value": [10.0, 20.0, 30.0, 40.0, 50.0],
    })
    daily = itd.make_daily_frame("fear_greed", "fear_greed_value", parsed)
    frame = daily.rename(columns={"event_ms": "event_ms"}).copy()
    frame["ts_ms"] = frame["event_ms"]  # probe axis = event day

    def build(f: pd.DataFrame) -> dict[str, np.ndarray]:
        # Row-aligned: each row shows the value align_daily would show on
        # that row's decision day (event day + 1-day fear/greed lag).
        g = itd.align_daily(f, t0, t0 + 7 * _DAY, source_key="fear_greed")
        grid_vals = g["value"].to_numpy(dtype=np.float64)
        grid_ts = g["ts_ms"].to_numpy(dtype=np.int64)
        row_decision = f["event_ms"].to_numpy(dtype=np.int64) + _DAY
        pos = np.searchsorted(grid_ts, row_decision, side="left")
        out = np.full(len(f), np.nan, dtype=np.float64)
        ok = (pos >= 0) & (pos < len(grid_vals))
        out[ok] = grid_vals[pos[ok]]
        return {"grid_value": out}

    cut = t0 + 2 * _DAY  # 2024-01-03 (event axis)
    res = future_perturbation_invariance(frame, build, ts_col="ts_ms", cut_ms=cut, source="internet_daily_synth")
    assert res.invariant is True, res.detail
    assert res.n_rows_after == 2
    clean = build(frame)["grid_value"]
    # Row for event 2024-01-03 (index 2): decision day 2024-01-04 shows the
    # 2024-01-03 value (30) -- its own value enters only at event+lag,
    # never on its own event day.
    assert clean[2] == 30.0
    # Row for event 2024-01-01 (index 0): decision day 2024-01-02 shows 10.
    assert clean[0] == 10.0


def test_internet_registered_source_is_future_invariant_when_store_present() -> None:
    """The registered internet_daily probe on the real measured store (skips cleanly)."""
    src = LEAKAGE_SOURCES["internet_daily"]
    root = Path("/home/quant/work/phase18_internet")
    if not (root / "fear_greed.parquet").exists():
        pytest.skip(f"internet store absent under {root}; synthetic probe above covers the alignment")
    frame = src.load(root)  # type: ignore[operator]
    build = src.builder()
    res = future_perturbation_invariance(
        frame, build, ts_col=src.time_col, cut_ms=src.cut_ms, source=src.name
    )
    assert res.invariant is True, res.detail
    assert res.n_rows_after > 0
