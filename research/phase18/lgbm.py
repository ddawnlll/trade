"""Issue #9: same-data LightGBM comparator for Phase 18 (``research/phase18/lgbm.py``).

Task (see ``research/phase18/DESIGN.md`` section 6, gate 6, and issue #9):
    * Extract daily summaries from the SAME inputs the K2 body sees: 1-minute
      futures bars (issue #3 corpus) aggregated to causal daily features,
      plus the panel's daily features, plus funding -- and, in the OI branch,
      the 5-minute open-interest / long-short archive (issue #5) aligned with
      the publication lag of issue #5.
    * Train LightGBM regressors on those daily summaries and run them through
      the SAME decision layer, engine and costs as the frozen K1 v2 baseline
      (``k1v2_adaptive_carry_2x``, 10,000 USDT, ``top30_pit``): the engine's
      vol-norm sizing, net-beta cap, no-trade buffer, exec slicing, stop/CPPI
      stack, rounding and cost model are all reused unchanged -- only the
      *signal* fed to the engine differs.  That makes the comparison honest:
      the only thing being measured is "same data, simple model" vs K1 v2
      (and, later, vs K2 in gate 6).
    * Run it across the three frozen exam rounds (``exam.ROUNDS``: expanding
      train, 7-day gap, one test year each), inner hyperparameter selection
      on the last 6 months of each training window only, and compare OPEN vs
      CLOSED open-interest features.

Design choices (locked here, before any test year is touched by fitting)
------------------------------------------------------------------------
* Target: next-day risk-adjusted forward return,
  ``y = log(close_{t+1}/close_t) / sigma_720(t)`` -- raw-dollar targets would
  let a handful of volatile coins dominate the loss.  The prediction is
  mapped back to a signal in [-1, 1] through a strike/dead-band exactly like
  the Phase 11 house LightGBM (``train_house_lgbm_seed``): predict an EV pair
  (long/short) only in the sense that ``pred`` keeps its sign; the signal is
  ``tanh``-free: ``sig = clip(pred / scale, -1, 1)`` with a dead band
  ``|pred| < thr -> 0``, both tuned on the inner validation window only.
  Sigma and vol-norm sizing stay in the engine (``vol_norm_weights``), so the
  LightGBM head never sees leverage -- same contract as K2's decision layer.
* Features are strictly causal at the daily 00:00Z decision point.  A daily
  summary of calendar day ``d`` -- whether built from the 1-minute corpus
  (bars with ``open_time`` in ``[d*DAY_MS, (d+1)*DAY_MS)``) or from the OI
  archive -- is attached to the decision at the FOLLOWING 00:00Z (``d+1``),
  never to day ``d`` itself: the day-``d`` 00:00Z decision cannot see day
  ``d``'s bars or snapshots.  Panel features sampled at bar ``t`` already
  obey this (production builders are causal at ``t``).  Funding/OI features
  obey the same rule, OI additionally with the 5-minute publication lag of
  issue #5.  (Measured guard: same-day attachment gave ``m1_log_ret``
  corr 0.83 with the next-day label; the +1 attachment drops it to ~0.05;
  see ``tests/test_phase18_lgbm.py`` attachment tests.)
* Labels need a 1-day forward window, so training rows end one day before
  the round's train end (the 7-day gap already covers this; the effective
  fit window is still inside training).
* One model per round.  No coin identity feature: symbol is never a column,
  so the model cannot memorise "SOL rises".
* Seeds: MODEL_SEEDS (11, 12, 13) from the exam harness, used for the
  LightGBM ``random_state`` and the subsample/colsample draws.  Per-seed
  LightGBM predictions are averaged before the engine (mirrors the exam's
  seed-mean primary series).

OI branch (open vs closed)
--------------------------
``use_oi=False`` (closed): no OI column is ever built.
``use_oi=True`` (open): daily OI summaries are built from the issue #5 store
(``/home/quant/data/phase18_metrics``, lossless float64 parquet per
symbol-month) **through ``trade.data.open_interest.align_to_grid`` with the
default 300 s publication lag**, so a snapshot stamped ``c`` is only visible
at ``c + 300 s``.  Missing slots stay NaN (never 0, never filled); the
feature matrix carries NaN and LightGBM handles it natively (missing goes
to the default branch per split).  A daily OI summary exists only if at
least ``OI_MIN_SLOTS`` lag-visible snapshots fall inside the day window.

Seal: every timestamp that enters this module is checked against
``2025-01-01T00:00:00Z``; anything at/after it raises.  Research only: no
orders, no keys, no network (the 1-minute corpus and OI store are read from
disk; downloads are rebuildable with the issue #3/#5 scripts).

Trial ledger: every ``run_round`` call is ONE trial and is recorded in the
run's JSON output (``n_trials`` per round + cumulative), so the count can be
transcribed into ``research/phase18/trial_ledger.md``.
"""

from __future__ import annotations

import gc
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from trade.data.open_interest import VALUE_COLUMNS as OI_VALUE_COLUMNS
from trade.data.open_interest import align_to_grid, month_bounds_ms, read_month
from trade.data.splits import HOUR_MS, to_utc_ms
from trade.signals.base import SignalOutput


def _trim() -> None:
    """Return freed heap pages to the OS (``malloc_trim``).

    The ``_rolling_epoch_mean_std`` helper allocates several (T, N) float64
    temporaries per call; NumPy's default allocator returns small blocks to
    its own pool, so freed buffers stay resident (RSS) even after ``del`` +
    ``gc.collect`` -- on a 12 GB shared box this turns the ~20 rolling calls
    of ``build_panel_daily_features`` into a phantom ~1.5 GB ratchet that
    OOM-kills the process (rc=-9).  ``malloc_trim`` after each block frees
    the top-of-heap pages; it changes NO values -- pure liveness hygiene,
    exactly like the existing ``del`` discipline in this function.
    """
    try:
        import ctypes

        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:  # pragma: no cover - non-glibc / restricted envs
        pass

# --------------------------------------------------------------------------- #
# Locked constants (design-time, before fitting -- see module docstring)
# --------------------------------------------------------------------------- #
SEALED_CUTOFF_MS: int = 1735689600000  # 2025-01-01T00:00:00Z
DAY_MS: int = 86_400_000
MINUTES_PER_DAY: int = 1440

#: Minimum lag-visible 5-minute snapshots inside a day for a daily OI summary
#: to exist (below this the features are NaN -- "no data", never zero-filled).
OI_MIN_SLOTS: int = 12

#: Forward label horizon in days (decision at day d -> label uses close d+1).
LABEL_HORIZON_DAYS: int = 1

#: LightGBM hyper-parameters (fixed a priori; the only tuned quantities are
#: the dead-band threshold and signal scale, chosen on the inner window).
LGBM_PARAMS: dict[str, Any] = {
    "n_estimators": 400,
    "learning_rate": 0.03,
    "num_leaves": 31,
    "max_depth": -1,
    "min_child_samples": 100,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_alpha": 1.0,
    "reg_lambda": 5.0,
    "verbose": -1,
    "n_jobs": 2,
}
EARLY_STOPPING_ROUNDS: int = 50

#: Dead-band / scale search grids (inner validation window ONLY).
THRESH_GRID: tuple[float, ...] = (0.0, 0.05, 0.10, 0.15, 0.20)
SCALE_GRID: tuple[float, ...] = (0.05, 0.10, 0.20, 0.40)

#: Daily-summary feature names from the 1-minute corpus (all causal at 00:00Z).
MINUTE_DAILY_FEATURES: tuple[str, ...] = (
    "m1_log_ret",
    "m1_rv",
    "m1_log_quote_vol",
    "m1_trades_log",
    "m1_taker_buy_ratio",
    "m1_range",
    "m1_close_mom_7d",
    "m1_vol_spike",
    "m1_minute_ret_std",
    "m1_max_minute_abs_ret",
    "m1_intraday_skew",
    "m1_n_minutes_log",
)

#: Daily OI features built through the lagged 5-minute grid.
OI_DAILY_FEATURES: tuple[str, ...] = (
    "oi_log_sum_oi_value",
    "oi_change_1d",
    "oi_log_sum_oi",
    "oi_toptrader_ls_mean",
    "oi_count_ls_mean",
    "oi_taker_ls_mean",
    "oi_slots_log",
)

#: Test years / seeds frozen by the exam harness.
TEST_YEARS: tuple[int, ...] = (2022, 2023, 2024)
MODEL_SEEDS: tuple[int, ...] = (11, 12, 13)


def _assert_before_seal(ts_ms: Any, context: str) -> np.ndarray:
    arr = np.asarray(ts_ms, dtype=np.int64)
    if arr.size == 0:
        raise ValueError(f"empty timestamps passed to {context}")
    if int(arr.max()) >= SEALED_CUTOFF_MS:
        raise RuntimeError(
            f"{context}: max timestamp reaches 2025-01-01 (sealed); refused"
        )
    return arr


# --------------------------------------------------------------------------- #
# 1. Daily summaries from the 1-minute corpus (issue #3)
# --------------------------------------------------------------------------- #
def _aggregate_1m_day(frame: pd.DataFrame) -> dict[str, float]:
    """Causal daily summaries of one (symbol, UTC day) 1-minute frame.

    ``frame`` must contain only minutes of that UTC day (the caller slices by
    day).  Returns NaN for a summary that cannot be computed (too few
    minutes) -- never a fabricated zero.
    """
    n = len(frame)
    out = {name: float("nan") for name in MINUTE_DAILY_FEATURES}
    if n < 60:  # need a minimum intraday sample for any summary to be honest
        return out
    o = frame["open"].to_numpy(dtype=np.float64)
    h = frame["high"].to_numpy(dtype=np.float64)
    l = frame["low"].to_numpy(dtype=np.float64)
    c = frame["close"].to_numpy(dtype=np.float64)
    v = frame["volume"].to_numpy(dtype=np.float64)
    qv = frame["quote_volume"].to_numpy(dtype=np.float64)
    tr = frame["trades"].to_numpy(dtype=np.float64)
    tbv = frame["taker_buy_volume"].to_numpy(dtype=np.float64)
    tbqv = frame["taker_buy_quote_volume"].to_numpy(dtype=np.float64)

    ok = np.isfinite(c) & (c > 0.0) & np.isfinite(o) & (o > 0.0)
    if int(ok.sum()) < 60:
        return out
    c_ok = c[ok]
    log_ret = math.log(float(c_ok[-1]) / float(c_ok[0]))
    minute_rets = np.diff(np.log(c_ok))
    out["m1_log_ret"] = log_ret
    out["m1_rv"] = float(np.sqrt(np.sum(minute_rets**2))) if minute_rets.size else float("nan")
    out["m1_log_quote_vol"] = float(np.log1p(np.nansum(qv)))
    out["m1_trades_log"] = float(np.log1p(np.nansum(tr)))
    tb_ratio = float(np.nansum(tbv) / np.nansum(v)) if np.nansum(v) > 0 else float("nan")
    out["m1_taker_buy_ratio"] = tb_ratio
    hi = float(np.nanmax(h)) if np.isfinite(h).any() else float("nan")
    lo = float(np.nanmin(l)) if np.isfinite(l).any() else float("nan")
    out["m1_range"] = math.log(hi / lo) if (hi > 0 and lo > 0) else float("nan")
    out["m1_minute_ret_std"] = float(np.std(minute_rets)) if minute_rets.size > 1 else float("nan")
    out["m1_max_minute_abs_ret"] = float(np.max(np.abs(minute_rets))) if minute_rets.size else float("nan")
    if minute_rets.size > 2:
        m = float(np.mean(minute_rets))
        s = float(np.std(minute_rets))
        out["m1_intraday_skew"] = (
            float(np.mean(((minute_rets - m) / s) ** 3)) if s > 0 else float("nan")
        )
    out["m1_n_minutes_log"] = float(np.log(float(n)))
    # m1_close_mom_7d / m1_vol_spike need history; filled by build_daily_minute_features.
    return out


def read_1m_month(root: Path, symbol: str, ym: str) -> pd.DataFrame:
    """Read one symbol-month 1-minute parquet (issue #3 store layout)."""
    path = Path(root) / symbol / f"{symbol}-1m-{ym}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"no 1-minute month file: {path}")
    return pd.read_parquet(path)


def build_daily_minute_features(
    root: Path,
    symbols: Sequence[str],
    day_ids: np.ndarray,
    *,
    max_workers: int = 2,
) -> tuple[np.ndarray, list[str]]:
    """Daily 1-minute summaries aligned to ``day_ids`` (UTC epoch days).

    Returns ``(x, symbols)`` with ``x`` of shape ``(len(day_ids), len(symbols),
    len(MINUTE_DAILY_FEATURES))`` float64, NaN where a (symbol, day) summary
    does not exist (never zero-filled).  ``m1_close_mom_7d`` (7-day log-return
    momentum from daily closes) and ``m1_vol_spike`` (log ratio of today's
    quote volume to its trailing 7-day mean) are causal trailing features
    computed from the same daily frame.

    ATTACHMENT (causality-critical): the summary of UTC day ``d`` -- all
    1-minute bars with ``open_time`` in ``[d*DAY_MS, (d+1)*DAY_MS)`` -- is
    attached to decision day ``d+1`` (the following 00:00Z), exactly like the
    panel features (``build_panel_daily_features`` returns the bar at
    ``d`` 00:00Z, which by construction only saw data <= that instant).
    Attaching day ``d``'s summary to decision ``d`` would let the model see
    the whole of day ``d`` at its 00:00Z open -- a one-day look-ahead leak
    (measured 2026-12-28: same-day ``m1_log_ret`` corr 0.83 with the
    next-day label).  Day ``max(day_ids)``'s summary is dropped (it would
    attach past the cube).
    """
    day_ids = np.asarray(day_ids, dtype=np.int64)
    _assert_before_seal(
        (day_ids.max() + 1) * DAY_MS - 1, "build_daily_minute_features"
    )
    n_days = len(day_ids)
    n_sym = len(symbols)
    n_feat = len(MINUTE_DAILY_FEATURES)
    feat_idx = {name: i for i, name in enumerate(MINUTE_DAILY_FEATURES)}
    x = np.full((n_days, n_sym, n_feat), np.nan, dtype=np.float64)

    day_set = set(int(d) for d in day_ids)
    months_needed = sorted(
        {
            pd.Timestamp(int(d) * DAY_MS, unit="ms", tz="UTC").strftime("%Y-%m")
            for d in day_ids
        }
    )

    def _one_symbol(si: int, symbol: str) -> None:
        parts: list[pd.DataFrame] = []
        for ym in months_needed:
            try:
                parts.append(read_1m_month(root, symbol, ym))
            except FileNotFoundError:
                continue
        if not parts:
            return
        df = pd.concat(parts, ignore_index=True)
        ot = df["open_time_ms"].to_numpy(dtype=np.int64)
        _assert_before_seal(ot, f"1m[{symbol}]")
        df = df.sort_values("open_time_ms", kind="mergesort").reset_index(drop=True)
        didx = (df["open_time_ms"].to_numpy(dtype=np.int64) // DAY_MS).astype(np.int64)
        day_pos = {int(d): i for i, d in enumerate(day_ids)}
        # group slices (minutes are time-sorted, so groups are contiguous)
        starts = np.flatnonzero(np.r_[True, didx[1:] != didx[:-1]])
        ends = np.r_[starts[1:], len(didx)]
        closes = np.full(n_days, np.nan, dtype=np.float64)
        qvols = np.full(n_days, np.nan, dtype=np.float64)
        for s, e in zip(starts, ends):
            d = int(didx[s])
            # ATTACHMENT: day d's summary is visible at decision day d+1.
            if (d + 1) not in day_pos:
                continue
            di = day_pos[d + 1]
            grp = df.iloc[int(s):int(e)]
            summ = _aggregate_1m_day(grp)
            for name, val in summ.items():
                x[di, si, feat_idx[name]] = val
            c_ok = grp["close"].to_numpy(dtype=np.float64)
            c_ok = c_ok[np.isfinite(c_ok) & (c_ok > 0.0)]
            if c_ok.size:
                closes[di] = float(c_ok[-1])
            qv = grp["quote_volume"].to_numpy(dtype=np.float64)
            if np.isfinite(qv).any():
                qvols[di] = float(np.nansum(qv))
        # causal trailing features from daily closes / quote volumes
        for di in range(n_days):
            if di >= 7 and np.isfinite(closes[di]) and np.isfinite(closes[di - 7]) and closes[di - 7] > 0:
                x[di, si, feat_idx["m1_close_mom_7d"]] = math.log(closes[di] / closes[di - 7])
            if di >= 7 and np.isfinite(qvols[di]):
                win = qvols[max(0, di - 7):di]
                win = win[np.isfinite(win)]
                if win.size >= 3 and float(np.mean(win)) > 0:
                    x[di, si, feat_idx["m1_vol_spike"]] = math.log(
                        (qvols[di] + 1.0) / (float(np.mean(win)) + 1.0)
                    )

    with ThreadPoolExecutor(max_workers=max(1, int(max_workers))) as ex:
        futs = [ex.submit(_one_symbol, si, sym) for si, sym in enumerate(symbols)]
        for f in futs:
            f.result()  # propagate errors fail-loud
    return x, list(symbols)


# --------------------------------------------------------------------------- #
# 2. Daily OI summaries through the publication-lag grid (issue #5)
# --------------------------------------------------------------------------- #
def build_daily_oi_features(
    root: Path,
    symbols: Sequence[str],
    day_ids: np.ndarray,
    *,
    max_workers: int = 2,
) -> tuple[np.ndarray, list[str]]:
    """Daily OI summaries from the issue #5 store, publication-lag aligned.

    For each decision day ``d`` the visible window is
    ``[(d-1)*DAY_MS, d*DAY_MS)`` on the 5-minute decision grid --
    i.e. the summary of calendar day ``d-1`` (lag-visible snapshots) is
    attached to the ``d`` 00:00Z decision, exactly like the minute cube.
    ``align_to_grid`` shows at grid time ``t`` only the snapshot stamped
    ``t - 300 s``, so a daily summary can never see a snapshot stamped
    inside its own window later than the grid time (and never its own
    stamp).  Summaries require >= ``OI_MIN_SLOTS`` visible slots; otherwise
    NaN.  ``oi_change_1d`` is the log change of mean ``sum_open_interest_value``
    vs the previous day (NaN if either day is missing).

    ATTACHMENT (causality-critical): attaching calendar day ``d``'s OI
    summary to decision day ``d`` would show the 00:00Z decision snapshots
    stamped later on day ``d`` -- a same-window look-ahead, 300 s lag not
   withstanding.  The summary is therefore attached one day later, like
    the minute cube (see ``build_daily_minute_features``).
    """
    day_ids = np.asarray(day_ids, dtype=np.int64)
    _assert_before_seal((day_ids.max() + 1) * DAY_MS - 1, "build_daily_oi_features")
    n_days = len(day_ids)
    xi = {name: i for i, name in enumerate(OI_DAILY_FEATURES)}
    x = np.full((n_days, len(symbols), len(OI_DAILY_FEATURES)), np.nan, dtype=np.float64)
    months_needed = sorted(
        {
            pd.Timestamp(int(d) * DAY_MS, unit="ms", tz="UTC").strftime("%Y-%m")
            for d in day_ids
        }
    )
    # previous-month window start so align_to_grid can lag across midnight
    first_day_ms = int(day_ids.min()) * DAY_MS

    def _one_symbol(si: int, symbol: str) -> None:
        parts: list[pd.DataFrame] = []
        for ym in months_needed:
            try:
                parts.append(read_month(root, symbol, ym))
            except FileNotFoundError:
                continue
        if not parts:
            return
        df = pd.concat(parts, ignore_index=True)
        if len(df) == 0:
            return
        _assert_before_seal(df["create_time_ms"].to_numpy(dtype=np.int64), f"oi[{symbol}]")
        lo_ms, hi_ms = month_bounds_ms(months_needed[0])
        # Calendar day (min(day_ids)-1) so the first decision day still gets
        # its (causal) previous-day summary; ATTACHMENT shifts by +1 below.
        start_ms = max(lo_ms, first_day_ms - DAY_MS)
        end_ms = int(day_ids.max() + 1) * DAY_MS
        if end_ms > SEALED_CUTOFF_MS:
            raise RuntimeError("OI window reaches the sealed cutoff")
        grid = align_to_grid(df, start_ms, end_ms)
        gts = grid["ts_ms"].to_numpy(dtype=np.int64)
        gday = (gts // DAY_MS).astype(np.int64)
        day_pos = {int(d): i for i, d in enumerate(day_ids)}
        # Calendar-day summaries first (indexed by calendar day), then the
        # +1 attachment to decision days: decision d sees calendar day d-1.
        cal_mean_val: dict[int, float] = {}
        cal_summaries: dict[int, dict[str, float]] = {}
        for d in sorted({int(v) for v in gday.tolist()}):
            dec = day_pos.get(d + 1)  # ATTACHMENT: day d -> decision d+1
            if dec is None:
                continue
            sub = grid.loc[gday == d]
            finite_val = sub["sum_open_interest_value"].to_numpy(dtype=np.float64)
            finite_val = finite_val[np.isfinite(finite_val) & (finite_val > 0.0)]
            n_slots = int(np.isfinite(sub["sum_open_interest_value"].to_numpy(dtype=np.float64)).sum())
            summ: dict[str, float] = {"oi_slots_log": float(np.log1p(float(n_slots)))}
            if n_slots >= OI_MIN_SLOTS and finite_val.size:
                cal_mean_val[d] = float(np.mean(finite_val))
                summ["oi_log_sum_oi_value"] = float(np.log(float(np.mean(finite_val))))
                soi = sub["sum_open_interest"].to_numpy(dtype=np.float64)
                soi = soi[np.isfinite(soi) & (soi > 0.0)]
                if soi.size:
                    summ["oi_log_sum_oi"] = float(np.log(float(np.mean(soi))))
                for col, name in (
                    ("count_toptrader_long_short_ratio", "oi_toptrader_ls_mean"),
                    ("count_long_short_ratio", "oi_count_ls_mean"),
                    ("sum_taker_long_short_vol_ratio", "oi_taker_ls_mean"),
                ):
                    vals = sub[col].to_numpy(dtype=np.float64)
                    vals = vals[np.isfinite(vals)]
                    if vals.size:
                        summ[name] = float(np.mean(vals))
            cal_summaries[d] = summ
        for d, summ in cal_summaries.items():
            dec = day_pos[d + 1]
            for name, val in summ.items():
                x[dec, si, xi[name]] = val
        for d in sorted(cal_mean_val):
            dec = day_pos[d + 1]
            prev = cal_mean_val.get(d - 1)
            if prev is not None and prev > 0 and cal_mean_val[d] > 0:
                x[dec, si, xi["oi_change_1d"]] = float(
                    math.log(cal_mean_val[d] / prev)
                )

    with ThreadPoolExecutor(max_workers=max(1, int(max_workers))) as ex:
        futs = [ex.submit(_one_symbol, si, sym) for si, sym in enumerate(symbols)]
        for f in futs:
            f.result()
    return x, list(symbols)


# --------------------------------------------------------------------------- #
# 3. Panel daily features (reuse the production causal builders)
# --------------------------------------------------------------------------- #
PANEL_FEATURE_NAMES: tuple[str, ...] = (
    "s_E6",
    "s_BTC_E6",
    "s_ETH_E6",
    "s_mkt_breadth",
    "s_ofi_z",
    "s_prem_slope",
    "s_crowd_damp",
    "s_vol_regime",
    "r_24h_norm",
    "vol_ratio",
    "funding_scaled",
    "btc_r24_norm",
    "c2_carry168_cs",
    "atr24_norm",
    "squeeze_z72",
    "fund_cs_z",
)


def build_panel_daily_features(panel: Any) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Strictly-causal daily features (Phase 7 12 + House 4) sampled at 00:00Z.

    Returns ``(x_raw, day_ts_ms, symbols)``; ``x_raw`` keeps NaN (LightGBM
    handles missing natively -- no zero-imputation in the comparator).

    The production builders (``build_house_features_16`` /
    ``build_daily_features_12``) seal-guard for the v1 slice
    (``assert_unsealed`` default), which refuses the extended v3 panel
    outright -- they cannot run on panel_v3 at all.  This comparator therefore
    re-implements their *raw* feature formulas here, verbatim, behind the v3
    seal (``>= 2025-01-01`` refused).  The only differences vs production:
    (a) no z-scoring -- LightGBM is scale-invariant and we keep NaN instead of
    NaN->0 imputation; (b) no OFI-centering assertion (that check is a v1
    pretrain diagnostic; the formula is unchanged).  Quarterly parity with
    the production builder is asserted in the test suite on the v1 panel.
    """
    from trade.data.splits import assert_unsealed
    from trade.risk.stops import compute_atr_same_epoch
    from trade.signals.factors import _epoch_active_run, _rolling_epoch_mean_std

    assert_unsealed(panel.ts_ms, "lgbm.build_panel_daily_features", split_version="v3")
    t_len, n_sym = panel.close.shape
    epoch = np.asarray(panel.contract_epoch, dtype=np.int32)
    close = np.asarray(panel.close, dtype=np.float64)
    active_nf = (
        np.asarray(panel.present, dtype=bool)
        & (~np.asarray(panel.is_frozen, dtype=bool))
        & (epoch >= 0)
        & np.isfinite(close)
        & (close > 0.0)
    )
    run = _epoch_active_run(active_nf, epoch)
    burn_720 = run >= 720

    # --- s_E6 (hourly, sampled at 00:00Z) — verbatim production formula ---
    sig720 = np.asarray(panel.sigma_720, dtype=np.float64)
    valid_e6 = (
        active_nf & burn_720 & np.isfinite(sig720) & (sig720 > 0.0)
        & np.asarray(panel.valid_72h, dtype=bool)
        & np.asarray(panel.valid_168h, dtype=bool)
        & np.asarray(panel.valid_336h, dtype=bool)
        & np.asarray(panel.valid_720h, dtype=bool)
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        s_e6_h = np.where(
            valid_e6,
            0.25 * (
                np.tanh(np.asarray(panel.r_72h, dtype=np.float64) / (sig720 * math.sqrt(72.0)))
                + np.tanh(np.asarray(panel.r_168h, dtype=np.float64) / (sig720 * math.sqrt(168.0)))
                + np.tanh(np.asarray(panel.r_336h, dtype=np.float64) / (sig720 * math.sqrt(336.0)))
                + np.tanh(np.asarray(panel.r_720h, dtype=np.float64) / (sig720 * math.sqrt(720.0)))
            ),
            np.nan,
        )
    bi = int(panel.btc_idx)
    # NOTE (memory): each (43848, 173) float64 intermediate is ~60 MB and the
    # rolling helper leaves its cumsum trail in-process; with ~20 rolling
    # calls the live set would OOM on a 12 GB box alongside the panel.  Every
    # block below therefore frees its temporaries (``del`` + ``gc.collect``)
    # before moving on.  Formulas are unchanged -- only liveness differs.
    del valid_e6
    gc.collect()
    _trim()

    # --- s_ofi_z (720h-demeaned OFI) ---
    qv = np.asarray(panel.quote_volume, dtype=np.float64)
    tbqv = np.asarray(panel.taker_buy_quote_volume, dtype=np.float64)
    flow_mask = active_nf & np.isfinite(qv) & (qv > 0.0) & np.isfinite(tbqv) & (tbqv >= 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        ofi_h = np.where(flow_mask, np.clip(2.0 * tbqv / qv - 1.0, -1.0, 1.0), np.nan)
    ofi_mean_720, ofi_std_720 = _rolling_epoch_mean_std(ofi_h, flow_mask, epoch, 720, 168)
    ofi_mean_72, _ = _rolling_epoch_mean_std(ofi_h, flow_mask, epoch, 72, int(math.ceil(0.80 * 72)))
    ofi_mean_168, _ = _rolling_epoch_mean_std(ofi_h, flow_mask, epoch, 168, int(math.ceil(0.80 * 168)))
    ofi_mean_336, _ = _rolling_epoch_mean_std(ofi_h, flow_mask, epoch, 336, int(math.ceil(0.80 * 336)))
    with np.errstate(divide="ignore", invalid="ignore"):
        t_72 = np.tanh((ofi_mean_72 - ofi_mean_720) / np.maximum(ofi_std_720 * math.sqrt(4.0 / 72.0), 0.005))
        t_168 = np.tanh((ofi_mean_168 - ofi_mean_720) / np.maximum(ofi_std_720 * math.sqrt(4.0 / 168.0), 0.005))
        t_336 = np.tanh((ofi_mean_336 - ofi_mean_720) / np.maximum(ofi_std_720 * math.sqrt(4.0 / 336.0), 0.005))
        s_ofi_z_h = np.where(
            active_nf & burn_720 & np.isfinite(t_72) & np.isfinite(t_168) & np.isfinite(t_336),
            (t_72 + t_168 + t_336) / 3.0,
            np.nan,
        )
    del ofi_mean_72, ofi_mean_168, ofi_mean_336, ofi_mean_720, ofi_std_720
    del t_72, t_168, t_336, ofi_h, flow_mask
    gc.collect()
    _trim()
    # MEMORY ACCEPTANCE: cache ONLY the day rows of s_ofi_z_h and free the
    # full (T, N) array immediately.  Copying day rows early changes NO
    # values -- features are sampled at 00:00Z only -- and removes ~60 MB
    # of live set for every subsequent block (the box OOM-kills around
    # ~2.0 GB RSS under a co-tenant pytest; see _trim docstring).
    day_idxs = np.flatnonzero(np.asarray(panel.is_day_00, dtype=bool))
    day_ts_ms = np.asarray(panel.ts_ms[day_idxs], dtype=np.int64)
    d_len = len(day_idxs)
    x_raw = np.full((d_len, n_sym, 16), np.nan, dtype=np.float64)
    x_raw[:, :, 4] = s_ofi_z_h[day_idxs]
    del s_ofi_z_h
    gc.collect()
    _trim()

    # --- s_prem_slope ---
    pc = np.asarray(panel.premium_close, dtype=np.float64)
    fi = np.asarray(panel.funding_interval_h, dtype=np.float64)
    prem_mask = active_nf & np.isfinite(pc) & np.isfinite(fi) & (fi > 2.0)
    pc_clip = np.where(prem_mask, np.clip(pc, -0.05, 0.05), np.nan)
    p_mean_72, _ = _rolling_epoch_mean_std(pc_clip, prem_mask, epoch, 72, int(math.ceil(0.80 * 72)))
    p_mean_168, _ = _rolling_epoch_mean_std(pc_clip, prem_mask, epoch, 168, int(math.ceil(0.80 * 168)))
    p_mean_336, _ = _rolling_epoch_mean_std(pc_clip, prem_mask, epoch, 336, int(math.ceil(0.80 * 336)))
    p_mean_720, p_std_720 = _rolling_epoch_mean_std(pc_clip, prem_mask, epoch, 720, int(math.ceil(0.80 * 720)))
    with np.errstate(divide="ignore", invalid="ignore"):
        p_den = np.maximum(p_std_720, 1e-4)
        zp_72_336 = (p_mean_72 - p_mean_336) / p_den
        zp_168_720 = (p_mean_168 - p_mean_720) / p_den
        s_prem_slope_h = np.where(
            active_nf & burn_720 & np.isfinite(zp_72_336) & np.isfinite(zp_168_720),
            0.50 * np.tanh(zp_72_336) + 0.50 * np.tanh(zp_168_720),
            np.nan,
        )
    # p_mean_72 / p_mean_720 / p_den are still needed by s_crowd_damp below.
    x_raw[:, :, 5] = s_prem_slope_h[day_idxs]
    del s_prem_slope_h
    del zp_72_336, zp_168_720, p_mean_168, p_mean_336, pc_clip, prem_mask
    gc.collect()
    _trim()

    # --- s_crowd_damp ---
    fph = np.asarray(panel.funding_per_h, dtype=np.float64)
    fund_mask = active_nf & np.isfinite(fph) & np.isfinite(fi) & (fi > 2.0)
    f_mean_72, _ = _rolling_epoch_mean_std(fph, fund_mask, epoch, 72, int(math.ceil(0.80 * 72)))
    f_mean_336, _ = _rolling_epoch_mean_std(fph, fund_mask, epoch, 336, int(math.ceil(0.80 * 336)))
    _, f_std_720 = _rolling_epoch_mean_std(fph, fund_mask, epoch, 720, int(math.ceil(0.80 * 720)))
    with np.errstate(divide="ignore", invalid="ignore"):
        z_df = np.clip((f_mean_72 - f_mean_336) / np.maximum(f_std_720, 5e-6), -3.0, 3.0)
        z_p = np.clip((p_mean_72 - p_mean_720) / p_den, -3.0, 3.0)
        sgn_e6 = np.sign(s_e6_h)
        q_crowd = sgn_e6 * (0.50 * z_df + 0.50 * z_p)
        crowd_norm = -sgn_e6 * np.clip(np.maximum(0.0, q_crowd - 0.50), 0.0, 2.5) / 2.5
        s_crowd_h = np.where(
            active_nf & burn_720 & np.isfinite(s_e6_h) & np.isfinite(z_df) & np.isfinite(z_p),
            crowd_norm,
            np.nan,
        )
        crisis_now = active_nf & np.isfinite(s_e6_h) & np.isfinite(fi) & (fi <= 2.0)
        s_crowd_h = np.where(crisis_now, -sgn_e6 * 0.50, s_crowd_h)
    del f_mean_72, f_mean_336, f_std_720, z_df, z_p, sgn_e6, q_crowd, crowd_norm, crisis_now
    del p_mean_72, p_mean_720, p_den, fund_mask
    gc.collect()
    _trim()
    x_raw[:, :, 6] = s_crowd_h[day_idxs]
    del s_crowd_h
    gc.collect()
    _trim()

    # --- context: r_24h_norm / vol_ratio / funding_scaled / btc_r24 ---
    r_1h = np.asarray(panel.r_1h, dtype=np.float64)
    r_ok = active_nf & np.isfinite(r_1h)
    _, sig24 = _rolling_epoch_mean_std(r_1h, r_ok, epoch, 24, 20)
    _, sig168 = _rolling_epoch_mean_std(r_1h, r_ok, epoch, 168, 135)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_c = np.where(active_nf, np.log(close), np.nan)
    r_24h = np.full((t_len, n_sym), np.nan, dtype=np.float64)
    cs_act = np.vstack([np.zeros((1, n_sym), dtype=np.int32), np.cumsum(active_nf.astype(np.int32), axis=0)])
    cnt_24 = cs_act[25:] - cs_act[1 : t_len - 24 + 1]
    same_24 = (epoch[24:] >= 0) & (epoch[24:] == epoch[:-24]) & active_nf[24:] & active_nf[:-24] & (cnt_24 >= 20)
    r_24h[24:] = np.where(same_24, log_c[24:] - log_c[:-24], np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        r24_norm_h = np.where(
            active_nf & np.isfinite(r_24h) & np.isfinite(sig720) & (sig720 > 0.0),
            np.clip(r_24h / (sig720 * math.sqrt(24.0)), -5.0, 5.0),
            np.nan,
        )
        vol_ratio_h = np.where(
            active_nf & np.isfinite(sig24) & (sig24 > 0.0) & np.isfinite(sig720) & (sig720 > 0.0),
            np.clip(np.log(sig24 / sig720), -5.0, 5.0),
            np.nan,
        )
        fund_sc_h = np.where(
            active_nf & np.isfinite(fph),
            np.clip(fph * 1e4, -5.0, 5.0),
            np.nan,
        )
    del log_c, r_24h, same_24, cnt_24, cs_act, r_1h, r_ok
    gc.collect()
    _trim()
    x_raw[:, :, 8] = r24_norm_h[day_idxs]
    x_raw[:, :, 9] = vol_ratio_h[day_idxs]
    x_raw[:, :, 10] = fund_sc_h[day_idxs]
    x_raw[:, :, 11] = r24_norm_h[day_idxs, bi][:, None]
    del r24_norm_h, vol_ratio_h, fund_sc_h
    gc.collect()
    _trim()

    x_raw[:, :, 0] = s_e6_h[day_idxs]
    # BTC/ETH spillover columns: broadcast the leader's value at day rows only
    # (memory: a full (T, N) repeat would pin another ~120 MB for nothing).
    eth_idx = panel.sym_to_idx.get("ETHUSDT")
    x_raw[:, :, 1] = s_e6_h[day_idxs, bi][:, None]
    if eth_idx is not None:
        x_raw[:, :, 2] = s_e6_h[day_idxs, eth_idx][:, None]
    top30_d = np.asarray(panel.in_top30[day_idxs], dtype=bool) & active_nf[day_idxs]
    sig168_d = sig168[day_idxs]
    sig720_d = sig720[day_idxs]
    se6_d = x_raw[:, :, 0]
    for di in range(d_len):
        m_b = top30_d[di] & np.isfinite(se6_d[di])
        if int(np.sum(m_b)) >= 5:
            x_raw[di, :, 3] = float(np.mean(se6_d[di, m_b]))
        m_v = top30_d[di] & np.isfinite(sig168_d[di]) & np.isfinite(sig720_d[di]) & (sig720_d[di] > 0.0)
        if int(np.sum(m_v)) >= 5:
            s168_med = float(np.median(sig168_d[di, m_v]))
            s720_med = float(np.median(sig720_d[di, m_v]))
            x_raw[di, :, 7] = math.tanh(s168_med / max(s720_med, 1e-6) - 1.0)

    # --- House extra 4 (raw, causal) ---
    # s_e6_h was needed up to here (cols 0-3); keep ONLY its day rows so the
    # full (T, N) array is freed before the ATR / carry rolls are computed.
    s_e6_d = np.asarray(s_e6_h[day_idxs], dtype=np.float64)
    # NOTE: ``s_e6_d`` is kept for signature parity / debugging; cols 0-3 of
    # x_raw already hold these day rows (written above), and col 0 of the
    # House-extra block below uses its own E6-eligibility mask -- no other
    # consumer.  Free it again with the hourly array to keep the liveness
    # win documented above.
    del s_e6_h, burn_720
    del s_e6_d
    del run, sig24, sig168
    gc.collect()
    _trim()
    atr = compute_atr_same_epoch(panel, window=24, min_valid=18)
    f_roll168, _ = _rolling_epoch_mean_std(fph, active_nf & np.isfinite(fph), epoch, 168, 56)
    # House extra col 0 = CrossSectionalCarrySignal(168).signal_at, inlined.
    # The class reads (a) E6 eligibility at bar t (compute_e6_at) and (b) its
    # own 168h same-epoch rolls of funding_per_h / clipped premium_close.
    # f_roll168 above (min_valid=56) is EXACTLY the class's funding roll
    # (window 168, mask active_nf & finite(fph), min_valid =
    # max(24, ceil(168 * MIN_VALID_FRAC)) = max(24, 56) = 56, since
    # MIN_VALID_FRAC = 1/3 in carry_ortho.py) -- so col 0 reuses f_roll168
    # directly; only the premium roll is needed additionally.  The parity
    # test (test_house_extra_carry_matches_class) pins identity with the
    # real class on a small panel.
    _pc_house = np.asarray(panel.premium_close, dtype=np.float64)
    _pc_clip_house = np.where(active_nf & np.isfinite(_pc_house),
                              np.clip(_pc_house, -0.05, 0.05), np.nan)
    p_roll168, _ = _rolling_epoch_mean_std(
        _pc_clip_house, active_nf & np.isfinite(_pc_clip_house), epoch, 168, 56
    )
    del _pc_house, _pc_clip_house
    gc.collect()
    _trim()
    extra_raw = np.full((d_len, n_sym, 4), np.nan, dtype=np.float64)
    for d_i, t in enumerate(day_idxs):
        ti = int(t)
        u_mask = (
            np.asarray(panel.in_top30[ti], dtype=bool)
            & active_nf[ti]
            & np.isfinite(np.asarray(panel.p_fill[ti], dtype=np.float64))
            & (np.asarray(panel.p_fill[ti], dtype=np.float64) > 0.0)
        )
        u_idxs = np.flatnonzero(u_mask)
        if len(u_idxs) >= 2:
            # --- inline CrossSectionalCarrySignal.signal_at(panel, ti, ...) ---
            elig = (
                np.asarray(panel.tradable[ti, u_idxs], dtype=bool)
                & (~np.asarray(panel.is_frozen[ti, u_idxs], dtype=bool))
                & np.isfinite(np.asarray(panel.sigma_ann[ti, u_idxs], dtype=np.float64))
                & np.isfinite(np.asarray(panel.sigma_720[ti, u_idxs], dtype=np.float64))
                & (np.asarray(panel.sigma_720[ti, u_idxs], dtype=np.float64) > 0.0)
                & np.asarray(panel.valid_72h[ti, u_idxs], dtype=bool)
                & np.asarray(panel.valid_168h[ti, u_idxs], dtype=bool)
                & np.asarray(panel.valid_336h[ti, u_idxs], dtype=bool)
                & np.asarray(panel.valid_720h[ti, u_idxs], dtype=bool)
                & np.asarray(panel.can_hold_next_top30[ti, u_idxs], dtype=bool)
            )
            e_idx = u_idxs[elig]
            if len(e_idx) >= 2:
                fv = f_roll168[ti, e_idx]
                pv = p_roll168[ti, e_idx]
                okc = np.isfinite(fv) & np.isfinite(pv)
                if int(np.sum(okc)) >= 2:
                    e2 = e_idx[okc]
                    fv2 = fv[okc]
                    pv2 = pv[okc]
                    zf = -(fv2 - float(np.mean(fv2))) / max(float(np.std(fv2)), 1e-6)
                    zp = -(pv2 - float(np.mean(pv2))) / max(float(np.std(pv2)), 1e-5)
                    raw = 0.65 * zf + 0.35 * zp
                    sigc = np.tanh(0.80 * raw)
                    # short-squeeze veto (verbatim: surge > 1.5 sigma over 72h cuts shorts)
                    r72v = np.asarray(panel.r_72h[ti, e2], dtype=np.float64)
                    s7v = np.asarray(panel.sigma_720[ti, e2], dtype=np.float64)
                    with np.errstate(divide="ignore", invalid="ignore"):
                        z72 = np.where(
                            np.isfinite(r72v) & np.isfinite(s7v) & (s7v > 0.0),
                            r72v / (s7v * math.sqrt(72.0)),
                            0.0,
                        )
                    sigc = np.where((sigc < 0.0) & (z72 > 1.50), sigc * 0.25, sigc)
                    extra_raw[d_i, e2, 0] = np.clip(sigc, -1.0, 1.0)
            fv = f_roll168[ti, u_idxs]
            ok_f = np.isfinite(fv)
            if int(np.sum(ok_f)) >= 2:
                f_valid = fv[ok_f]
                mu_f = float(np.mean(f_valid))
                sd_f = max(float(np.std(f_valid)), 1e-6)
                extra_raw[d_i, u_idxs[ok_f], 3] = np.clip(-(f_valid - mu_f) / sd_f, -5.0, 5.0)
        ok_a = active_nf[ti] & np.isfinite(atr[ti]) & (atr[ti] >= 0.0)
        if np.any(ok_a):
            extra_raw[d_i, ok_a, 1] = np.clip(atr[ti, ok_a] / close[ti, ok_a], 0.0, 0.25)
        r72 = np.asarray(panel.r_72h[ti], dtype=np.float64)
        s7 = np.asarray(panel.sigma_720[ti], dtype=np.float64)
        ok_sq = active_nf[ti] & np.isfinite(r72) & np.isfinite(s7) & (s7 > 0.0)
        if np.any(ok_sq):
            extra_raw[d_i, ok_sq, 2] = np.clip(r72[ok_sq] / (s7[ok_sq] * math.sqrt(72.0)), -5.0, 5.0)

    x_raw = np.concatenate([x_raw, extra_raw], axis=2)
    _assert_before_seal(day_ts_ms, "lgbm.build_panel_daily_features")
    return x_raw, day_ts_ms, list(panel.symbols)


# --------------------------------------------------------------------------- #
# 4. Labels, training, prediction -> signal
# --------------------------------------------------------------------------- #
def forward_label(panel: Any, day_ts_ms: np.ndarray, *, horizon_days: int = LABEL_HORIZON_DAYS) -> np.ndarray:
    """Next-day vol-normalised log return per (day, symbol) from panel closes.

    ``y[d, i] = log(close_{d+h} / close_d) / sigma_720`` at the daily 00:00Z
    samples; NaN where the endpoint/sigma is unavailable.  The label of the
    decision at day ``d`` is realised strictly after ``d``.
    """
    from trade.data.splits import assert_unsealed
    from trade.signals.factors import _epoch_active_run  # noqa: F401  (causal helpers live here)

    assert_unsealed(panel.ts_ms, "lgbm.forward_label", split_version="v3")
    day_ts_ms = np.asarray(day_ts_ms, dtype=np.int64)
    pos = {int(ts): i for i, ts in enumerate(panel.ts_ms)}
    day_idx = np.array([pos[int(ts)] for ts in day_ts_ms], dtype=np.int64)
    close = np.asarray(panel.close, dtype=np.float64)
    sig720 = np.asarray(panel.sigma_720, dtype=np.float64)
    epoch = np.asarray(panel.contract_epoch, dtype=np.int32)
    n_days = len(day_idx)
    n_sym = close.shape[1]
    y = np.full((n_days, n_sym), np.nan, dtype=np.float64)
    hs = horizon_days * 24
    for di, t in enumerate(day_idx):
        t2 = int(t) + hs
        if t2 >= close.shape[0]:
            continue
        same_ep = (epoch[t2] == epoch[t]) & (epoch[t] >= 0)
        ok = (
            same_ep
            & np.isfinite(close[t2]) & (close[t2] > 0)
            & np.isfinite(close[t]) & (close[t] > 0)
            & np.isfinite(sig720[t]) & (sig720[t] > 0)
        )
        r = np.full(n_sym, np.nan, dtype=np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            r[ok] = np.log(close[t2, ok] / close[t, ok]) / (sig720[t, ok] * math.sqrt(float(hs)))
        y[di] = r
    return y


def _valid_row_mask(
    x: np.ndarray, y1d: np.ndarray, active: np.ndarray
) -> np.ndarray:
    """Row exists iff label+active hold and at least half the features finite."""
    n_feat = x.shape[1]
    fin = np.isfinite(x).sum(axis=1)
    return active & np.isfinite(y1d) & np.isfinite(x).all(axis=1) & (fin >= max(1, n_feat // 2))


def pred_to_signal(pred: np.ndarray, *, thresh: float, scale: float) -> np.ndarray:
    """Map predictions to signals in [-1, 1] with a dead band (Phase 11 style)."""
    p = np.asarray(pred, dtype=np.float64)
    sig = np.clip(p / max(float(scale), 1e-12), -1.0, 1.0)
    sig = np.where(np.abs(p) < float(thresh), 0.0, sig)
    sig = np.where(np.isfinite(p), sig, np.nan)
    return sig


@dataclass
class LgbmFit:
    """One fitted LightGBM (per round, per seed)."""

    model: Any
    best_iteration: int
    n_train_rows: int
    n_val_rows: int


def fit_lightgbm(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    *,
    seed: int,
) -> LgbmFit:
    """Train one LightGBM regressor with early stopping on the inner window.

    Uses the native ``lightgbm.train`` API (``lgb.Dataset`` + ``lgb.train``
    with an early-stopping callback) rather than ``LGBMRegressor``: the
    research venv has LightGBM 4.7 but no scikit-learn, and the comparator
    must not silently depend on a package the repo never declared.  Same
    hyper-parameters, same early stopping -- only the wrapper differs.
    """
    import lightgbm as lgb  # declared in pyproject [dev]; see tests/_lgbm_skip.py

    params = {k: v for k, v in LGBM_PARAMS.items() if k != "verbose"}
    params["random_state"] = int(seed)
    params["verbosity"] = -1
    train_set = lgb.Dataset(np.asarray(x_train, dtype=np.float64),
                            label=np.asarray(y_train, dtype=np.float64))
    val_set = lgb.Dataset(np.asarray(x_val, dtype=np.float64),
                          label=np.asarray(y_val, dtype=np.float64),
                          reference=train_set)
    model = lgb.train(
        params,
        train_set,
        num_boost_round=int(LGBM_PARAMS["n_estimators"]),
        valid_sets=[val_set],
        callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)],
    )
    return LgbmFit(
        model=model,
        best_iteration=int(model.best_iteration or int(LGBM_PARAMS["n_estimators"])),
        n_train_rows=int(len(y_train)),
        n_val_rows=int(len(y_val)),
    )


def choose_signal_map(
    pred_val: np.ndarray,
    y_val: np.ndarray,
    sigma_ann_val: np.ndarray,
    *,
    horizon_days: int = LABEL_HORIZON_DAYS,
) -> dict[str, Any]:
    """Pick (thresh, scale) on the inner window by a vol-normalised score.

    Score = mean daily cross-sectional PnL of ``sig * y_next`` (y is already
    vol-normalised), penalising nothing but requiring a non-degenerate mean
    |signal|.  This is a *selection* statistic on training-internal data
    only -- it never sees the test year.
    """
    best = {"thresh": 0.0, "scale": 0.20, "score": float("-inf")}
    pv = np.asarray(pred_val, dtype=np.float64)
    ok = np.isfinite(pv) & np.isfinite(y_val)
    if int(ok.sum()) < 100:
        return best
    for thr in THRESH_GRID:
        for scale in SCALE_GRID:
            sig = pred_to_signal(pv, thresh=thr, scale=scale)
            m = ok & np.isfinite(sig)
            if int(m.sum()) < 100:
                continue
            mean_abs = float(np.mean(np.abs(sig[m])))
            if mean_abs < 0.02:
                continue
            score = float(np.mean(sig[m] * y_val[m]))
            if score > best["score"]:
                best = {"thresh": float(thr), "scale": float(scale), "score": score}
    return best


# --------------------------------------------------------------------------- #
# 5. Signal model handed to the frozen engine (same decision layer/costs)
# --------------------------------------------------------------------------- #
class LightGBMSignalModel:
    """``SignalModel`` adapter: precomputed daily signals, sampled at 00:00Z.

    The engine calls ``signal_at`` only at daily 00:00Z bars; this adapter
    looks the (day, symbol) prediction up and returns it with the panel's
    ``sigma_ann`` -- i.e. ``vol_norm_weights`` + net-beta cap + no-trade
    buffer + exec slicing + stops/CPPI + rounding + costs all stay exactly
    the frozen K1 v2 stack.  Predictions are *already causal*: day ``d``'s
    row uses only data with timestamp <= day ``d`` 00:00Z (the builders
    above guarantee it, and the tests probe it).
    """

    name: str = "phase18_lightgbm"

    def __init__(
        self,
        pred_daily: np.ndarray,
        day_ts_ms: np.ndarray,
        *,
        thresh: float = 0.0,
        scale: float = 0.20,
    ) -> None:
        self.pred_daily = np.asarray(pred_daily, dtype=np.float64)
        self.day_ts_to_pos = {int(ts): i for i, ts in enumerate(day_ts_ms)}
        self.thresh = float(thresh)
        self.scale = float(scale)

    def signal_at(self, panel: Any, t: int, u_idxs: np.ndarray, can_hold_all: np.ndarray) -> SignalOutput:
        ts = int(panel.ts_ms[int(t)])
        di = self.day_ts_to_pos.get(ts)
        empty_i = np.array([], dtype=np.int64)
        empty_f = np.array([], dtype=np.float64)
        if di is None:
            return SignalOutput(empty_i, empty_f, empty_f)
        row = self.pred_daily[di]
        u_idxs = np.asarray(u_idxs, dtype=np.int64)
        p = row[u_idxs]
        elig = (
            np.asarray(panel.tradable[t, u_idxs], dtype=bool)
            & (~np.asarray(panel.is_frozen[t, u_idxs], dtype=bool))
            & np.isfinite(np.asarray(panel.sigma_ann[t, u_idxs], dtype=np.float64))
            & np.isfinite(np.asarray(panel.sigma_720[t, u_idxs], dtype=np.float64))
            & (np.asarray(panel.sigma_720[t, u_idxs], dtype=np.float64) > 0.0)
            & np.asarray(panel.valid_720h[t, u_idxs], dtype=bool)
            & np.asarray(can_hold_all[t, u_idxs], dtype=bool)
            & np.isfinite(p)
        )
        e_idxs = u_idxs[elig]
        if len(e_idxs) == 0:
            return SignalOutput(empty_i, empty_f, empty_f)
        sig = pred_to_signal(p[elig], thresh=self.thresh, scale=self.scale)
        sig_ann = np.asarray(panel.sigma_ann[t, e_idxs], dtype=np.float64)
        return SignalOutput(e_idxs.astype(np.int64), np.clip(sig, -1.0, 1.0), sig_ann)


# --------------------------------------------------------------------------- #
# 6. One exam round: fit on train, predict daily, run the frozen engine
# --------------------------------------------------------------------------- #
@dataclass
class RoundResult:
    rnd_index: int
    test_year: int
    use_oi: bool
    hourly_net_r_1x: np.ndarray
    hourly_net_r_2x: np.ndarray
    liquidations_1x: int
    n_trials_offset: int
    detail: dict[str, Any] = field(default_factory=dict)


def _day_window(round_, panel_day_ts_ms: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Boolean masks (train_fit, inner_val) over daily rows for one exam round."""
    import datetime as _dt

    from research.phase18.exam import inner_validation_window

    val_lo_s, val_hi_s = inner_validation_window(round_)
    val_lo = to_utc_ms(val_lo_s)
    val_hi = to_utc_ms(val_hi_s)
    train_end = to_utc_ms(round_.train_end_utc)
    dts = np.asarray(panel_day_ts_ms, dtype=np.int64)
    fit_mask = dts <= (train_end - LABEL_HORIZON_DAYS * DAY_MS)  # label must be realised in-train
    val_mask = (dts >= val_lo) & (dts <= val_hi)
    fit_mask = fit_mask & (~val_mask)
    _assert_before_seal(dts, "lgbm._day_window")
    return fit_mask, val_mask


def _assemble_features(
    panel: Any,
    *,
    minute_root: Path,
    oi_root: Path | None,
    use_oi: bool,
) -> dict[str, Any]:
    """Build the (D, N, F) feature cube for the whole panel span."""
    x_panel, day_ts_ms, symbols = build_panel_daily_features(panel)
    day_ids = (day_ts_ms // DAY_MS).astype(np.int64)
    x_min, _ = build_daily_minute_features(minute_root, symbols, day_ids)
    blocks = [x_panel, x_min]
    names = list(PANEL_FEATURE_NAMES) + list(MINUTE_DAILY_FEATURES)
    if use_oi:
        if oi_root is None:
            raise ValueError("use_oi=True requires oi_root")
        x_oi, _ = build_daily_oi_features(oi_root, symbols, day_ids)
        blocks.append(x_oi)
        names += list(OI_DAILY_FEATURES)
    x = np.concatenate(blocks, axis=2)
    _assert_before_seal(day_ts_ms, "lgbm._assemble_features")
    return {"x": x, "day_ts_ms": day_ts_ms, "symbols": symbols, "feature_names": names}


def _gather_rows(
    x_day: np.ndarray,
    y_day: np.ndarray,
    active_day: np.ndarray,
    day_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Flatten (day, symbol) rows inside ``day_mask`` -> (X, y, day, sym)."""
    xs, ys, ds, ss = [], [], [], []
    dpos = np.flatnonzero(day_mask)
    for di in dpos:
        xa = x_day[di]
        ya = y_day[di]
        act = active_day[di]
        ok = act & np.isfinite(ya)
        if not ok.any():
            continue
        xs.append(xa[ok])
        ys.append(ya[ok])
        ds.append(np.full(int(ok.sum()), int(di), dtype=np.int64))
        ss.append(np.flatnonzero(ok).astype(np.int64))
    if not xs:
        return (
            np.empty((0, x_day.shape[2]), dtype=np.float64),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
        )
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(ds), np.concatenate(ss)


def _pred_ic(pred_flat: Any, y_flat: Any) -> dict[str, Any]:
    """Pearson IC + sign hit-rate of predictions vs realised labels.

    Diagnostics only (never feeds back into fitting or the signal map):
    ``ic`` is the pooled correlation over the given rows, ``hit_rate`` the
    sign-agreement share where both prediction and label are non-zero.
    Returns ``None`` values (fail-closed reporting, never 0) when there are
    too few usable rows or zero variance.
    """
    p = np.asarray(pred_flat, dtype=np.float64).ravel()
    yy = np.asarray(y_flat, dtype=np.float64).ravel()
    ok = np.isfinite(p) & np.isfinite(yy)
    n = int(ok.sum())
    if n < 10:
        return {"ic": None, "hit_rate": None, "n": n}
    pv, yv = p[ok], yy[ok]
    ic: float | None = None
    if float(np.std(pv)) > 0.0 and float(np.std(yv)) > 0.0:
        c = float(np.corrcoef(pv, yv)[0, 1])
        ic = c if math.isfinite(c) else None
    hit: float | None = None
    nz = (pv != 0.0) & (yv != 0.0)
    if int(nz.sum()) >= 10:
        hit = float(np.mean(np.sign(pv[nz]) == np.sign(yv[nz])))
    return {"ic": ic, "hit_rate": hit, "n": n}


def run_round(
    panel: Any,
    round_,
    *,
    minute_root: Path,
    oi_root: Path | None = None,
    use_oi: bool = False,
    seeds: Sequence[int] = MODEL_SEEDS,
    features: dict[str, Any] | None = None,
) -> RoundResult:
    """Fit LightGBM on one round's train window and score the test year.

    Predictions are averaged over ``seeds`` (exam primary-series convention),
    mapped through the inner-window-chosen (thresh, scale), and run through
    the frozen K1 v2 engine stack at cost 1x and 2x (fresh cash, test year).
    """
    from trade.config import AccountConfig, BacktestConfig, CostConfig, get_strategy_preset
    from trade.engine.backtest import BacktestEngine

    from research.phase18.exam import ACCOUNT_USDT, BASELINE_PRESET, UNIVERSE, _year_idx

    t0 = time.time()
    if features is None:
        features = _assemble_features(
            panel, minute_root=minute_root, oi_root=oi_root, use_oi=use_oi
        )
    x = np.asarray(features["x"], dtype=np.float64)
    day_ts_ms = np.asarray(features["day_ts_ms"], dtype=np.int64)
    feature_names: list[str] = list(features["feature_names"])
    if use_oi and not any(n.startswith("oi_") for n in feature_names):
        raise ValueError("use_oi=True but the feature cube has no OI columns")

    y = forward_label(panel, day_ts_ms)
    # active = top30_pit at the daily 00:00Z bar (the engine's universe)
    from trade.data.splits import assert_unsealed

    assert_unsealed(panel.ts_ms, "lgbm.run_round", split_version="v3")
    pos = {int(ts): i for i, ts in enumerate(panel.ts_ms)}
    day_idx = np.array([pos[int(ts)] for ts in day_ts_ms], dtype=np.int64)
    active = np.asarray(panel.in_top30[day_idx], dtype=bool) & np.asarray(
        panel.present[day_idx], dtype=bool
    )
    sig720_day = np.asarray(panel.sigma_720[day_idx], dtype=np.float64)

    fit_mask, val_mask = _day_window(round_, day_ts_ms)

    # Gather train/val rows ONCE (identical for every seed -- the seed only
    # changes LightGBM's subsample/colsample draws).  The seed loop below
    # re-gathers ~16365+5455 rows per seed; on this shared 12 GB box that
    # repeated flattening (plus the (D,N) predictions per seed) is what
    # pushes peak RSS past the co-tenant kill line.  Pure liveness: same
    # rows, same order, same values.
    x_tr, y_tr, _, _ = _gather_rows(x, y, active, fit_mask)
    x_va, y_va, d_va, s_va = _gather_rows(x, y, active, val_mask)
    if len(y_tr) == 0 or len(y_va) == 0:
        raise RuntimeError(
            f"round {round_.index}: empty train/val rows "
            f"(train={len(y_tr)}, val={len(y_va)}) -- refusing to fit"
        )
    sigma_ann_va = np.asarray(panel.sigma_ann[day_idx][d_va, s_va], dtype=np.float64)
    n_days, n_sym = y.shape

    fits: list[LgbmFit] = []
    val_preds: list[np.ndarray] = []
    pred_sum = np.zeros((n_days, n_sym), dtype=np.float64)
    pred_cnt = np.zeros((n_days, n_sym), dtype=np.float64)
    chosen_maps: list[dict[str, Any]] = []
    for seed in seeds:
        fit = fit_lightgbm(x_tr, y_tr, x_va, y_va, seed=int(seed))
        fits.append(fit)
        p_va = fit.model.predict(x_va)
        val_preds.append(p_va)
        # Accumulate this seed's daily predictions into the running mean
        # (identical to nanmean over the stacked seeds; frees each p_day).
        for di in range(n_days):
            m = active[di] & np.isfinite(x[di]).any(axis=1)
            if m.any():
                p_day_m = fit.model.predict(x[di, m])
                pred_sum[di, m] += np.where(np.isfinite(p_day_m), p_day_m, 0.0)
                pred_cnt[di, m] += np.isfinite(p_day_m).astype(np.float64)
        del fit
        gc.collect()
        _trim()
        sm = choose_signal_map(p_va, y_va, sigma_ann_va)
        chosen_maps.append(sm)

    if fits:
        with np.errstate(invalid="ignore", divide="ignore"):
            pred_daily = np.where(pred_cnt > 0, pred_sum / np.maximum(pred_cnt, 1.0), np.nan)
    else:
        raise RuntimeError("no seeds fitted")
    del pred_sum, pred_cnt, x_tr, y_tr, x_va, y_va
    gc.collect()
    _trim()
    # Signal map: use the first seed's chosen map on the seed-mean predictions
    # (selection statistic computed on the inner window only).
    chosen = chosen_maps[0] if chosen_maps else {"thresh": 0.0, "scale": 0.20, "score": float("nan")}

    sig_model = LightGBMSignalModel(
        pred_daily, day_ts_ms, thresh=float(chosen["thresh"]), scale=float(chosen["scale"])
    )

    # Prediction-quality diagnostics (issue #9 checkbox 1: "tahmin ... sonuçları
    # K1 v2 ile yan yana").  These are PURE diagnostics computed after fitting:
    # inner-window IC is training-internal (early-stopped window), test-window
    # IC is out-of-sample against the realised next-day labels.  Neither feeds
    # back into fitting, the signal map, or the engine.
    inner_ic = _pred_ic(
        np.mean(np.stack(val_preds), axis=0) if val_preds else np.empty(0),
        _gather_rows(x, y, active, val_mask)[1],
    )
    test_mask = (day_ts_ms >= to_utc_ms(round_.test_start_utc)) & (
        day_ts_ms <= to_utc_ms(round_.test_end_utc)
    )
    test_ic = _pred_ic(pred_daily[test_mask], y[test_mask])
    # Share of test-year active predictions mapped to a non-zero signal
    # (dead-band behaviour; 0/0 -> None, never fabricated).
    _p_test = pred_daily[test_mask]
    _act_test = active[test_mask] & np.isfinite(_p_test)
    if int(_act_test.sum()) > 0:
        _sig_test = pred_to_signal(
            _p_test[_act_test],
            thresh=float(chosen["thresh"]),
            scale=float(chosen["scale"]),
        )
        signal_frac: float | None = float(
            np.mean(np.isfinite(_sig_test) & (_sig_test != 0.0))
        )
    else:
        signal_frac = None

    strat = get_strategy_preset(BASELINE_PRESET)
    engine = BacktestEngine(panel=panel)
    s_idx, e_idx = _year_idx(panel, int(round_.test_year))
    yearly: dict[float, np.ndarray] = {}
    liquidations = 0
    for cost_mult in (1.0, 2.0):
        cfg = BacktestConfig(
            strategy=strat,
            account=AccountConfig(ACCOUNT_USDT, UNIVERSE),  # type: ignore[arg-type]
            slice_name="selection",
            cost=CostConfig(cost_mult=cost_mult),
            skip_mc=True,
        )
        res = engine.run(
            cfg, signal_model=sig_model, start_idx_override=int(s_idx), end_idx_override=int(e_idx)
        )
        yearly[cost_mult] = np.asarray(res.hourly_net_r, dtype=np.float64)
        if cost_mult == 1.0:
            liquidations = int(res.metrics["liquidations"])

    detail = {
        "seeds": [int(s) for s in seeds],
        "feature_names": feature_names,
        "n_features": int(x.shape[2]),
        "n_train_rows_first_seed": int(fits[0].n_train_rows) if fits else 0,
        "n_val_rows_first_seed": int(fits[0].n_val_rows) if fits else 0,
        "best_iterations": [int(f.best_iteration) for f in fits],
        "chosen_signal_maps": chosen_maps,
        "inner_ic": inner_ic,
        "test_ic": test_ic,
        "signal_frac_test": signal_frac,
        "train_fit_days": int(fit_mask.sum()),
        "inner_val_days": int(val_mask.sum()),
        "seconds": round(float(time.time() - t0), 1),
        "sealed_cutoff_ms": SEALED_CUTOFF_MS,
    }
    return RoundResult(
        rnd_index=int(round_.index),
        test_year=int(round_.test_year),
        use_oi=bool(use_oi),
        hourly_net_r_1x=yearly[1.0],
        hourly_net_r_2x=yearly[2.0],
        liquidations_1x=liquidations,
        n_trials_offset=0,
        detail=detail,
    )


def summarize_result(res: RoundResult) -> dict[str, Any]:
    """Compact per-round metrics (Sharpe via the exam's fail-closed helper)."""
    from research.phase18.exam import annualized_sharpe, summarize_stitched

    s1 = summarize_stitched(res.hourly_net_r_1x)
    s2 = summarize_stitched(res.hourly_net_r_2x)
    return {
        "round": int(res.rnd_index),
        "test_year": int(res.test_year),
        "use_oi": bool(res.use_oi),
        "sharpe_1x": float(annualized_sharpe(res.hourly_net_r_1x)),
        "sharpe_2x_cost": float(annualized_sharpe(res.hourly_net_r_2x)),
        "max_dd_pct_1x": float(s1["max_drawdown_pct"]),
        "monthly_comp_pct_1x": float(s1["monthly_comp_return_pct"]),
        "n_hours": int(len(res.hourly_net_r_1x)),
        "liquidations_1x": int(res.liquidations_1x),
        "detail": res.detail,
    }
