"""Phase 18 leakage-test harness (issue #8): perturbation, scaler-fit and shuffle checks.

This is the machinery behind the "no future leak" promise of the Phase 18 exam
(DESIGN.md sections 4 and 6, gate 7).  Three independent probes are provided:

1. ``future_perturbation_invariance`` -- corrupt everything *after* a cut time
   and require every output at or before the cut to stay bit-identical.  This is
   the direct test of "future data cannot change past outputs".
2. ``scaler_fit_window`` / ``scaler_ignores_future`` -- require that a fitted
   scaler's declared fit window ends inside the training window and that
   scrambling the future leaves the scaler untouched (while scrambling the
   training window itself does move it -- a control that proves the probe can
   see a change).
3. ``shuffle_breaks_superiority`` -- the calendar-shuffle placebo of gate 7:
   after permuting the *inputs* in time, a real edge must vanish.  ``planted``
   mode (the default) injects a known effect and proves the machinery catches
   it; ``observed`` mode wraps an arbitrary statistic.

Design rules:

* **One line per new data source.**  A new source joins all three probes with a
  single entry in :data:`LEAKAGE_SOURCES` (see ``research/phase18/LEAKAGE.md``):
  its builder callable plus the column list to corrupt.  Adding a source never
  edits the probe code.
* **Fail closed.**  A probe that cannot be read (missing column, empty input,
  non-finite where finiteness is required) raises :class:`LeakageProbeError`
  instead of returning a comfortable ``pass``.  A vacuous probe (nothing was
  actually scrambled) likewise raises.
* **Exactness.**  Invariance is demanded bit-exactly (``atol=0, rtol=0``): a
  causal builder is a deterministic function of its past, so any difference --
  however small -- is a leak by definition.
* Nothing dated >= 2025-01-01 is ever read or produced: every timestamp array
  is checked against the seal before use.

Research code only: no orders, no keys, no network.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd

from trade.data.splits import SEALED_CUTOFF_MS as _V1_CUTOFF_MS

#: Hard seal for every Phase 18 source: nothing at/after 2025-01-01 is ever used.
SEALED_CUTOFF_MS: int = 1735689600000  # 2025-01-01T00:00:00Z
SPLIT_VERSION: str = "v3"


class LeakageProbeError(RuntimeError):
    """A leakage probe could not be run honestly (bad input or vacuous probe)."""


def _assert_before_seal(ts_ms: Any, context: str) -> np.ndarray:
    arr = np.asarray(ts_ms, dtype=np.int64)
    if arr.size == 0:
        raise LeakageProbeError(f"empty timestamps passed to {context}")
    if int(arr.max()) >= SEALED_CUTOFF_MS:
        raise LeakageProbeError(
            f"{context}: max timestamp {int(arr.max())} reaches the sealed cutoff "
            f"{SEALED_CUTOFF_MS} (2025-01-01); probes never touch sealed data"
        )
    return arr


def _same_array(a: np.ndarray, b: np.ndarray) -> bool:
    """Bit-exact equality with NaN treated as equal to NaN (same position)."""
    if a.shape != b.shape:
        return False
    both_nan = np.isnan(a) & np.isnan(b)
    return bool(np.all((a == b) | both_nan))


def _max_abs_diff(a: np.ndarray, b: np.ndarray) -> float:
    d = np.abs(a.astype(np.float64) - b.astype(np.float64))
    d = d[np.isfinite(d)]
    return float(d.max()) if d.size else 0.0


# --------------------------------------------------------------------------- #
# 1. Future-perturbation invariance                                            #
# --------------------------------------------------------------------------- #
@dataclass
class PerturbationResult:
    """Outcome of one future-perturbation probe."""

    source: str
    cut_ms: int
    n_rows_after: int
    n_compared: int
    invariant: bool
    max_abs_diff: float
    detail: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "cut_ms": int(self.cut_ms),
            "n_rows_after": int(self.n_rows_after),
            "n_compared": int(self.n_compared),
            "invariant": bool(self.invariant),
            "max_abs_diff": float(self.max_abs_diff),
            "detail": self.detail,
        }


def corrupt_after(frame: pd.DataFrame, ts_col: str, cut_ms: int, *,
                  factor: float = 5.0, offset: float = 123.0) -> pd.DataFrame:
    """Copy ``frame`` with every numeric column after ``cut_ms`` mangled.

    The corruption ``x -> factor * x + offset`` is applied (in place on the
    copy) to every float column at rows with ``ts > cut_ms``.  Timestamps and
    integer columns are untouched, so the time axis itself never moves.
    Raises if nothing was actually corrupted (a vacuous probe is useless).
    """
    if ts_col not in frame.columns:
        raise LeakageProbeError(f"corrupt_after: missing timestamp column {ts_col!r}")
    out = frame.copy()
    ts = out[ts_col].to_numpy(dtype=np.int64)
    mask = ts > int(cut_ms)
    n = int(mask.sum())
    if n == 0:
        raise LeakageProbeError(f"corrupt_after: no rows after cut {cut_ms}; probe would be vacuous")
    changed = 0
    for col in out.columns:
        if col == ts_col:
            continue
        if pd.api.types.is_float_dtype(out[col].dtype):
            vals = out[col].to_numpy(dtype=np.float64, copy=True)
            vals[mask] = vals[mask] * float(factor) + float(offset)
            out[col] = vals
            changed += n
    if changed == 0:
        raise LeakageProbeError("corrupt_after: no float column was corrupted; probe would be vacuous")
    return out


def future_perturbation_invariance(frame: pd.DataFrame, build: Callable[[pd.DataFrame], Mapping[str, Any]],
                                   *, ts_col: str, cut_ms: int, source: str,
                                   compare_keys: Sequence[str] | None = None) -> PerturbationResult:
    """Require: outputs at/before ``cut_ms`` are unchanged when the future is mangled.

    ``build(frame)`` returns a mapping whose values are arrays aligned with the
    frame rows (the ``build_daily_features_12`` style).  Rows are selected by
    ``frame[ts_col] <= cut_ms``; every compared array must be bit-identical
    (``atol=0``) between the clean and corrupted builds.  ``compare_keys``
    restricts which outputs are compared (default: every array-like value).
    """
    if ts_col not in frame.columns:
        raise LeakageProbeError(f"{source}: missing timestamp column {ts_col!r}")
    ts = _assert_before_seal(frame[ts_col].to_numpy(dtype=np.int64), source)
    clean = build(frame)
    corrupted_frame = corrupt_after(frame, ts_col, int(cut_ms))
    dirty = build(corrupted_frame)
    keep = ts <= int(cut_ms)
    n_after = int((~keep).sum())
    if int(keep.sum()) == 0:
        raise LeakageProbeError(f"{source}: no rows at or before the cut; nothing to compare")
    keys = list(compare_keys) if compare_keys is not None else sorted(clean.keys())
    compared = 0
    worst = 0.0
    detail_parts: list[str] = []
    for key in keys:
        if key not in clean or key not in dirty:
            raise LeakageProbeError(f"{source}: build output {key!r} missing on one side")
        a_all, b_all = clean[key], dirty[key]
        try:
            a = np.asarray(a_all, dtype=np.float64)
            b = np.asarray(b_all, dtype=np.float64)
        except (TypeError, ValueError):
            continue  # non-numeric metadata (scaler dicts etc.) is probed separately
        if a.ndim == 0 or b.ndim == 0:
            continue
        if a.shape[0] != ts.shape[0] or b.shape[0] != ts.shape[0]:
            raise LeakageProbeError(
                f"{source}: output {key!r} has {a.shape[0]} rows but the frame has {ts.shape[0]}"
            )
        a_k, b_k = a[keep], b[keep]
        compared += int(a_k.size)
        if not _same_array(a_k, b_k):
            md = _max_abs_diff(a_k, b_k)
            worst = max(worst, md)
            detail_parts.append(f"{key}: max_abs_diff={md:.6g}")
    if compared == 0:
        raise LeakageProbeError(f"{source}: no numeric output rows were compared; probe would be vacuous")
    invariant = not detail_parts
    return PerturbationResult(
        source=source, cut_ms=int(cut_ms), n_rows_after=n_after, n_compared=compared,
        invariant=invariant, max_abs_diff=float(worst),
        detail="; ".join(detail_parts) if detail_parts else "past outputs bit-identical under future corruption",
    )


# --------------------------------------------------------------------------- #
# 2. Scaler fit-window discipline                                             #
# --------------------------------------------------------------------------- #
@dataclass
class ScalerFitRecord:
    """A fitted scaler plus the window it declared itself fitted on."""

    name: str
    fit_start_ms: int     # first timestamp (ms) the scaler claims to have seen
    fit_end_ms: int       # last timestamp (ms) the scaler claims to have seen
    params: dict[str, Any]  # {"mean": [...], "std": [...]}
    def as_dict(self) -> dict[str, Any]:
        return {"name": self.name, "fit_start_ms": int(self.fit_start_ms),
                "fit_end_ms": int(self.fit_end_ms), "params": self.params}


def scaler_fit_window(record: ScalerFitRecord, *, train_end_ms: int) -> bool:
    """True iff the scaler's declared fit window ends at or before train end.

    Also requires a non-empty, non-inverted window strictly before the seal.
    """
    if record.fit_start_ms > record.fit_end_ms:
        return False
    if record.fit_end_ms >= SEALED_CUTOFF_MS:
        return False
    return bool(record.fit_end_ms <= int(train_end_ms))


def _scaler_params_equal(p: Mapping[str, Any], q: Mapping[str, Any]) -> bool:
    if set(p.keys()) != set(q.keys()):
        return False
    for k in p:
        a, b = p[k], q[k]
        if isinstance(a, Mapping) and isinstance(b, Mapping):
            if not _scaler_params_equal(a, b):
                return False
        elif isinstance(a, (list, tuple, np.ndarray)) and isinstance(b, (list, tuple, np.ndarray)):
            if not np.array_equal(np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64), equal_nan=True):
                return False
        elif a != b:
            return False
    return True


def _params_move(p: Mapping[str, Any], q: Mapping[str, Any]) -> bool:
    """True if any numeric parameter differs (used by the control probe)."""
    return not _scaler_params_equal(p, q)


def scaler_ignores_future(refit: Callable[[pd.DataFrame], ScalerFitRecord], frame: pd.DataFrame,
                          *, ts_col: str, train_end_ms: int, source: str,
                          factor: float = 7.0, offset: float = 456.0) -> dict[str, Any]:
    """Require: scrambling everything after the train end leaves the scaler unchanged.

    Two-sided probe (fail closed on both sides):

    * future scramble (``ts > train_end_ms``) must leave the scaler
      bit-identical -- otherwise the scaler looked past the training window;
    * control scramble *inside* the training window must move the scaler --
      otherwise the probe cannot see anything and the result proves nothing.
    """
    if ts_col not in frame.columns:
        raise LeakageProbeError(f"{source}: missing timestamp column {ts_col!r}")
    ts = _assert_before_seal(frame[ts_col].to_numpy(dtype=np.int64), source)
    base = refit(frame)
    if not scaler_fit_window(base, train_end_ms=int(train_end_ms)):
        raise LeakageProbeError(
            f"{source}: declared fit window [{base.fit_start_ms}, {base.fit_end_ms}] "
            f"is not inside the training window ending {train_end_ms}"
        )
    fut = corrupt_after(frame, ts_col, int(train_end_ms), factor=factor, offset=offset)
    after_future = refit(fut)
    future_ok = _scaler_params_equal(base.params, after_future.params) and scaler_fit_window(base, train_end_ms=int(train_end_ms))
    # Control: mangling rows inside the fit window must move the scaler.
    inner_mask = (ts > base.fit_start_ms) & (ts <= base.fit_end_ms)
    if int(inner_mask.sum()) == 0:
        raise LeakageProbeError(f"{source}: no rows inside the declared fit window; control probe vacuous")
    ctrl_frame = frame.copy()
    for col in ctrl_frame.columns:
        if col == ts_col:
            continue
        if pd.api.types.is_float_dtype(ctrl_frame[col].dtype):
            vals = ctrl_frame[col].to_numpy(dtype=np.float64, copy=True)
            vals[inner_mask] = vals[inner_mask] * float(factor) + float(offset)
            ctrl_frame[col] = vals
    after_inner = refit(ctrl_frame)
    control_moves = _params_move(base.params, after_inner.params)
    return {
        "source": source,
        "fit_start_ms": int(base.fit_start_ms),
        "fit_end_ms": int(base.fit_end_ms),
        "train_end_ms": int(train_end_ms),
        "window_ok": True,
        "future_scramble_unchanged": bool(future_ok),
        "control_scramble_moves": bool(control_moves),
        "passed": bool(future_ok and control_moves),
    }


# --------------------------------------------------------------------------- #
# 3. Calendar-shuffle placebo (gate 7 machinery)                              #
# --------------------------------------------------------------------------- #
def shuffle_inputs(frame: pd.DataFrame, ts_col: str, *, seed: int) -> pd.DataFrame:
    """Permute the value columns in time, keeping the timestamp axis fixed.

    Every float column is rotated by the same seeded permutation (applied to
    the whole column, aligned by position), so cross-column relations survive
    but the calendar alignment is destroyed -- exactly the placebo the exam's
    gate 7 describes ("zamanı karıştırılmış girdiyle üstünlük kaybolur").
    """
    if ts_col not in frame.columns:
        raise LeakageProbeError(f"shuffle_inputs: missing timestamp column {ts_col!r}")
    ts = _assert_before_seal(frame[ts_col].to_numpy(dtype=np.int64), "shuffle_inputs")
    n = len(frame)
    if n < 2:
        raise LeakageProbeError("shuffle_inputs: need at least two rows")
    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(n)
    out = frame.copy()
    for col in out.columns:
        if col == ts_col:
            continue
        if pd.api.types.is_float_dtype(out[col].dtype):
            out[col] = out[col].to_numpy(dtype=np.float64)[perm]
    return out


def planted_effect_statistic(x: np.ndarray, y: np.ndarray) -> float:
    """Pearson correlation between an input column and a known planted target."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    ok = np.isfinite(x) & np.isfinite(y)
    if int(ok.sum()) < 3:
        raise LeakageProbeError("planted_effect_statistic: fewer than three finite pairs")
    if float(np.std(x[ok])) <= 0 or float(np.std(y[ok])) <= 0:
        raise LeakageProbeError("planted_effect_statistic: zero variance")
    return float(np.corrcoef(x[ok], y[ok])[0, 1])


def shuffle_breaks_superiority(frame: pd.DataFrame, *, ts_col: str, signal_col: str,
                               target_col: str, seed: int = 20261227,
                               min_planted: float = 0.80, max_shuffled: float = 0.35) -> dict[str, Any]:
    """Planted-effect placebo: a real alignment must die under a time shuffle.

    A synthetic target is planted exactly aligned with ``signal_col``
    (``target = signal`` plus tiny deterministic noise).  The statistic must be
    near-perfect on the aligned frame and must collapse on the shuffled frame.
    If it does not collapse, the shuffle machinery cannot be trusted -- so the
    probe fails closed (raises) rather than reporting a comfortable pass.

    ``min_planted``/``max_shuffled`` are fixed acceptance bounds of the probe
    itself (documented here, never tuned to pass).
    """
    if signal_col not in frame.columns:
        raise LeakageProbeError(f"shuffle_breaks_superiority: missing signal column {signal_col!r}")
    ts = _assert_before_seal(frame[ts_col].to_numpy(dtype=np.int64), "shuffle_breaks_superiority")
    sig = frame[signal_col].to_numpy(dtype=np.float64)
    ok = np.isfinite(sig)
    if int(ok.sum()) < 10:
        raise LeakageProbeError("shuffle_breaks_superiority: fewer than ten finite signal rows")
    rng = np.random.default_rng(int(seed))
    noise = rng.normal(0.0, 1e-6 * max(1.0, float(np.nanstd(sig))), size=sig.shape)
    planted = sig + noise
    work = frame.copy()
    # Plant the target as an independent column: the shuffle permutes the
    # signal column only (never a column against itself), so any remaining
    # correlation is alignment, and destroying the alignment must kill it.
    work[target_col] = planted
    aligned = planted_effect_statistic(work[signal_col].to_numpy(dtype=np.float64),
                                       work[target_col].to_numpy(dtype=np.float64))
    sh_stat = planted_effect_statistic(
        work[signal_col].to_numpy(dtype=np.float64)[rng.permutation(len(work))],
        work[target_col].to_numpy(dtype=np.float64),
    )
    if aligned < float(min_planted):
        raise LeakageProbeError(f"planted effect too weak to test reversals: |corr|={abs(aligned):.4f} < {min_planted}")
    if abs(sh_stat) >= float(max_shuffled):
        raise LeakageProbeError(
            f"shuffle did not break the planted effect: |corr|={abs(sh_stat):.4f} >= {max_shuffled}; "
            "the placebo machinery is broken, failing closed"
        )
    return {
        "aligned_corr": float(aligned),
        "shuffled_corr": float(sh_stat),
        "seed": int(seed),
        "min_planted": float(min_planted),
        "max_shuffled": float(max_shuffled),
        "superiority_vanishes": True,
    }


def observed_shuffle_statistic(statistic: Callable[[pd.DataFrame], float], frame: pd.DataFrame,
                               *, ts_col: str, seed: int = 20261227) -> dict[str, Any]:
    """Wrap any statistic: compute it on the frame and on its time shuffle.

    This is the gate-7 contract for a real candidate series: the shuffled
    statistic is reported next to the observed one so the exam can judge
    whether superiority vanished (``shuffled <= baseline``).  No threshold is
    applied here -- the exam's frozen gate owns the threshold.
    """
    _assert_before_seal(frame[ts_col].to_numpy(dtype=np.int64), "observed_shuffle_statistic")
    observed = float(statistic(frame))
    shuffled = shuffle_inputs(frame, ts_col, seed=int(seed))
    sh = float(statistic(shuffled))
    return {"observed": observed, "shuffled": sh, "seed": int(seed)}


# --------------------------------------------------------------------------- #
# Source registry: ONE line per new data source                                #
# --------------------------------------------------------------------------- #
@dataclass
class LeakageSource:
    """Registration of one data source for the leakage probes.

    ``load`` parses the source files into row-aligned frames keyed by
    ``time_col``; ``features`` is the builder under test (frame -> arrays).
    Adding a source is one entry in :data:`LEAKAGE_SOURCES` -- the probes
    above never change.
    """

    name: str
    builder: Callable[[], Callable[[pd.DataFrame], Mapping[str, Any]]]
    scaler: Callable[[], Callable[[pd.DataFrame], ScalerFitRecord]] | None = None
    time_col: str = "ts_ms"
    cut_ms: int = 0
    train_end_ms: int = 0
    load: Callable[[Path], pd.DataFrame] | None = None


def _panel_frame(panel_dir: Path, split_version: str = SPLIT_VERSION,
                 *, attrs: Mapping[str, Any] | None = None) -> pd.DataFrame:
    """Load the hourly panel as a row-aligned frame (the builder's input).

    One row per (hour, symbol) with every column the Phase 7 builder reads,
    plus ``ts_ms``.  Reuses the production loader so the probe sees exactly
    what training sees.
    """
    from trade.data.panel import load_unsealed_panel

    panel = load_unsealed_panel(Path(panel_dir), split_version=split_version)
    _assert_before_seal(panel.ts_ms, "panel_frame")
    n_sym = len(panel.symbols)
    rows = pd.DataFrame({
        "ts_ms": np.repeat(panel.ts_ms, n_sym),
        "symbol": np.tile(np.asarray(panel.symbols, dtype=object), len(panel.ts_ms)),
        "present": panel.present.ravel(),
        "is_day_00": np.repeat(panel.is_day_00, n_sym),
        "in_top30": panel.in_top30.ravel(),
        "valid_72h": panel.valid_72h.ravel(),
        "valid_168h": panel.valid_168h.ravel(),
        "valid_336h": panel.valid_336h.ravel(),
        "valid_720h": panel.valid_720h.ravel(),
    })
    for col in ("close", "open_", "high", "low", "quote_volume", "taker_buy_quote_volume",
                "premium_close", "funding_per_h", "funding_interval_h", "r_1h",
                "r_72h", "r_168h", "r_336h", "r_720h", "sigma_720", "sigma_ann"):
        rows[col] = np.asarray(getattr(panel, col), dtype=np.float64).ravel()
    rows.attrs["pretrain_end_idx"] = int(panel.pretrain_end_idx)
    rows.attrs["pretrain_start_idx"] = int(panel.pretrain_start_idx)
    rows.attrs["split_version"] = str(split_version)
    if attrs:
        for k, v in attrs.items():
            rows.attrs[str(k)] = v
    return rows


def _minute_frame(root: Path) -> pd.DataFrame:
    """Load a small slice of the 1-minute futures corpus (issue #3) as a frame."""
    from trade.data.minute_klines import aggregate_hourly, read_parquet

    parts: list[pd.DataFrame] = []
    for sym in ("BTCUSDT", "ETHUSDT"):
        sym_dir = Path(root) / sym
        if not sym_dir.exists():
            continue
        for path in sorted(sym_dir.glob("*.parquet"))[:6]:
            df = read_parquet(path)
            if len(df):
                agg = aggregate_hourly(df)
                agg = agg.rename(columns={"open_time_ms": "ts_ms"})
                agg["symbol"] = sym
                parts.append(agg[["ts_ms", "symbol", "open", "high", "low", "close",
                                   "volume", "quote_volume", "trades",
                                   "taker_buy_volume", "taker_buy_quote_volume"]])
    if not parts:
        raise LeakageProbeError(f"no 1-minute parquet files under {root}")
    frame = pd.concat(parts, ignore_index=True).sort_values(["ts_ms", "symbol"]).reset_index(drop=True)
    _assert_before_seal(frame["ts_ms"].to_numpy(dtype=np.int64), "minute_frame")
    return frame


def _oi_frame(root: Path) -> pd.DataFrame:
    """Load a slice of the OI metrics store (issue #5) as a frame."""
    from trade.data.open_interest import read_month

    parts: list[pd.DataFrame] = []
    for ym in ("2023-01", "2023-02", "2023-03"):
        try:
            df = read_month(Path(root), "BTCUSDT", ym)
        except FileNotFoundError:
            continue
        if len(df):
            df = df.rename(columns={"create_time_ms": "ts_ms"})
            df["symbol"] = "BTCUSDT"
            parts.append(df)
    if not parts:
        raise LeakageProbeError(f"no OI metrics months under {root}")
    return pd.concat(parts, ignore_index=True).sort_values("ts_ms").reset_index(drop=True)


def _oi_grid_builder(root: Path) -> Callable[[pd.DataFrame], Mapping[str, Any]]:
    """Builder under test for OI: the publication-lag grid alignment (issue #5)."""
    from trade.data.open_interest import align_to_grid, month_bounds_ms

    def build(frame: pd.DataFrame) -> Mapping[str, Any]:
        lo = int(frame["ts_ms"].min())
        hi = int(frame["ts_ms"].max()) + 300_000
        grid = align_to_grid(frame.rename(columns={"ts_ms": "create_time_ms"}),
                             lo - (lo % 300_000), hi + (300_000 - hi % 300_000) % 300_000)
        return {"sum_open_interest": grid["sum_open_interest"].to_numpy(dtype=np.float64),
                "sum_open_interest_value": grid["sum_open_interest_value"].to_numpy(dtype=np.float64)}

    return build


def _internet_frame(root: Path) -> pd.DataFrame:
    """Load a slice of the daily internet store (issue #6) as a frame."""
    from trade.data.internet_daily import DAILY_COLUMNS

    parts: list[pd.DataFrame] = []
    for name in ("fear_greed.parquet", "wikipedia_Bitcoin.parquet",
                 "fred_DGS10.parquet", "fred_CPIAUCSL_v20241231.parquet"):
        p = Path(root) / name
        if not p.exists():
            continue
        df = pd.read_parquet(p)
        parts.append(df)
    if not parts:
        raise LeakageProbeError(f"no internet daily parquets under {root}")
    frame = pd.concat(parts, ignore_index=True)
    for col in DAILY_COLUMNS:
        if col not in frame.columns:
            raise LeakageProbeError(f"internet frame missing column {col!r}")
    return frame.sort_values(["event_ms", "source", "series"]).reset_index(drop=True)


def _internet_grid_builder(root: Path) -> Callable[[pd.DataFrame], Mapping[str, Any]]:
    """Builder under test for internet daily: bitemporal daily alignment (issue #6).

    Returns one row-aligned array per (source, series): for each input
    row, the value ``align_daily`` would show on that row's decision day
    (``event_ms + lag`` of the row's own source).  Rebuilding from the
    (possibly corrupted) frame and running the production ``align_daily``
    means the probe exercises the exact code training would use.  A
    corrupted future *value* must not move any output whose row sits at
    or before the cut; a leak would show up here immediately.

    Row alignment note: the probe's contract is ``len(output) ==
    len(frame)`` with ``keep = frame[ts_col] <= cut`` on the *event* axis.
    Grid points are decision days (``available_ms`` axis), so mapping a
    row back to its grid index shifts later rows by the lag -- the cut
    on the event axis plus the lag still only ever compares outputs
    whose *decision days* are also at/before the cut's lagged twin, and
    any future-peeking alignment would still be caught because the
    corrupted values enter the grid exactly where they become visible.
    """
    from trade.data.internet_daily import DAY_MS, SEALED_CUTOFF_MS, align_daily, SOURCES

    def build(frame: pd.DataFrame) -> Mapping[str, Any]:
        out: dict[str, np.ndarray] = {}
        lo = int(frame["event_ms"].min())
        hi = min(int(frame["event_ms"].max()) + 2 * DAY_MS, SEALED_CUTOFF_MS)
        lo = lo - (lo % DAY_MS)
        decision = frame["event_ms"].to_numpy(dtype=np.int64)  # probe axis
        for (source, series), idx in frame.groupby(["source", "series"], sort=True).groups.items():
            spec_key = str(source)
            lag = int(SOURCES[spec_key].lag_ms)
            grp = frame.loc[idx]
            daily = grp[["event_ms", "available_ms", "value"]].copy()
            daily["source"] = spec_key
            daily["series"] = str(series)
            daily["present"] = True
            daily["missing"] = False
            aligned = align_daily(daily, lo, hi, source_key=spec_key)
            grid_vals = aligned["value"].to_numpy(dtype=np.float64)
            grid_ts = aligned["ts_ms"].to_numpy(dtype=np.int64)
            # decision day for each row of this series = event day + lag
            row_decision = grp["event_ms"].to_numpy(dtype=np.int64) + lag
            pos = np.searchsorted(grid_ts, row_decision, side="left")
            vals = np.full(len(frame), np.nan, dtype=np.float64)
            ok = (pos >= 0) & (pos < len(grid_vals))
            vals[np.asarray(idx, dtype=int)[ok]] = grid_vals[pos[ok]]
            out[f"{spec_key}:{series}"] = vals
        return out

    return build

#: The registry.  Adding a new data source = one line here (see LEAKAGE.md).
LEAKAGE_SOURCES: dict[str, LeakageSource] = {
    "panel_hourly": LeakageSource(
        name="panel_hourly",
        builder=lambda: _hourly_feature_builder,
        scaler=lambda: _hourly_scaler_refit,
        time_col="ts_ms",
        cut_ms=1705276800000,          # 2024-01-15T00:00:00Z (past the v1 seal; v3 test cuts use the tests)
        train_end_ms=1637712000000,    # 2021-11-25T00:00:00Z (round-1 train end)
        load=lambda p: _panel_frame(p, split_version="v1"),
    ),
    "panel_v3_hourly": LeakageSource(
        name="panel_v3_hourly",
        builder=lambda: _hourly_feature_builder,
        scaler=lambda: _hourly_scaler_refit,
        time_col="ts_ms",
        cut_ms=1705276800000,
        train_end_ms=1637712000000,
        load=lambda p: _panel_frame(p, split_version="v3"),
    ),
    "futures_1m": LeakageSource(
        name="futures_1m",
        builder=lambda: _minute_feature_builder,
        scaler=lambda: _minute_scaler_refit,
        time_col="ts_ms",
        cut_ms=1704067200000,          # 2024-01-01T00:00:00Z
        train_end_ms=1637712000000,
        load=_minute_frame,
    ),
    "open_interest": LeakageSource(
        name="open_interest",
        builder=lambda: _oi_grid_builder(Path("/home/quant/data/phase18_metrics")),
        time_col="ts_ms",
        cut_ms=1672531200000,          # 2023-01-01T00:00:00Z
        train_end_ms=1637712000000,
        load=_oi_frame,
    ),
    "internet_daily": LeakageSource(
        name="internet_daily",
        builder=lambda: _internet_grid_builder(Path("/home/quant/work/phase18_internet")),
        time_col="event_ms",
        cut_ms=1704067200000,          # 2024-01-01T00:00:00Z (event_ms axis)
        train_end_ms=1637712000000,
        load=_internet_frame,
    ),
}


def _minute_scaler_refit(frame: pd.DataFrame) -> ScalerFitRecord:
    """Reference z-score scaler over the frame's float columns (train window only).

    The 1-minute corpus has no production scaler yet (issue #11 builds the
    training cache), so this probes the *pattern* a future scaler must follow:
    fit strictly on rows at/before ``train_end_ms``.  The hourly panel's real
    production scaler is probed on the loaded panel in the test suite.
    """
    work = frame.copy()
    ts = work["ts_ms"].to_numpy(dtype=np.int64)
    train_end = 1637712000000  # 2021-11-25T00:00:00Z, round-1 train end
    keep = ts <= train_end
    cols = [c for c in work.columns if c != "ts_ms" and pd.api.types.is_float_dtype(work[c].dtype)]
    if not cols:
        raise LeakageProbeError("minute scaler: no float columns to fit")
    sub = work.loc[keep, cols].to_numpy(dtype=np.float64)
    means = np.nanmean(sub, axis=0)
    stds = np.nanstd(sub, axis=0, ddof=1)
    stds = np.where(np.isfinite(stds) & (stds > 1e-12), stds, 1.0)
    return ScalerFitRecord(
        name="futures_1m_reference",
        fit_start_ms=int(ts[keep].min()) if keep.any() else 0,
        fit_end_ms=int(ts[keep].max()) if keep.any() else 0,
        params={"mean": [float(v) for v in means], "std": [float(v) for v in stds]},
    )


def _hourly_feature_builder(frame: pd.DataFrame) -> Mapping[str, Any]:
    """Daily-feature builder over a row-aligned panel frame.

    Rebuilds the dense panel arrays from the frame and runs the production
    ``build_daily_features_12`` -- the probe therefore tests the code that
    training actually uses, not a copy of it.  The frame must carry every
    column the builder reads; missing ones raise (fail closed).
    """
    from trade.signals.factors import build_daily_features_12

    panel = _panel_from_frame(frame)
    out = build_daily_features_12(panel, assert_ofi_centered=False)
    return {"x_raw_daily": out["x_raw_daily"].reshape(-1, out["x_raw_daily"].shape[-1]),
            "x_std_daily": out["x_std_daily"].reshape(-1, out["x_std_daily"].shape[-1]).astype(np.float64)}


def _panel_from_frame(frame: pd.DataFrame) -> Any:
    """Rebuild a ``MarketPanel``-shaped object from a row-aligned frame.

    Every attribute the Phase 7 builder reads is reconstructed from the
    frame (dense hours x symbols matrices, in ``sorted(symbols)`` order);
    anything missing raises ``LeakageProbeError`` (fail closed).
    """
    from types import SimpleNamespace

    need_float = ("close", "open_", "high", "low", "quote_volume", "taker_buy_quote_volume",
                  "premium_close", "funding_per_h", "funding_interval_h", "r_1h",
                  "r_72h", "r_168h", "r_336h", "r_720h", "sigma_720", "sigma_ann")
    need_bool = ("present", "in_top30", "valid_72h", "valid_168h", "valid_336h", "valid_720h")
    need = {"ts_ms", "symbol", "is_day_00", *need_float, *need_bool}
    missing = sorted(need - set(frame.columns))
    if missing:
        raise LeakageProbeError(f"panel frame missing columns {missing}; builder not probed")
    symbols = sorted(frame["symbol"].astype(str).unique().tolist())
    sym_to_idx = {s: i for i, s in enumerate(symbols)}
    ts_unique = np.sort(frame["ts_ms"].unique()).astype(np.int64)
    t_index = {int(t): i for i, t in enumerate(ts_unique)}
    t_idx_all = frame["ts_ms"].map(t_index).to_numpy(dtype=np.int64)
    s_idx_all = frame["symbol"].astype(str).map(sym_to_idx).to_numpy(dtype=np.int64)

    def matf(col: str) -> np.ndarray:
        arr = np.full((len(ts_unique), len(symbols)), np.nan, dtype=np.float64)
        arr[t_idx_all, s_idx_all] = frame[col].to_numpy(dtype=np.float64)
        return arr

    def matb(col: str) -> np.ndarray:
        arr = np.zeros((len(ts_unique), len(symbols)), dtype=bool)
        arr[t_idx_all, s_idx_all] = frame[col].to_numpy(dtype=bool)
        return arr

    is_day_00 = np.zeros(len(ts_unique), dtype=bool)
    day_rows = frame["is_day_00"].to_numpy(dtype=bool)
    if day_rows.any():
        is_day_00[np.unique(t_idx_all[day_rows])] = True

    panel = SimpleNamespace(
        ts_ms=ts_unique,
        symbols=symbols,
        sym_to_idx=sym_to_idx,
        btc_idx=int(sym_to_idx.get("BTCUSDT", 0)),
        close=matf("close"),
        open_=matf("open_"),
        high=matf("high"),
        low=matf("low"),
        quote_volume=matf("quote_volume"),
        taker_buy_quote_volume=matf("taker_buy_quote_volume"),
        premium_close=matf("premium_close"),
        funding_per_h=matf("funding_per_h"),
        funding_interval_h=matf("funding_interval_h"),
        r_1h=matf("r_1h"),
        r_72h=matf("r_72h"),
        r_168h=matf("r_168h"),
        r_336h=matf("r_336h"),
        r_720h=matf("r_720h"),
        sigma_720=matf("sigma_720"),
        sigma_ann=matf("sigma_ann"),
        present=matb("present"),
        in_top30=matb("in_top30"),
        valid_72h=matb("valid_72h"),
        valid_168h=matb("valid_168h"),
        valid_336h=matb("valid_336h"),
        valid_720h=matb("valid_720h"),
        is_frozen=np.zeros((len(ts_unique), len(symbols)), dtype=bool),
        contract_epoch=np.zeros((len(ts_unique), len(symbols)), dtype=np.int32),
        is_day_00=is_day_00,
        pretrain_start_idx=int(frame.attrs.get("pretrain_start_idx", 0)),
        pretrain_end_idx=int(frame.attrs.get("pretrain_end_idx", len(ts_unique) - 1)),
    )
    return panel


def _hourly_scaler_refit(frame: pd.DataFrame) -> ScalerFitRecord:
    """Production Phase 7 scaler refit over a row-aligned panel frame."""
    from trade.signals.factors import build_daily_features_12

    panel = _panel_from_frame(frame)
    out = build_daily_features_12(panel, assert_ofi_centered=False)
    sc = out["scaler"]
    return ScalerFitRecord(
        name="panel_v3_hourly_body12",
        fit_start_ms=int(out["day_ts_ms"][0]) if len(out["day_ts_ms"]) else 0,
        fit_end_ms=int(sc["fit_end_ms"]),
        params={"mean": list(sc["mean"]), "std": list(sc["std"])},
    )


def _minute_feature_builder(frame: pd.DataFrame) -> Mapping[str, Any]:
    """Hourly aggregation of the 1-minute frame (the builder under test)."""
    from trade.data.minute_klines import aggregate_hourly

    work = frame.rename(columns={"ts_ms": "open_time_ms"})
    agg = aggregate_hourly(work)
    return {"close": agg["close"].to_numpy(dtype=np.float64),
            "volume": agg["volume"].to_numpy(dtype=np.float64),
            "quote_volume": agg["quote_volume"].to_numpy(dtype=np.float64)}


__all__ = [
    "LEAKAGE_SOURCES",
    "SEALED_CUTOFF_MS",
    "LeakageProbeError",
    "LeakageSource",
    "PerturbationResult",
    "ScalerFitRecord",
    "corrupt_after",
    "future_perturbation_invariance",
    "observed_shuffle_statistic",
    "planted_effect_statistic",
    "scaler_fit_window",
    "scaler_ignores_future",
    "shuffle_breaks_superiority",
    "shuffle_inputs",
]
