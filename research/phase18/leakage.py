"""Phase 18 leakage-test harness (issue #8): perturbation, scaler-fit and shuffle checks.

This is the machinery behind the "no future leak" promise of the Phase 18 exam
(DESIGN.md sections 4 and 6, gate 7).  Three independent probes are provided:

1. ``future_perturbation_invariance`` -- corrupt everything *after* a cut time
   and require every output at or before the cut to stay bit-identical.  This is
   the direct test of "future data cannot change past outputs".  Builders whose
   output rows are not aligned with the frame rows (daily features sampled from
   an hourly panel frame, hourly bars aggregated from 1-minute rows, a dense
   grid built from sparse snapshots) declare the timestamp of every output row
   with ``output_ts``; comparison is then aligned by those timestamps rather
   than by position, and outputs with no timestamp are still rejected.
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
  its builder callable, its output timestamps (when the builder re-clocks the
  frame), its loader, and probe cut/train-end values that lie inside the
  loaded slice.  Adding a source never edits the probe code.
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
                                   compare_keys: Sequence[str] | None = None,
                                   output_ts: Mapping[str, Any] | None = None) -> PerturbationResult:
    """Require: outputs at/before ``cut_ms`` are unchanged when the future is mangled.

    ``build(frame)`` returns a mapping whose values are arrays.  By default each
    output is expected row-aligned with the frame rows (the
    ``build_daily_features_12`` style when fed an already-daily frame); rows are
    selected by ``frame[ts_col] <= cut_ms``.  When a builder returns arrays on a
    different clock than the frame (daily rows from an hourly frame, hourly bars
    from 1-minute rows, a dense grid from sparse snapshots), pass ``output_ts``:
    either a mapping from output key to the timestamp of every output *row*
    (or the special key ``"*"`` applying to every numeric output), or -- for a
    builder that flattens a ``(days, symbols, features)`` tensor into one long
    vector of rows -- the timestamp of every flattened *cell*, in flattening
    order.  Comparison is aligned by those timestamps: outputs stamped
    at/before the cut must be bit-identical (``atol=0``) between the clean and
    corrupted builds, and a numeric output with no timestamps still raises
    rather than being skipped.  A 2-D output whose first axis carries stamps
    is compared row-wise; a flattened tensor is compared cell-wise.
    ``compare_keys`` restricts which outputs are compared (default: every
    array-like value).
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
    if not isinstance(clean, Mapping) or not isinstance(dirty, Mapping):
        raise LeakageProbeError(f"{source}: builder must return a mapping of outputs")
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
        ots_raw = None
        if output_ts is not None:
            if key in output_ts:
                ots_raw = output_ts[key]
            elif "*" in output_ts:
                ots_raw = output_ts["*"]
        if ots_raw is not None:
            ots = _assert_before_seal(np.asarray(ots_raw, dtype=np.int64), f"{source}:{key} output_ts")
            # Two honest alignments: per output *row* (ots length == first
            # axis), or per flattened *cell* (ots length == total size, for
            # builders that melt a (days, symbols, features) tensor).  Anything
            # else is a shape lie and fails closed.  ``a`` here is the melted
            # 2-D view (rows x features) the probe builders return, so a
            # per-row clock has one stamp per melted row and a per-cell clock
            # has one stamp per melted row repeated across features -- both
            # share the same length (``a.shape[0]``); the cell case is told
            # apart by its non-decreasing-but-repeating stamps.
            if a.shape != b.shape:
                raise LeakageProbeError(f"{source}: output {key!r} shape changed between builds")
            if ots.shape[0] == a.shape[0] and ots.shape[0] == b.shape[0]:
                # Row/cell alignment over the melted first axis.  Require a
                # non-decreasing clock; a strictly increasing clock is the
                # common case (grid/hourly outputs), repeated stamps are the
                # flattened-tensor case (one stamp per symbol within a day).
                if ots.size > 1 and not bool(np.all(np.diff(ots) >= 0)):
                    raise LeakageProbeError(
                        f"{source}: output_ts for {key!r} is not non-decreasing; "
                        "stamp-aligned comparison would be ambiguous"
                    )
                keep_out = ots <= int(cut_ms)
                if int(keep_out.sum()) == 0:
                    raise LeakageProbeError(
                        f"{source}: no output rows of {key!r} at or before the cut; nothing to compare"
                    )
                a_k, b_k = a[keep_out], b[keep_out]
                n_after = max(n_after, int((ots > int(cut_ms)).sum()))
            elif ots.shape[0] == a.size and a.ndim >= 1:
                # Per-cell clock over a genuinely flattened 1-D output.
                if ots.size > 1 and not bool(np.all(np.diff(ots) >= 0)):
                    raise LeakageProbeError(
                        f"{source}: output_ts for {key!r} is not non-decreasing; "
                        "cell-aligned comparison would be ambiguous"
                    )
                keep_out = ots <= int(cut_ms)
                if int(keep_out.sum()) == 0:
                    raise LeakageProbeError(
                        f"{source}: no output cells of {key!r} at or before the cut; nothing to compare"
                    )
                a_k, b_k = (a.ravel()[keep_out], b.ravel()[keep_out])
                n_after = max(n_after, int((ots > int(cut_ms)).sum()))
            else:
                raise LeakageProbeError(
                    f"{source}: output {key!r} has shape {a.shape} but "
                    f"{ots.shape[0]} output timestamps (need one stamp per row or per flattened cell)"
                )
        else:
            if a.shape[0] != ts.shape[0] or b.shape[0] != ts.shape[0]:
                raise LeakageProbeError(
                    f"{source}: output {key!r} has {a.shape[0]} rows but the frame has {ts.shape[0]} "
                    "(declare output_ts to align a re-clocked builder)"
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
      bit-identical -- otherwise the scaler looked past the training window.
      The *post-scramble* record must also still declare a fit window inside
      training and with the same ``fit_start``/``fit_end`` as the base fit: a
      refit whose window drifts outside training after the scramble fails even
      if its parameters happen not to move;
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
    after_window_ok = scaler_fit_window(after_future, train_end_ms=int(train_end_ms))
    window_unchanged = (
        int(after_future.fit_start_ms) == int(base.fit_start_ms)
        and int(after_future.fit_end_ms) == int(base.fit_end_ms)
    )
    future_ok = (
        _scaler_params_equal(base.params, after_future.params)
        and after_window_ok
        and window_unchanged
    )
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
        "after_fit_start_ms": int(after_future.fit_start_ms),
        "after_fit_end_ms": int(after_future.fit_end_ms),
        "train_end_ms": int(train_end_ms),
        "window_ok": True,
        "after_future_window_ok": bool(after_window_ok),
        "fit_window_unchanged": bool(window_unchanged),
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
    ``time_col``; ``builder`` is the feature builder under test (frame ->
    arrays).  ``output_ts`` (optional) gives, per output key (or ``"*"`` for
    every numeric output), the timestamp of every output row -- needed
    whenever the builder re-clocks the frame (daily from hourly, hourly from
    1-minute, grid from snapshots).  ``cut_ms``/``train_end_ms`` are the
    probe cut and the training end *for the slice ``load`` returns*; they must
    lie strictly inside that slice or the probes raise as vacuous.  Adding a
    source is one entry in :data:`LEAKAGE_SOURCES` -- the probes above never
    change.
    """

    name: str
    builder: Callable[[], Callable[[pd.DataFrame], Mapping[str, Any]]]
    scaler: Callable[[], Callable[[pd.DataFrame], ScalerFitRecord]] | None = None
    time_col: str = "ts_ms"
    cut_ms: int = 0
    train_end_ms: int = 0
    load: Callable[[Path], pd.DataFrame] | None = None
    output_ts: Callable[[pd.DataFrame], Mapping[str, Any]] | None = None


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
    # Keep the builder-visible slice small and inside its guard: the
    # production feature builder is v1-sealed at 2023-12-18, so the v3
    # registration probes the v3 panel sliced before that date (the rest of
    # the v3 dev window is K1-v2's, not the feature builder's -- LEAKAGE.md).
    # For v1, keep pretrain + the first days of selection: enough future,
    # after the cut, for a non-vacuous probe without carrying the whole panel.
    # The v3 slice additionally starts 90 days before its end (plus the 720h
    # burn-in the features need): the full v3 frame is ~6M rows and the
    # production builder's temporaries over it do not fit alongside the other
    # work on this shared 12 GB machine -- the probe's contract (past outputs
    # bit-identical under future corruption; scaler window inside training)
    # is identical on the tail slice, which still contains ~90 post-burn-in
    # days and a cut one day before its end.
    if split_version == "v3":
        slice_end_ms = 1702854000000   # 2023-12-17T23:00:00Z (last hour < 2023-12-18)
        slice_start_ms = 1692486000000  # slice end - 90 days - 720h burn-in
    else:
        slice_end_ms = 1665619200000   # 2022-10-13T00:00:00Z (selection start + 1 day)
        slice_start_ms = int(np.asarray(panel.ts_ms, dtype=np.int64)[0])
    ts_all = np.asarray(panel.ts_ms, dtype=np.int64)
    i0 = int(np.searchsorted(ts_all, slice_start_ms, side="left"))
    i1 = int(np.searchsorted(ts_all, slice_end_ms, side="right"))
    n_hours = i1 - i0
    if n_hours <= 0:
        raise LeakageProbeError(f"panel_frame: empty slice for split_version={split_version}")
    ts_s = ts_all[i0:i1]
    # Re-base pretrain indices onto the sliced clock (production indices are
    # absolute into the full panel); clip the end to the slice.
    pre_start_idx = max(0, int(panel.pretrain_start_idx) - i0)
    pre_end_idx = min(int(panel.pretrain_end_idx), i1 - 1) - i0
    rows = pd.DataFrame({
        "ts_ms": np.repeat(ts_s, n_sym),
        "symbol": np.tile(np.asarray(panel.symbols, dtype=object), n_hours),
        "present": np.asarray(panel.present, dtype=bool)[i0:i1].ravel(),
        "is_day_00": np.repeat(np.asarray(panel.is_day_00, dtype=bool)[i0:i1], n_sym),
        "in_top30": np.asarray(panel.in_top30, dtype=bool)[i0:i1].ravel(),
        "valid_72h": np.asarray(panel.valid_72h, dtype=bool)[i0:i1].ravel(),
        "valid_168h": np.asarray(panel.valid_168h, dtype=bool)[i0:i1].ravel(),
        "valid_336h": np.asarray(panel.valid_336h, dtype=bool)[i0:i1].ravel(),
        "valid_720h": np.asarray(panel.valid_720h, dtype=bool)[i0:i1].ravel(),
    })
    for col in ("close", "open_", "high", "low", "quote_volume", "taker_buy_quote_volume",
                "premium_close", "funding_per_h", "funding_interval_h", "r_1h",
                "r_72h", "r_168h", "r_336h", "r_720h", "sigma_720", "sigma_ann"):
        rows[col] = np.asarray(getattr(panel, col), dtype=np.float64)[i0:i1].ravel()
    rows.attrs["pretrain_end_idx"] = int(pre_end_idx)
    rows.attrs["pretrain_start_idx"] = int(pre_start_idx)
    rows.attrs["split_version"] = str(split_version)
    rows.attrs["slice_end_ms"] = int(slice_end_ms)
    rows.attrs["slice_start_ms"] = int(slice_start_ms)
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
    frame = pd.concat(parts, ignore_index=True).sort_values("ts_ms").reset_index(drop=True)
    _assert_before_seal(frame["ts_ms"].to_numpy(dtype=np.int64), "oi_frame")
    return frame


def _oi_grid_ts(frame: pd.DataFrame) -> tuple[int, int]:
    """Grid bounds the OI builder uses: 5-minute floor/ceil around the frame."""
    lo = int(frame["ts_ms"].min())
    hi = int(frame["ts_ms"].max()) + 300_000
    return lo - (lo % 300_000), hi + (300_000 - hi % 300_000) % 300_000


def _oi_output_ts(frame: pd.DataFrame) -> np.ndarray:
    """Timestamps of the dense 5-minute grid rows the OI builder returns."""
    lo, hi = _oi_grid_ts(frame)
    return np.arange(lo, hi, 300_000, dtype=np.int64)


def _minute_output_ts(frame: pd.DataFrame) -> np.ndarray:
    """Hourly output stamps of the 1-minute builder: distinct hour starts.

    The builder aggregates *all* symbols' minutes together (its probe
    contract), so the output clock is the sorted set of hour floors present
    in the frame -- exactly ``aggregate_hourly``'s row order.
    """
    hours = (frame["ts_ms"].to_numpy(dtype=np.int64) // 3_600_000) * 3_600_000
    return np.unique(hours).astype(np.int64)


def _panel_output_ts(frame: pd.DataFrame) -> np.ndarray:
    """Cell stamps of the panel builder's flattened daily outputs.

    The production builder returns ``(days, symbols, features)`` tensors and
    the probe builder melts them to ``(days*symbols, features)`` rows, so one
    output row mixes all features of one (day, symbol) cell.  The honest
    stamp per flattened row is therefore its day's 00:00Z timestamp repeated
    once per symbol: ``day_ts`` repeated ``n_symbols`` times, in day-major
    order (the same order ``reshape(-1, F)`` produces).  The stamp sequence
    is non-decreasing and each value repeats ``n_symbols`` times.
    """
    ts_vals = np.asarray(frame["ts_ms"], dtype=np.int64)
    day_mask = frame["is_day_00"].astype(bool).to_numpy()
    day_ts = np.unique(ts_vals[day_mask]).astype(np.int64)
    if day_ts.size == 0:
        raise LeakageProbeError("panel frame has no is_day_00 rows; daily outputs have no stamps")
    n_sym = int(frame["symbol"].astype(str).nunique())
    if n_sym <= 0:
        raise LeakageProbeError("panel frame has no symbols; daily outputs have no stamps")
    return np.repeat(day_ts, n_sym).astype(np.int64)


def _oi_grid_builder(root: Path) -> Callable[[pd.DataFrame], Mapping[str, Any]]:
    """Builder under test for OI: the publication-lag grid alignment (issue #5)."""
    from trade.data.open_interest import align_to_grid

    def build(frame: pd.DataFrame) -> Mapping[str, Any]:
        lo, hi = _oi_grid_ts(frame)
        grid = align_to_grid(frame.rename(columns={"ts_ms": "create_time_ms"}), lo, hi)
        return {"sum_open_interest": grid["sum_open_interest"].to_numpy(dtype=np.float64),
                "sum_open_interest_value": grid["sum_open_interest_value"].to_numpy(dtype=np.float64)}

    return build


def _oi_scaler_refit(frame: pd.DataFrame) -> ScalerFitRecord:
    """Reference z-score scaler for OI (train window only).

    OI has no production scaler yet, so the registry's ``scaler=None`` is the
    honest default and the scaler probe is skipped for OI.  This helper is
    kept tested (via a parametrized train end) so registration is a one-line
    swap when a production OI scaler lands; it is *not* wired into
    ``LEAKAGE_SOURCES`` today.
    """
    raise LeakageProbeError(
        "OI has no refit wired (scaler=None in LEAKAGE_SOURCES); "
        "register a production refit before probing"
    )


#: Registered probe windows.  Each entry's ``cut_ms``/``train_end_ms`` lies
#: strictly inside the slice its ``load`` returns (measured against the real
#: loaders), so neither probe is vacuous:
#:
#: * ``panel_hourly`` (v1 loader, sliced to the pretrain window + selection
#:   head): train end is the v1 pretrain last-valid hour (2022-10-09 22:00Z);
#:   the production scaler's declared fit end (last pretrain day 00:00Z,
#:   2022-10-10) is at/before it.  The future cut (2022-10-12, selection
#:   start) sits *after* the fit window, so scrubbing the future cannot move
#:   the already-fitted scaler either -- with a cut inside the fit window,
#:   ``x_std_daily`` *legitimately* moves (its scaler saw the scrambled fit
#:   rows), which is probe B's sensitivity control in ``measure_leakage.py``,
#:   not a leak.
#: * ``panel_v3_hourly`` (v3 loader, tail slice before the builder's guard):
#:   the production feature builder is v1-sealed at 2023-12-18, so the slice
#:   ends 2023-12-17 23:00Z and starts 120 days earlier (90 days + 720h
#:   burn-in; the full v3 frame's builder temporaries do not fit on this
#:   shared 12 GB machine -- LEAKAGE.md).  Train end and cut are both
#:   2023-12-17 12:00Z: the production scaler fits on the whole sliced dev
#:   window, so its declared fit end is the last sliced day 00:00Z
#:   (2023-12-17), at/before the train end, and 11 frame hours remain after
#:   the train end for the future scramble (non-vacuous).  The cut sits
#:   after that fit end, for the same reason as the v1 panel.
#: * ``futures_1m`` (loader: first 6 months of BTC/ETH, 2020-07..2020-12):
#:   train end 2020-09-01, cut 2020-10-01 (both inside the loader slice).
#: * ``open_interest`` (loader: BTC 2023-01..03): train end/cut 2023-01-16
#:   (inside the loader slice).  No production scaler exists for OI yet, so
#:   ``scaler=None`` is honest: the scaler probe is skipped for this source,
#:   the future probe still runs end-to-end (see LEAKAGE.md).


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
        cut_ms=1665532800000,          # 2022-10-12T00:00:00Z (selection start; after the fit window)
        train_end_ms=1665352800000,    # 2022-10-09T22:00:00Z (v1 pretrain last valid h=24)
        load=lambda p: _panel_frame(p, split_version="v1"),
        output_ts=lambda f: {"*": _panel_output_ts(f)},
    ),
    "panel_v3_hourly": LeakageSource(
        name="panel_v3_hourly",
        builder=lambda: _hourly_feature_builder,
        scaler=lambda: _hourly_scaler_refit,
        time_col="ts_ms",
        cut_ms=1702814400000,          # 2023-12-17T12:00:00Z (after fit end; inside slice)
        train_end_ms=1702814400000,    # same: 11 frame hours remain after it (non-vacuous)
        load=lambda p: _panel_frame(p, split_version="v3"),
        output_ts=lambda f: {"*": _panel_output_ts(f)},
    ),
    "futures_1m": LeakageSource(
        name="futures_1m",
        builder=lambda: _minute_feature_builder,
        scaler=lambda: _minute_scaler_refit,
        time_col="ts_ms",
        cut_ms=1601510400000,          # 2020-10-01T00:00:00Z (inside the loader's 2020-07..12 slice)
        train_end_ms=1598918400000,    # 2020-09-01T00:00:00Z (inside the loader slice)
        load=_minute_frame,
        output_ts=lambda f: {"*": _minute_output_ts(f)},
    ),
    "open_interest": LeakageSource(
        name="open_interest",
        builder=lambda: _oi_grid_builder(Path("/home/quant/data/phase18_metrics")),
        scaler=None,                   # no production OI scaler yet; scaler probe skipped honestly
        time_col="ts_ms",
        cut_ms=1673827200000,          # 2023-01-16T00:00:00Z (inside the loader's 2023-01..03 slice)
        train_end_ms=1673827200000,    # same: inside the loader slice (no scaler registered)
        load=_oi_frame,
        output_ts=lambda f: {"*": _oi_output_ts(f)},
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


def _minute_scaler_refit(frame: pd.DataFrame, *, train_end_ms: int = 1598918400000) -> ScalerFitRecord:
    """Reference z-score scaler over the frame's float columns (train window only).

    The 1-minute corpus has no production scaler yet (issue #11 builds the
    training cache), so this probes the *pattern* a future scaler must follow:
    fit strictly on rows at/before ``train_end_ms`` (registered default:
    2020-09-01, inside the loader slice).  The hourly panel's real production
    scaler is probed on the loaded panel in the test suite.
    """
    work = frame.copy()
    ts = work["ts_ms"].to_numpy(dtype=np.int64)
    train_end = int(train_end_ms)
    keep = ts <= train_end
    if not bool(keep.any()):
        raise LeakageProbeError(f"minute scaler: no rows at/before train end {train_end}; probe would be vacuous")
    if bool((ts > train_end).all()) or int((ts > train_end).sum()) == 0:
        raise LeakageProbeError(f"minute scaler: no rows after train end {train_end}; probe would be vacuous")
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
    """Production Phase 7 scaler refit over a row-aligned panel frame.

    The declared fit end is the production scaler's own ``fit_end_ms``
    (last pretrain day 00:00Z); for the v3 registration the frame is sliced
    before 2023-12-18 with ``pretrain_end_idx`` set to the slice end, so the
    fit end is the last sliced day 00:00Z -- at/before the registered train
    end (the slice end).  See ``_panel_frame``.
    """
    from trade.signals.factors import build_daily_features_12

    panel = _panel_from_frame(frame)
    out = build_daily_features_12(panel, assert_ofi_centered=False)
    sc = out["scaler"]
    return ScalerFitRecord(
        name="panel_body12",
        fit_start_ms=int(out["day_ts_ms"][0]) if len(out["day_ts_ms"]) else 0,
        fit_end_ms=int(sc["fit_end_ms"]) if int(sc.get("fit_end_ms", -1)) >= 0 else 0,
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
