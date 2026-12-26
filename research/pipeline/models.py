"""Strictly causal baseline models, pinball loss, and circular block bootstrap.

Implements the Phase 1 modeling and statistical inference primitives required
by ``research/phase1/phase1_preregistration.md`` Sec 5 and ``docs/MONOGRAPH.md``
Sec 5.2 & 6.1:

- ``HORIZONS = (1, 4, 24)`` hours
- ``QUANTILES = (0.02, 0.10, 0.25, 0.50, 0.75, 0.90, 0.98)``
- ``QUANTILE_WEIGHTS = (0.06, 0.115, 0.20, 0.25, 0.20, 0.115, 0.06)``
- ``pinball_loss(y_true, q_pred, quantiles=QUANTILES)``
- ``UnconditionalQuantileBaseline`` (train-only empirical quantiles per horizon)
- ``CausalLinearQuantileModel`` (train-only scaler + Ridge conditional mean +
  empirical residual quantiles with guaranteed non-crossing; optional
  ``QuantileRegressor`` mode)
- ``block_bootstrap_indices`` & ``block_bootstrap_ci`` (circular block bootstrap
  over time index ``t``, jointly resampling all cross-coin entries per hour)
"""

from __future__ import annotations

from typing import Any, Callable, Sequence

import numpy as np

HORIZONS: tuple[int, ...] = (1, 4, 24)
QUANTILES: tuple[float, ...] = (0.02, 0.10, 0.25, 0.50, 0.75, 0.90, 0.98)
QUANTILE_WEIGHTS: tuple[float, ...] = (0.06, 0.115, 0.20, 0.25, 0.20, 0.115, 0.06)
CV_ALPHA_GRID: tuple[float, ...] = (
    10.0, 100.0, 500.0, 2000.0, 5000.0, 10000.0, 50000.0,
    100000.0, 200000.0, 500000.0, 1000000.0,
)  # RT-P1-06d: upper bound extended to 1e6
CV_N_FOLDS: int = 4


def _scaler_stats_from_rows(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return train-only ``(mean, safe_std)`` for finite feature rows ``(n, F)``."""
    mean = np.mean(rows, axis=0)
    std = np.std(rows, axis=0)
    return mean, np.where(std > 1e-12, std, 1.0)


def _enforce_non_crossing_local(q_pred: np.ndarray) -> np.ndarray:
    """Guarantee q_02 <= q_10 <= ... <= q_98 along the last axis."""
    arr = np.asarray(q_pred, dtype=np.float64)
    return np.sort(arr, axis=-1)


def _causal_train_time_mask(
    n_bars: int,
    train_end: int,
    horizon: int,
    strict_pbar_buffer: bool = True,
) -> np.ndarray:
    """Return boolean mask of length ``n_bars`` keeping only causal train rows.

    When ``strict_pbar_buffer=True``, ``P_bar_{t+h}`` reads minutes ``+1..+5``
    after bar ``t + h`` close (i.e. inside bar ``t + h + 1``), so the latest
    valid train index is ``train_end - horizon - 2`` (zero read past
    ``train_end - 1``). When ``False``, requires ``t + horizon < train_end``.
    """
    mask = np.zeros(n_bars, dtype=bool)
    offset = horizon + 2 if strict_pbar_buffer else horizon + 1
    cutoff = max(0, min(train_end, n_bars) - offset + 1)
    if cutoff > 0:
        mask[:cutoff] = True
    return mask


def pinball_loss(
    y_true: np.ndarray,
    q_pred: np.ndarray,
    quantiles: Sequence[float] = QUANTILES,
    reduction: str = "mean",
) -> float | np.ndarray:
    """Compute exact Monograph Sec 6.1 quantile (pinball) loss.

    .. math::
        \\mathcal{L} = \\frac{1}{|H||Q|} \\sum_{h \\in H} \\sum_{\\tau \\in Q}
        \\max(\\tau e, (\\tau - 1) e), \\quad e = y_{t,h} - \\hat{q}_{t,h}^{\\tau}

    Parameters
    ----------
    y_true:
        Array of shape ``(...)`` (e.g., ``(T, N)`` for one horizon or
        ``(T, N, H)`` for multiple horizons).
    q_pred:
        Array of shape ``(..., K)`` where ``K = len(quantiles)``.
    quantiles:
        Sequence of quantile levels in ``(0, 1)``.
    reduction:
        ``"mean"`` (scalar float over all finite entries),
        ``"per_bar"`` (1D array of shape ``(T,)`` averaging over remaining axes
        at each bar ``t``), or ``"none"`` (full elementwise array).
    """
    y = np.asarray(y_true, dtype=np.float64)
    q = np.asarray(q_pred, dtype=np.float64)
    taus = np.asarray(quantiles, dtype=np.float64)

    if q.shape[:-1] != y.shape:
        raise ValueError(
            f"Shape mismatch: y_true {y.shape} vs q_pred {q.shape} "
            f"(expected q_pred.shape[:-1] == y_true.shape)."
        )
    if q.shape[-1] != taus.shape[0]:
        raise ValueError(
            f"Quantile count mismatch: q_pred has {q.shape[-1]}, got {taus.shape[0]} quantiles."
        )

    e = y[..., None] - q
    loss = np.maximum(taus * e, (taus - 1.0) * e)
    valid = np.isfinite(y[..., None]) & np.isfinite(q)
    loss = np.where(valid, loss, np.nan)

    if reduction == "none":
        return loss
    if reduction == "mean":
        return float(np.nanmean(loss)) if np.any(valid) else float("nan")
    if reduction == "per_bar":
        if loss.ndim < 2:
            raise ValueError("reduction='per_bar' requires at least 2D q_pred (T, ..., K).")
        axes = tuple(range(1, loss.ndim))
        out = np.full(loss.shape[0], np.nan, dtype=np.float64)
        for t in range(loss.shape[0]):
            sl = loss[t]
            if np.any(np.isfinite(sl)):
                out[t] = float(np.nanmean(sl))
        _ = axes  # explicit per-bar loop avoids empty-slice RuntimeWarnings
        return out
    raise ValueError(f"Unsupported reduction {reduction!r}; use 'mean', 'per_bar', or 'none'.")


class UnconditionalQuantileBaseline:
    """Empirical training-slice quantiles per horizon, held constant on OOS.

    Fits strictly on ``[0:train_end]`` with causal target horizon masking so no
    training target reads past ``train_end - 1``.
    """

    def __init__(
        self,
        horizons: Sequence[int] = HORIZONS,
        quantiles: Sequence[float] = QUANTILES,
        strict_pbar_buffer: bool = True,
    ) -> None:
        self.horizons = tuple(int(h) for h in horizons)
        self.quantiles = tuple(float(q) for q in quantiles)
        self.strict_pbar_buffer = bool(strict_pbar_buffer)
        self.quantiles_by_horizon_: dict[int, np.ndarray] = {}
        self.train_end_: int | None = None
        self.fit_counts_: dict[int, int] = {}

    def fit(
        self,
        y: np.ndarray | dict[int, np.ndarray],
        train_end: int | None = None,
        valid_mask: np.ndarray | dict[int, np.ndarray] | None = None,
    ) -> "UnconditionalQuantileBaseline":
        """Estimate empirical quantiles strictly from the training slice."""
        if isinstance(y, dict):
            self.quantiles_by_horizon_ = {}
            self.fit_counts_ = {}
            for h in self.horizons:
                if h not in y:
                    raise KeyError(f"Horizon h={h} missing from target dict.")
                arr = np.asarray(y[h], dtype=np.float64)
                t_end = arr.shape[0] if train_end is None else int(train_end)
                t_mask = _causal_train_time_mask(
                    arr.shape[0], t_end, h, strict_pbar_buffer=self.strict_pbar_buffer
                )
                sub = arr[t_mask]
                if valid_mask is not None:
                    vm = valid_mask[h] if isinstance(valid_mask, dict) else valid_mask
                    sub = np.where(np.asarray(vm, dtype=bool)[t_mask], sub, np.nan)
                flat = sub[np.isfinite(sub)]
                if flat.size == 0:
                    raise ValueError(f"No valid training targets for horizon h={h}.")
                q_vals = np.quantile(flat, self.quantiles)
                self.quantiles_by_horizon_[h] = _enforce_non_crossing_local(q_vals)
                self.fit_counts_[h] = int(flat.size)
                self.train_end_ = t_end
            return self

        arr = np.asarray(y, dtype=np.float64)
        if arr.ndim == 2:
            # Single-horizon array (T, N) mapped to self.horizons[0]
            h = self.horizons[0]
            t_end = arr.shape[0] if train_end is None else int(train_end)
            t_mask = _causal_train_time_mask(
                arr.shape[0], t_end, h, strict_pbar_buffer=self.strict_pbar_buffer
            )
            sub = arr[t_mask]
            if valid_mask is not None:
                sub = np.where(np.asarray(valid_mask, dtype=bool)[t_mask], sub, np.nan)
            flat = sub[np.isfinite(sub)]
            if flat.size == 0:
                raise ValueError(f"No valid training targets for horizon h={h}.")
            q_vals = np.quantile(flat, self.quantiles)
            self.quantiles_by_horizon_ = {h: _enforce_non_crossing_local(q_vals)}
            self.fit_counts_ = {h: int(flat.size)}
            self.train_end_ = t_end
            return self

        if arr.ndim == 3 and arr.shape[2] == len(self.horizons):
            t_end = arr.shape[0] if train_end is None else int(train_end)
            self.quantiles_by_horizon_ = {}
            self.fit_counts_ = {}
            for hi, h in enumerate(self.horizons):
                t_mask = _causal_train_time_mask(
                    arr.shape[0], t_end, h, strict_pbar_buffer=self.strict_pbar_buffer
                )
                sub = arr[t_mask, :, hi]
                if valid_mask is not None:
                    vm = np.asarray(valid_mask, dtype=bool)
                    vm_h = vm[t_mask, :, hi] if vm.ndim == 3 else vm[t_mask]
                    sub = np.where(vm_h, sub, np.nan)
                flat = sub[np.isfinite(sub)]
                if flat.size == 0:
                    raise ValueError(f"No valid training targets for horizon h={h}.")
                q_vals = np.quantile(flat, self.quantiles)
                self.quantiles_by_horizon_[h] = _enforce_non_crossing_local(q_vals)
                self.fit_counts_[h] = int(flat.size)
            self.train_end_ = t_end
            return self

        raise ValueError(
            f"Unsupported target shape {arr.shape} for horizons {self.horizons}."
        )

    def predict(
        self,
        shape_tn: tuple[int, int],
        horizon: int | None = None,
    ) -> np.ndarray | dict[int, np.ndarray]:
        """Broadcast constant empirical train quantiles to ``(T, N, K)``."""
        if not self.quantiles_by_horizon_:
            raise RuntimeError("Model must be fit before calling predict.")
        t_bars, n_coins = int(shape_tn[0]), int(shape_tn[1])
        k = len(self.quantiles)
        if horizon is not None:
            q_vec = self.quantiles_by_horizon_[int(horizon)]
            return np.broadcast_to(q_vec[None, None, :], (t_bars, n_coins, k)).copy()
        if len(self.quantiles_by_horizon_) == 1:
            q_vec = next(iter(self.quantiles_by_horizon_.values()))
            return np.broadcast_to(q_vec[None, None, :], (t_bars, n_coins, k)).copy()
        return {
            h: np.broadcast_to(q_vec[None, None, :], (t_bars, n_coins, k)).copy()
            for h, q_vec in self.quantiles_by_horizon_.items()
        }

    def predict_quantiles(
        self,
        X: np.ndarray,
        horizon: int | None = None,
    ) -> np.ndarray | dict[int, np.ndarray]:
        """Convenience wrapper matching ``CausalLinearQuantileModel`` interface."""
        return self.predict((X.shape[0], X.shape[1]), horizon=horizon)


class CausalLinearQuantileModel:
    """Strictly causal linear model with train-only scaler and Ridge regression.

    Fits standardized Ridge regression for conditional mean ``E[y_{t,h} | X_t]``
    using ONLY training slice ``[0:train_end]`` with horizon boundary masking so
    no target reads past ``train_end - 1``. Conditional quantiles are computed
    by adding empirical train-residual quantiles (default ``"residual"``, exact,
    fast, low-variance, guaranteed non-crossing) or via L1 linear quantile
    regression (``"quantile_regression"``).
    """

    def __init__(
        self,
        horizons: Sequence[int] = HORIZONS,
        quantiles: Sequence[float] = QUANTILES,
        alpha: float | str = "cv",
        alpha_grid: Sequence[float] = CV_ALPHA_GRID,
        n_cv_folds: int = CV_N_FOLDS,
        quantile_method: str = "residual",
        strict_pbar_buffer: bool = True,
        clip_z: float = 8.0,
    ) -> None:
        if quantile_method not in ("residual", "quantile_regression"):
            raise ValueError(
                f"Unsupported quantile_method {quantile_method!r}; "
                "use 'residual' or 'quantile_regression'."
            )
        if isinstance(alpha, str) and alpha != "cv":
            raise ValueError(f"Unsupported alpha mode {alpha!r}; pass 'cv' or a positive float.")
        self.horizons = tuple(int(h) for h in horizons)
        self.quantiles = tuple(float(q) for q in quantiles)
        self.alpha: float | str = "cv" if isinstance(alpha, str) else float(alpha)
        self.alpha_grid = tuple(float(a) for a in alpha_grid)
        self.n_cv_folds = int(n_cv_folds)
        self.quantile_method = quantile_method
        self.strict_pbar_buffer = bool(strict_pbar_buffer)
        self.clip_z = float(clip_z)

        self.scaler_: dict[str, Any] = {}
        self.coef_: dict[int, np.ndarray] = {}
        self.intercept_: dict[int, float] = {}
        self.alpha_by_horizon_: dict[int, float] = {}
        self.cv_mse_by_horizon_: dict[int, dict[str, float]] = {}
        self.cv_fold_scaler_stats_: list[dict[str, Any]] = []
        self.resid_quantiles_: dict[int, np.ndarray] = {}
        self.q_coef_: dict[int, np.ndarray] = {}
        self.q_intercept_: dict[int, np.ndarray] = {}
        self.fit_counts_: dict[int, int] = {}
        self.train_end_: int | None = None

    def _fit_scaler(self, X_train: np.ndarray, train_end: int) -> None:
        """Fit mean and std strictly on finite entries inside ``[0:train_end]``."""
        flat = X_train.reshape(-1, X_train.shape[-1])
        finite_rows = np.all(np.isfinite(flat), axis=1)
        if not np.any(finite_rows):
            raise ValueError("No finite feature rows in training slice.")
        valid = flat[finite_rows]
        mean, std_safe = _scaler_stats_from_rows(valid)
        self.scaler_ = {
            "mean": mean,
            "std": std_safe,
            "fit_start": 0,
            "fit_end": int(train_end),
            "n_fit_rows": int(valid.shape[0]),
            "uses_future_data": False,
        }

    def _transform(self, X: np.ndarray) -> np.ndarray:
        """Standardize ``X`` using train-only scaler stats with mild clipping."""
        if not self.scaler_:
            raise RuntimeError("Scaler not fit yet.")
        z = (np.asarray(X, dtype=np.float64) - self.scaler_["mean"]) / self.scaler_["std"]
        if self.clip_z > 0.0:
            z = np.clip(z, -self.clip_z, self.clip_z)
        return z

    def _select_alpha_blocked_cv(
        self,
        X_raw: np.ndarray,
        y_h: np.ndarray,
        t_mask: np.ndarray,
        h: int,
        vm_h: np.ndarray | None = None,
    ) -> tuple[float, dict[str, float]]:
        """Select Ridge alpha strictly inside train using purged blocked time-series CV.

        Splits the valid train timeline into ``n_cv_folds`` contiguous chronological
        blocks and applies an ``(h + 1)``-bar purge gap on both sides of each
        validation block so zero target overlaps occur between CV-train and CV-val.

        RT-P1-06d: ``X_raw`` is unscaled. Standardization statistics are fit strictly
        on each fold's CV-training rows (never on validation rows or the full train
        slice) and then applied to that fold's train and validation rows.
        """
        t_bars, n_coins, n_feat = X_raw.shape
        valid_t_indices = np.flatnonzero(t_mask)
        if valid_t_indices.size < self.n_cv_folds * 10:
            return float(self.alpha_grid[-1]), {}

        t_lo = int(valid_t_indices[0])
        t_hi = int(valid_t_indices[-1]) + 1
        edges = np.linspace(t_lo, t_hi, self.n_cv_folds + 1, dtype=np.int64)
        purge = int(h) + 2 if self.strict_pbar_buffer else int(h) + 1

        # Precompute per-bar finite mask matching full training filter
        row_ok = np.all(np.isfinite(X_raw), axis=-1) & np.isfinite(y_h) & t_mask[:, None]
        if vm_h is not None:
            row_ok &= np.asarray(vm_h, dtype=bool)

        sse_by_alpha: dict[float, float] = {a: 0.0 for a in self.alpha_grid}
        cnt_by_alpha: dict[float, int] = {a: 0 for a in self.alpha_grid}
        eye_f = np.eye(n_feat, dtype=np.float64)

        for k in range(self.n_cv_folds):
            val_start = int(edges[k])
            val_end = int(edges[k + 1])

            tr_time = np.zeros(t_bars, dtype=bool)
            tr_time[t_lo:t_hi] = True
            tr_time[max(t_lo, val_start - purge) : min(t_hi, val_end + purge)] = False

            val_time = np.zeros(t_bars, dtype=bool)
            val_time[val_start:val_end] = True

            tr_mask = row_ok & tr_time[:, None]
            va_mask = row_ok & val_time[:, None]
            n_tr = int(np.sum(tr_mask))
            n_va = int(np.sum(va_mask))
            if n_tr <= n_feat or n_va == 0:
                continue

            # RT-P1-06d: fold-local standardization fit only on this fold's CV-train rows.
            mean_f, std_f = _scaler_stats_from_rows(X_raw[tr_mask])
            X_tr_raw = (X_raw[tr_mask] - mean_f) / std_f
            X_va_raw = (X_raw[va_mask] - mean_f) / std_f
            if self.clip_z > 0.0:
                X_tr = np.clip(X_tr_raw, -self.clip_z, self.clip_z)
                X_va = np.clip(X_va_raw, -self.clip_z, self.clip_z)
            else:
                X_tr = X_tr_raw
                X_va = X_va_raw
            self.cv_fold_scaler_stats_.append(
                {
                    "horizon": int(h),
                    "fold": int(k),
                    "val_start": int(val_start),
                    "val_end": int(val_end),
                    "n_fit_rows": int(n_tr),
                    "mean": mean_f,
                    "std": std_f,
                }
            )

            y_tr = y_h[tr_mask]
            y_va = y_h[va_mask]

            y_mu = float(np.mean(y_tr))
            yc = y_tr - y_mu
            xtx = X_tr.T @ X_tr
            xty = X_tr.T @ yc

            for a in self.alpha_grid:
                beta = np.linalg.solve(xtx + a * eye_f, xty)
                err = y_va - (X_va @ beta + y_mu)
                sse_by_alpha[a] += float(np.dot(err, err))
                cnt_by_alpha[a] += n_va

        cv_mse: dict[str, float] = {}
        best_alpha = float(self.alpha_grid[0])
        best_mse = float("inf")
        for a in self.alpha_grid:
            cnt = cnt_by_alpha[a]
            if cnt > 0:
                mse = sse_by_alpha[a] / float(cnt)
                cv_mse[str(a)] = mse
                if mse < best_mse:
                    best_mse = mse
                    best_alpha = float(a)
        return best_alpha, cv_mse

    def _fit_single_horizon(
        self,
        X_z: np.ndarray,
        y_h: np.ndarray,
        h: int,
        train_end: int,
        vm_h: np.ndarray | None = None,
        X_raw: np.ndarray | None = None,
    ) -> None:
        t_bars, n_coins, n_feat = X_z.shape
        t_mask = _causal_train_time_mask(
            t_bars, train_end, h, strict_pbar_buffer=self.strict_pbar_buffer
        )
        if self.alpha == "cv":
            chosen_alpha, cv_mse = self._select_alpha_blocked_cv(
                X_z if X_raw is None else X_raw, y_h, t_mask, h, vm_h
            )
            self.cv_mse_by_horizon_[h] = cv_mse
        else:
            chosen_alpha = float(self.alpha)
            self.cv_mse_by_horizon_[h] = {}
        self.alpha_by_horizon_[h] = chosen_alpha

        X_sub = X_z[t_mask].reshape(-1, n_feat)
        y_sub = y_h[t_mask].reshape(-1)
        ok = np.all(np.isfinite(X_sub), axis=1) & np.isfinite(y_sub)
        if vm_h is not None:
            ok &= np.asarray(vm_h, dtype=bool)[t_mask].reshape(-1)
        X_fit = X_sub[ok]
        y_fit = y_sub[ok]
        if X_fit.shape[0] <= n_feat:
            raise ValueError(
                f"Insufficient valid rows ({X_fit.shape[0]}) for horizon h={h} "
                f"with {n_feat} features."
            )

        # Closed-form Ridge with unpenalized intercept
        y_mean = float(np.mean(y_fit))
        y_centered = y_fit - y_mean
        xtx = X_fit.T @ X_fit
        reg = np.eye(n_feat, dtype=np.float64) * chosen_alpha
        beta = np.linalg.solve(xtx + reg, X_fit.T @ y_centered)

        self.coef_[h] = beta
        self.intercept_[h] = y_mean
        self.fit_counts_[h] = int(X_fit.shape[0])

        if self.quantile_method == "residual":
            resid = y_fit - (X_fit @ beta + y_mean)
            q_resid = np.quantile(resid, self.quantiles)
            self.resid_quantiles_[h] = _enforce_non_crossing_local(q_resid)
        else:
            from sklearn.linear_model import QuantileRegressor

            q_coefs = np.zeros((len(self.quantiles), n_feat), dtype=np.float64)
            q_ints = np.zeros(len(self.quantiles), dtype=np.float64)
            # Normalize L1 alpha gently by sample size
            qr_alpha = max(1e-5, chosen_alpha / max(1.0, float(X_fit.shape[0])))
            for qi, tau in enumerate(self.quantiles):
                qr = QuantileRegressor(quantile=tau, alpha=qr_alpha, solver="highs")
                qr.fit(X_fit, y_fit)
                q_coefs[qi] = qr.coef_
                q_ints[qi] = float(qr.intercept_)
            self.q_coef_[h] = q_coefs
            self.q_intercept_[h] = q_ints

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray | dict[int, np.ndarray],
        train_end: int,
        valid_mask: np.ndarray | dict[int, np.ndarray] | None = None,
        pre_scaled: bool = False,
    ) -> "CausalLinearQuantileModel":
        """Fit strictly on ``[0:train_end]`` with causal target horizon masking.

        Parameters
        ----------
        X:
            Feature tensor of shape ``(T, N, F)``.
        y:
            Target dict ``{h: (T, N)}``, single-horizon array ``(T, N)``, or
            multi-horizon array ``(T, N, len(horizons))``.
        train_end:
            Exclusive end index of the training slice (e.g. ``2160``).
        valid_mask:
            Optional boolean mask matching ``y`` shape.
        pre_scaled:
            If ``True``, bypasses internal train-only scaling (used strictly
            for Test 3c deliberate scaler-leak canary testing).
        """
        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim != 3:
            raise ValueError(f"Expected X of shape (T, N, F), got {X_arr.shape}.")
        t_end = int(train_end)
        if t_end <= 0 or t_end > X_arr.shape[0]:
            raise ValueError(f"Invalid train_end={t_end} for T={X_arr.shape[0]}.")

        if pre_scaled:
            self.scaler_ = {
                "mean": np.zeros(X_arr.shape[-1], dtype=np.float64),
                "std": np.ones(X_arr.shape[-1], dtype=np.float64),
                "fit_start": 0,
                "fit_end": X_arr.shape[0],
                "uses_future_data": True,
            }
            X_z = np.clip(X_arr, -self.clip_z, self.clip_z) if self.clip_z > 0 else X_arr
        else:
            self._fit_scaler(X_arr[:t_end], t_end)
            X_z = self._transform(X_arr)

        self.coef_ = {}
        self.intercept_ = {}
        self.alpha_by_horizon_ = {}
        self.cv_mse_by_horizon_ = {}
        self.cv_fold_scaler_stats_ = []
        self.resid_quantiles_ = {}
        self.q_coef_ = {}
        self.q_intercept_ = {}
        self.fit_counts_ = {}
        self.train_end_ = t_end
        X_cv_raw = X_z if pre_scaled else X_arr

        if isinstance(y, dict):
            for h in self.horizons:
                if h not in y:
                    raise KeyError(f"Horizon h={h} missing from target dict.")
                vm_h = valid_mask[h] if isinstance(valid_mask, dict) else valid_mask
                self._fit_single_horizon(
                    X_z, np.asarray(y[h], dtype=np.float64), h, t_end, vm_h, X_cv_raw
                )
            return self

        y_arr = np.asarray(y, dtype=np.float64)
        if y_arr.ndim == 2:
            h = self.horizons[0]
            self._fit_single_horizon(X_z, y_arr, h, t_end, valid_mask, X_cv_raw)
            return self

        if y_arr.ndim == 3 and y_arr.shape[2] == len(self.horizons):
            for hi, h in enumerate(self.horizons):
                vm_h = None
                if valid_mask is not None:
                    vm_arr = np.asarray(valid_mask, dtype=bool)
                    vm_h = vm_arr[:, :, hi] if vm_arr.ndim == 3 else vm_arr
                self._fit_single_horizon(X_z, y_arr[:, :, hi], h, t_end, vm_h, X_cv_raw)
            return self

        raise ValueError(
            f"Unsupported target shape {y_arr.shape} for horizons {self.horizons}."
        )

    def _predict_single(
        self,
        X_arr: np.ndarray,
        h: int,
        pre_scaled: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        X_z = (
            np.clip(X_arr, -self.clip_z, self.clip_z) if (pre_scaled and self.clip_z > 0)
            else (X_arr if pre_scaled else self._transform(X_arr))
        )
        valid = np.all(np.isfinite(X_z), axis=-1)
        X_safe = np.where(np.isfinite(X_z), X_z, 0.0)

        mean_pred = X_safe @ self.coef_[h] + self.intercept_[h]
        mean_pred = np.where(valid, mean_pred, np.nan)

        if self.quantile_method == "residual":
            q_pred = mean_pred[..., None] + self.resid_quantiles_[h]
        else:
            q_pred = X_safe @ self.q_coef_[h].T + self.q_intercept_[h]
            q_pred = np.where(valid[..., None], q_pred, np.nan)

        # Keep NaNs intact when sorting for non-crossing
        q_out = np.where(
            np.all(np.isfinite(q_pred), axis=-1, keepdims=True),
            _enforce_non_crossing_local(np.where(np.isfinite(q_pred), q_pred, 0.0)),
            np.nan,
        )
        return mean_pred, q_out

    def predict_mean_and_quantiles(
        self,
        X: np.ndarray,
        horizon: int | None = None,
        pre_scaled: bool = False,
    ) -> tuple[np.ndarray, np.ndarray] | tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
        """Predict conditional mean and non-crossing quantiles for ``X``.

        If ``horizon`` is given (or only one horizon was fit), returns
        ``(mean_pred, q_pred)`` with shapes ``(T, N)`` and ``(T, N, K)``.
        Otherwise returns ``(mean_dict, q_dict)`` keyed by horizon ``h``.
        """
        if not self.coef_:
            raise RuntimeError("Model must be fit before calling predict_mean_and_quantiles.")
        X_arr = np.asarray(X, dtype=np.float64)
        if horizon is not None:
            return self._predict_single(X_arr, int(horizon), pre_scaled=pre_scaled)
        if len(self.coef_) == 1:
            h = next(iter(self.coef_.keys()))
            return self._predict_single(X_arr, h, pre_scaled=pre_scaled)
        means: dict[int, np.ndarray] = {}
        quants: dict[int, np.ndarray] = {}
        for h in self.coef_:
            m_h, q_h = self._predict_single(X_arr, h, pre_scaled=pre_scaled)
            means[h] = m_h
            quants[h] = q_h
        return means, quants


def block_bootstrap_indices(
    t_len: int,
    block_len: int = 168,
    n_boot: int = 1000,
    seed: int = 20260101,
) -> np.ndarray:
    """Generate deterministic circular block bootstrap index matrix ``(B, T)``.

    Each resample draws ``ceil(T / block_len)`` block start indices uniformly
    from ``[0, T-1]`` with replacement, wraps circularly modulo ``T``, and
    truncates to length ``T``.
    """
    if t_len <= 0 or block_len <= 0 or n_boot <= 0:
        raise ValueError("t_len, block_len, and n_boot must all be positive integers.")
    rng = np.random.default_rng(np.random.SeedSequence(int(seed)))
    n_blocks = int(np.ceil(t_len / block_len))
    starts = rng.integers(0, t_len, size=(n_boot, n_blocks))
    offsets = np.arange(block_len, dtype=np.int64)
    idx = (starts[:, :, None] + offsets[None, None, :]) % t_len
    return idx.reshape(n_boot, n_blocks * block_len)[:, :t_len]


def block_bootstrap_ci(
    series_t: np.ndarray,
    block_len: int = 168,
    n_boot: int = 1000,
    seed: int = 20260101,
    two_sided: bool = True,
    alpha: float = 0.05,
    stat_fn: Callable[[np.ndarray], float] | None = None,
    boot_indices: np.ndarray | None = None,
) -> dict[str, Any]:
    """Circular block bootstrap confidence interval over time axis 0.

    Jointly resamples full cross-coin slices ``series_t[idx]`` so cross-coin
    correlation and temporal dependence up to ``block_len`` hours are preserved.

    Parameters
    ----------
    series_t:
        Array with time along axis 0 (e.g., ``(T,)`` or ``(T, N)``).
    block_len:
        Circular block length in bars (default ``168`` = 7 days).
    n_boot:
        Number of bootstrap resamples (default ``1000``).
    seed:
        Integer seed for ``numpy.random.SeedSequence``.
    two_sided:
        Controls ``ci_low`` / ``ci_high``: ``[alpha/2, 1-alpha/2]`` when
        ``True``, ``[alpha, 1.0]`` when ``False``. Both ``lower_95`` and
        ``upper_95`` one-sided bounds are always returned explicitly.
    alpha:
        Significance level (default ``0.05``).
    stat_fn:
        Optional callable mapping a resampled array ``(T, ...)`` to a scalar.
        Defaults to ``np.nanmean``.
    boot_indices:
        Optional precomputed ``(B, T)`` integer index array for paired tests.
    """
    arr = np.asarray(series_t, dtype=np.float64)
    if arr.ndim < 1 or arr.shape[0] == 0:
        raise ValueError("series_t must be a non-empty array with time on axis 0.")

    t_len = arr.shape[0]
    fn = stat_fn if stat_fn is not None else (
        lambda x: float(np.nanmean(x)) if np.any(np.isfinite(x)) else float("nan")
    )
    point = float(fn(arr))

    idx = (
        boot_indices
        if boot_indices is not None
        else block_bootstrap_indices(t_len, block_len=block_len, n_boot=n_boot, seed=seed)
    )
    b_actual = idx.shape[0]
    boots = np.empty(b_actual, dtype=np.float64)
    for b in range(b_actual):
        boots[b] = float(fn(arr[idx[b]]))

    finite = boots[np.isfinite(boots)]
    if finite.size == 0:
        return {
            "point": point,
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "lower_95": float("nan"),
            "upper_95": float("nan"),
            "boot_mean": float("nan"),
            "boot_std": float("nan"),
            "p_value_le0": float("nan"),
            "n_boot": int(b_actual),
            "n_finite": 0,
            "block_len": int(block_len),
            "seed": int(seed),
            "two_sided": bool(two_sided),
            "alpha": float(alpha),
        }

    lower_1s = float(np.quantile(finite, alpha))
    upper_1s = float(np.quantile(finite, 1.0 - alpha))
    if two_sided:
        ci_low = float(np.quantile(finite, alpha / 2.0))
        ci_high = float(np.quantile(finite, 1.0 - alpha / 2.0))
    else:
        ci_low = lower_1s
        ci_high = float("inf")

    return {
        "point": point,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "lower_95": lower_1s,
        "upper_95": upper_1s,
        "boot_mean": float(np.mean(finite)),
        "boot_std": float(np.std(finite, ddof=1)) if finite.size > 1 else 0.0,
        "p_value_le0": float(np.mean(finite <= 0.0)),
        "n_boot": int(b_actual),
        "n_finite": int(finite.size),
        "block_len": int(block_len),
        "seed": int(seed),
        "two_sided": bool(two_sided),
        "alpha": float(alpha),
    }
