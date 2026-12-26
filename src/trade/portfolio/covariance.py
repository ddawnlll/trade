"""Causal shrinkage annualized covariance matrix estimator (lambda_cov = 0.10)."""

from __future__ import annotations

import numpy as np
import pandas as pd

HOURS_PER_YEAR: float = 8_760.0
SIGMA_ANN_FLOOR_DEFAULT: float = 0.10


def estimate_shrunk_covariance_ann(
    r_1h_window: np.ndarray,
    lambda_cov: float = 0.10,
    min_periods: int = 24,
    sigma_ann_floor: float = SIGMA_ANN_FLOOR_DEFAULT,
    eps: float = 1e-12,
) -> np.ndarray:
    """Estimate pairwise-safe shrunk annualized covariance ``Sigma_t^{(lambda_cov)}``.

    Args:
        r_1h_window: Hourly log returns of shape ``(W, M)`` strictly <= decision bar ``t``.
        lambda_cov: Shrinkage weight toward diagonal in ``[0, 1]`` (default ``0.10``).
        min_periods: Minimum overlapping finite observations per pair.
        sigma_ann_floor: Fallback annualized vol when diagonal variance is missing.
        eps: Minimum eigenvalue floor for strict positive definiteness.
    """
    r = np.asarray(r_1h_window, dtype=np.float64)
    if r.ndim != 2 or r.shape[1] == 0:
        raise ValueError(f"Expected 2D non-empty window, got shape {r.shape}")
    m = r.shape[1]
    floor_var_1h = (sigma_ann_floor**2) / HOURS_PER_YEAR

    if m == 1:
        col = r[:, 0]
        fin = col[np.isfinite(col)]
        var_1h = float(np.var(fin, ddof=1)) if len(fin) >= 2 else floor_var_1h
        return np.array([[max(var_1h * HOURS_PER_YEAR, eps)]], dtype=np.float64)

    sample_cov = pd.DataFrame(r).cov(min_periods=min_periods).to_numpy(dtype=np.float64)
    diag = np.diag(sample_cov).copy()
    fin_diag = diag[np.isfinite(diag) & (diag > 0.0)]
    med_var = float(np.median(fin_diag)) if len(fin_diag) > 0 else floor_var_1h
    diag = np.where(np.isfinite(diag) & (diag > 0.0), diag, med_var)

    cov = np.where(np.isfinite(sample_cov), sample_cov, 0.0)
    np.fill_diagonal(cov, diag)
    cov = (1.0 - float(lambda_cov)) * cov + float(lambda_cov) * np.diag(diag)
    cov = 0.5 * (cov + cov.T)
    cov_ann = cov * HOURS_PER_YEAR

    min_eig = float(np.linalg.eigvalsh(cov_ann)[0])
    if min_eig < eps:
        cov_ann = cov_ann + (eps - min_eig) * np.eye(m, dtype=np.float64)
    return cov_ann
