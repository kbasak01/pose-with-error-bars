"""Weighted split conformal under covariate shift (Tibshirani et al. 2019)."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray

from poseconf.conformal.split import as_scores, rational_alpha

# Tolerance on the cumulative-mass comparison. With equal weights the cumulative sum can land one
# ulp below (1 - alpha)(n + 1), which would pick one order statistic too high.
_MASS_REL_TOL = 1e-12


def _as_weights(weights: ArrayLike, name: str) -> NDArray[np.float64]:
    w = np.asarray(weights, dtype=np.float64)
    if np.isnan(w).any() or np.isinf(w).any() or (w < 0).any():
        raise ValueError(f"{name}: every weight must be finite and >= 0")
    return w


def weighted_conformal_quantiles(
    cal_scores: ArrayLike, cal_weights: ArrayLike, test_weights: ArrayLike, alpha: float
) -> NDArray[np.float64]:
    """Per-test-point weighted conformal quantiles."""
    s = as_scores(cal_scores, "cal_scores")
    w = _as_weights(cal_weights, "cal_weights")
    w_test = _as_weights(test_weights, "test_weights").reshape(-1)
    if w.shape != s.shape:
        raise ValueError(f"cal_weights length {w.shape} does not match cal_scores {s.shape}")
    level = float(1 - rational_alpha(alpha))

    order = np.argsort(s, kind="stable")
    s_sorted = s[order]
    cum = np.cumsum(w[order])
    total = w.sum() + w_test  # (m,), includes the test point's own mass
    threshold = level * total * (1.0 - _MASS_REL_TOL)
    # First index whose cumulative mass reaches the threshold; == n means none does.
    idx = np.searchsorted(cum, threshold, side="left")
    out = np.full(w_test.shape, math.inf)
    hit = (idx < s.size) & (total > 0)
    out[hit] = s_sorted[idx[hit]]
    return out


def effective_sample_size(weights: ArrayLike) -> float:
    """Kish effective sample size (sum w)^2 / sum w^2."""
    w = _as_weights(weights, "weights").reshape(-1)
    denom = float(np.sum(w**2))
    if denom == 0.0:
        raise ValueError("all weights are zero")
    return float(np.sum(w) ** 2 / denom)


def max_normalised_weight(weights: ArrayLike) -> float:
    """max_i w_i / sum_j w_j."""
    w = _as_weights(weights, "weights").reshape(-1)
    total = float(np.sum(w))
    if total == 0.0:
        raise ValueError("all weights are zero")
    return float(np.max(w) / total)
