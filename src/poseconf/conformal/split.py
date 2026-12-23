"""Split conformal quantile: the ceil((n+1)(1-alpha))-th order statistic, +inf past n."""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
from numpy.typing import ArrayLike, NDArray

# PnP-failure conventions and the score a failed frame gets under each.
CONVENTIONS: dict[str, float] = {"answer_required": math.inf, "abstain_allowed": -math.inf}

# Largest denominator considered when rationalising alpha.
_ALPHA_MAX_DENOMINATOR = 10**6


def failure_score(convention: str) -> float:
    """The score of a frame with no point estimate under a PnP-failure convention."""
    if convention not in CONVENTIONS:
        raise ValueError(f"unknown convention {convention!r}; expected one of {list(CONVENTIONS)}")
    return CONVENTIONS[convention]


def check_alpha(alpha: float) -> float:
    """Validate a miscoverage level."""
    alpha = float(alpha)
    if not 0.0 < alpha < 1.0:  # also rejects NaN
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    return alpha


def rational_alpha(alpha: float) -> Fraction:
    """alpha as an exact fraction (nearest with denominator <= 10**6)."""
    fraction = Fraction(check_alpha(alpha)).limit_denominator(_ALPHA_MAX_DENOMINATOR)
    if not 0 < fraction < 1:
        raise ValueError(
            f"alpha {alpha} rounds to {fraction} at denominator <= {_ALPHA_MAX_DENOMINATOR}"
        )
    return fraction


def quantile_index(n: int, alpha: float) -> int:
    """k = ceil((n + 1)(1 - alpha)), computed exactly. 1-indexed; k > n means q = +inf."""
    if n < 0:
        raise ValueError(f"n must be >= 0, got {n}")
    return math.ceil((n + 1) * (1 - rational_alpha(alpha)))


def as_scores(scores: ArrayLike, name: str = "scores") -> NDArray[np.float64]:
    """Validate a 1-D float score array: NaN is refused, +/-inf is kept."""
    values = np.asarray(scores, dtype=np.float64)
    if values.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got shape {values.shape}")
    if np.isnan(values).any():
        raise ValueError(f"{name} contain NaN; a NaN score is a bug upstream, not a value")
    return values


def conformal_quantile(scores: ArrayLike, alpha: float) -> float:
    """Split conformal quantile of calibration scores."""
    values = as_scores(scores)
    k = quantile_index(values.size, alpha)
    if k > values.size:
        return math.inf
    return float(np.partition(values, k - 1)[k - 1])
