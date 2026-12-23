"""Coverage, answer rate, silent failures, set size, and the exact law of re-split coverage."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import stats

from poseconf.conformal.split import as_scores, failure_score, quantile_index

# Default two-sided confidence level for coverage intervals.
CI_LEVEL = 0.95


def outcomes(
    scores: ArrayLike, valid: ArrayLike, q: float | ArrayLike, convention: str
) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    """Per-frame (covered, answered) for test scores against a quantile."""
    s = as_scores(scores)
    ok = np.asarray(valid, dtype=bool)
    if ok.shape != s.shape:
        raise ValueError(f"valid has shape {ok.shape}, scores {s.shape}")
    qs = np.asarray(q, dtype=np.float64)
    if qs.ndim not in (0, 1) or (qs.ndim == 1 and qs.shape != s.shape):
        raise ValueError(f"q must be a scalar or have shape {s.shape}, got {qs.shape}")
    if np.isnan(qs).any():
        raise ValueError("q is NaN")
    fail = failure_score(convention)
    if np.any(s[~ok] != fail):
        raise ValueError(
            f"scores inconsistent with convention {convention!r}: failed frames must score {fail}"
        )
    if not np.all(np.isfinite(s[ok])):
        raise ValueError(
            f"scores inconsistent with convention {convention!r}: a valid frame has an infinite "
            "score"
        )
    answered = ok & (qs > -math.inf)
    inside = s <= qs
    covered = (~answered | inside) if convention == "abstain_allowed" else inside
    return covered, answered


def clopper_pearson(k: int, m: int, level: float = CI_LEVEL) -> tuple[float, float]:
    """Exact (Clopper-Pearson) binomial interval for k successes in m trials."""
    if m < 1 or not 0 <= k <= m:
        raise ValueError(f"need 0 <= k <= m and m >= 1, got k={k}, m={m}")
    tail = (1.0 - level) / 2.0
    lo = 0.0 if k == 0 else float(stats.beta.ppf(tail, k, m - k + 1))
    hi = 1.0 if k == m else float(stats.beta.ppf(1.0 - tail, k + 1, m - k))
    return lo, hi


def coverage_summary(
    covered: ArrayLike, answered: ArrayLike, level: float = CI_LEVEL
) -> dict[str, Any]:
    """Coverage, its Clopper-Pearson interval, answer rate and silent-failure rate."""
    c = np.asarray(covered, dtype=bool)
    a = np.asarray(answered, dtype=bool)
    if c.shape != a.shape or c.ndim != 1 or c.size == 0:
        raise ValueError(f"covered/answered must be equal-length non-empty 1-D, got {c.shape}")
    m, k = int(c.size), int(c.sum())
    return {
        "n_total": m,
        "n_covered": k,
        "n_answered": int(a.sum()),
        "coverage": k / m,
        "coverage_ci95": list(clopper_pearson(k, m, level)),
        "answer_rate": float(a.mean()),
        "silent_failure_rate": float((a & ~c).mean()),
    }


def coverage_by_slice(
    covered: ArrayLike, answered: ArrayLike, slices: ArrayLike, level: float = CI_LEVEL
) -> dict[Any, dict[str, Any]]:
    """`coverage_summary` per slice label."""
    c = np.asarray(covered, dtype=bool)
    a = np.asarray(answered, dtype=bool)
    labels = np.asarray(slices)
    if labels.shape != c.shape:
        raise ValueError(f"slices has shape {labels.shape}, covered {c.shape}")
    return {
        label.item(): coverage_summary(c[labels == label], a[labels == label], level)
        for label in np.unique(labels)
    }


def set_size_summary(radii: ArrayLike) -> dict[str, float]:
    """Median and p90 of per-frame set radii, keeping +inf (never interpolated, never dropped)."""
    r = np.asarray(radii, dtype=np.float64).reshape(-1)
    if r.size == 0:
        raise ValueError("no radii to summarise")
    if np.isnan(r).any():
        raise ValueError("radii contain NaN")
    med, p90 = np.quantile(r, [0.5, 0.9], method="inverted_cdf")
    return {"median": float(med), "p90": float(p90)}


def mc_standard_error(values: ArrayLike) -> float:
    """Monte-Carlo standard error of a mean: sd(values, ddof=1) / sqrt(R)."""
    x = np.asarray(values, dtype=np.float64).reshape(-1)
    if x.size < 2:
        raise ValueError("need at least two values for a standard error")
    return float(np.std(x, ddof=1) / math.sqrt(x.size))


def resplit_coverage_law(
    n: int, m: int, alpha: float, *, n_top_atom: int = 0, n_bottom_atom: int = 0
) -> NDArray[np.float64]:
    """Exact law of the covered count when a fixed pool is re-split at random (cal n, test m)."""
    if n < 1 or m < 1:
        raise ValueError(f"need n >= 1 and m >= 1, got n={n}, m={m}")
    total = n + m
    if n_top_atom < 0 or n_bottom_atom < 0 or n_top_atom + n_bottom_atom > total:
        raise ValueError(f"atoms ({n_bottom_atom}, {n_top_atom}) do not fit a pool of {total}")
    pmf = np.zeros(m + 1)
    k = quantile_index(n, alpha)
    if k > n:
        pmf[m] = 1.0
        return pmf
    j = np.arange(m + 1)
    tie_broken = stats.betabinom.pmf(j, m, k, n + 1 - k)
    to_full = (k + j > total - n_top_atom) | (k + j <= n_bottom_atom)
    pmf[~to_full] = tie_broken[~to_full]
    pmf[m] += float(tie_broken[to_full].sum())
    return pmf / pmf.sum()


def pmf_mean(pmf: ArrayLike) -> float:
    """Mean coverage X / m of a covered-count pmf over 0..m."""
    p = np.asarray(pmf, dtype=np.float64)
    m = p.size - 1
    return float(np.dot(np.arange(m + 1), p) / m)


def ks_against_pmf(counts: ArrayLike, pmf: ArrayLike) -> tuple[float, float]:
    """KS test of integer covered counts (0..m) against a discrete pmf."""
    x = np.asarray(counts).reshape(-1)
    p = np.asarray(pmf, dtype=np.float64)
    m = p.size - 1
    if x.size < 1 or np.any(x != np.round(x)) or np.any((x < 0) | (x > m)):
        raise ValueError(f"counts must be integers in [0, {m}]")
    empirical = np.cumsum(np.bincount(x.astype(np.int64), minlength=m + 1)) / x.size
    statistic = float(np.max(np.abs(empirical - np.cumsum(p))))
    return statistic, float(stats.kstwo.sf(statistic, x.size))
