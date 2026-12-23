"""Level A: pose scores A1-A3, and the repeated-split check shared by all levels."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.isotonic import IsotonicRegression

from poseconf.conformal.metrics import (
    coverage_summary,
    ks_against_pmf,
    mc_standard_error,
    outcomes,
    pmf_mean,
    resplit_coverage_law,
    set_size_summary,
)
from poseconf.conformal.scores import (
    SCORES,
    PoseSet,
    median_normaliser,
    pose_error_components,
    score_a1,
)
from poseconf.conformal.split import CONVENTIONS, conformal_quantile, quantile_index

# The pose scores this module handles.
LEVEL_A_SCORES = ("A1", "A2", "A3")

_RAD_TO_DEG = 180.0 / math.pi


@dataclass(frozen=True)
class Frames:
    """Per-frame predictions joined to synthetic labels, in a fixed filename order."""

    filenames: NDArray[np.str_]
    q_hat: NDArray[np.float64]
    t_hat: NDArray[np.float64]
    valid: NDArray[np.bool_]
    conf: NDArray[np.float64]
    q_gt: NDArray[np.float64]
    t_gt: NDArray[np.float64]

    def __len__(self) -> int:
        """Number of frames."""
        return len(self.filenames)


def join_frames(
    predictions: dict[str, NDArray[Any]],
    label_filenames: NDArray[np.str_],
    q_gt: NDArray[np.float64],
    t_gt: NDArray[np.float64],
    names: Sequence[str],
) -> Frames:
    """Join per-frame predictions and labels on `names`."""

    def index_of(column: NDArray[np.str_], source: str) -> NDArray[np.int64]:
        position = {str(name): i for i, name in enumerate(column)}
        if len(position) != len(column):
            raise ValueError(f"{source} has duplicate filenames")
        missing = [name for name in names if name not in position]
        if missing:
            raise ValueError(f"{len(missing)} names missing from {source}, e.g. {missing[:3]}")
        return np.array([position[name] for name in names], dtype=np.int64)

    if len(set(names)) != len(names):
        raise ValueError("split names must be unique")
    s = index_of(predictions["filename"], "predictions")
    lab = index_of(label_filenames, "labels")
    return Frames(
        filenames=np.asarray(names),
        q_hat=predictions["q_pred"][s].astype(np.float64),
        t_hat=predictions["t_pred"][s].astype(np.float64),
        valid=predictions["success"][s].astype(bool),
        conf=predictions["confidence_mean"][s].astype(np.float64),
        q_gt=np.asarray(q_gt, dtype=np.float64)[lab],
        t_gt=np.asarray(t_gt, dtype=np.float64)[lab],
    )


@dataclass(frozen=True)
class LevelAFit:
    """Error normalisers and the confidence-difficulty function g, fitted on `val_tune`."""

    c_R: float
    c_t: float
    c_z: float
    c_xy: float
    g_x: NDArray[np.float64]
    g_y: NDArray[np.float64]
    n_fit: int

    def difficulty(self, conf: NDArray[np.float64]) -> NDArray[np.float64]:
        """g(conf) by linear interpolation between knots, flat outside (sklearn's `clip`)."""
        return np.interp(np.asarray(conf, dtype=np.float64), self.g_x, self.g_y)

    def as_dict(self) -> dict[str, Any]:
        """JSON-ready record."""
        return {
            "c_R_rad": self.c_R,
            "c_t": self.c_t,
            "c_z": self.c_z,
            "c_xy": self.c_xy,
            "g": {
                "kind": "isotonic_decreasing_A1_on_confidence_mean",
                "x": self.g_x.tolist(),
                "y": self.g_y.tolist(),
            },
            "n_fit_solved": self.n_fit,
        }


def fit_level_a(tune: Frames) -> LevelAFit:
    """Fit the normalisers and g(conf) on the solved frames of `val_tune`."""
    ok = tune.valid
    comp = pose_error_components(tune.q_hat[ok], tune.t_hat[ok], tune.q_gt[ok], tune.t_gt[ok])
    every = np.ones(int(ok.sum()), dtype=bool)
    c = {key: median_normaliser(comp[key], every) for key in comp}
    a1 = score_a1(
        tune.q_hat[ok],
        tune.t_hat[ok],
        tune.q_gt[ok],
        tune.t_gt[ok],
        every,
        c_R=c["rot"],
        c_t=c["trans_rel"],
        convention="answer_required",
    )
    iso = IsotonicRegression(increasing=False, out_of_bounds="clip").fit(tune.conf[ok], a1)
    g_x = np.asarray(iso.X_thresholds_, dtype=np.float64)
    g_y = np.asarray(iso.y_thresholds_, dtype=np.float64)
    if not np.all(g_y > 0.0) or not np.all(np.isfinite(g_y)):
        raise ValueError("isotonic g(conf) must be finite and > 0 at every knot")
    return LevelAFit(
        c_R=c["rot"],
        c_t=c["trans_rel"],
        c_z=c["boresight_rel"],
        c_xy=c["lateral_rel"],
        g_x=g_x,
        g_y=g_y,
        n_fit=int(ok.sum()),
    )


def _score_kwargs(score_id: str, fit: LevelAFit, conf: NDArray[np.float64]) -> dict[str, Any]:
    if score_id == "A1":
        return {"c_R": fit.c_R, "c_t": fit.c_t}
    if score_id == "A2":
        return {"c_R": fit.c_R, "c_z": fit.c_z, "c_xy": fit.c_xy}
    if score_id == "A3":
        return {"c_R": fit.c_R, "c_t": fit.c_t, "difficulty": fit.difficulty(conf)}
    raise ValueError(f"not a Level A score: {score_id!r}; expected one of {LEVEL_A_SCORES}")


def score_frames(score_id: str, frames: Frames, fit: LevelAFit, convention: str) -> NDArray:
    """Nonconformity scores (uses labels), +/-inf on PnP failure per `convention`."""
    spec = SCORES[score_id]
    return spec.score_fn(
        frames.q_hat,
        frames.t_hat,
        frames.q_gt,
        frames.t_gt,
        frames.valid,
        convention=convention,
        **_score_kwargs(score_id, fit, frames.conf),
    )


def pose_set(score_id: str, frames: Frames, fit: LevelAFit, q: float) -> PoseSet:
    """The test-time set, from predictions, fitted inputs and q."""
    return SCORES[score_id].set_fn(
        frames.q_hat, frames.t_hat, frames.valid, q, **_score_kwargs(score_id, fit, frames.conf)
    )


def set_size_report(pset: PoseSet, answered: NDArray[np.bool_]) -> dict[str, Any] | None:
    """Median / p90 set radii over answered frames; None when no frame is answered."""
    if not answered.any():
        return None
    pred_range = np.linalg.norm(pset.t_center[answered], axis=-1)
    trans = pset.trans_radius[answered]
    out: dict[str, Any] = {"rot_deg": set_size_summary(pset.rot_radius[answered] * _RAD_TO_DEG)}
    parts = ("trans",) if pset.translation == "ball" else ("boresight", "lateral")
    for column, part in enumerate(parts):
        out[f"{part}_frac"] = set_size_summary(trans[:, column] / pred_range)
        out[f"{part}_m"] = set_size_summary(trans[:, column])
    return out


# --- repeated splits (used by levels A, B and C)


@dataclass(frozen=True)
class ResplitDraws:
    """R random calibration/test re-partitions of one pool: quantiles and covered counts."""

    alphas: tuple[float, ...]
    n_cal: int
    n_test: int
    q: NDArray[np.float64]
    n_covered: NDArray[np.int64]

    @property
    def coverage(self) -> NDArray[np.float64]:
        """Covered fraction per draw."""
        return self.n_covered / self.n_test


def resplit_draws(
    scores: NDArray[np.float64],
    valid: NDArray[np.bool_],
    perms: NDArray[np.int64],
    n_cal: int,
    alphas: Sequence[float],
    convention: str,
) -> ResplitDraws:
    """Split CP on each re-partition: first `n_cal` of each permutation calibrate, the rest test."""
    fail = CONVENTIONS[convention]
    if np.any(scores[~valid] != fail) or not np.all(np.isfinite(scores[valid])):
        raise ValueError(f"scores inconsistent with convention {convention!r}")
    cal, test = perms[:, :n_cal], perms[:, n_cal:]
    cal_sorted = np.sort(scores[cal], axis=1)
    s_test, v_test = scores[test], valid[test]
    q_all = np.empty((len(alphas), perms.shape[0]))
    covered_all = np.empty(q_all.shape, dtype=np.int64)
    for i, alpha in enumerate(alphas):
        k = quantile_index(n_cal, alpha)
        q = cal_sorted[:, k - 1] if k <= n_cal else np.full(perms.shape[0], math.inf)
        answered = v_test & (q[:, None] > -math.inf)
        inside = s_test <= q[:, None]
        covered = (~answered | inside) if convention == "abstain_allowed" else inside
        q_all[i] = q
        covered_all[i] = covered.sum(axis=1)
    return ResplitDraws(tuple(alphas), n_cal, test.shape[1], q_all, covered_all)


def summarise_draws(
    draws: ResplitDraws,
    index: int,
    *,
    n_top_atom: int,
    n_bottom_atom: int,
    ks_min_p: float,
    mean_band_se: float,
    fixed_n_covered: int | None = None,
) -> dict[str, Any]:
    """Compare one alpha's re-split coverages with the exact law of split CP on this pool.

    consistent: the KS test and the mean agree with the law. degenerate: every quantile is infinite
    (the failure rate exceeds alpha), so coverage is trivially 1. deviates: neither.
    """
    alpha = draws.alphas[index]
    n, m = draws.n_cal, draws.n_test
    cov = draws.coverage[index]
    q = draws.q[index]
    mean = float(cov.mean())
    se = mc_standard_error(cov)
    law = resplit_coverage_law(n, m, alpha, n_top_atom=n_top_atom, n_bottom_atom=n_bottom_atom)
    law_mean = pmf_mean(law)
    ks_statistic, ks_pvalue = ks_against_pmf(draws.n_covered[index], law)
    frac_pos, frac_neg = float(np.mean(q == math.inf)), float(np.mean(q == -math.inf))
    if (frac_pos == 1.0 or frac_neg == 1.0) and ks_pvalue >= ks_min_p:
        law_check = "degenerate"
    elif ks_pvalue >= ks_min_p and abs(mean - law_mean) <= mean_band_se * se:
        law_check = "consistent"
    else:
        law_check = "deviates"
    return {
        "R": int(cov.size),
        "mean_coverage": mean,
        "mc_se": se,
        "law_mean": law_mean,
        "fixed_split_law_cdf": (
            None if fixed_n_covered is None else float(law[: fixed_n_covered + 1].sum())
        ),
        "ks_statistic": ks_statistic,
        "ks_pvalue": ks_pvalue,
        "frac_q_pos_inf": frac_pos,
        "frac_q_neg_inf": frac_neg,
        "law_check": law_check,
    }


def resplit_permutations(config: dict[str, Any], n_pool: int) -> NDArray[np.int64]:
    """The R seeded permutations shared by every score, convention, alpha and level."""
    block = config["repeated_splits"]
    rng = np.random.default_rng(int(block["seed"]))
    return np.stack([rng.permutation(n_pool) for _ in range(int(block["n_resplits"]))])


def coverage_rows(
    scores: NDArray[np.float64],
    valid: NDArray[np.bool_],
    n_cal: int,
    perms: NDArray[np.int64],
    config: dict[str, Any],
    convention: str,
    set_size: Callable[[float, NDArray[np.bool_]], dict[str, Any] | None],
) -> list[dict[str, Any]]:
    """One row per alpha for a pool whose first `n_cal` frames calibrate and the rest test.

    `set_size(q, answered)` summarises the test sets at quantile q.
    """
    alphas = [float(a) for a in config["alpha_grid"]]
    draws = resplit_draws(scores, valid, perms, n_cal, alphas, convention)
    n_fail = int((~valid).sum())
    rows = []
    for i, alpha in enumerate(alphas):
        q = conformal_quantile(scores[:n_cal], alpha)
        covered, answered = outcomes(scores[n_cal:], valid[n_cal:], q, convention)
        row = coverage_summary(covered, answered)
        rows.append(
            {
                "convention": convention,
                "alpha": alpha,
                **row,
                "quantile": q,
                "n_cal": n_cal,
                "set_size": set_size(q, answered),
                "resplits": summarise_draws(
                    draws,
                    i,
                    n_top_atom=n_fail if convention == "answer_required" else 0,
                    n_bottom_atom=n_fail if convention == "abstain_allowed" else 0,
                    ks_min_p=float(config["repeated_splits"]["ks_min_p"]),
                    mean_band_se=float(config["repeated_splits"]["mean_band_se"]),
                    fixed_n_covered=row["n_covered"],
                ),
            }
        )
    return rows


def print_rows(rows: list[dict[str, Any]]) -> None:
    """Coverage of the fixed split and the repeated-split check, one line per row."""
    for row in rows:
        lo, hi = row["coverage_ci95"]
        print(
            f"{row['score']} {row['convention']:<16} alpha {row['alpha']:.2f}  "
            f"coverage {row['coverage']:.4f} [{lo:.4f}, {hi:.4f}]  q {row['quantile']:.4g}  "
            f"re-splits {row['resplits']['mean_coverage']:.4f} {row['resplits']['law_check']}"
        )
