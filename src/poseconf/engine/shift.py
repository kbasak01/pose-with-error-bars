"""Coverage under the synthetic-to-HIL shift: calibration arms, per-frame quantiles, evaluation.

Arms: `split` (one synthetic quantile), `mondrian` (one per range x confidence bin),
`weighted_unlabeled_target` (importance weights from a domain classifier on unlabelled poolA
images) and `oracle_target_labels_n<n>` (calibrated on n labelled poolA frames).
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from poseconf import baseline
from poseconf.conformal.metrics import (
    coverage_by_slice,
    coverage_summary,
    outcomes,
    set_size_summary,
)
from poseconf.conformal.mondrian import (
    assign_bins,
    bin_edges,
    mondrian_quantiles,
    product_groups,
)
from poseconf.conformal.propagate import CameraGeometry
from poseconf.conformal.split import conformal_quantile
from poseconf.conformal.weighted import (
    effective_sample_size,
    max_normalised_weight,
)
from poseconf.data.dump import load_dump_labels
from poseconf.data.splits import DOMAIN_KEYS
from poseconf.engine import level_a, level_b
from poseconf.engine.level_c import PoseSigma, c2_scores, c2_set, pose_sigma

SHIFT_SCORES = ("A1", "A2", "A3", "B1", "B2", "C1", "C2")

SPLIT = "split"
MONDRIAN = "mondrian"
WEIGHTED = "weighted_unlabeled_target"
ORACLE = "oracle_target_labels"

_RAD_TO_DEG = 180.0 / math.pi
_RANGE_TERTILES = 3
_CONF_TERTILES = 3
_CONF_QUINTILES = 5
# Slice edges on the IoU of the predicted and true box.
IOU_BIN_EDGES = (0.5, 0.8)


def oracle_arm_tag(n: int) -> str:
    """`oracle_target_labels_n<n>`, the tag of one oracle arm."""
    return f"{ORACLE}_n{int(n)}"


# --- frames


@dataclass(frozen=True)
class ShiftFrames:
    """The frames of one subset, with both covariances and C2's pose sigma."""

    kp: level_b.KeypointFrames
    cov_vhead: NDArray[np.float64]
    conf: NDArray[np.float64]
    bbox_used: NDArray[np.float64]
    bbox_gt: NDArray[np.float64]
    sigma: PoseSigma

    def __len__(self) -> int:
        """Number of frames."""
        return len(self.kp)

    @property
    def c1(self) -> level_b.KeypointFrames:
        """The keypoint frames with the variance head's covariance (C1)."""
        return dataclasses.replace(self.kp, cov=self.cov_vhead)


def build_frames(
    dump: dict[str, NDArray[Any]],
    labels: dict[str, NDArray[Any]],
    names: Sequence[str],
    geometry: CameraGeometry,
    order: str,
) -> ShiftFrames:
    """Join `names` of a dump (with the variance-head columns) to their labels."""
    kp = level_b.join_dump(dump, labels, names, geometry, order)
    position = {str(name): i for i, name in enumerate(dump["filename"])}
    rows = np.array([position[str(name)] for name in names], dtype=np.int64)
    l_position = {str(name): i for i, name in enumerate(labels["filename"])}
    l_rows = np.array([l_position[str(name)] for name in names], dtype=np.int64)
    cov_vhead = np.asarray(dump["vhead_cov_full"], dtype=np.float64)[rows]
    extents = level_b.linearised_frames(dataclasses.replace(kp, cov=cov_vhead), geometry, order)
    return ShiftFrames(
        kp=kp,
        cov_vhead=cov_vhead,
        conf=np.asarray(dump["confidence"], dtype=np.float64)[rows].mean(axis=1),
        bbox_used=np.asarray(dump["bbox_used"], dtype=np.float64)[rows],
        bbox_gt=np.asarray(labels["bbox_gt"], dtype=np.float64)[l_rows],
        sigma=pose_sigma(extents),
    )


def pose_frames(frames: ShiftFrames) -> level_a.Frames:
    """The Level A view of the frames."""
    kp = frames.kp
    return level_a.Frames(
        filenames=kp.filenames,
        q_hat=kp.q_hat,
        t_hat=kp.t_hat,
        valid=kp.valid,
        conf=frames.conf,
        q_gt=kp.q_gt,
        t_gt=kp.t_gt,
    )


# --- label and feature access


def evaluation_labels(
    dumps_root: Path, run: str, domain: str, *, tag: str
) -> tuple[dict[str, NDArray[Any]], dict[str, Any]]:
    """Labels of the evaluation frames: all synthetic validation frames, or HIL poolB."""
    pool = "poolB" if domain in baseline.HIL_DOMAINS else "all"
    return load_dump_labels(dumps_root, run, domain, pool, tag=tag)


def oracle_target_labels(
    dumps_root: Path, run: str, domain: str
) -> tuple[dict[str, NDArray[Any]], dict[str, Any]]:
    """HIL poolA labels, for the oracle arms only."""
    if domain not in baseline.HIL_DOMAINS:
        raise ValueError(f"the oracle arm calibrates on HIL poolA only, got {domain!r}")
    return load_dump_labels(dumps_root, run, domain, "poolA", tag=ORACLE)


def require_label_free_dump(meta: dict[str, Any], arm: str) -> None:
    """Refuse a dump made with ground-truth HIL boxes unless the arm is an oracle."""
    if meta.get("oracle") and not arm.startswith("oracle_"):
        raise baseline.HILLabelAccessError(
            f"dump tagged {meta.get('tag')!r} used ground-truth boxes; arm {arm!r} may not read it"
        )


def dump_features(
    dump: dict[str, NDArray[Any]], meta: dict[str, Any], names: Sequence[str], *, arm: str
) -> NDArray[np.float64]:
    """Pooled 512-d encoder features of `names`."""
    require_label_free_dump(meta, arm)
    position = {str(name): i for i, name in enumerate(dump["filename"])}
    missing = [name for name in names if str(name) not in position]
    if missing:
        raise ValueError(f"{len(missing)} names missing from the dump, e.g. {missing[:3]}")
    rows = np.array([position[str(name)] for name in names], dtype=np.int64)
    return np.asarray(dump["enc_feat"], dtype=np.float64)[rows]


# --- scores and set radii


def valid_mask(score_id: str, frames: ShiftFrames) -> NDArray[np.bool_]:
    """Frames with a point estimate for `score_id` (C2 also needs a defined sigma)."""
    if score_id == "C2":
        return frames.kp.valid & frames.sigma.ok
    return frames.kp.valid


def _keypoint_frames(score_id: str, frames: ShiftFrames) -> level_b.KeypointFrames:
    return frames.c1 if score_id == "C1" else frames.kp


def scores(
    score_id: str, frames: ShiftFrames, fit: level_a.LevelAFit, convention: str
) -> NDArray[np.float64]:
    """Nonconformity scores (uses labels), +/-inf on an invalid frame per `convention`."""
    if score_id in level_a.LEVEL_A_SCORES:
        return level_a.score_frames(score_id, pose_frames(frames), fit, convention)
    if score_id in level_b.KEYPOINT_SCORES:
        return level_b.score_frames(score_id, _keypoint_frames(score_id, frames), convention)
    if score_id == "C2":
        return c2_scores(frames.kp, frames.sigma, convention)
    raise ValueError(f"unknown score {score_id!r}; expected one of {SHIFT_SCORES}")


def unit_radii(
    score_id: str, frames: ShiftFrames, fit: level_a.LevelAFit
) -> dict[str, NDArray[np.float64]]:
    """Per-frame set radii at q = 1."""
    if score_id in level_b.KEYPOINT_SCORES:
        kset = level_b.keypoint_set(score_id, _keypoint_frames(score_id, frames), 1.0)
        return {"kp_px": kset.radius_px}
    if score_id in level_a.LEVEL_A_SCORES:
        pset = level_a.pose_set(score_id, pose_frames(frames), fit, 1.0)
    elif score_id == "C2":
        pset = c2_set(frames.kp, frames.sigma, 1.0)
    else:
        raise ValueError(f"unknown score {score_id!r}; expected one of {SHIFT_SCORES}")
    pred_range = np.linalg.norm(np.nan_to_num(pset.t_center, nan=1.0), axis=-1)
    trans = pset.trans_radius
    out = {"rot_deg": pset.rot_radius * _RAD_TO_DEG}
    parts = ("trans",) if pset.translation == "ball" else ("boresight", "lateral")
    for column, part in enumerate(parts):
        out[f"{part}_frac"] = trans[:, column] / pred_range
        out[f"{part}_m"] = trans[:, column]
    return out


def _scaled(unit: NDArray[np.float64], q: NDArray[np.float64]) -> NDArray[np.float64]:
    """q * unit with q = +inf or unit = +inf giving +inf (never NaN from 0 * inf)."""
    out = q * np.where(np.isinf(unit), 1.0, unit)
    return np.where(np.isinf(unit) | np.isinf(q), math.inf, out)


def set_size_at(
    unit: dict[str, NDArray[np.float64]], q: NDArray[np.float64], answered: NDArray[np.bool_]
) -> dict[str, Any] | None:
    """Median / p90 of `q_i * unit_i` over answered frames, keeping +inf."""
    if not answered.any():
        return None
    return {
        key: set_size_summary(_scaled(np.asarray(value)[answered], q[answered]))
        for key, value in unit.items()
    }


def q_summary(q: NDArray[np.float64]) -> dict[str, Any]:
    """Distribution of per-frame quantiles (order statistics, so +/-inf survive)."""
    lo, med, p90, hi = np.quantile(q, [0.0, 0.5, 0.9, 1.0], method="inverted_cdf")
    return {
        "min": float(lo),
        "median": float(med),
        "p90": float(p90),
        "max": float(hi),
        "frac_pos_inf": float(np.mean(q == math.inf)),
        "frac_neg_inf": float(np.mean(q == -math.inf)),
    }


# --- arms: one quantile per test frame


def split_frame_quantiles(s_cal: NDArray[np.float64], alpha: float, m: int) -> NDArray[np.float64]:
    """Split CP: the one finite-sample quantile, broadcast to `m` test frames."""
    return np.full(m, conformal_quantile(s_cal, alpha))


@dataclass(frozen=True)
class MondrianBins:
    """Predicted-range tertiles x mean-confidence tertiles; failed frames form their own group."""

    range_edges: NDArray[np.float64]
    conf_edges: NDArray[np.float64]

    @property
    def n_levels(self) -> tuple[int, int]:
        """(range levels, confidence levels)."""
        return len(self.range_edges) + 1, len(self.conf_edges) + 1

    @property
    def failure_group(self) -> int:
        """The group of frames without a point estimate."""
        a, b = self.n_levels
        return a * b

    @property
    def group_ids(self) -> list[int]:
        """Every group, the failure group last."""
        return list(range(self.failure_group + 1))

    def groups(self, frames: ShiftFrames, valid: NDArray[np.bool_]) -> NDArray[np.int64]:
        """(n,) group per frame, from ||t_hat|| and mean confidence."""
        out = np.full(len(frames), self.failure_group, dtype=np.int64)
        if valid.any():
            rng = np.linalg.norm(frames.kp.t_hat[valid], axis=-1)
            out[valid] = product_groups(
                [
                    assign_bins(rng, self.range_edges),
                    assign_bins(frames.conf[valid], self.conf_edges),
                ],
                self.n_levels,
            )
        return out

    def as_dict(self) -> dict[str, Any]:
        """JSON-ready record."""
        return {
            "range_edges_m": self.range_edges.tolist(),
            "conf_edges": self.conf_edges.tolist(),
        }


def fit_mondrian_bins(tune: ShiftFrames) -> MondrianBins:
    """Tertile edges of ||t_hat|| and mean confidence on solved `val_tune` frames."""
    ok = tune.kp.valid
    return MondrianBins(
        range_edges=bin_edges(np.linalg.norm(tune.kp.t_hat[ok], axis=-1), _RANGE_TERTILES),
        conf_edges=bin_edges(tune.conf[ok], _CONF_TERTILES),
    )


def mondrian_frame_quantiles(
    s_cal: NDArray[np.float64],
    g_cal: NDArray[np.int64],
    g_test: NDArray[np.int64],
    alpha: float,
    group_ids: Sequence[int],
) -> NDArray[np.float64]:
    """Per-group split CP; each test frame gets its group's quantile (+inf for a thin group)."""
    per_group = mondrian_quantiles(s_cal, g_cal, alpha, group_ids=group_ids)
    return np.array([per_group[int(g)] for g in g_test], dtype=np.float64)


@dataclass(frozen=True)
class DomainClassifier:
    """Logistic source (synthetic `val_tune`) vs target (HIL poolA) classifier."""

    model: Any
    n_source: int
    n_target: int
    cv_auc: list[float]

    def logits(self, features: NDArray[np.float64]) -> NDArray[np.float64]:
        """log P(target | x) / P(source | x) for each row."""
        return np.asarray(self.model.decision_function(features), dtype=np.float64)


def _classifier(c: float, max_iter: int, standardise: bool) -> Any:
    logistic = LogisticRegression(C=c, max_iter=max_iter)
    return make_pipeline(StandardScaler(), logistic) if standardise else make_pipeline(logistic)


def fit_domain_classifier(
    source: NDArray[np.float64],
    target: NDArray[np.float64],
    *,
    c: float,
    max_iter: int,
    standardise: bool,
    cv_folds: int,
    cv_seed: int,
) -> DomainClassifier:
    """Fit the domain classifier and its `cv_folds`-fold stratified out-of-fold AUC."""
    x = np.vstack([source, target])
    y = np.concatenate([np.zeros(len(source), dtype=int), np.ones(len(target), dtype=int)])
    folds = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=cv_seed)
    auc = []
    for train, held in folds.split(x, y):
        model = _classifier(c, max_iter, standardise).fit(x[train], y[train])
        auc.append(float(roc_auc_score(y[held], model.decision_function(x[held]))))
    model = _classifier(c, max_iter, standardise).fit(x, y)
    return DomainClassifier(model, len(source), len(target), auc)


def likelihood_ratio_weights(
    logit_cal: NDArray[np.float64],
    logit_test: NDArray[np.float64],
    n_source: int,
    n_target: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64], float]:
    """w = exp(logit - c) * n_s / n_t with c = max logit, which avoids overflow and cancels out."""
    shift = float(max(np.max(logit_cal), np.max(logit_test)))
    ratio = n_source / n_target
    return np.exp(logit_cal - shift) * ratio, np.exp(logit_test - shift) * ratio, shift


def weight_report(w_cal: NDArray[np.float64]) -> dict[str, Any]:
    """Effective sample size and concentration of the calibration weights."""
    return {
        "ess_cal": effective_sample_size(w_cal),
        "n_cal": int(w_cal.size),
        "max_normalised_weight_cal": max_normalised_weight(w_cal),
    }


def oracle_draws(
    n_pool: int, n: int, draws: int, seed: int, domain: str
) -> list[NDArray[np.int64]]:
    """`draws` seeded random subsets of size n of the pool, as sorted indices."""
    if not 0 < n <= n_pool:
        raise ValueError(f"cannot draw n={n} from a pool of {n_pool}")
    out = []
    for draw in range(draws):
        rng = np.random.default_rng(np.random.SeedSequence([seed, DOMAIN_KEYS[domain], n, draw]))
        out.append(np.sort(rng.choice(n_pool, size=n, replace=False)))
    return out


# --- evaluation


def evaluate(
    score_id: str,
    frames: ShiftFrames,
    s_test: NDArray[np.float64],
    q: NDArray[np.float64],
    unit: dict[str, NDArray[np.float64]],
    convention: str,
) -> tuple[dict[str, Any], NDArray[np.bool_], NDArray[np.bool_]]:
    """One result row, with the per-frame covered and answered masks."""
    valid = valid_mask(score_id, frames)
    covered, answered = outcomes(s_test, valid, q, convention)
    row: dict[str, Any] = coverage_summary(covered, answered)
    # Reported beside the marginal coverage, because abstentions count as covered.
    row["coverage_given_answered"] = (
        float((covered & answered).sum() / answered.sum()) if answered.any() else None
    )
    row["set_size"] = set_size_at(unit, q, answered)
    return row, covered, answered


def _iou(a: NDArray[np.float64], b: NDArray[np.float64]) -> NDArray[np.float64]:
    x0, y0 = np.maximum(a[:, 0], b[:, 0]), np.maximum(a[:, 1], b[:, 1])
    x1, y1 = np.minimum(a[:, 2], b[:, 2]), np.minimum(a[:, 3], b[:, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    area = lambda box: (box[:, 2] - box[:, 0]) * (box[:, 3] - box[:, 1])  # noqa: E731
    union = area(a) + area(b) - inter
    return np.where(union > 0, inter / np.where(union > 0, union, 1.0), 0.0)


def slice_labels(
    test: ShiftFrames, tune: ShiftFrames, *, with_iou: bool
) -> dict[str, NDArray[np.int64]]:
    """Slice index per frame: true range, mean confidence and box IoU. For evaluation only."""
    gt_range_edges = bin_edges(np.linalg.norm(tune.kp.t_gt, axis=-1), _RANGE_TERTILES)
    conf_edges = bin_edges(tune.conf, _CONF_QUINTILES)
    out = {
        "gt_range_tertile": assign_bins(np.linalg.norm(test.kp.t_gt, axis=-1), gt_range_edges),
        "confidence_quintile": assign_bins(test.conf, conf_edges),
    }
    if with_iou:
        iou = _iou(test.bbox_used, test.bbox_gt)
        out["gt_bbox_iou_bin"] = np.searchsorted(np.asarray(IOU_BIN_EDGES), iou, side="right")
    return out


def sliced_coverage(
    covered: NDArray[np.bool_], answered: NDArray[np.bool_], slices: dict[str, NDArray[np.int64]]
) -> dict[str, Any]:
    """`coverage_by_slice` for each slicing, keys as strings for JSON."""
    return {
        name: {str(k): v for k, v in coverage_by_slice(covered, answered, labels).items()}
        for name, labels in slices.items()
    }
