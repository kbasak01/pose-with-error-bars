"""Level B: keypoint sets (B1, B2, and C1 with the learned covariance) and their pose sets."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from poseconf.conformal.metrics import set_size_summary
from poseconf.conformal.propagate import (
    CameraGeometry,
    LinearisedExtent,
    PurseSet,
    linearised_extent,
    project,
    projection_jacobian,
)
from poseconf.conformal.scores import SCORES, KeypointSet
from poseconf.conformal.so3 import quat_to_matrix

LEVEL_B_SCORES = ("B1", "B2")
# C1 is B2 with the variance head's covariance.
KEYPOINT_SCORES = ("B1", "B2", "C1")


@dataclass(frozen=True)
class KeypointFrames:
    """Per-frame dump predictions joined to labels."""

    filenames: NDArray[np.str_]
    y_hat: NDArray[np.float64]
    cov: NDArray[np.float64]
    unconstrained: NDArray[np.bool_]
    d_hat: NDArray[np.float64]
    valid: NDArray[np.bool_]
    q_hat: NDArray[np.float64]
    t_hat: NDArray[np.float64]
    q_gt: NDArray[np.float64]
    t_gt: NDArray[np.float64]
    y_gt: NDArray[np.float64]
    include: NDArray[np.bool_]

    def __len__(self) -> int:
        """Number of frames."""
        return len(self.filenames)


def _index_of(column: NDArray[np.str_], names: Sequence[str], source: str) -> NDArray[np.int64]:
    position = {str(name): i for i, name in enumerate(column)}
    if len(position) != len(column):
        raise ValueError(f"{source} has duplicate filenames")
    missing = [name for name in names if name not in position]
    if missing:
        raise ValueError(f"{len(missing)} names missing from {source}, e.g. {missing[:3]}")
    return np.array([position[name] for name in names], dtype=np.int64)


def join_dump(
    dump: dict[str, NDArray[Any]],
    labels: dict[str, NDArray[Any]],
    names: Sequence[str],
    geometry: CameraGeometry,
    order: str,
    *,
    cov_key: str = "heatmap_cov_full",
) -> KeypointFrames:
    """Join a prediction dump and its label file on `names`; true keypoints are the projected poses.

    `cov_key` picks the covariance: heatmap moments (B2) or the variance head (C1, C2).
    """
    if len(set(names)) != len(names):
        raise ValueError("split names must be unique")
    d = _index_of(dump["filename"], names, "dump")
    lab = _index_of(labels["filename"], names, "labels")
    q_gt = np.asarray(labels["q_gt"], dtype=np.float64)[lab]
    t_gt = np.asarray(labels["t_gt"], dtype=np.float64)[lab]
    y_gt, visible = project(quat_to_matrix(q_gt, order), t_gt, geometry)
    include = np.asarray(labels["in_frame"], dtype=bool)[lab]
    if not np.array_equal(visible, include):
        raise ValueError("projected label visibility disagrees with the stored in_frame mask")
    box = np.asarray(dump["bbox_used"], dtype=np.float64)[d]
    d_hat = np.hypot(box[:, 2] - box[:, 0], box[:, 3] - box[:, 1])
    valid = np.asarray(dump["success"], dtype=bool)[d]
    if not np.all(np.isfinite(d_hat[valid]) & (d_hat[valid] > 0)):
        raise ValueError("a solved frame has a degenerate predicted box")
    return KeypointFrames(
        filenames=np.asarray(names),
        y_hat=np.asarray(dump["kp_pred_full"], dtype=np.float64)[d],
        cov=np.asarray(dump[cov_key], dtype=np.float64)[d],
        unconstrained=np.asarray(dump["heatmap_empty"], dtype=bool)[d],
        d_hat=d_hat,
        valid=valid,
        q_hat=np.asarray(dump["q_pred"], dtype=np.float64)[d],
        t_hat=np.asarray(dump["t_pred"], dtype=np.float64)[d],
        q_gt=q_gt,
        t_gt=t_gt,
        y_gt=y_gt,
        include=include,
    )


def _kwargs(score_id: str, frames: KeypointFrames) -> dict[str, Any]:
    if score_id == "B1":
        return {"d_hat": frames.d_hat, "unconstrained": frames.unconstrained}
    if score_id in ("B2", "C1"):
        return {"cov": frames.cov, "unconstrained": frames.unconstrained}
    raise ValueError(f"not a keypoint score: {score_id!r}; expected one of {KEYPOINT_SCORES}")


def score_frames(score_id: str, frames: KeypointFrames, convention: str) -> NDArray[np.float64]:
    """Joint keypoint scores (uses labels), +/-inf on PnP failure per `convention`."""
    return SCORES[score_id].score_fn(
        frames.y_hat,
        frames.y_gt,
        frames.include,
        frames.valid,
        convention=convention,
        **_kwargs(score_id, frames),
    )


def keypoint_set(score_id: str, frames: KeypointFrames, q: float) -> KeypointSet:
    """The test-time keypoint sets, from predictions and q."""
    return SCORES[score_id].set_fn(frames.y_hat, frames.valid, q, **_kwargs(score_id, frames))


def set_size_report(kset: KeypointSet, answered: NDArray[np.bool_]) -> dict[str, Any] | None:
    """Median / p90 of the largest keypoint radius (px) over answered frames; None if none."""
    if not answered.any():
        return None
    return {"kp_px": set_size_summary(kset.radius_px[answered])}


def purse_agreement(
    kset: KeypointSet,
    frames: KeypointFrames,
    scores: NDArray[np.float64],
    order: str,
    geometry: CameraGeometry,
) -> tuple[int, int]:
    """(agreeing, checked) frames: true pose in the PURSE exactly when its keypoints are covered."""
    ok = frames.valid
    member = PurseSet(kset, geometry).contains(frames.q_gt, frames.t_gt, order)
    covered = scores <= kset.q
    return int((member[ok] == covered[ok]).sum()), int(ok.sum())


def linearised_frames(
    frames: KeypointFrames, geometry: CameraGeometry, order: str
) -> list[LinearisedExtent | None]:
    """Pose covariance extent at each solved frame's PnP estimate, from `frames.cov`."""
    shapes = keypoint_set("C1", frames, 1.0).cov
    q_hat = frames.q_hat.copy()
    q_hat[~frames.valid] = (1.0, 0.0, 0.0, 0.0)
    rotations = quat_to_matrix(q_hat, order)
    out: list[LinearisedExtent | None] = [None] * len(frames)
    for i in np.flatnonzero(frames.valid):
        _, visible = project(rotations[i][None], frames.t_hat[i][None], geometry)
        use = visible[0] & ~frames.unconstrained[i]
        jac = projection_jacobian(rotations[i], frames.t_hat[i], geometry)
        out[i] = linearised_extent(jac, shapes[i], use)
    return out
