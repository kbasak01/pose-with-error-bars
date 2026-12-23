"""Level C: C2 pose sets from the learned covariance, and how good that covariance is."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from poseconf.conformal.propagate import LinearisedExtent
from poseconf.conformal.scores import SCORES, PoseSet
from poseconf.engine.head_metrics import head_quality


def attach_variance(
    dump: dict[str, NDArray[Any]], variance: dict[str, NDArray[Any]]
) -> dict[str, NDArray[Any]]:
    """Add the variance-head columns to the dump they were computed from."""
    if not np.array_equal(dump["filename"], variance["filename"]):
        raise ValueError("variance dump frame order differs from the dump")
    if not np.array_equal(dump["kp_pred_crop"], variance["kp_pred_crop"]):
        raise ValueError("variance dump coordinates differ from the dump")
    return {
        **dump,
        "vhead_chol_crop": variance["vhead_chol_crop"],
        "vhead_cov_crop": variance["vhead_cov_crop"],
        "vhead_cov_full": variance["vhead_cov_full"],
    }


def crop_residuals(
    dump: dict[str, NDArray[Any]], labels: dict[str, NDArray[Any]], names: list[str]
) -> tuple[NDArray[np.float64], NDArray[np.bool_], NDArray[np.int64]]:
    """(residuals in crop px, in-frame mask, dump rows) of `names`."""
    d_index = {str(f): i for i, f in enumerate(dump["filename"])}
    l_index = {str(f): i for i, f in enumerate(labels["filename"])}
    d = np.array([d_index[name] for name in names], dtype=np.int64)
    lab = np.array([l_index[name] for name in names], dtype=np.int64)
    affine = np.asarray(dump["affine"], dtype=np.float64)[d]
    gt_full = np.asarray(labels["kp_gt_full"], dtype=np.float64)[lab]
    gt_crop = np.einsum("nij,nkj->nki", affine[:, :, :2], gt_full) + affine[:, None, :, 2]
    residual = np.asarray(dump["kp_pred_crop"], dtype=np.float64)[d] - gt_crop
    return residual, np.asarray(labels["in_frame"], dtype=bool)[lab], d


def head_quality_report(
    dump: dict[str, NDArray[Any]],
    labels: dict[str, NDArray[Any]],
    *,
    fit_names: list[str],
    test_names: list[str],
) -> dict[str, Any]:
    """Learned covariance vs heatmap moments. The global scale is fitted on `fit_names` only."""
    out: dict[str, Any] = {}
    scales: dict[str, float] = {}
    for split, names in (("val_tune", fit_names), ("val_test", test_names)):
        residual, in_frame, rows = crop_residuals(dump, labels, names)
        mask = in_frame & ~np.asarray(dump["heatmap_empty"], dtype=bool)[rows]
        confidence = np.asarray(dump["confidence"], dtype=np.float64)[rows]
        block = {}
        for source, key in (("learned", "vhead_cov_crop"), ("heatmap_moment", "heatmap_cov_crop")):
            cov = np.asarray(dump[key], dtype=np.float64)[rows]
            block[source] = head_quality(
                cov,
                residual,
                mask,
                scale=scales.get(source),
                confidence=confidence if source == "learned" else None,
            )
            scales.setdefault(source, block[source]["global_scale"])
        out[split] = block
    return out


@dataclass(frozen=True)
class PoseSigma:
    """Per-frame predicted pose standard deviations (rad, m); `ok` marks the defined ones."""

    sigma_R: NDArray[np.float64]
    sigma_t: NDArray[np.float64]
    ok: NDArray[np.bool_]
    n_used: NDArray[np.int64]


def pose_sigma(extents: list[LinearisedExtent | None]) -> PoseSigma:
    """Square roots of the linearised rotation and translation variances."""
    n = len(extents)
    sigma_r, sigma_t = np.full(n, np.nan), np.full(n, np.nan)
    n_used = np.zeros(n, dtype=np.int64)
    for i, extent in enumerate(extents):
        if extent is None:
            continue
        n_used[i] = extent.n_used
        if math.isfinite(extent.rot_var) and math.isfinite(extent.trans_var):
            sigma_r[i], sigma_t[i] = math.sqrt(extent.rot_var), math.sqrt(extent.trans_var)
    ok = np.isfinite(sigma_r) & np.isfinite(sigma_t) & (sigma_r > 0) & (sigma_t > 0)
    return PoseSigma(sigma_R=sigma_r, sigma_t=sigma_t, ok=ok, n_used=n_used)


def c2_scores(frames: Any, sigma: PoseSigma, convention: str) -> NDArray[np.float64]:
    """C2 scores (uses labels); frames without a defined sigma count as failures."""
    valid = frames.valid & sigma.ok
    return SCORES["C2"].score_fn(
        frames.q_hat,
        frames.t_hat,
        frames.q_gt,
        frames.t_gt,
        valid,
        sigma_R=np.where(valid, sigma.sigma_R, 1.0),
        sigma_t=np.where(valid, sigma.sigma_t, 1.0),
        convention=convention,
    )


def c2_set(frames: Any, sigma: PoseSigma, q: float) -> PoseSet:
    """The test-time C2 set, from predictions, sigma and q."""
    valid = frames.valid & sigma.ok
    return SCORES["C2"].set_fn(
        frames.q_hat,
        frames.t_hat,
        valid,
        q,
        sigma_R=np.where(valid, sigma.sigma_R, 1.0),
        sigma_t=np.where(valid, sigma.sigma_t, 1.0),
    )
