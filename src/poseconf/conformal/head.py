"""`ConformalPoseHead`: a saved calibration applied to one frame at a time.

A calibration file holds the quantile and everything else that fixes the set: score, alpha,
convention, normalisers and, for C2, the camera geometry. It belongs to the exact networks named
in its `models` entry. A quantile fitted on one pipeline says nothing about another, so recalibrate
after changing the detector, the keypoint network or the variance head.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from poseconf.conformal.propagate import (
    CameraGeometry,
    linearised_extent,
    project,
    projection_jacobian,
)
from poseconf.conformal.scores import SCORES, KeypointSet, PoseSet, set_mahalanobis
from poseconf.conformal.so3 import QUATERNION_ORDERS, quat_to_matrix
from poseconf.conformal.split import CONVENTIONS, check_alpha

# Normalisers each score needs. B2 is missing: the exported graph has no heatmap moments.
NORMALISERS: dict[str, tuple[str, ...]] = {
    "A1": ("c_R", "c_t"),
    "A2": ("c_R", "c_z", "c_xy"),
    "A3": ("c_R", "c_t", "g_x", "g_y"),
    "B1": (),
    "C1": (),
    "C2": (),
}
DEPLOYABLE_SCORES = tuple(NORMALISERS)
_COVARIANCE_SCORES = ("C1", "C2")


def _encode(value: Any) -> Any:
    """JSON-safe copy: numpy to plain Python, +/-inf as "inf" / "-inf", no NaN."""
    if isinstance(value, Mapping):
        return {str(k): _encode(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_encode(v) for v in value]
    if isinstance(value, np.ndarray):
        return _encode(value.tolist())
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        x = float(value)
        if math.isnan(x):
            raise ValueError("NaN in a calibration")
        return x if math.isfinite(x) else ("inf" if x > 0 else "-inf")
    return value


def geometry_to_dict(geometry: CameraGeometry) -> dict[str, Any]:
    """`CameraGeometry` as plain JSON values."""
    return _encode(vars(geometry))


def geometry_from_dict(block: Mapping[str, Any]) -> CameraGeometry:
    """Inverse of `geometry_to_dict`."""
    distortion = block["distortion"]
    return CameraGeometry(
        wireframe=np.asarray(block["wireframe"], dtype=np.float64),
        camera_matrix=np.asarray(block["camera_matrix"], dtype=np.float64),
        distortion=None if distortion is None else np.asarray(distortion, dtype=np.float64),
        width=int(block["width"]),
        height=int(block["height"]),
        min_depth=float(block["min_depth"]),
        max_normalised_radius=float(block["max_normalised_radius"]),
    )


def build_calibration(
    *,
    score_id: str,
    alpha: float,
    convention: str,
    quantile: float,
    n_cal: int,
    normalisers: Mapping[str, Any],
    quaternion_order: str,
    geometry: CameraGeometry | None = None,
    models: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Assemble a calibration as a JSON-ready dict."""
    calibration = _encode(
        {
            "score_id": score_id,
            "alpha": alpha,
            "convention": convention,
            "quantile": quantile,
            "n_cal": n_cal,
            "models": dict(models or {}),
            "normalisers": dict(normalisers),
            "quaternion_order": quaternion_order,
            "geometry": None if geometry is None else geometry_to_dict(geometry),
        }
    )
    _validate(calibration)
    return calibration


def _validate(calibration: Mapping[str, Any]) -> None:
    score_id = calibration["score_id"]
    if score_id not in DEPLOYABLE_SCORES:
        raise ValueError(f"{score_id!r} is not deployable (supported: {DEPLOYABLE_SCORES})")
    if calibration["convention"] not in CONVENTIONS:
        raise ValueError(f"unknown convention {calibration['convention']!r}")
    check_alpha(calibration["alpha"])
    if math.isnan(float(calibration["quantile"])):
        raise ValueError("quantile is NaN")
    if int(calibration["n_cal"]) < 1:
        raise ValueError("n_cal must be positive")
    if calibration["quaternion_order"] not in QUATERNION_ORDERS:
        raise ValueError(f"unknown quaternion order {calibration['quaternion_order']!r}")
    if set(calibration["normalisers"]) != set(NORMALISERS[score_id]):
        raise ValueError(
            f"{score_id} needs normalisers {NORMALISERS[score_id]}, "
            f"got {sorted(calibration['normalisers'])}"
        )
    if (score_id == "C2") != (calibration["geometry"] is not None):
        raise ValueError(f"geometry is required for C2 only (score {score_id})")


@dataclass(frozen=True)
class FrameEstimate:
    """One frame's predictions: pose, full-frame keypoints, mean confidence and detector box."""

    valid: bool
    q_hat: NDArray[np.float64]
    t_hat: NDArray[np.float64]
    keypoints: NDArray[np.float64]
    confidence_mean: float
    bbox: NDArray[np.float64]
    unconstrained: NDArray[np.bool_] | None = None


@dataclass(frozen=True)
class Answer:
    """A set was issued."""

    set: PoseSet | KeypointSet
    score_id: str
    alpha: float
    convention: str
    sigma: tuple[float, float] | None = None


@dataclass(frozen=True)
class Abstain:
    """No set was issued. Under `answer_required` this is a miss unless q = +inf."""

    reason: str
    covered_if_abstained: bool


@dataclass(frozen=True)
class ConformalPoseHead:
    """A loaded calibration; `predict` returns the set of one frame, or an abstention."""

    score_id: str
    alpha: float
    convention: str
    quantile: float
    n_cal: int
    normalisers: dict[str, Any]
    quaternion_order: str
    geometry: CameraGeometry | None = None

    @classmethod
    def from_json(cls, path: str | Path) -> ConformalPoseHead:
        """Load a calibration file."""
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    @classmethod
    def from_dict(cls, calibration: Mapping[str, Any]) -> ConformalPoseHead:
        """Build the head from a calibration dict."""
        _validate(calibration)
        geometry = calibration["geometry"]
        return cls(
            score_id=calibration["score_id"],
            alpha=float(calibration["alpha"]),
            convention=calibration["convention"],
            quantile=float(calibration["quantile"]),
            n_cal=int(calibration["n_cal"]),
            normalisers=dict(calibration["normalisers"]),
            quaternion_order=calibration["quaternion_order"],
            geometry=None if geometry is None else geometry_from_dict(geometry),
        )

    def pose_sigma(self, estimate: FrameEstimate, cov: ArrayLike) -> tuple[float, float] | None:
        """C2's (sigma_R, sigma_t) at the PnP estimate from full-frame keypoint covariances."""
        if self.geometry is None:
            raise ValueError("pose_sigma needs the camera geometry of a C2 calibration")
        if not estimate.valid:
            return None
        order = self.quaternion_order
        rotation = quat_to_matrix(np.asarray(estimate.q_hat, np.float64)[None], order)[0]
        t_hat = np.asarray(estimate.t_hat, dtype=np.float64)
        _, visible = project(rotation[None], t_hat[None], self.geometry)
        unconstrained = _unconstrained(estimate)
        use = visible[0] & ~unconstrained
        keypoints = np.asarray(estimate.keypoints, dtype=np.float64)
        shapes = set_mahalanobis(
            keypoints[None],
            np.array([True]),
            1.0,
            cov=np.asarray(cov, dtype=np.float64)[None],
            unconstrained=unconstrained[None],
        ).cov[0]
        jac = projection_jacobian(rotation, t_hat, self.geometry)
        extent = linearised_extent(jac, shapes, use)
        if not (math.isfinite(extent.rot_var) and math.isfinite(extent.trans_var)):
            return None
        sigma_r, sigma_t = math.sqrt(extent.rot_var), math.sqrt(extent.trans_var)
        if not (sigma_r > 0 and sigma_t > 0):
            return None
        return sigma_r, sigma_t

    def predict(self, estimate: FrameEstimate, cov: ArrayLike | None = None) -> Answer | Abstain:
        """Issue this frame's set, or abstain. C1 and C2 need `cov`, (K, 2, 2) in px^2."""
        sid, q = self.score_id, self.quantile
        valid = bool(estimate.valid)
        if sid in _COVARIANCE_SCORES and valid and cov is None:
            raise ValueError(f"{sid} needs the frame's keypoint covariances")

        sigma: tuple[float, float] | None = None
        reason = "no_estimate"
        if sid == "C2" and valid:
            got = self.pose_sigma(estimate, cov)
            if got is None:
                valid, reason = False, "sigma_undefined"
            else:
                sigma = got

        built = self._set(estimate, cov, valid, q, sigma)
        if not valid or q == -math.inf:
            if valid:
                reason = "q_neg_inf"
            covered = self.convention == "abstain_allowed" or q == math.inf
            return Abstain(reason, covered)
        return Answer(built, sid, self.alpha, self.convention, sigma)

    def _set(
        self,
        estimate: FrameEstimate,
        cov: ArrayLike | None,
        valid: bool,
        q: float,
        sigma: tuple[float, float] | None,
    ) -> PoseSet | KeypointSet:
        """The one-frame set, built by the same `set_fn` the evaluation uses."""
        sid = self.score_id
        spec = SCORES[sid]
        ok = np.array([valid])
        norm = self.normalisers
        if spec.level == "pose":
            q_hat = np.asarray(estimate.q_hat, dtype=np.float64)[None]
            t_hat = np.asarray(estimate.t_hat, dtype=np.float64)[None]
            if sid == "A1":
                kwargs = {"c_R": norm["c_R"], "c_t": norm["c_t"]}
            elif sid == "A2":
                kwargs = {"c_R": norm["c_R"], "c_z": norm["c_z"], "c_xy": norm["c_xy"]}
            elif sid == "A3":
                g = np.interp(
                    np.array([estimate.confidence_mean], dtype=np.float64),
                    np.asarray(norm["g_x"], dtype=np.float64),
                    np.asarray(norm["g_y"], dtype=np.float64),
                )
                kwargs = {"c_R": norm["c_R"], "c_t": norm["c_t"], "difficulty": g}
            else:  # C2
                s_r, s_t = sigma if sigma is not None else (1.0, 1.0)
                kwargs = {"sigma_R": np.array([s_r]), "sigma_t": np.array([s_t])}
            return spec.set_fn(q_hat, t_hat, ok, q, **kwargs)

        y_hat = np.asarray(estimate.keypoints, dtype=np.float64)[None]
        unconstrained = _unconstrained(estimate)[None]
        if sid == "B1":
            box = np.asarray(estimate.bbox, dtype=np.float64)
            d_hat = np.array([math.hypot(box[2] - box[0], box[3] - box[1])])
            return spec.set_fn(y_hat, ok, q, d_hat=d_hat, unconstrained=unconstrained)
        k = y_hat.shape[1]
        c = np.broadcast_to(np.eye(2), (1, k, 2, 2)) if cov is None else np.asarray(cov)[None]
        return spec.set_fn(y_hat, ok, q, cov=c, unconstrained=unconstrained)


def _unconstrained(estimate: FrameEstimate) -> NDArray[np.bool_]:
    k = np.asarray(estimate.keypoints).shape[0]
    if estimate.unconstrained is None:
        return np.zeros(k, dtype=bool)
    unc = np.asarray(estimate.unconstrained)
    if unc.dtype != np.bool_ or unc.shape != (k,):
        raise ValueError(f"unconstrained must be bool of shape ({k},), got {unc.dtype} {unc.shape}")
    return unc
