"""From keypoint sets to pose.

`PurseSet` is the pose uncertainty set (PURSE, Yang & Pavone 2023) induced by a keypoint set.
`linearised_extent` propagates keypoint covariances through the PnP Jacobian; C2 is normalised by it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import ArrayLike, NDArray

from poseconf.conformal.scores import KeypointSet, _joint
from poseconf.conformal.so3 import quat_to_matrix

# Fewest used keypoints for which the 6-DoF linearised information matrix can be full rank.
MIN_LINEARISED_KEYPOINTS = 3

# Below this rotation angle the SO(3) left Jacobian uses its Taylor expansion.
_SMALL_ANGLE = 1e-6


@dataclass(frozen=True)
class CameraGeometry:
    """Wireframe, camera and the validity limits of the distortion model."""

    wireframe: NDArray[np.float64]
    camera_matrix: NDArray[np.float64]
    distortion: NDArray[np.float64] | None
    width: int
    height: int
    min_depth: float
    max_normalised_radius: float

    @property
    def dist_coeffs(self) -> NDArray[np.float64]:
        """(5, 1) coefficients for OpenCV; zeros when no distortion is applied."""
        if self.distortion is None:
            return np.zeros((5, 1))
        return np.asarray(self.distortion, dtype=np.float64).reshape(-1)[:5].reshape(5, 1)


# --- covariance frames


def crop_cov_to_full(cov_crop: ArrayLike, affines: ArrayLike) -> NDArray[np.float64]:
    """Map crop-px^2 covariances to full-frame px^2: Sigma_full = A^-1 Sigma_crop A^-T."""
    cov = np.asarray(cov_crop, dtype=np.float64)
    aff = np.asarray(affines, dtype=np.float64)
    if cov.ndim != 4 or cov.shape[-2:] != (2, 2) or aff.shape != (cov.shape[0], 2, 3):
        raise ValueError(
            f"need cov (n, K, 2, 2) and affines (n, 2, 3); got {cov.shape}, {aff.shape}"
        )
    a_inv = np.linalg.inv(aff[:, :, :2])
    return np.einsum("nij,nkjl,nml->nkim", a_inv, cov, a_inv)


# --- projection (same model as speedpose.geometry.projection.project_points)


def project(
    rotation: ArrayLike, translation: ArrayLike, geometry: CameraGeometry
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Project the wireframe for n poses; returns pixels (n, K, 2) and in-image visibility (n, K)."""
    rot = np.asarray(rotation, dtype=np.float64)
    off = np.asarray(translation, dtype=np.float64)
    if rot.ndim != 3 or rot.shape[1:] != (3, 3) or off.shape != (rot.shape[0], 3):
        raise ValueError(
            f"need rotation (n, 3, 3), translation (n, 3); got {rot.shape}, {off.shape}"
        )
    cam = geometry.wireframe[None] @ rot.transpose(0, 2, 1) + off[:, None, :]
    depth = cam[..., 2]
    in_front = depth > geometry.min_depth
    modellable = in_front.copy()
    with np.errstate(divide="ignore", invalid="ignore"):
        x = np.where(in_front, cam[..., 0] / depth, np.nan)
        y = np.where(in_front, cam[..., 1] / depth, np.nan)
    if geometry.distortion is not None:
        k1, k2, p1, p2, k3 = geometry.dist_coeffs.reshape(-1).tolist()
        r2 = x * x + y * y
        with np.errstate(invalid="ignore"):
            within = r2 <= geometry.max_normalised_radius**2
        modellable &= within
        radial = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
        x, y = (
            x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x),
            y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y,
        )
        x = np.where(within, x, np.nan)
        y = np.where(within, y, np.nan)
    k = geometry.camera_matrix
    points = np.stack([k[0, 0] * x + k[0, 2], k[1, 1] * y + k[1, 2]], axis=-1)
    with np.errstate(invalid="ignore"):
        inside = (
            (points[..., 0] >= 0.0)
            & (points[..., 0] <= geometry.width - 1)
            & (points[..., 1] >= 0.0)
            & (points[..., 1] <= geometry.height - 1)
        )
    return points, modellable & inside


# --- PURSE membership


@dataclass(frozen=True)
class PurseSet:
    """Poses whose visible, constrained keypoints all lie in their sets.

    The set is unbounded: a pose that projects no keypoint into the image meets no constraint.
    """

    keypoints: KeypointSet
    geometry: CameraGeometry

    def contains_pose(self, rotation: ArrayLike, translation: ArrayLike) -> NDArray[np.bool_]:
        """Membership of one candidate pose per frame (rotation matrices)."""
        ks = self.keypoints
        ok = ks.valid
        rot = np.asarray(rotation, dtype=np.float64)
        off = np.asarray(translation, dtype=np.float64)
        n = ok.shape[0]
        if rot.shape != (n, 3, 3) or off.shape != (n, 3):
            raise ValueError(f"need rotation ({n}, 3, 3), translation ({n}, 3)")
        if not (np.all(np.isfinite(rot[ok])) and np.all(np.isfinite(off[ok]))):
            raise ValueError("candidate pose has NaN or inf on a valid frame")
        inside = np.full(n, ks.q == math.inf)
        if ok.any():
            points, visible = project(rot[ok], off[ok], self.geometry)
            errors = ks.keypoint_errors(points, ok)
            inside[ok] = _joint(errors, visible & ks.constrained[ok]) <= ks.q
        return inside

    def contains(self, q_pose: ArrayLike, t_pose: ArrayLike, order: str) -> NDArray[np.bool_]:
        """`contains_pose` for quaternions in `order` (`"scalar_first"` / `"scalar_last"`)."""
        qp = np.array(q_pose, dtype=np.float64)
        qp[~self.keypoints.valid] = (1.0, 0.0, 0.0, 0.0)  # ignored rows; keep the converter happy
        return self.contains_pose(quat_to_matrix(qp, order), t_pose)


# --- linearised extent


def _skew(v: NDArray[np.float64]) -> NDArray[np.float64]:
    x, y, z = v
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def left_jacobian(rvec: ArrayLike) -> NDArray[np.float64]:
    """SO(3) left Jacobian J_l(r): Exp(r + d) = Exp(J_l(r) d) Exp(r) to first order."""
    r = np.asarray(rvec, dtype=np.float64).reshape(3)
    a = float(np.linalg.norm(r))
    w = _skew(r)
    if a < _SMALL_ANGLE:
        return np.eye(3) + 0.5 * w + w @ w / 6.0
    return np.eye(3) + (1.0 - math.cos(a)) / a**2 * w + (a - math.sin(a)) / a**3 * (w @ w)


def projection_jacobian(
    rotation: ArrayLike, translation: ArrayLike, geometry: CameraGeometry
) -> NDArray[np.float64]:
    """d(projected keypoints)/d(omega, t) at one pose, (K, 2, 6), from `cv2.projectPoints`."""
    rvec, _ = cv2.Rodrigues(np.asarray(rotation, dtype=np.float64))
    tvec = np.asarray(translation, dtype=np.float64).reshape(3, 1)
    _, jac = cv2.projectPoints(
        geometry.wireframe.reshape(-1, 1, 3),
        rvec,
        tvec,
        geometry.camera_matrix,
        geometry.dist_coeffs,
    )
    k = geometry.wireframe.shape[0]
    jac = jac.reshape(k, 2, -1)
    d_rot = jac[..., :3] @ np.linalg.inv(left_jacobian(rvec))
    return np.concatenate([d_rot, jac[..., 3:6]], axis=-1)


@dataclass(frozen=True)
class LinearisedExtent:
    """Largest eigenvalue of the rotation (rad^2) and translation (m^2) blocks of H^-1."""

    rot_var: float
    trans_var: float
    n_used: int


def linearised_extent(jacobian: ArrayLike, shapes: ArrayLike, use: ArrayLike) -> LinearisedExtent:
    """Pose covariance H^-1, H = sum_k J_k^T S_k^-1 J_k over the used keypoints.

    Both variances are +inf when fewer than 3 keypoints are used or H is singular.
    """
    sel = np.asarray(use, dtype=bool)
    n_used = int(sel.sum())
    singular = LinearisedExtent(math.inf, math.inf, n_used)
    if n_used < MIN_LINEARISED_KEYPOINTS:
        return singular
    j = np.asarray(jacobian, dtype=np.float64)[sel]
    inv = np.linalg.inv(np.asarray(shapes, dtype=np.float64)[sel])
    info = np.einsum("kai,kab,kbj->ij", j, inv, j)
    info = 0.5 * (info + info.T)
    eig, vec = np.linalg.eigh(info)
    if not (np.all(np.isfinite(eig)) and eig[0] > eig[-1] * np.finfo(np.float64).eps * 6):
        return singular
    cov = (vec / eig) @ vec.T
    return LinearisedExtent(
        rot_var=float(np.linalg.eigvalsh(cov[:3, :3])[-1]),
        trans_var=float(np.linalg.eigvalsh(cov[3:, 3:])[-1]),
        n_used=n_used,
    )
