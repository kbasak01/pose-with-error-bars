"""Numerical differences between PyTorch and ONNX Runtime on the variance graph."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray


def difference_stats(reference: NDArray[Any], other: NDArray[Any]) -> dict[str, float]:
    """max / mean / p99 of |other - reference| over every element."""
    diff = np.abs(np.asarray(other, np.float64) - np.asarray(reference, np.float64)).reshape(-1)
    if diff.size == 0:
        return {"max": float("nan"), "mean": float("nan"), "p99": float("nan"), "n": 0}
    return {
        "max": float(diff.max()),
        "mean": float(diff.mean()),
        "p99": float(np.percentile(diff, 99.0)),
        "n": int(diff.size),
    }


def relative_stats(reference: NDArray[Any], other: NDArray[Any]) -> dict[str, float]:
    """max / p99 of |other - reference| / |reference| over finite, non-zero references."""
    ref = np.asarray(reference, np.float64).reshape(-1)
    oth = np.asarray(other, np.float64).reshape(-1)
    ok = np.isfinite(ref) & np.isfinite(oth) & (ref != 0)
    rel = np.abs(oth[ok] - ref[ok]) / np.abs(ref[ok])
    if rel.size == 0:
        return {"max": float("nan"), "p99": float("nan"), "n": 0}
    return {"max": float(rel.max()), "p99": float(np.percentile(rel, 99.0)), "n": int(rel.size)}


def chol_to_cov(chol: NDArray[Any]) -> NDArray[np.float64]:
    """(..., 3) lower Cholesky factors to (..., 2, 2) covariances L L^T."""
    c = np.asarray(chol, dtype=np.float64)
    l0, l1, l2 = c[..., 0], c[..., 1], c[..., 2]
    cxx, cxy, cyy = l0 * l0, l0 * l1, l1 * l1 + l2 * l2
    return np.stack([np.stack([cxx, cxy], -1), np.stack([cxy, cyy], -1)], -2)


def c1_radius(chol: NDArray[Any], empty: NDArray[np.bool_], q: float) -> NDArray[np.float64]:
    """(n,) C1 set radius in crop px: q times the largest keypoint standard deviation."""
    lam = np.linalg.eigvalsh(chol_to_cov(chol))[..., -1]
    lam = np.where(empty, -np.inf, lam)
    radius = q * np.sqrt(np.maximum(lam.max(axis=-1), 0.0))
    return np.where(np.asarray(empty).any(axis=-1), np.inf, radius)


def parity_record(
    outputs: dict[str, dict[str, NDArray[Any]]], *, c1_quantile: float
) -> dict[str, Any]:
    """Differences of each backend's outputs from `outputs["torch_fp32"]`."""
    ref = outputs["torch_fp32"]
    ref_empty = ref["keypoint_empty"].astype(bool)
    ref_radius = c1_radius(ref["cov_chol"], ref_empty, c1_quantile)
    record = {}
    for backend, out in outputs.items():
        if backend == "torch_fp32":
            continue
        empty = out["keypoint_empty"].astype(bool)
        radius = c1_radius(out["cov_chol"], empty, c1_quantile)
        finite = np.isfinite(radius) & np.isfinite(ref_radius)
        record[backend] = {
            "coords_px": difference_stats(ref["coords"], out["coords"]),
            "confidence": difference_stats(ref["confidence"], out["confidence"]),
            "cov_chol_px": difference_stats(ref["cov_chol"], out["cov_chol"]),
            "cov_px2": difference_stats(chol_to_cov(ref["cov_chol"]), chol_to_cov(out["cov_chol"])),
            "c1_radius_relative": relative_stats(ref_radius[finite], radius[finite]),
            "keypoint_empty_mismatches": int((empty != ref_empty).sum()),
        }
    return record
