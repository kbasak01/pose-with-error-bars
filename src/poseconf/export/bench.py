"""Latency of the uncertainty stage and of the full frame."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from poseconf.conformal.head import Answer, ConformalPoseHead, FrameEstimate
from poseconf.conformal.propagate import crop_cov_to_full
from poseconf.export.parity import chol_to_cov


def latency_stats(samples_ms: NDArray[np.float64]) -> dict[str, float]:
    """p50 / p90 / p99 / max / mean of per-call latencies, milliseconds."""
    s = np.asarray(samples_ms, dtype=np.float64)
    return {
        "p50_ms": float(np.percentile(s, 50.0)),
        "p90_ms": float(np.percentile(s, 90.0)),
        "p99_ms": float(np.percentile(s, 99.0)),
        "max_ms": float(s.max()),
        "mean_ms": float(s.mean()),
    }


def time_calls(
    fn: Callable[[int], Any],
    *,
    n_inputs: int,
    warmup: int,
    iters: int,
) -> dict[str, Any]:
    """Time `fn(i)` per call after a warmup, cycling `i` over `n_inputs` inputs."""
    for i in range(warmup):
        fn(i % n_inputs)
    samples = np.empty(iters, dtype=np.float64)
    for i in range(iters):
        started = time.perf_counter()
        fn(i % n_inputs)
        samples[i] = (time.perf_counter() - started) * 1e3
    return latency_stats(samples)


def uncertainty_inputs(
    *,
    valid: bool,
    rotation_quat: NDArray[np.float64],
    translation: NDArray[np.float64],
    keypoints_full: NDArray[np.float64],
    confidence: NDArray[np.float64],
    bbox: NDArray[np.float64],
    cov_chol_crop: NDArray[np.float64],
    keypoint_empty: NDArray[np.bool_],
    affine: NDArray[np.float64],
) -> tuple[FrameEstimate, NDArray[np.float64]]:
    """Graph outputs to the inputs of `ConformalPoseHead.predict`."""
    cov_full = crop_cov_to_full(chol_to_cov(cov_chol_crop)[None], affine[None])[0]
    estimate = FrameEstimate(
        valid=valid,
        q_hat=rotation_quat,
        t_hat=translation,
        keypoints=keypoints_full,
        confidence_mean=float(np.asarray(confidence, np.float32).mean(dtype=np.float32)),
        bbox=bbox,
        unconstrained=np.asarray(keypoint_empty, dtype=bool),
    )
    return estimate, cov_full


@dataclass
class _Output:
    stage_times_ms: dict[str, float]
    answers: dict[str, bool]


class UncertaintyFrame:
    """The ONNX Runtime pipeline plus the conformal heads as one timed `uncertainty` stage."""

    def __init__(self, pipeline: Any, heads: Sequence[ConformalPoseHead]) -> None:
        self.pipeline = pipeline
        self.heads = list(heads)

    def __call__(self, frame: NDArray[np.uint8], bbox: Any = None) -> _Output:
        """Run one frame end to end; `bbox` exists only to match the pipeline's signature."""
        if bbox is not None:
            raise ValueError("UncertaintyFrame uses the detector's box")
        out = self.pipeline(frame)
        started = time.perf_counter()
        solved = bool(out.pnp.success)
        estimate, cov_full = uncertainty_inputs(
            valid=solved,
            rotation_quat=(
                self.pipeline.pose_quaternion(out.pnp.rotation) if solved else np.full(4, np.nan)
            ),
            translation=(
                np.asarray(out.pnp.translation, np.float64) if solved else np.full(3, np.nan)
            ),
            keypoints_full=np.asarray(out.keypoints_2d, dtype=np.float64),
            confidence=out.confidence,
            bbox=np.asarray(out.bbox, dtype=np.float64),
            cov_chol_crop=self.pipeline.last_cov_chol[0],
            keypoint_empty=self.pipeline.last_keypoint_empty[0],
            affine=np.asarray(self.pipeline.last_affine, dtype=np.float64),
        )
        answers = {
            head.score_id: isinstance(head.predict(estimate, cov=cov_full), Answer)
            for head in self.heads
        }
        times = dict(out.stage_times_ms)
        times["uncertainty"] = (time.perf_counter() - started) * 1e3
        return _Output(stage_times_ms=times, answers=answers)
