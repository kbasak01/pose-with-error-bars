"""Per-frame prediction dumps: `<dumps_root>/<run>/<domain>_<crop_source>.npz`.

Each dump holds the pipeline's boxes, keypoints, heatmap moments, encoder features and PnP poses.
Labels go to separate files, one per HIL pool, so that poolA labels are never loaded by accident.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from numpy.typing import NDArray

from poseconf import baseline
from poseconf.conformal.propagate import crop_cov_to_full
from poseconf.models.variance_head import chol_to_cov

# Detector box, or the ground-truth box (an oracle on HIL domains).
CROP_ARMS = ("predicted_crop", "gt_crop")
DEGENERATE_BOX_REASON = "detector box was degenerate"

# Label pools per domain: synthetic has one file, HIL domains one per pool.
_LABEL_POOLS = {
    "synthetic": ("all",),
    "lightbox": ("poolA", "poolB"),
    "sunlamp": ("poolA", "poolB"),
}


def arm_tag(domain: str, crop_source: str) -> str:
    """The tag of a dump: ground-truth crops on a HIL domain are an oracle."""
    if crop_source == "gt_crop" and domain in baseline.HIL_DOMAINS:
        return "oracle_gt_box"
    return crop_source


def dump_file(dumps_root: Path, run: str, domain: str, crop_source: str) -> Path:
    """Path of a prediction dump."""
    return Path(dumps_root) / run / f"{domain}_{crop_source}.npz"


def variance_dump_file(dumps_root: Path, run: str, domain: str, crop_source: str) -> Path:
    """Path of the variance-head covariances of a prediction dump."""
    return Path(dumps_root) / run / f"{domain}_{crop_source}_vhead.npz"


def labels_file(dumps_root: Path, run: str, domain: str, pool: str) -> Path:
    """Path of a label file; `pool` is `all` for synthetic, `poolA`/`poolB` for HIL."""
    if pool not in _LABEL_POOLS.get(domain, ()):
        raise ValueError(f"{domain} has label pools {_LABEL_POOLS.get(domain)}, not {pool!r}")
    stem = f"{domain}_labels" if pool == "all" else f"{domain}_labels_{pool}"
    return Path(dumps_root) / run / f"{stem}.npz"


@dataclass(frozen=True)
class HeatmapMoments:
    """Moments of the soft-argmax refine distribution, per keypoint."""

    mean_crop: torch.Tensor
    cov_crop: torch.Tensor
    entropy: torch.Tensor
    peak: torch.Tensor
    empty: torch.Tensor


def heatmap_moments(heatmaps: torch.Tensor, head: Any, stride: float) -> HeatmapMoments:
    """Mean and covariance of the windowed distribution the soft-argmax takes its coordinate from."""
    maps = heatmaps.float()
    height, width = maps.shape[-2:]
    xs = torch.arange(width, dtype=maps.dtype, device=maps.device)
    ys = torch.arange(height, dtype=maps.dtype, device=maps.device)
    rectified = torch.relu(maps)

    locate = head._centroid(rectified.pow(head.locate_exponent), xs, ys)
    two_sigma_squared = 2.0 * head.window_sigma * head.window_sigma
    offset_x = xs.view(1, 1, 1, width) - locate[..., 0].unsqueeze(-1).unsqueeze(-1)
    offset_y = ys.view(1, 1, height, 1) - locate[..., 1].unsqueeze(-1).unsqueeze(-1)
    window = torch.exp(-(offset_x * offset_x + offset_y * offset_y) / two_sigma_squared)
    weights = rectified.pow(head.refine_exponent) * window
    mean = head._centroid(weights, xs, ys)

    tiny = torch.finfo(weights.dtype).tiny
    mass = weights.sum(dim=(-2, -1), keepdim=True)
    probability = weights / mass.clamp_min(tiny)
    dx = xs.view(1, 1, 1, width) - mean[..., 0].unsqueeze(-1).unsqueeze(-1)
    dy = ys.view(1, 1, height, 1) - mean[..., 1].unsqueeze(-1).unsqueeze(-1)
    cxx = (probability * dx * dx).sum(dim=(-2, -1))
    cyy = (probability * dy * dy).sum(dim=(-2, -1))
    cxy = (probability * dx * dy).sum(dim=(-2, -1))
    cov = torch.stack((torch.stack((cxx, cxy), -1), torch.stack((cxy, cyy), -1)), -2)

    rectified_mass = rectified.sum(dim=(-2, -1), keepdim=True).clamp_min(tiny)
    spread = rectified / rectified_mass
    entropy = -torch.special.xlogy(spread, spread).sum(dim=(-2, -1))

    return HeatmapMoments(
        mean_crop=(mean + 0.5) * stride - 0.5,
        cov_crop=cov * (stride * stride),
        entropy=entropy,
        peak=maps.amax(dim=(-2, -1)),
        empty=mass.squeeze(-1).squeeze(-1) == 0,
    )


@dataclass(frozen=True)
class DumpOutput:
    """What one dump pass produced."""

    fields: dict[str, NDArray[Any]]
    info: dict[str, Any]


def _read_grayscale(path: str) -> NDArray[np.uint8]:
    image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"could not read source image: {path}")
    return image


def _image_batches(
    paths: Sequence[str], batch_size: int, pool: ThreadPoolExecutor
) -> Iterator[tuple[int, list[NDArray[np.uint8]]]]:
    """Yield `(start, images)` in order, decoding the next batch while this one is consumed."""
    pending: tuple[int, list[Future]] | None = None
    for start in range(0, len(paths), batch_size):
        futures = [pool.submit(_read_grayscale, path) for path in paths[start : start + batch_size]]
        if pending is not None:
            yield pending[0], [future.result() for future in pending[1]]
        pending = (start, futures)
    if pending is not None:
        yield pending[0], [future.result() for future in pending[1]]


def run_dump(
    pipeline: Any,
    frames: baseline.EvalFrames,
    *,
    crop_source: str,
    boxes_gt: NDArray[np.float64] | None,
    batch_size: int,
    solve_workers: int,
    solve_seed: int,
    decode_threads: int,
    moment_tol_crop_px: float,
    log: Callable[[str], None] = print,
    log_every: int = 50,
) -> DumpOutput:
    """Run detector, keypoint network and PnP over one domain and collect their outputs."""
    n = len(frames)
    if crop_source == "predicted_crop":
        if boxes_gt is not None:
            raise ValueError("predicted_crop takes its boxes from the detector; pass boxes_gt=None")
    elif crop_source == "gt_crop":
        if boxes_gt is None or len(boxes_gt) != n:
            raise ValueError("gt_crop needs one GT box per frame")
    else:
        raise ValueError(f"unknown crop_source {crop_source!r}; expected one of {CROP_ARMS}")

    model = pipeline.keypoint_model
    num_keypoints = int(model.num_keypoints)
    crop_size = int(pipeline.crop_size)
    timings: dict[str, float] = {}
    pipeline.seed_rng()

    with ThreadPoolExecutor(max_workers=decode_threads) as pool:
        started = time.perf_counter()
        if crop_source == "predicted_crop":
            boxes = np.empty((n, 4), dtype=np.float64)
            for batch_index, (start, images) in enumerate(
                _image_batches(frames.image_paths, batch_size, pool)
            ):
                prepared = torch.stack([pipeline.prepare_frame(image) for image in images])
                boxes[start : start + len(images)] = pipeline.detect_boxes(prepared)
                if batch_index % log_every == 0:
                    log(f"  detect {start + len(images)}/{n}")
        else:
            boxes = np.asarray(boxes_gt, dtype=np.float64).copy()
        timings["detect_s"] = time.perf_counter() - started

        started = time.perf_counter()
        coords = np.empty((n, num_keypoints, 2))
        confidence = np.empty((n, num_keypoints))
        affines = np.empty((n, 2, 3))
        croppable = np.ones(n, dtype=bool)
        cov_crop = np.empty((n, num_keypoints, 2, 2))
        entropy = np.empty((n, num_keypoints), dtype=np.float32)
        peak = np.empty((n, num_keypoints), dtype=np.float32)
        empty = np.empty((n, num_keypoints), dtype=bool)
        enc_feat: NDArray[np.float16] | None = None
        worst_moment_dev = 0.0
        placeholder = np.zeros((crop_size, crop_size), dtype=np.uint8)

        with baseline.keypoint_hooks(pipeline) as capture:
            for batch_index, (start, images) in enumerate(
                _image_batches(frames.image_paths, batch_size, pool)
            ):
                stop = start + len(images)
                tensors = []
                for offset, image in enumerate(images):
                    try:
                        crop, affine = pipeline.crop_one(image, boxes[start + offset])
                    except ValueError:
                        # As in the baseline's evaluation: a degenerate box is carried through as
                        # a blank crop and counted as a failure below.
                        crop, affine = placeholder, np.eye(2, 3, dtype=np.float64)
                        croppable[start + offset] = False
                    affines[start + offset] = affine
                    tensors.append(pipeline.normalise_crop(crop))
                batch_coords, batch_conf = pipeline.keypoints(torch.stack(tensors))
                coords[start:stop], confidence[start:stop] = batch_coords, batch_conf

                moments = heatmap_moments(capture.heatmaps, model.head, float(model.stride))
                mean = moments.mean_crop.cpu().double().numpy()
                hit = ~moments.empty.cpu().numpy()
                if hit.any():
                    deviation = float(np.abs(mean - batch_coords)[hit].max())
                    worst_moment_dev = max(worst_moment_dev, deviation)
                    if deviation > moment_tol_crop_px:
                        raise RuntimeError(
                            f"heatmap moment mean differs from the coordinate by {deviation:.3g} "
                            f"crop px in frames {start}..{stop - 1}"
                        )
                cov_crop[start:stop] = moments.cov_crop.cpu().double().numpy()
                entropy[start:stop] = moments.entropy.cpu().numpy()
                peak[start:stop] = moments.peak.cpu().numpy()
                empty[start:stop] = moments.empty.cpu().numpy()

                pooled = capture.encoder_pooled.cpu().numpy()
                if enc_feat is None:
                    enc_feat = np.empty((n, pooled.shape[1]), dtype=np.float16)
                enc_feat[start:stop] = pooled.astype(np.float16)

                if batch_index % log_every == 0:
                    log(f"  keypoints {stop}/{n}")
        timings["keypoints_s"] = time.perf_counter() - started

    started = time.perf_counter()
    solved = baseline.solve_frames(
        pipeline, coords, confidence, affines, workers=solve_workers, seed=solve_seed
    )
    timings["solve_s"] = time.perf_counter() - started

    success = solved.success.copy()
    q_pred, t_pred = solved.q.copy(), solved.t.copy()
    n_inliers = solved.n_inliers.copy()
    rmse = solved.reprojection_rmse.copy()
    reasons = solved.failure_reason.astype(object)
    bad = ~croppable
    success[bad], q_pred[bad], t_pred[bad] = False, np.nan, np.nan
    n_inliers[bad], rmse[bad], reasons[bad] = 0, np.nan, DEGENERATE_BOX_REASON

    kp_full = np.stack([baseline.crop_to_full(coords[i], affines[i]) for i in range(n)])
    cov_full = crop_cov_to_full(cov_crop, affines)

    fields = {
        "filename": np.asarray(frames.filenames).astype(np.str_),
        "bbox_used": boxes,
        "affine": affines,
        "croppable": croppable,
        "kp_pred_crop": coords,
        "kp_pred_full": kp_full,
        "confidence": confidence,
        "heatmap_cov_crop": cov_crop,
        "heatmap_cov_full": cov_full,
        "heatmap_peak": peak,
        "heatmap_entropy": entropy,
        "heatmap_empty": empty,
        "enc_feat": enc_feat,
        "success": success,
        "failure_reason": reasons.astype(np.str_),
        "q_pred": q_pred,
        "t_pred": t_pred,
        "n_inliers": n_inliers,
        "reprojection_rmse": rmse,
    }
    info = {
        "n_frames": n,
        "n_solved": int(success.sum()),
        "n_uncroppable": int(bad.sum()),
        "max_moment_mean_dev_crop_px": worst_moment_dev,
        "n_empty_heatmap_channels": int(empty.sum()),
        "timings_s": {key: round(value, 2) for key, value in timings.items()},
    }
    return DumpOutput(fields=fields, info=info)


def run_variance_dump(
    pipeline: Any,
    frames: baseline.EvalFrames,
    head: torch.nn.Module,
    dump: dict[str, NDArray[Any]],
    *,
    batch_size: int,
    decode_threads: int,
    log: Callable[[str], None] = print,
    log_every: int = 50,
) -> dict[str, NDArray[Any]]:
    """The variance head's covariance for every frame of an existing dump."""
    n = len(frames)
    if list(np.asarray(dump["filename"]).astype(str)) != [str(f) for f in frames.filenames]:
        raise RuntimeError("frames are not in the dump's order")
    model = pipeline.keypoint_model
    crop_size = int(pipeline.crop_size)
    boxes = np.asarray(dump["bbox_used"], dtype=np.float64)
    croppable = np.asarray(dump["croppable"], dtype=bool)
    placeholder = np.zeros((crop_size, crop_size), dtype=np.uint8)
    coords = np.empty((n, int(model.num_keypoints), 2))
    chol = np.empty((n, int(model.num_keypoints), 3))
    device = pipeline.device
    with (
        ThreadPoolExecutor(max_workers=decode_threads) as pool,
        baseline.keypoint_hooks(pipeline, keep_decoder=True) as capture,
    ):
        for batch_index, (start, images) in enumerate(
            _image_batches(frames.image_paths, batch_size, pool)
        ):
            stop = start + len(images)
            tensors = []
            for offset, image in enumerate(images):
                row = start + offset
                if croppable[row]:
                    crop, affine = pipeline.crop_one(image, boxes[row])
                else:
                    crop, affine = placeholder, np.eye(2, 3, dtype=np.float64)
                if not np.array_equal(affine, dump["affine"][row]):
                    raise RuntimeError(f"frame {row}: affine differs from the dump")
                tensors.append(pipeline.normalise_crop(crop))
            batch_coords, _ = pipeline.keypoints(torch.stack(tensors))
            with (
                torch.no_grad(),
                torch.autocast(
                    device_type=device.type,
                    dtype=pipeline.amp_dtype,
                    enabled=device.type == "cuda",
                ),
            ):
                batch_chol = head(capture.decoder, capture.heatmaps, model.head)
            coords[start:stop] = batch_coords
            chol[start:stop] = batch_chol.double().cpu().numpy()
            if batch_index % log_every == 0:
                log(f"  vhead {stop}/{n}")
    expected = np.asarray(dump["kp_pred_crop"], dtype=np.float64)
    if not np.array_equal(coords, expected):
        bad = int(np.flatnonzero((coords != expected).any(axis=(1, 2)))[0])
        raise RuntimeError(f"frame {bad}: keypoints differ from the dump")
    cov_crop = chol_to_cov(torch.from_numpy(chol)).numpy()
    return {
        "filename": np.asarray(frames.filenames).astype(np.str_),
        "kp_pred_crop": coords,
        "vhead_chol_crop": chol,
        "vhead_cov_crop": cov_crop,
        "vhead_cov_full": crop_cov_to_full(cov_crop, np.asarray(dump["affine"], dtype=np.float64)),
    }


def write_dump(path: Path, arrays: dict[str, NDArray[Any]], meta: dict[str, Any]) -> Path:
    """Write a dump npz with a JSON `meta` record."""
    lengths = {key: len(value) for key, value in arrays.items()}
    if len(set(lengths.values())) != 1:
        raise ValueError(f"ragged dump arrays: {lengths}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, meta=np.array(json.dumps(meta, sort_keys=True)), **arrays)
    return path


def load_dump(path: Path) -> tuple[dict[str, NDArray[Any]], dict[str, Any]]:
    """Read a dump: `(arrays, meta)`."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"no dump {path}; run scripts/dump_predictions.py first")
    with np.load(path, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files if key != "meta"}
        meta = json.loads(str(archive["meta"]))
    return arrays, meta


def write_labels(path: Path, labels: baseline.EvalLabels, meta: dict[str, Any]) -> Path:
    """Write one label file (`filename, q_gt, t_gt, kp_gt_full, in_frame, bbox_gt`)."""
    return write_dump(
        path,
        {
            "filename": labels.filenames,
            "q_gt": labels.q,
            "t_gt": labels.t,
            "kp_gt_full": labels.keypoints_2d,
            "in_frame": labels.in_frame,
            "bbox_gt": labels.bbox_tight,
        },
        meta,
    )


def load_dump_labels(
    dumps_root: Path, run: str, domain: str, pool: str, *, tag: str | None
) -> tuple[dict[str, NDArray[Any]], dict[str, Any]]:
    """Read a label file. HIL poolA labels need an oracle tag."""
    path = labels_file(dumps_root, run, domain, pool)
    if domain in baseline.HIL_DOMAINS and pool == "poolA" and tag not in baseline.ORACLE_TAGS:
        raise baseline.HILLabelAccessError(
            f"{path.name}: poolA labels need an oracle tag, got tag={tag!r}"
        )
    return load_dump(path)
