"""Everything taken from the frozen baseline pipeline (the `speedpose` package).

`speedpose` is the package of `external/spacecraft-pose-baseline`. This module loads its networks,
labels and PnP solver unchanged and maps its configs onto the local paths.
"""

from __future__ import annotations

import copy
import os
from collections.abc import Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import speedpose
import yaml
from numpy.typing import NDArray
from speedpose.config import load_config

from poseconf.data.splits import HIL_DOMAINS, load_split
from poseconf.results import REPO_ROOT

BASELINE_ROOT = Path(speedpose.__file__).resolve().parents[2]
DEFAULT_LOCAL_PATHS = REPO_ROOT / "configs" / "paths.local.yaml"
DOMAINS = ("synthetic", "lightbox", "sunlamp")

# The official split each domain is evaluated on.
_EVAL_SPLITS = {"synthetic": "validation", "lightbox": "test", "sunlamp": "test"}
_SYNTHETIC_SPLITS = ("train", "validation")

# Only these arms may read HIL labels outside poolB.
ORACLE_TAGS = frozenset({"oracle_gt_box", "oracle_target_labels"})

# speedpose's `solve_many` solves sequentially below this many frames; `solve_chunks` mirrors it.
_PARALLEL_MIN_FRAMES = 256

# Graph input name; speedpose's TensorRT profile options expect it.
ONNX_INPUT_NAME = "images"


@dataclass(frozen=True)
class LocalPaths:
    """Dataset, baseline and output locations, from `configs/paths.local.yaml`."""

    speedplus_root: Path
    baseline_runs: Path
    dumps_root: Path
    keypoint_labels: Path | None = None
    crop_cache: Path | None = None


def local_paths(path: str | Path = DEFAULT_LOCAL_PATHS) -> LocalPaths:
    """Read `configs/paths.local.yaml`; relative paths are taken from the repository root."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; copy configs/paths.local.example.yaml to it")
    values = yaml.safe_load(path.read_text(encoding="utf-8"))
    missing = [
        key for key in ("speedplus_root", "baseline_runs", "dumps_root") if key not in values
    ]
    if missing:
        raise KeyError(f"{path} is missing {missing}")
    paths = LocalPaths(
        **{key: REPO_ROOT / Path(str(value)).expanduser() for key, value in values.items()}
    )
    if not (paths.speedplus_root / "camera.json").is_file():
        raise FileNotFoundError(f"speedplus_root={paths.speedplus_root} has no camera.json")
    if not paths.baseline_runs.is_dir():
        raise FileNotFoundError(f"baseline_runs={paths.baseline_runs} is not a directory")
    return paths


def load_baseline_config(name: str, *, paths: LocalPaths | None = None) -> dict[str, Any]:
    """A speedpose config with absolute `paths:`. Data paths not set locally are removed."""
    config_path = BASELINE_ROOT / "configs" / f"{name}.yaml"
    if not config_path.is_file():
        raise FileNotFoundError(f"no baseline config {name!r} in {config_path.parent}")
    config = copy.deepcopy(load_config(config_path))
    block = config["paths"]
    for key in ("wireframe", "pose_convention"):
        block[key] = str((BASELINE_ROOT / block[key]).resolve())
    local = {
        "dataset_root": paths and paths.speedplus_root,
        "camera_json": paths and paths.speedplus_root / "camera.json",
        "output_root": paths and paths.baseline_runs,
        "crop_cache": paths and paths.crop_cache,
        "keypoint_labels": paths and paths.keypoint_labels,
    }
    for key, value in local.items():
        block.pop(key, None)
        if value is not None:
            block[key] = str(value)
    return config


def checkpoint_path(run: str, paths: LocalPaths) -> Path:
    """`<baseline_runs>/<run>/best.pt`, which must exist."""
    checkpoint = paths.baseline_runs / run / "best.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"baseline checkpoint {checkpoint} not found")
    return checkpoint


# --- labels and frames


class HILLabelAccessError(PermissionError):
    """A HIL label was requested outside poolB evaluation and outside an `oracle_*` arm."""


def hil_label_access_allowed(domain: str, frames: Sequence[str] | None, tag: str | None) -> bool:
    """HIL labels are readable for poolB evaluation and inside the oracle arms only."""
    if domain not in HIL_DOMAINS:
        return True
    if tag in ORACLE_TAGS:
        return True
    if frames is None or len(frames) == 0:
        return False
    pool_b = set(load_split(f"{domain}_poolB"))
    return all(str(name) in pool_b for name in frames)


def load_predictions(run: str, crop_source: str = "predicted_crop") -> dict[str, NDArray[Any]]:
    """The baseline's per-frame results on synthetic validation, one array per column."""
    path = BASELINE_ROOT / "results" / run / f"synthetic_{crop_source}_samples.npz"
    if not path.is_file():
        raise FileNotFoundError(f"no per-frame baseline results {path}")
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files if key != "meta"}


@dataclass(frozen=True)
class SyntheticLabels:
    """Ground-truth poses for one synthetic official split, in label-file order."""

    filenames: NDArray[np.str_]
    q: NDArray[np.float64]
    t: NDArray[np.float64]

    def __len__(self) -> int:
        """Number of labelled frames."""
        return len(self.filenames)


def load_synthetic_labels(split: str, *, paths: LocalPaths) -> SyntheticLabels:
    """Ground-truth poses of a synthetic split."""
    from speedpose.data.speedplus import load_split

    if split not in _SYNTHETIC_SPLITS:
        raise ValueError(f"synthetic split must be one of {_SYNTHETIC_SPLITS}, got {split!r}")
    index = load_split(paths.speedplus_root, "synthetic", split)
    return SyntheticLabels(
        filenames=np.array([sample.filename for sample in index.samples]),
        q=np.stack([sample.quaternion for sample in index.samples]).astype(np.float64),
        t=np.stack([sample.translation for sample in index.samples]).astype(np.float64),
    )


def list_image_filenames(domain: str, *, paths: LocalPaths) -> list[str]:
    """Sorted image filenames of a domain."""
    if domain not in DOMAINS:
        raise ValueError(f"unknown domain {domain!r}; expected one of {DOMAINS}")
    image_dir = paths.speedplus_root / domain / "images"
    names = sorted(p.name for p in image_dir.glob("*.jpg"))
    if not names:
        raise FileNotFoundError(f"no *.jpg files in {image_dir}")
    return names


def eval_split(domain: str) -> str:
    """The official split `domain` is evaluated on."""
    return _EVAL_SPLITS[domain]


def keypoint_labels_file(domain: str, *, paths: LocalPaths) -> Path:
    """The baseline's keypoint labels for a domain's evaluation split."""
    if paths.keypoint_labels is None:
        raise KeyError("configs/paths.local.yaml has no 'keypoint_labels'")
    return paths.keypoint_labels / f"{domain}_{eval_split(domain)}.npz"


@dataclass(frozen=True)
class EvalFrames:
    """One domain's evaluation frames, in the order of the official split."""

    domain: str
    filenames: NDArray[np.str_]
    image_paths: list[str]

    def __len__(self) -> int:
        """Number of frames."""
        return len(self.filenames)


def eval_frames(domain: str, *, paths: LocalPaths) -> EvalFrames:
    """Evaluation frames of a domain. Only the filenames of the label file are read."""
    with np.load(keypoint_labels_file(domain, paths=paths), allow_pickle=False) as archive:
        filenames = np.asarray(archive["filenames"]).astype(np.str_)
    image_dir = paths.speedplus_root / domain / "images"
    return EvalFrames(
        domain=domain,
        filenames=filenames,
        image_paths=[str(image_dir / name) for name in filenames],
    )


@dataclass(frozen=True)
class EvalLabels:
    """Ground truth for a set of evaluation frames, in the requested order."""

    filenames: NDArray[np.str_]
    q: NDArray[np.float64]
    t: NDArray[np.float64]
    keypoints_2d: NDArray[np.float64]
    in_frame: NDArray[np.bool_]
    bbox_tight: NDArray[np.float64]

    def __len__(self) -> int:
        """Number of frames."""
        return len(self.filenames)


def load_eval_labels(
    domain: str, *, paths: LocalPaths, frames: Sequence[str], tag: str | None
) -> EvalLabels:
    """Ground truth for `frames`; HIL labels outside poolB need an oracle tag."""
    from speedpose.data.speedplus import load_split

    if not hil_label_access_allowed(domain, frames, tag):
        raise HILLabelAccessError(
            f"{domain} labels outside poolB need an oracle tag, got tag={tag!r}"
        )
    index = load_split(paths.speedplus_root, domain, eval_split(domain))
    with np.load(keypoint_labels_file(domain, paths=paths), allow_pickle=False) as archive:
        label_names = [str(name) for name in archive["filenames"]]
        if [sample.filename for sample in index.samples] != label_names:
            raise ValueError(f"{domain} label file and official split disagree row for row")
        position = {name: row for row, name in enumerate(label_names)}
        missing = [name for name in frames if str(name) not in position]
        if missing:
            raise ValueError(f"{len(missing)} requested {domain} frames are not in the split")
        rows = np.array([position[str(name)] for name in frames], dtype=np.int64)
        keypoints = np.asarray(archive["keypoints_2d"], dtype=np.float64)[rows]
        visible = np.asarray(archive["visible"], dtype=bool)[rows]
        boxes = np.asarray(archive["bbox_tight"], dtype=np.float64)[rows]
    return EvalLabels(
        filenames=np.asarray(frames).astype(np.str_),
        q=np.stack([index.samples[row].quaternion for row in rows]).astype(np.float64),
        t=np.stack([index.samples[row].translation for row in rows]).astype(np.float64),
        keypoints_2d=keypoints,
        in_frame=visible,
        bbox_tight=boxes,
    )


# --- networks and PnP


def pose_quaternion_order(run: str = "keypoint_a2") -> str:
    """Quaternion component order of the baseline's labels and predictions."""
    from speedpose.geometry.conventions import load_convention

    convention_path = load_baseline_config(run)["paths"]["pose_convention"]
    return load_convention(convention_path).quaternion_order


def load_pipeline(run: str, *, crop_source: str, paths: LocalPaths, device: Any = None) -> Any:
    """speedpose's `PosePipeline` for a run; the detector is loaded for `predicted_crop` only."""
    from speedpose.pipeline import PosePipeline

    if crop_source not in ("predicted_crop", "gt_crop"):
        raise ValueError(f"unknown crop_source {crop_source!r}")
    detector = checkpoint_path("detector", paths) if crop_source == "predicted_crop" else None
    return PosePipeline(
        config=load_baseline_config(run, paths=paths),
        detector_checkpoint=detector,
        keypoint_checkpoint=checkpoint_path(run, paths),
        dataset_root=paths.speedplus_root,
        device=device,
    )


@dataclass
class HookCapture:
    """Tensors captured by `keypoint_hooks` during the last `pipeline.keypoints()` call."""

    heatmaps: Any = None
    encoder_pooled: Any = None
    decoder: Any = None
    keep_decoder: bool = False


@contextmanager
def keypoint_hooks(pipeline: Any, *, keep_decoder: bool = False) -> Iterator[HookCapture]:
    """Record heatmaps and features of the keypoint network without changing its outputs."""
    import torch

    model = pipeline.keypoint_model
    final = model.decoder[-1]
    if not isinstance(final, torch.nn.Conv2d):
        raise TypeError(f"expected KeypointNet.decoder to end in a Conv2d, got {type(final)}")
    capture = HookCapture(keep_decoder=keep_decoder)

    def on_model(_module: Any, _inputs: Any, output: Any) -> None:
        capture.heatmaps = output[2].detach()

    def on_encoder(_module: Any, _inputs: Any, output: Any) -> None:
        capture.encoder_pooled = output[-1].detach().float().mean(dim=(2, 3))

    def on_final_conv(_module: Any, inputs: Any) -> None:
        capture.decoder = inputs[0].detach() if capture.keep_decoder else None

    handles = [
        model.register_forward_hook(on_model),
        model.encoder.register_forward_hook(on_encoder),
        final.register_forward_pre_hook(on_final_conv),
    ]
    try:
        yield capture
    finally:
        for handle in handles:
            handle.remove()


def crop_to_full(coords: NDArray[np.float64], affine: NDArray[np.float64]) -> NDArray[np.float64]:
    """Map (K, 2) crop-pixel points to full-frame pixels."""
    from speedpose.geometry.projection import invert_affine, transform_points

    return transform_points(coords, invert_affine(affine))


@dataclass(frozen=True)
class SolveResults:
    """Per-frame PnP outcomes, aligned with the input frames."""

    success: NDArray[np.bool_]
    q: NDArray[np.float64]
    t: NDArray[np.float64]
    n_inliers: NDArray[np.int32]
    reprojection_rmse: NDArray[np.float64]
    failure_reason: NDArray[np.str_]
    chunks: list[tuple[int, int, int]] = field(default_factory=list)


def solve_chunks(total: int, *, workers: int, seed: int) -> list[tuple[int, int, int]]:
    """The `(start, stop, rng_seed)` chunks of speedpose's `solve_many`; they fix RANSAC's draws."""
    if total == 0:
        return []
    effective = min(max(workers, 1), os.cpu_count() or 1)
    if effective <= 1 or total < _PARALLEL_MIN_FRAMES:
        return [(0, total, seed)]
    bounds = np.linspace(0, total, effective + 1).astype(int)
    return [
        (int(start), int(stop), seed + index)
        for index, (start, stop) in enumerate(zip(bounds[:-1], bounds[1:], strict=True))
        if stop > start
    ]


def _solve_chunk(payload: dict[str, Any]) -> list[tuple[Any, ...]]:
    """Solve one chunk with speedpose's `solve_single`."""
    import cv2
    from speedpose.engine.pose import solve_single
    from speedpose.geometry.conventions import rotation_matrix_to_quat

    if payload["in_worker"]:
        cv2.setNumThreads(0)
    cv2.setRNGSeed(int(payload["seed"]))
    rows: list[tuple[Any, ...]] = []
    for coords, confidence, affine in zip(
        payload["coords"], payload["confidence"], payload["affines"], strict=True
    ):
        result = solve_single(
            coords=coords,
            confidence=confidence,
            affine=affine,
            wireframe=payload["wireframe"],
            intrinsics=payload["intrinsics"],
            convention=payload["convention"],
            config=payload["config"],
        )
        if not result.success or result.rotation is None or result.translation is None:
            rows.append(
                (
                    False,
                    None,
                    None,
                    result.n_inliers,
                    result.reprojection_rmse,
                    result.failure_reason,
                )
            )
            continue
        rows.append(
            (
                True,
                rotation_matrix_to_quat(result.rotation, payload["convention"]),
                np.asarray(result.translation, dtype=np.float64),
                result.n_inliers,
                result.reprojection_rmse,
                None,
            )
        )
    return rows


def solve_frames(
    pipeline: Any,
    coords: NDArray[np.float64],
    confidence: NDArray[np.float64],
    affines: NDArray[np.float64],
    *,
    workers: int,
    seed: int,
) -> SolveResults:
    """Solve PnP for a whole pass as the baseline's evaluation does."""
    total = len(coords)
    chunks = solve_chunks(total, workers=workers, seed=seed)
    parallel = len(chunks) > 1
    shared = {
        "wireframe": pipeline.wireframe,
        "intrinsics": pipeline.intrinsics,
        "convention": pipeline.convention,
        "config": pipeline.config,
        "in_worker": bool(parallel),
    }
    payloads = [
        {
            "coords": coords[start:stop],
            "confidence": confidence[start:stop],
            "affines": affines[start:stop],
            "seed": chunk_seed,
            **shared,
        }
        for start, stop, chunk_seed in chunks
    ]
    rows: list[tuple[Any, ...]] = []
    if parallel:
        with ProcessPoolExecutor(max_workers=len(payloads)) as pool:
            for chunk_rows in pool.map(_solve_chunk, payloads):
                rows.extend(chunk_rows)
    else:
        for payload in payloads:
            rows.extend(_solve_chunk(payload))

    q = np.full((total, 4), np.nan)
    t = np.full((total, 3), np.nan)
    for index, row in enumerate(rows):
        if row[0]:
            q[index], t[index] = row[1], row[2]
    return SolveResults(
        success=np.array([row[0] for row in rows], dtype=bool),
        q=q,
        t=t,
        n_inliers=np.array([row[3] for row in rows], dtype=np.int32),
        reprojection_rmse=np.array(
            [np.nan if row[4] is None else row[4] for row in rows], dtype=np.float64
        ),
        failure_reason=np.array([row[5] or "" for row in rows], dtype=np.str_),
        chunks=chunks,
    )


def projection_geometry(run: str = "keypoint_a2", *, paths: LocalPaths) -> Any:
    """The baseline's wireframe, camera and projection limits."""
    from speedpose.geometry import projection
    from speedpose.geometry.camera import load_camera
    from speedpose.geometry.conventions import load_convention

    from poseconf.conformal.propagate import CameraGeometry

    block = load_baseline_config(run, paths=paths)["paths"]
    convention = load_convention(block["pose_convention"])
    camera = load_camera(block["camera_json"])
    if convention.apply_distortion and camera.distortion is None:
        raise ValueError("the pose convention applies distortion but camera.json has none")
    if convention.transpose_rotation:
        raise ValueError("pose conventions that transpose the rotation are not supported")
    return CameraGeometry(
        wireframe=np.asarray(projection.load_wireframe(block["wireframe"]), dtype=np.float64),
        camera_matrix=np.asarray(camera.matrix, dtype=np.float64),
        distortion=(
            np.asarray(camera.distortion, dtype=np.float64).reshape(-1)[:5]
            if convention.apply_distortion
            else None
        ),
        width=int(camera.width),
        height=int(camera.height),
        min_depth=float(projection._MIN_DEPTH_M),
        max_normalised_radius=float(projection._MAX_MONOTONIC_NORMALISED_RADIUS),
    )


def wireframe_edges() -> tuple[tuple[int, int], ...]:
    """Keypoint index pairs of the wireframe, for drawing."""
    from speedpose.geometry.projection import WIREFRAME_EDGES

    return tuple((int(a), int(b)) for a, b in WIREFRAME_EDGES)


def load_keypoint_model(run: str, *, paths: LocalPaths, device: Any = None) -> Any:
    """The EMA weights of a keypoint run as a `KeypointNet` in eval mode."""
    from speedpose.export.to_onnx import load_ema_model

    model, _ = load_ema_model(checkpoint_path(run, paths), expected_model="keypoint_net")
    return (model if device is None else model.to(device)).eval()


def keypoint_crop_dataset(
    run: str, split: str, *, paths: LocalPaths, augmentation: str, seed: int
) -> Any:
    """The keypoint network's crop dataset for a synthetic split."""
    from speedpose.data.datasets import SpeedPlusCrop

    if split not in _SYNTHETIC_SPLITS:
        raise ValueError(f"split must be one of {_SYNTHETIC_SPLITS}, got {split!r}")
    if paths.crop_cache is None or paths.keypoint_labels is None:
        raise FileNotFoundError("training needs crop_cache and keypoint_labels in paths.local.yaml")
    raw = load_baseline_config(run, paths=paths)
    return SpeedPlusCrop(
        paths.crop_cache / f"synthetic_{split}",
        paths.speedplus_root,
        "synthetic",
        split,
        heatmap_size=raw["model"]["heatmap_size"],
        heatmap_sigma=raw["loss"]["heatmap_sigma"],
        augmentation=augmentation,
        crop_size=raw["crop"]["size"],
        margin_eval=raw["crop"]["margin_eval"],
        margin_train=(raw["crop"]["margin_train_min"], raw["crop"]["margin_train_max"]),
        translation_jitter=raw["crop"]["translation_jitter"],
        augmentation_options=raw.get("augmentation"),
        labels_path=paths.keypoint_labels / f"synthetic_{split}.npz",
        seed=seed,
    )


def crop_dataset_filenames(dataset: Any) -> NDArray[np.str_]:
    """Image filename of every sample of a crop dataset, in index order."""
    return np.asarray([dataset.cache.filenames[int(row)] for row in dataset.rows]).astype(np.str_)


def keypoint_loader(
    dataset: Any, *, batch_size: int, shuffle: bool, workers: int, seed: int, pin_memory: bool
) -> Any:
    """A `DataLoader` with the baseline's training settings and a seeded generator."""
    import torch
    from speedpose.data.datasets import worker_init_fn

    generator = torch.Generator()
    generator.manual_seed(seed)
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
        num_workers=workers,
        pin_memory=pin_memory and torch.cuda.is_available(),
        drop_last=shuffle,
        persistent_workers=workers > 0,
        prefetch_factor=4 if workers > 0 else None,
        worker_init_fn=worker_init_fn,
    )


# --- ONNX export and deployment


def onnx_export(
    model: Any,
    *,
    output_path: str | Path,
    input_shape: tuple[int, int, int, int],
    output_names: Sequence[str],
    half_precision: bool,
    opset: int = 17,
) -> Path:
    """Export a module with speedpose's `export_model`."""
    from speedpose.export.to_onnx import ExportSpec, export_model

    spec = ExportSpec(
        output_path=output_path,
        input_shape=input_shape,
        opset=opset,
        dynamic_batch=True,
        half_precision=half_precision,
        input_names=(ONNX_INPUT_NAME,),
        output_names=tuple(output_names),
    )
    return export_model(model, spec)


def onnx_export_baseline(
    run: str, *, paths: LocalPaths, output_path: str | Path, half_precision: bool
) -> Path:
    """Export a baseline network (EMA weights) to ONNX."""
    from speedpose.export.to_onnx import export_model, load_ema_model, spec_for_config

    model, stored = load_ema_model(checkpoint_path(run, paths))
    return export_model(
        model, spec_for_config(stored, output_path=output_path, half_precision=half_precision)
    )


def ort_pose_pipeline(
    run: str,
    *,
    paths: LocalPaths,
    keypoint_onnx: str | Path,
    detector_onnx: str | Path,
    provider: str,
    with_uncertainty: bool,
) -> Any:
    """speedpose's end-to-end ONNX Runtime pipeline, optionally with the keypoint covariances."""
    from speedpose.export.ort_pipeline import OrtPosePipeline
    from speedpose.geometry.conventions import rotation_matrix_to_quat

    class _Pipeline(OrtPosePipeline):
        def crop_one(self, image: Any, bbox: Any) -> Any:
            crop, affine = super().crop_one(image, bbox)
            self.last_affine = affine
            return crop, affine

        def keypoints(self, crops: Any) -> Any:
            if not with_uncertainty:
                return super().keypoints(crops)
            array = crops.detach().cpu().numpy().astype(self._keypoint_dtype, copy=False)
            coords, confidence, cov_chol, empty = self.keypoint_session.run(
                ["coords", "confidence", "cov_chol", "keypoint_empty"],
                {ONNX_INPUT_NAME: array},
            )
            self.last_cov_chol = cov_chol.astype(np.float64)
            self.last_keypoint_empty = empty.astype(bool)
            return coords.astype(np.float64), confidence.astype(np.float64)

        def pose_quaternion(self, rotation: Any) -> NDArray[np.float64]:
            return np.asarray(rotation_matrix_to_quat(rotation, self.convention), np.float64)

    return _Pipeline(
        config=load_baseline_config(run, paths=paths),
        keypoint_onnx=keypoint_onnx,
        detector_onnx=detector_onnx,
        provider=provider,
        detector_checkpoint=checkpoint_path("detector", paths),
        keypoint_checkpoint=checkpoint_path(run, paths),
        dataset_root=paths.speedplus_root,
    )
