"""Latency of the keypoint network with and without the variance head, and of the full frame."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import cv2
import torch
import yaml
from speedpose.export.bench import (
    benchmark_onnx,
    end_to_end_frame_budget,
    resolve_providers,
    stats_to_dict,
)

from poseconf.baseline import eval_frames, local_paths, ort_pose_pipeline
from poseconf.conformal.head import DEPLOYABLE_SCORES, ConformalPoseHead
from poseconf.data.dump import dump_file, load_dump, variance_dump_file
from poseconf.data.splits import load_split
from poseconf.engine.level_c import attach_variance
from poseconf.export.bench import UncertaintyFrame, time_calls, uncertainty_inputs
from poseconf.results import read_result, write_result_json

PROVIDERS = ("TensorrtExecutionProvider", "CUDAExecutionProvider")
BATCHES = (1, 4, 8, 16)
CONVENTION = "abstain_allowed"  # the cost does not depend on the convention
PARTS = ("postprocess", "keypoint_stage", "frame_budget")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", nargs="+", choices=PARTS, default=list(PARTS))
    parser.add_argument("--config", type=Path, default=Path("configs/variance_head.yaml"))
    parser.add_argument("--paths", type=Path, default=Path("configs/paths.local.yaml"))
    parser.add_argument("--exports", type=Path, default=Path("exports"))
    parser.add_argument("--calibration", type=Path, default=Path("results/calibration"))
    parser.add_argument("--out", type=Path, default=Path("results/latency.json"))
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--iters", type=int, default=500)
    parser.add_argument("--frames", type=int, default=64)
    return parser.parse_args(argv)


def load_heads(directory: Path, scores: tuple[str, ...]) -> dict[str, ConformalPoseHead]:
    return {s: ConformalPoseHead.from_json(directory / f"{s}_{CONVENTION}.json") for s in scores}


def keypoint_stage(args: argparse.Namespace, run: str, name: str) -> list[dict[str, Any]]:
    """Network latency per head on/off, precision, provider and batch size."""
    rows = []
    for role, graph in (("head_off", run), ("head_on", name)):
        for precision, suffix in (("fp32", ""), ("fp16", "_fp16")):
            path = args.exports / f"{graph}{suffix}.onnx"
            for provider in resolve_providers(PROVIDERS, onnx_path=path):
                stats = benchmark_onnx(
                    path,
                    providers=(provider,),
                    batch_sizes=BATCHES,
                    warmup_iters=args.warmup,
                    timed_iters=args.iters,
                )
                rows += [
                    {"role": role, "precision": precision, **row} for row in stats_to_dict(stats)
                ]
    return rows


def postprocess(args: argparse.Namespace, paths: Any, run: str) -> dict[str, Any]:
    """CPU time of `ConformalPoseHead.predict` per score, from graph outputs to set."""
    dump, _ = load_dump(dump_file(paths.dumps_root, run, "synthetic", "predicted_crop"))
    variance, _ = load_dump(
        variance_dump_file(paths.dumps_root, run, "synthetic", "predicted_crop")
    )
    dump = attach_variance(dump, variance)
    row_of = {name: i for i, name in enumerate(dump["filename"])}
    rows = [row_of[name] for name in load_split("synthetic_val_test")[: args.frames]]
    timings = {}
    for score_id, head in load_heads(args.calibration, DEPLOYABLE_SCORES).items():

        def call(i: int, head: ConformalPoseHead = head) -> None:
            r = rows[i]
            estimate, cov = uncertainty_inputs(
                valid=bool(dump["success"][r]),
                rotation_quat=dump["q_pred"][r],
                translation=dump["t_pred"][r],
                keypoints_full=dump["kp_pred_full"][r],
                confidence=dump["confidence"][r],
                bbox=dump["bbox_used"][r],
                cov_chol_crop=dump["vhead_chol_crop"][r],
                keypoint_empty=dump["heatmap_empty"][r],
                affine=dump["affine"][r],
            )
            head.predict(estimate, cov=cov)

        timings[f"predict_{score_id}"] = time_calls(
            call, n_inputs=len(rows), warmup=args.warmup, iters=args.iters
        )
    return timings


def frame_budget(args: argparse.Namespace, paths: Any, run: str, name: str) -> dict[str, Any]:
    """Per-stage p50 / p99 of the ONNX Runtime CUDA pipeline, without and with uncertainty."""
    frames = eval_frames("synthetic", paths=paths)
    path_of = dict(zip(frames.filenames, frames.image_paths, strict=True))
    images = [
        cv2.imread(path_of[file], cv2.IMREAD_GRAYSCALE)
        for file in load_split("synthetic_val_test")[: args.frames]
    ]
    heads = list(load_heads(args.calibration, ("C1", "C2")).values())
    budgets = {}
    for precision, suffix in (("fp32", ""), ("fp16", "_fp16")):
        for role, graph in (("head_off", run), ("head_on", name)):
            pipeline = ort_pose_pipeline(
                run,
                paths=paths,
                keypoint_onnx=args.exports / f"{graph}{suffix}.onnx",
                detector_onnx=args.exports / f"detector{suffix}.onnx",
                provider="CUDAExecutionProvider",
                with_uncertainty=role == "head_on",
            )
            if role == "head_on":
                pipeline = UncertaintyFrame(pipeline, heads)
            budgets[f"{precision}_{role}"] = end_to_end_frame_budget(
                config={
                    "pipeline": pipeline,
                    "frames": images,
                    "warmup": args.warmup,
                    "iters": args.iters,
                }
            )
    return budgets


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    paths = local_paths(args.paths)
    run, name = config["keypoint_run"], config["run_name"]
    record = read_result(args.out) if args.out.is_file() else {}
    record["gpu"] = torch.cuda.get_device_name(0)
    record["warmup_iters"], record["timed_iters"] = args.warmup, args.iters
    record["n_frames"] = args.frames
    if "postprocess" in args.part:
        record["postprocess"] = postprocess(args, paths, run)
    if "keypoint_stage" in args.part:
        record["keypoint_stage"] = keypoint_stage(args, run, name)
    if "frame_budget" in args.part:
        record["frame_budget"] = frame_budget(args, paths, run, name)
    write_result_json(args.out, record)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
