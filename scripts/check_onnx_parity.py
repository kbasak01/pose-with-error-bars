"""Compare the exported variance graph with PyTorch on synthetic val_test crops (needs CUDA)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch
import yaml
from torch.utils.data import DataLoader, Subset

from poseconf.baseline import (
    ONNX_INPUT_NAME,
    crop_dataset_filenames,
    keypoint_crop_dataset,
    local_paths,
)
from poseconf.conformal.head import ConformalPoseHead
from poseconf.data.splits import load_split
from poseconf.engine.train_variance import load_variance_net
from poseconf.export.parity import parity_record
from poseconf.export.to_onnx import VARIANCE_OUTPUTS, VarianceExportNet
from poseconf.results import write_result_json


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/variance_head.yaml"))
    parser.add_argument("--paths", type=Path, default=Path("configs/paths.local.yaml"))
    parser.add_argument("--exports", type=Path, default=Path("exports"))
    parser.add_argument("--samples", type=int, default=512)
    parser.add_argument(
        "--calibration", type=Path, default=Path("results/calibration/C1_abstain_allowed.json")
    )
    parser.add_argument("--out", type=Path, default=Path("results/onnx_parity.json"))
    return parser.parse_args(argv)


def run_torch(model: torch.nn.Module, loader: DataLoader) -> dict[str, np.ndarray]:
    parts: dict[str, list[np.ndarray]] = {key: [] for key in VARIANCE_OUTPUTS}
    with torch.no_grad():
        for batch in loader:
            for key, value in zip(VARIANCE_OUTPUTS, model(batch["image"].cuda()), strict=True):
                parts[key].append(value.cpu().numpy())
    return {key: np.concatenate(value) for key, value in parts.items()}


def run_onnx(path: Path, loader: DataLoader, dtype: Any) -> dict[str, np.ndarray]:
    # TF32 off, as on the PyTorch side.
    session = ort.InferenceSession(
        str(path), providers=[("CUDAExecutionProvider", {"use_tf32": 0})]
    )
    if session.get_providers()[0] != "CUDAExecutionProvider":
        raise RuntimeError("the CUDA execution provider is not available")
    parts: dict[str, list[np.ndarray]] = {key: [] for key in VARIANCE_OUTPUTS}
    for batch in loader:
        feed = {ONNX_INPUT_NAME: batch["image"].numpy().astype(dtype)}
        for key, value in zip(
            VARIANCE_OUTPUTS, session.run(list(VARIANCE_OUTPUTS), feed), strict=True
        ):
            parts[key].append(np.asarray(value))
    return {key: np.concatenate(value) for key, value in parts.items()}


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    paths = local_paths(args.paths)
    run, name = config["keypoint_run"], config["run_name"]
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False

    dataset = keypoint_crop_dataset(run, "validation", paths=paths, augmentation="a0", seed=1337)
    index = {file: i for i, file in enumerate(crop_dataset_filenames(dataset))}
    names = [file for file in load_split("synthetic_val_test") if file in index][: args.samples]
    subset = Subset(dataset, [index[file] for file in names])
    loader = DataLoader(subset, batch_size=48, shuffle=False, num_workers=4)

    checkpoint = Path(config["out_root"]) / name / "best.pt"
    net, _ = load_variance_net(checkpoint, paths=paths, device=torch.device("cuda"))
    outputs = {
        "torch_fp32": run_torch(VarianceExportNet(net).eval(), loader),
        "ort_fp32": run_onnx(args.exports / f"{name}.onnx", loader, np.float32),
        "ort_fp16": run_onnx(args.exports / f"{name}_fp16.onnx", loader, np.float16),
    }
    record = parity_record(
        outputs, c1_quantile=ConformalPoseHead.from_json(args.calibration).quantile
    )
    for backend, block in record.items():
        print(
            f"{backend}: cov_chol max |diff| {block['cov_chol_px']['max']:.3g} px, "
            f"C1 radius max relative diff {block['c1_radius_relative']['max']:.3g}"
        )
    write_result_json(
        args.out, {"samples": len(names), "subset": "synthetic_val_test", "backends": record}
    )
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
