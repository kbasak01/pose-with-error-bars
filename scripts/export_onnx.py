"""Export the detector, the keypoint network and the keypoint network with the variance head."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import yaml

from poseconf.baseline import (
    load_baseline_config,
    local_paths,
    onnx_export,
    onnx_export_baseline,
)
from poseconf.engine.train_variance import load_variance_net
from poseconf.export.to_onnx import VARIANCE_OUTPUTS, VarianceExportNet


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/variance_head.yaml"))
    parser.add_argument("--paths", type=Path, default=Path("configs/paths.local.yaml"))
    parser.add_argument("--out-dir", type=Path, default=Path("exports"))
    parser.add_argument("--fp16", action="store_true", help="also export fp16 graphs (needs CUDA)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    paths = local_paths(args.paths)
    run, name = config["keypoint_run"], config["run_name"]
    crop = int(load_baseline_config(run)["crop"]["size"])
    for half, suffix in ((False, ""), (True, "_fp16")) if args.fp16 else ((False, ""),):
        # Loaded per precision: the fp16 export halves the module in place.
        net, _ = load_variance_net(
            Path(config["out_root"]) / name / "best.pt", paths=paths, device=torch.device("cpu")
        )
        graphs = [
            onnx_export(
                VarianceExportNet(net),
                output_path=args.out_dir / f"{name}{suffix}.onnx",
                input_shape=(1, 1, crop, crop),
                output_names=VARIANCE_OUTPUTS,
                half_precision=half,
            )
        ]
        for base in (run, "detector"):
            output = args.out_dir / f"{base}{suffix}.onnx"
            graphs.append(
                onnx_export_baseline(base, paths=paths, output_path=output, half_precision=half)
            )
        for graph in graphs:
            print(f"wrote {graph}")


if __name__ == "__main__":
    main()
