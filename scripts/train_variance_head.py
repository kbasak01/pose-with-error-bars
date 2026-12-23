"""Train the variance head on the frozen keypoint network (synthetic train split only)."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import torch
import yaml

from poseconf import baseline
from poseconf.data.splits import load_split
from poseconf.engine.train_variance import train_head
from poseconf.models.variance_head import HeadConfig, VarianceHead, VarianceKeypointNet
from poseconf.results import write_result_json


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/variance_head.yaml"))
    parser.add_argument("--paths", type=Path, default=Path("configs/paths.local.yaml"))
    parser.add_argument("--out", type=Path, default=None, help="default: <out_root>/<run_name>")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--result", type=Path, default=Path("results/variance_head_training.json"))
    return parser.parse_args(argv)


def val_tune_dataset(run: str, *, paths: baseline.LocalPaths, seed: int) -> torch.utils.data.Subset:
    """The unaugmented validation crops of `val_tune`, the only frames selection may see."""
    dataset = baseline.keypoint_crop_dataset(
        run, "validation", paths=paths, augmentation="a0", seed=seed
    )
    names = baseline.crop_dataset_filenames(dataset)
    keep = np.flatnonzero(np.isin(names, load_split("synthetic_val_tune")))
    return torch.utils.data.Subset(dataset, keep.tolist())


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    paths = baseline.local_paths(args.paths)
    run, seed, train_cfg = config["keypoint_run"], int(config["seed"]), config["train"]
    out_dir = args.out or Path(config["out_root"]) / config["run_name"]
    if (out_dir / "best.pt").exists():
        raise SystemExit(f"{out_dir}/best.pt exists; choose another --out")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.jsonl").unlink(missing_ok=True)

    device = torch.device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = bool(train_cfg["tf32"])
    torch.backends.cudnn.allow_tf32 = bool(train_cfg["tf32"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    model = baseline.load_keypoint_model(run, paths=paths)
    net = VarianceKeypointNet(model, VarianceHead(HeadConfig.from_dict(config["head"]))).to(device)
    train_set = baseline.keypoint_crop_dataset(
        run, train_cfg["split"], paths=paths, augmentation=train_cfg["augmentation"], seed=seed
    )
    val_set = val_tune_dataset(run, paths=paths, seed=seed)
    print(f"{len(train_set)} training and {len(val_set)} val_tune crops; writing to {out_dir}")
    loaders = [
        baseline.keypoint_loader(
            dataset,
            batch_size=int(block["batch_size"]),
            shuffle=shuffle,
            workers=int(block["workers"]),
            seed=seed,
            pin_memory=bool(train_cfg["pin_memory"]),
        )
        for dataset, block, shuffle in (
            (train_set, train_cfg, True),
            (val_set, config["selection"], False),
        )
    ]
    summary = train_head(net, *loaders, config=config, device=device, out_dir=out_dir)
    write_result_json(
        args.result,
        {
            "run_name": config["run_name"],
            "keypoint_run": run,
            "seed": seed,
            "n_train": len(train_set),
            "n_val_tune": len(val_set),
            **summary,
        },
    )
    print(f"best epoch {summary['best_epoch']}: val_tune NLL {summary['best_val_tune_nll']:.4f}")


if __name__ == "__main__":
    main()
