"""Run the frozen pipeline over the evaluation frames and save its per-frame predictions."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
import yaml

from poseconf.baseline import (
    DOMAINS,
    HIL_DOMAINS,
    eval_frames,
    load_eval_labels,
    load_pipeline,
    local_paths,
)
from poseconf.data.dump import (
    CROP_ARMS,
    arm_tag,
    dump_file,
    labels_file,
    run_dump,
    write_dump,
    write_labels,
)
from poseconf.data.splits import load_split


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/conformal.yaml"))
    parser.add_argument("--paths", type=Path, default=Path("configs/paths.local.yaml"))
    parser.add_argument("--domain", nargs="+", choices=DOMAINS, default=list(DOMAINS))
    parser.add_argument("--crop-source", choices=CROP_ARMS, default=None)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args(argv)


def write_label_files(domain: str, names: list[str], *, run: str, paths) -> None:
    """One label file for synthetic; separate poolA and poolB files for a HIL domain."""
    groups = {"all": (names, None)}
    if domain in HIL_DOMAINS:
        groups = {
            pool: ([n for n in names if n in members], tag)
            for pool, members, tag in (
                ("poolA", set(load_split(f"{domain}_poolA")), "oracle_target_labels"),
                ("poolB", set(load_split(f"{domain}_poolB")), None),
            )
        }
    for pool, (members, tag) in groups.items():
        labels = load_eval_labels(domain, paths=paths, frames=members, tag=tag)
        meta = {"domain": domain, "pool": pool}
        write_labels(labels_file(paths.dumps_root, run, domain, pool), labels, meta)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    dump_cfg = config["dump"]
    run, crop = config["run"], args.crop_source or config["crop_source"]
    paths = local_paths(args.paths)
    device = torch.device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = bool(dump_cfg["tf32"])
    torch.backends.cudnn.allow_tf32 = bool(dump_cfg["tf32"])
    # Autotuning could pick another convolution algorithm and change the predictions.
    torch.backends.cudnn.benchmark = False

    for domain in args.domain:
        started = time.perf_counter()
        frames = eval_frames(domain, paths=paths)
        names = [str(name) for name in frames.filenames]
        write_label_files(domain, names, run=run, paths=paths)
        tag = arm_tag(domain, crop)
        boxes_gt = None
        if crop == "gt_crop":
            boxes_gt = load_eval_labels(domain, paths=paths, frames=names, tag=tag).bbox_tight
        output = run_dump(
            load_pipeline(run, crop_source=crop, paths=paths, device=device),
            frames,
            crop_source=crop,
            boxes_gt=boxes_gt,
            batch_size=int(dump_cfg["batch_size"]),
            solve_workers=int(dump_cfg["solve_workers"]),
            solve_seed=int(dump_cfg["solve_seed"]),
            decode_threads=int(dump_cfg["decode_threads"]),
            moment_tol_crop_px=float(dump_cfg["moment_mean_tol_crop_px"]),
        )
        meta = {
            "run": run,
            "domain": domain,
            "crop_source": crop,
            "tag": tag,
            "oracle": tag.startswith("oracle_"),
            "info": output.info,
        }
        path = write_dump(dump_file(paths.dumps_root, run, domain, crop), output.fields, meta)
        print(
            f"{domain}: solved {output.info['n_solved']}/{output.info['n_frames']} frames in "
            f"{time.perf_counter() - started:.0f} s -> {path}"
        )


if __name__ == "__main__":
    main()
