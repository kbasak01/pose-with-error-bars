"""Run the variance head over the frames of existing prediction dumps."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import yaml

from poseconf.baseline import DOMAINS, eval_frames, load_pipeline, local_paths
from poseconf.data.dump import (
    CROP_ARMS,
    dump_file,
    load_dump,
    run_variance_dump,
    variance_dump_file,
    write_dump,
)
from poseconf.engine.train_variance import load_variance_net


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/conformal.yaml"))
    parser.add_argument("--paths", type=Path, default=Path("configs/paths.local.yaml"))
    parser.add_argument("--variance-head", type=Path, default=Path("runs/vhead_a2_s1337/best.pt"))
    parser.add_argument("--domain", nargs="+", choices=DOMAINS, default=list(DOMAINS))
    parser.add_argument("--crop-source", choices=CROP_ARMS, default=None)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    run, crop = config["run"], args.crop_source or config["crop_source"]
    paths = local_paths(args.paths)
    device = torch.device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = bool(config["dump"]["tf32"])
    torch.backends.cudnn.allow_tf32 = bool(config["dump"]["tf32"])
    torch.backends.cudnn.benchmark = False

    net, head_meta = load_variance_net(args.variance_head, paths=paths, device=device)
    if head_meta["keypoint_run"] != run:
        raise SystemExit(f"head was trained on {head_meta['keypoint_run']}, the dump is {run}")
    for domain in args.domain:
        dump, base_meta = load_dump(dump_file(paths.dumps_root, run, domain, crop))
        arrays = run_variance_dump(
            load_pipeline(run, crop_source=crop, paths=paths, device=device),
            eval_frames(domain, paths=paths),
            net.head,
            dump,
            batch_size=int(config["dump"]["batch_size"]),
            decode_threads=int(config["dump"]["decode_threads"]),
        )
        meta = {
            "run": run,
            "domain": domain,
            "crop_source": crop,
            "oracle": base_meta["oracle"],
            "variance_head": head_meta["run_name"],
        }
        path = write_dump(variance_dump_file(paths.dumps_root, run, domain, crop), arrays, meta)
        print(f"{domain}: {len(arrays['filename'])} frames -> {path}")


if __name__ == "__main__":
    main()
