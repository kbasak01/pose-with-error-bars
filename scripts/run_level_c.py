"""Level C on synthetic frames: C1 and C2 from the variance head, and the head's quality."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from poseconf.baseline import local_paths, pose_quaternion_order, projection_geometry
from poseconf.data.dump import dump_file, load_dump, load_dump_labels, variance_dump_file
from poseconf.data.splits import load_split
from poseconf.engine import level_a as la
from poseconf.engine import level_b as lb
from poseconf.engine import level_c as lc
from poseconf.results import write_result_json


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/conformal.yaml"))
    parser.add_argument("--paths", type=Path, default=Path("configs/paths.local.yaml"))
    parser.add_argument("--out", type=Path, default=Path("results/level_c.json"))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    run, crop = config["run"], config["crop_source"]
    paths = local_paths(args.paths)
    geometry, order = projection_geometry(run, paths=paths), pose_quaternion_order(run)
    dump, _ = load_dump(dump_file(paths.dumps_root, run, "synthetic", crop))
    variance, variance_meta = load_dump(
        variance_dump_file(paths.dumps_root, run, "synthetic", crop)
    )
    dump = lc.attach_variance(dump, variance)
    labels, _ = load_dump_labels(paths.dumps_root, run, "synthetic", "all", tag=None)

    cal, test_names = load_split("synthetic_val_cal"), load_split("synthetic_val_test")

    def frames(names: list[str]) -> lb.KeypointFrames:
        return lb.join_dump(dump, labels, names, geometry, order, cov_key="vhead_cov_full")

    pool, test = frames(cal + test_names), frames(test_names)
    sigma = lc.pose_sigma(lb.linearised_frames(pool, geometry, order))
    sigma_test = lc.pose_sigma(lb.linearised_frames(test, geometry, order))
    perms = la.resplit_permutations(config, len(pool))

    def c1_size(q, answered):
        return lb.set_size_report(lb.keypoint_set("C1", test, q), answered)

    def c2_size(q, answered):
        return la.set_size_report(lc.c2_set(test, sigma_test, q), answered)

    rows = []
    for score_id, valid, size in (
        ("C1", pool.valid, c1_size),
        ("C2", pool.valid & sigma.ok, c2_size),
    ):
        for convention in config["conventions"]:
            if score_id == "C1":
                scores = lb.score_frames("C1", pool, convention)
            else:
                scores = lc.c2_scores(pool, sigma, convention)
            rows += [
                {"score": score_id, **row}
                for row in la.coverage_rows(
                    scores, valid, len(cal), perms, config, convention, size
                )
            ]
    la.print_rows(rows)
    quality = lc.head_quality_report(
        dump, labels, fit_names=load_split("synthetic_val_tune"), test_names=test_names
    )
    for source, block in quality["val_test"].items():
        print(f"{source}: val_test NLL {block['nll_mean']:.3f} nats per keypoint")
    write_result_json(
        args.out,
        {
            "run": run,
            "variance_head": variance_meta["variance_head"],
            "domain": "synthetic",
            "crop_source": crop,
            "calibration": "synthetic_val_cal",
            "evaluation": "synthetic_val_test",
            "head_quality": quality,
            "rows": rows,
        },
    )
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
