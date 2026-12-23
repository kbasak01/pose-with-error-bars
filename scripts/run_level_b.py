"""Level B on synthetic frames: keypoint sets B1 and B2, and the pose sets they induce."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from poseconf.baseline import local_paths, pose_quaternion_order, projection_geometry
from poseconf.data.dump import dump_file, load_dump, load_dump_labels
from poseconf.data.splits import load_split
from poseconf.engine import level_a as la
from poseconf.engine import level_b as lb
from poseconf.results import write_result_json


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/conformal.yaml"))
    parser.add_argument("--paths", type=Path, default=Path("configs/paths.local.yaml"))
    parser.add_argument("--out", type=Path, default=Path("results/level_b.json"))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    run, crop = config["run"], config["crop_source"]
    paths = local_paths(args.paths)
    geometry, order = projection_geometry(run, paths=paths), pose_quaternion_order(run)
    dump, _ = load_dump(dump_file(paths.dumps_root, run, "synthetic", crop))
    labels, _ = load_dump_labels(paths.dumps_root, run, "synthetic", "all", tag=None)

    cal, test_names = load_split("synthetic_val_cal"), load_split("synthetic_val_test")
    pool = lb.join_dump(dump, labels, cal + test_names, geometry, order)
    test = lb.join_dump(dump, labels, test_names, geometry, order)
    perms = la.resplit_permutations(config, len(pool))

    rows = []
    for score_id in lb.LEVEL_B_SCORES:
        for convention in config["conventions"]:
            scores = lb.score_frames(score_id, pool, convention)
            for row in la.coverage_rows(
                scores,
                pool.valid,
                len(cal),
                perms,
                config,
                convention,
                lambda q, answered, s=score_id: lb.set_size_report(
                    lb.keypoint_set(s, test, q), answered
                ),
            ):
                kset = lb.keypoint_set(score_id, test, row["quantile"])
                agree, checked = lb.purse_agreement(kset, test, scores[len(cal) :], order, geometry)
                if agree != checked:
                    raise RuntimeError(f"PURSE and keypoint coverage differ on {checked - agree}")
                rows.append({"score": score_id, **row})
    la.print_rows(rows)
    write_result_json(
        args.out,
        {
            "run": run,
            "domain": "synthetic",
            "crop_source": crop,
            "calibration": "synthetic_val_cal",
            "evaluation": "synthetic_val_test",
            "rows": rows,
        },
    )
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
