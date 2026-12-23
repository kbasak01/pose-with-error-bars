"""Level A on synthetic frames: pose sets A1-A3 from the baseline's published predictions."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from poseconf.baseline import load_predictions, load_synthetic_labels, local_paths
from poseconf.data.splits import load_split
from poseconf.engine import level_a as la
from poseconf.results import write_result_json


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/conformal.yaml"))
    parser.add_argument("--paths", type=Path, default=Path("configs/paths.local.yaml"))
    parser.add_argument("--out", type=Path, default=Path("results/level_a.json"))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    predictions = load_predictions(config["run"], config["crop_source"])
    labels = load_synthetic_labels("validation", paths=local_paths(args.paths))

    def frames(names: list[str]) -> la.Frames:
        return la.join_frames(predictions, labels.filenames, labels.q, labels.t, names)

    cal, test_names = load_split("synthetic_val_cal"), load_split("synthetic_val_test")
    fit = la.fit_level_a(frames(load_split("synthetic_val_tune")))
    pool, test = frames(cal + test_names), frames(test_names)
    perms = la.resplit_permutations(config, len(pool))

    rows = []
    for score_id in la.LEVEL_A_SCORES:
        for convention in config["conventions"]:
            scores = la.score_frames(score_id, pool, fit, convention)
            rows += [
                {"score": score_id, **row}
                for row in la.coverage_rows(
                    scores,
                    pool.valid,
                    len(cal),
                    perms,
                    config,
                    convention,
                    lambda q, answered, s=score_id: la.set_size_report(
                        la.pose_set(s, test, fit, q), answered
                    ),
                )
            ]
    la.print_rows(rows)
    write_result_json(
        args.out,
        {
            "run": config["run"],
            "domain": "synthetic",
            "crop_source": config["crop_source"],
            "calibration": "synthetic_val_cal",
            "evaluation": "synthetic_val_test",
            "fit": fit.as_dict(),
            "rows": rows,
        },
    )
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
