"""Write the calibration files used by `ConformalPoseHead` from the level A, B and C results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from poseconf.baseline import local_paths, pose_quaternion_order, projection_geometry
from poseconf.conformal.head import DEPLOYABLE_SCORES, build_calibration
from poseconf.results import read_result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/conformal.yaml"))
    parser.add_argument("--paths", type=Path, default=Path("configs/paths.local.yaml"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/calibration"))
    return parser.parse_args(argv)


def normalisers(score_id: str, fit: dict) -> dict:
    """The fitted constants a score's set needs."""
    if score_id == "A1":
        return {"c_R": fit["c_R_rad"], "c_t": fit["c_t"]}
    if score_id == "A2":
        return {"c_R": fit["c_R_rad"], "c_z": fit["c_z"], "c_xy": fit["c_xy"]}
    if score_id == "A3":
        g = fit["g"]
        return {"c_R": fit["c_R_rad"], "c_t": fit["c_t"], "g_x": g["x"], "g_y": g["y"]}
    return {}


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    run, alpha = config["run"], float(config["headline_alpha"])
    order = pose_quaternion_order(run)
    geometry = projection_geometry(run, paths=local_paths(args.paths))
    levels = {x: read_result(args.results / f"level_{x.lower()}.json") for x in "ABC"}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for score_id in DEPLOYABLE_SCORES:
        level = levels[score_id[0]]
        models = {"keypoint": run, "detector": "detector"}
        if score_id[0] == "C":
            models["variance_head"] = level["variance_head"]
        for convention in config["conventions"]:
            (row,) = [
                r
                for r in level["rows"]
                if (r["score"], r["convention"], r["alpha"]) == (score_id, convention, alpha)
            ]
            calibration = build_calibration(
                score_id=score_id,
                alpha=alpha,
                convention=convention,
                quantile=row["quantile"],
                n_cal=row["n_cal"],
                normalisers=normalisers(score_id, level.get("fit", {})),
                quaternion_order=order,
                geometry=geometry if score_id == "C2" else None,
                models=models,
            )
            path = args.out_dir / f"{score_id}_{convention}.json"
            path.write_text(json.dumps(calibration, indent=2) + "\n", encoding="utf-8")
            print(f"wrote {path}  q = {row['quantile']:.4g}")


if __name__ == "__main__":
    main()
