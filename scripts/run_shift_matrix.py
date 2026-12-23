"""Coverage of every score and calibration arm on synthetic, lightbox and sunlamp frames."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from poseconf.baseline import (
    HIL_DOMAINS,
    LocalPaths,
    local_paths,
    pose_quaternion_order,
    projection_geometry,
)
from poseconf.conformal.weighted import weighted_conformal_quantiles
from poseconf.data.dump import dump_file, load_dump, variance_dump_file
from poseconf.data.splits import load_split
from poseconf.engine import level_a
from poseconf.engine import shift as sh
from poseconf.engine.level_c import attach_variance
from poseconf.results import write_result_json

Row = dict[str, Any]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/conformal.yaml"))
    parser.add_argument("--paths", type=Path, default=Path("configs/paths.local.yaml"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/shift"))
    return parser.parse_args(argv)


def load(paths: LocalPaths, run: str, domain: str, crop: str) -> tuple[dict, dict]:
    """A domain's prediction dump with the variance-head columns attached, and its meta record."""
    dump, meta = load_dump(dump_file(paths.dumps_root, run, domain, crop))
    variance, _ = load_dump(variance_dump_file(paths.dumps_root, run, domain, crop))
    return attach_variance(dump, variance), meta


def median_sizes(sizes: list[dict[str, Any] | None]) -> dict[str, Any] | None:
    """The median over draws of each set-size statistic, among draws that answer."""
    present = [s for s in sizes if s is not None]
    if not present:
        return None
    out: dict[str, Any] = {
        key: {
            stat: float(np.quantile([s[key][stat] for s in present], 0.5, method="inverted_cdf"))
            for stat in ("median", "p90")
        }
        for key in present[0]
    }
    out["n_draws_with_answers"] = len(present)
    return out


def summarise_oracle(draws: list[Row]) -> Row:
    """Mean over the draws; the interval is the envelope of the per-draw intervals."""
    coverage = np.array([d["coverage"] for d in draws])
    given = [
        d["coverage_given_answered"] for d in draws if d["coverage_given_answered"] is not None
    ]
    return {
        "n_total": draws[0]["n_total"],
        "n_answered": int(round(np.mean([d["n_answered"] for d in draws]))),
        "coverage": float(coverage.mean()),
        "coverage_min": float(coverage.min()),
        "coverage_max": float(coverage.max()),
        "coverage_ci95": [
            min(d["coverage_ci95"][0] for d in draws),
            max(d["coverage_ci95"][1] for d in draws),
        ],
        "answer_rate": float(np.mean([d["answer_rate"] for d in draws])),
        "silent_failure_rate": float(np.mean([d["silent_failure_rate"] for d in draws])),
        "coverage_given_answered": float(np.mean(given)) if given else None,
        "set_size": median_sizes([d["set_size"] for d in draws]),
        "quantile": [d["quantile"] for d in draws],
        "n_draws": len(draws),
    }


class Study:
    """The synthetic side of the study: fits, calibration scores and the arms' shared settings."""

    def __init__(self, config: dict[str, Any], paths: LocalPaths) -> None:
        self.cfg, self.run, self.crop = config["shift"], config["run"], config["crop_source"]
        self.scores = list(config["scores"])
        self.cells = [(s, c) for s in self.scores for c in config["conventions"]]
        self.alphas = [float(a) for a in config["alpha_grid"]]
        self.headline = float(config["headline_alpha"])
        self.paths = paths
        self.geometry = projection_geometry(self.run, paths=paths)
        self.order = pose_quaternion_order(self.run)

        self.tune_names = load_split("synthetic_val_tune")
        self.cal_names = load_split("synthetic_val_cal")
        self.dump, self.meta = load(paths, self.run, "synthetic", self.crop)
        labels = self.labels("synthetic")
        self.tune = self.frames(self.dump, labels, self.tune_names)
        cal = self.frames(self.dump, labels, self.cal_names)
        self.n_cal = len(cal)
        self.fit = level_a.fit_level_a(sh.pose_frames(self.tune))
        self.bins = sh.fit_mondrian_bins(self.tune)
        self.cal_scores = self.score(cal)
        self.cal_groups = {s: self.bins.groups(cal, sh.valid_mask(s, cal)) for s in self.scores}

    def labels(self, domain: str) -> dict:
        """Evaluation labels: synthetic validation or HIL poolB."""
        return sh.evaluation_labels(self.paths.dumps_root, self.run, domain, tag="evaluation")[0]

    def frames(self, dump: dict, labels: dict, names: list[str]) -> sh.ShiftFrames:
        return sh.build_frames(dump, labels, names, self.geometry, self.order)

    def score(self, frames: sh.ShiftFrames) -> dict[tuple[str, str], np.ndarray]:
        return {(s, c): sh.scores(s, frames, self.fit, c) for s, c in self.cells}

    def weights(
        self, domain: str, dump: dict, meta: dict, test_names: list[str]
    ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        """Importance weights of calibration and test frames, and a report on the classifier."""
        cfg = self.cfg["classifier"]
        pool = f"{domain}_poolA"
        clf = sh.fit_domain_classifier(
            sh.dump_features(self.dump, self.meta, self.tune_names, arm=sh.WEIGHTED),
            sh.dump_features(dump, meta, load_split(pool), arm=sh.WEIGHTED),
            c=float(cfg["C"]),
            max_iter=int(cfg["max_iter"]),
            standardise=bool(cfg["standardise"]),
            cv_folds=int(cfg["cv_folds"]),
            cv_seed=int(cfg["cv_seed"]),
        )
        w_cal, w_test, _ = sh.likelihood_ratio_weights(
            clf.logits(sh.dump_features(self.dump, self.meta, self.cal_names, arm=sh.WEIGHTED)),
            clf.logits(sh.dump_features(dump, meta, test_names, arm=sh.WEIGHTED)),
            clf.n_source,
            clf.n_target,
        )
        report = {
            "source": "synthetic_val_tune",
            "target": pool,
            "n_source": clf.n_source,
            "n_target": clf.n_target,
            "cv_auc_mean": float(np.mean(clf.cv_auc)),
            "cv_auc_sd": float(np.std(clf.cv_auc, ddof=1)),
            **sh.weight_report(w_cal),
        }
        return w_cal, w_test, report


def evaluate_domain(study: Study, domain: str) -> dict[str, Any]:
    """Every arm, score, convention and alpha on one domain's evaluation frames."""
    cfg, bins = study.cfg, study.bins
    hil = domain in HIL_DOMAINS
    evaluation = f"{domain}_poolB" if hil else "synthetic_val_test"
    test_names = load_split(evaluation)
    dump, meta = study.dump, study.meta
    if hil:
        dump, meta = load(study.paths, study.run, domain, study.crop)
    test = study.frames(dump, study.labels(domain), test_names)
    test_scores = study.score(test)
    unit = {s: sh.unit_radii(s, test, study.fit) for s in study.scores}
    slices = sh.slice_labels(test, study.tune, with_iou=study.crop == "predicted_crop")
    rows: list[Row] = []

    def evaluate(s: str, c: str, q: np.ndarray) -> tuple[Row, np.ndarray, np.ndarray]:
        return sh.evaluate(s, test, test_scores[(s, c)], q, unit[s], c)

    def add(arm: str, quantiles: Callable[[str, str, float], np.ndarray]) -> None:
        """Rows of an arm calibrated on synthetic val_cal."""
        for s, c in study.cells:
            for alpha in study.alphas:
                q = quantiles(s, c, alpha)
                fields, covered, answered = evaluate(s, c, q)
                row = {"arm": arm, "score": s, "convention": c, "alpha": alpha, **fields}
                row["quantile"] = float(q[0]) if arm == sh.SPLIT else sh.q_summary(q)
                row["n_cal"] = study.n_cal
                if arm == sh.SPLIT and alpha == study.headline:
                    row["slices"] = sh.sliced_coverage(covered, answered, slices)
                rows.append(row)

    def split(s: str, c: str, alpha: float) -> np.ndarray:
        return sh.split_frame_quantiles(study.cal_scores[(s, c)], alpha, len(test))

    def mondrian(s: str, c: str, alpha: float) -> np.ndarray:
        groups = bins.groups(test, sh.valid_mask(s, test))
        return sh.mondrian_frame_quantiles(
            study.cal_scores[(s, c)], study.cal_groups[s], groups, alpha, bins.group_ids
        )

    add(sh.SPLIT, split)
    add(sh.MONDRIAN, mondrian)
    result: dict[str, Any] = {
        "run": study.run,
        "domain": domain,
        "crop_source": study.crop,
        "evaluation": evaluation,
        "n_eval": len(test),
    }
    if not hil:
        return {**result, "rows": rows}

    if not meta["oracle"]:
        w_cal, w_test, result["classifier"] = study.weights(domain, dump, meta, test_names)
        add(
            sh.WEIGHTED,
            lambda s, c, alpha: weighted_conformal_quantiles(
                study.cal_scores[(s, c)], w_cal, w_test, alpha
            ),
        )

    pool_labels, _ = sh.oracle_target_labels(study.paths.dumps_root, study.run, domain)
    pool = study.frames(dump, pool_labels, load_split(f"{domain}_poolA"))
    pool_scores = study.score(pool)
    for n in cfg["oracle_n"]:
        subsets = sh.oracle_draws(
            len(pool), n, int(cfg["oracle_draws"]), int(cfg["oracle_seed"]), domain
        )
        for s, c in study.cells:
            for alpha in study.alphas:
                draws = []
                for index in subsets:
                    q = sh.split_frame_quantiles(pool_scores[(s, c)][index], alpha, len(test))
                    draws.append({**evaluate(s, c, q)[0], "quantile": float(q[0])})
                row = {"arm": sh.oracle_arm_tag(n), "score": s, "convention": c, "alpha": alpha}
                rows.append({**row, **summarise_oracle(draws), "n_cal": n})
    return {**result, "rows": rows}


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    study = Study(config, local_paths(args.paths))
    write_result_json(
        args.out_dir / "fit.json",
        {"level_a": study.fit.as_dict(), "mondrian_bins": study.bins.as_dict()},
    )
    for domain in config["shift"]["domains"]:
        result = evaluate_domain(study, domain)
        path = write_result_json(args.out_dir / f"{domain}.json", result)
        print(f"wrote {path} ({len(result['rows'])} rows)")


if __name__ == "__main__":
    main()
