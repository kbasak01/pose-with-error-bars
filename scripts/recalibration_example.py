"""Worked example on simulated data: calibrate C1 for another target and camera.

The target is a ship deck with 6 markers. The simulated keypoint model predicts covariances that
are too small, and its errors are heavy-tailed. Needs no dataset, checkpoint or GPU.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import chi2

from poseconf.conformal.head import Answer, ConformalPoseHead, FrameEstimate, build_calibration
from poseconf.conformal.metrics import clopper_pearson
from poseconf.conformal.propagate import CameraGeometry, project
from poseconf.conformal.scores import score_mahalanobis
from poseconf.conformal.split import CONVENTIONS, conformal_quantile
from poseconf.results import write_result_json

# 6 deck markers (metres, deck frame, z up out of the deck).
DECK_MARKERS = np.array(
    [
        [-10.0, -6.0, 0.0],
        [10.0, -6.0, 0.0],
        [10.0, 6.0, 0.0],
        [-10.0, 6.0, 0.0],
        [0.0, -6.0, 0.0],
        [0.0, 3.0, 1.5],  # a raised marker, so the target is not exactly planar
    ]
)
CAMERA = CameraGeometry(
    wireframe=DECK_MARKERS,
    camera_matrix=np.array([[900.0, 0.0, 640.0], [0.0, 900.0, 360.0], [0.0, 0.0, 1.0]]),
    distortion=None,
    width=1280,
    height=720,
    min_depth=0.1,
    max_normalised_radius=10.0,
)
# Simulated poses and keypoint model.
RANGE_M = (30.0, 80.0)
LATERAL_M = 6.0
TILT_DEG = 15.0
SIGMA_PX = (0.8, 4.0)
# The true errors are Student-t and this much wider than the predicted covariance.
TRUE_SCALE = 1.6
STUDENT_DOF = 4
FAILURE_RATE = 0.05


def simulate(n: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Labelled frames: keypoint predictions, predicted covariances, true keypoints, PnP flags."""
    rotvec = rng.normal(size=(n, 3))
    rotvec *= np.deg2rad(rng.uniform(0.0, TILT_DEG, n) / np.linalg.norm(rotvec, axis=1))[:, None]
    rotation = Rotation.from_rotvec(rotvec).as_matrix()
    translation = np.column_stack(
        [rng.uniform(-LATERAL_M, LATERAL_M, (n, 2)), rng.uniform(*RANGE_M, n)]
    )
    y_gt, visible = project(rotation, translation, CAMERA)
    k = len(DECK_MARKERS)
    sx, sy = rng.uniform(*SIGMA_PX, (n, k)), rng.uniform(*SIGMA_PX, (n, k))
    rho = rng.uniform(-0.6, 0.6, (n, k))
    cov = np.empty((n, k, 2, 2))
    cov[..., 0, 0], cov[..., 1, 1] = sx**2, sy**2
    cov[..., 0, 1] = cov[..., 1, 0] = rho * sx * sy
    chol = np.linalg.cholesky(cov)
    t = rng.standard_t(STUDENT_DOF, (n, k, 2)) * math.sqrt((STUDENT_DOF - 2) / STUDENT_DOF)
    y_hat = y_gt + TRUE_SCALE * np.einsum("nkij,nkj->nki", chol, t)
    valid = rng.uniform(size=n) >= FAILURE_RATE
    # C1 never reads the pose estimate, so the true pose stands in for it.
    q_hat = np.roll(Rotation.from_matrix(rotation).as_quat(), 1, axis=1)
    return {
        "y_hat": y_hat,
        "cov": cov,
        "y_gt": y_gt,
        "include": visible,
        "valid": valid,
        "q_hat": q_hat,
        "t_hat": translation,
    }


def calibrate(frames: dict[str, np.ndarray], alpha: float, convention: str) -> dict[str, Any]:
    """C1 scores on labelled calibration frames, their conformal quantile, and the calibration."""
    scores = score_mahalanobis(
        frames["y_hat"],
        frames["y_gt"],
        frames["include"],
        frames["valid"],
        cov=frames["cov"],
        convention=convention,
    )
    return build_calibration(
        score_id="C1",
        alpha=alpha,
        convention=convention,
        quantile=conformal_quantile(scores, alpha),
        n_cal=len(scores),
        normalisers={},
        quaternion_order="scalar_first",
        models={"keypoint": "deck-keypoints", "detector": "deck-roi", "variance_head": "deck-var"},
    )


def serve(head: ConformalPoseHead, frames: dict[str, np.ndarray]) -> dict[str, Any]:
    """One `predict` per frame, then compare the sets with the labels."""
    covered, answered, radius = [], [], []
    for i in range(len(frames["valid"])):
        estimate = FrameEstimate(
            valid=bool(frames["valid"][i]),
            q_hat=frames["q_hat"][i],
            t_hat=frames["t_hat"][i],
            keypoints=frames["y_hat"][i],
            confidence_mean=float("nan"),
            bbox=np.r_[frames["y_hat"][i].min(0), frames["y_hat"][i].max(0)],
        )
        out = head.predict(estimate, cov=frames["cov"][i])
        if isinstance(out, Answer):
            hit = out.set.contains(frames["y_gt"][i][None], frames["include"][i][None])[0]
            covered.append(bool(hit))
            answered.append(True)
            radius.append(float(out.set.radius_px[0]))
        else:
            covered.append(out.covered_if_abstained)
            answered.append(False)
    covered_arr, answered_arr = np.array(covered), np.array(answered)
    m, k = len(covered_arr), int(covered_arr.sum())
    n_ans, k_ans = int(answered_arr.sum()), int((covered_arr & answered_arr).sum())
    return {
        "n_total": m,
        "n_answered": int(answered_arr.sum()),
        "n_covered": k,
        "coverage": k / m,
        "coverage_ci95": list(clopper_pearson(k, m)),
        "answer_rate": float(answered_arr.mean()),
        "silent_failure_rate": float((answered_arr & ~covered_arr).mean()),
        "coverage_given_answered": k_ans / n_ans,
        "coverage_given_answered_ci95": list(clopper_pearson(k_ans, n_ans)),
        "radius_px_median": float(np.median(radius)),
    }


def repeated_draws(
    alpha: float, convention: str, n_cal: int, n_test: int, repeats: int, rng: np.random.Generator
) -> dict[str, Any]:
    """Coverage over fresh calibration and test draws; the guarantee is on its mean."""
    coverage = np.empty(repeats)
    for r in range(repeats):
        cal, test = simulate(n_cal, rng), simulate(n_test, rng)
        scores = [
            score_mahalanobis(
                f["y_hat"], f["y_gt"], f["include"], f["valid"], cov=f["cov"], convention=convention
            )
            for f in (cal, test)
        ]
        coverage[r] = float(np.mean(scores[1] <= conformal_quantile(scores[0], alpha)))
    mean, sd = float(coverage.mean()), float(coverage.std(ddof=1))
    return {
        "repeats": repeats,
        "n_cal": n_cal,
        "n_test": n_test,
        "mean_coverage": mean,
        "sd_coverage": sd,
        "mc_se": sd / math.sqrt(repeats),
        "min_coverage": float(coverage.min()),
        "max_coverage": float(coverage.max()),
    }


def naive_gaussian(frames: dict[str, np.ndarray], alpha: float) -> dict[str, Any]:
    """Coverage of uncalibrated chi-square(2) ellipses, Bonferroni-corrected over keypoints."""
    k = len(DECK_MARKERS)
    q = math.sqrt(chi2.ppf(1.0 - alpha / k, df=2))
    ok = frames["valid"]
    s = score_mahalanobis(
        frames["y_hat"][ok],
        frames["y_gt"][ok],
        frames["include"][ok],
        np.ones(int(ok.sum()), dtype=bool),
        cov=frames["cov"][ok],
        convention="abstain_allowed",
    )
    hits = int((s <= q).sum())
    return {
        "q": q,
        "n_answered": int(ok.sum()),
        "coverage_given_answered": hits / int(ok.sum()),
        "coverage_given_answered_ci95": list(clopper_pearson(hits, int(ok.sum()))),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-cal", type=int, default=2000)
    parser.add_argument("--n-test", type=int, default=5000)
    parser.add_argument("--alpha", type=float, default=0.10)
    parser.add_argument("--convention", default="abstain_allowed", choices=list(CONVENTIONS))
    parser.add_argument("--repeats", type=int, default=200, help="fresh cal/test draws")
    parser.add_argument("--seed", type=int, default=20261008)
    parser.add_argument("--out", type=Path, default=None, help="result JSON (default: print only)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    rng = np.random.default_rng(args.seed)
    cal, test = simulate(args.n_cal, rng), simulate(args.n_test, rng)
    head = ConformalPoseHead.from_dict(calibrate(cal, args.alpha, args.convention))
    result = {
        "score": head.score_id,
        "convention": head.convention,
        "alpha": head.alpha,
        "n_cal": head.n_cal,
        "seed": args.seed,
        "quantile": head.quantile,
        "test": serve(head, test),
        "naive_gaussian": naive_gaussian(test, args.alpha),
        "repeated_draws": repeated_draws(
            args.alpha, args.convention, args.n_cal, args.n_test, args.repeats, rng
        ),
    }
    t, naive, rep = result["test"], result["naive_gaussian"], result["repeated_draws"]
    print(f"quantile {head.quantile:.3f} from {args.n_cal} calibration frames")
    print(
        f"coverage {t['coverage']:.4f} on {t['n_total']} test frames, answer rate "
        f"{t['answer_rate']:.3f}"
    )
    print(
        f"on answered frames: conformal {t['coverage_given_answered']:.4f}, "
        f"predicted covariance taken as Gaussian {naive['coverage_given_answered']:.4f}"
    )
    print(
        f"{rep['repeats']} fresh calibration and test draws: mean coverage "
        f"{rep['mean_coverage']:.4f} (nominal {1 - args.alpha:.2f})"
    )
    if args.out is not None:
        write_result_json(args.out, result)


if __name__ == "__main__":
    main()
