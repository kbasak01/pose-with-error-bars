"""Write `results/TABLES.md` from the JSON files in `results/`."""

from __future__ import annotations

import argparse
import math
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from poseconf.results import read_result

DOMAINS = ("synthetic", "lightbox", "sunlamp")
CONVENTIONS = ("abstain_allowed", "answer_required")
ALPHA = 0.1


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path, default=Path("results/TABLES.md"))
    return parser.parse_args(argv)


def num(x: float | None, digits: int) -> str:
    if x is None:
        return "-"
    return ("∞" if x > 0 else "-∞") if math.isinf(x) else f"{x:.{digits}f}"


def coverage(row: dict[str, Any], digits: int = 4) -> str:
    lo, hi = row["coverage_ci95"]
    return f"{num(row['coverage'], digits)} [{num(lo, digits)}, {num(hi, digits)}]"


def size(row: dict[str, Any], stat: str = "median") -> str:
    """Rotation radius x translation radius (% of range), or the largest keypoint radius."""
    block = row["set_size"]
    if block is None:
        return "-"
    if math.isinf(next(iter(block.values()))[stat]):
        return "unbounded"
    if "kp_px" in block:
        return f"{num(block['kp_px'][stat], 1)} px"
    rot = f"{num(block['rot_deg'][stat], 2)}°"
    if "trans_frac" in block:
        return f"{rot} x {num(100 * block['trans_frac'][stat], 2)}%"
    z, xy = (num(100 * block[key][stat], 2) for key in ("boresight_frac", "lateral_frac"))
    return f"{rot} x {z}% (z), {xy}% (xy)"


def table(header: Iterable[str], rows: Iterable[Iterable[str]]) -> list[str]:
    header = list(header)
    lines = [header, ["---"] * len(header), *rows]
    return ["| " + " | ".join(cells) + " |" for cells in lines] + [""]


def shift_tables(shift: dict[str, dict[str, Any]], true_box: list[dict[str, Any]]) -> list[str]:
    rows = [{"domain": d, **row} for d in DOMAINS for row in shift[d]["rows"]]
    at_alpha = [r for r in rows if r["alpha"] == ALPHA]
    header = ("score", "domain", "n", "answered", "coverage [95% CI]", "coverage if answered",
              "silent failures", "median set size")  # fmt: skip

    def cells(r: dict[str, Any], first: str) -> tuple[str, ...]:
        return (
            first, r["domain"], str(r["n_total"]), str(r["n_answered"]), coverage(r),
            num(r["coverage_given_answered"], 3), num(r["silent_failure_rate"], 3), size(r),
        )  # fmt: skip

    out = []
    for convention in CONVENTIONS:
        split = [r for r in at_alpha if r["arm"] == "split" and r["convention"] == convention]
        split.sort(key=lambda r: (r["score"], DOMAINS.index(r["domain"])))
        out += [f"## One synthetic quantile (`split`), `{convention}`", ""]
        out += table(header, (cells(r, r["score"]) for r in split))
    out += [
        "## True boxes instead of detector boxes (A1, `split`)",
        "",
        "The crops of all frames, calibration included, use the true box, so the HIL rows use a test "
        "label. From `run_shift_matrix.py` with `crop_source: gt_crop` and a separate `--out-dir`.",
        "",
    ]
    out += table(("convention", *header[1:]), (cells(r, f"`{r['convention']}`") for r in true_box))
    out += ["## Coverage at every α (`split`, `abstain_allowed`)", ""]
    alphas = sorted({r["alpha"] for r in rows})
    grid = {
        (r["score"], r["domain"], r["alpha"]): coverage(r, 3)
        for r in rows
        if r["arm"] == "split" and r["convention"] == "abstain_allowed"
    }
    out += table(
        ("score", "domain", *(f"α = {a}" for a in alphas)),
        (
            (s, d, *(grid[s, d, a] for a in alphas))
            for s, d in dict.fromkeys(key[:2] for key in sorted(grid, key=lambda k: k[0]))
        ),
    )
    for arm, title in (
        ("mondrian", "Quantiles per range and confidence bin (`mondrian`)"),
        ("weighted_unlabeled_target", "Weights from a domain classifier"),
    ):
        block = [r for r in at_alpha if r["arm"] == arm and r["convention"] == "abstain_allowed"]
        block.sort(key=lambda r: (r["score"], DOMAINS.index(r["domain"])))
        out += [f"## {title}, `abstain_allowed`", ""]
        out += table(header, (cells(r, r["score"]) for r in block))
    out += table(
        ("domain", "classifier AUC (5-fold)", "effective sample size", "largest weight"),
        (
            (d, f"{num(c['cv_auc_mean'], 4)} ± {num(c['cv_auc_sd'], 4)}",
             f"{num(c['ess_cal'], 2)} of {c['n_cal']}", num(c["max_normalised_weight_cal"], 3))
            for d, c in ((d, shift[d]["classifier"]) for d in DOMAINS[1:])
        ),
    )  # fmt: skip
    out += [
        "## Calibration on n labelled poolA frames (oracle), `abstain_allowed`",
        "",
        "Mean over 5 draws. The interval is the envelope of the per-draw 95% intervals. Coverage if "
        "answered and set size use the draws that answer. Under `answer_required` every set at "
        "α = 0.10 is infinite, because PnP fails on more than 10% of the target frames.",
        "",
    ]
    oracle = [
        r
        for r in at_alpha
        if r["arm"].startswith("oracle") and r["convention"] == "abstain_allowed"
    ]
    oracle.sort(key=lambda r: (r["score"], r["domain"], r["n_cal"]))
    out += table(
        ("score", "domain", "n labels", "coverage [envelope]", "min to max", "answer rate",
         "coverage if answered", "silent failures", "median set size"),
        (
            (r["score"], r["domain"], str(r["n_cal"]), coverage(r),
             f"{num(r['coverage_min'], 4)} to {num(r['coverage_max'], 4)}",
             num(r["answer_rate"], 3), num(r["coverage_given_answered"], 3),
             num(r["silent_failure_rate"], 3), size(r))
            for r in oracle
        ),
    )  # fmt: skip
    return out


def slice_tables(shift: dict[str, dict[str, Any]]) -> list[str]:
    out = ["## Coverage by slice (A1, `split`, `abstain_allowed`)", ""]
    names = {
        "gt_range_tertile": "true range, tertiles of val_tune, near to far",
        "confidence_quintile": "mean confidence, quintiles of val_tune, low to high",
        "gt_bbox_iou_bin": "IoU of the predicted and true box: below 0.5, 0.5 to 0.8, above 0.8",
    }
    for key, title in names.items():
        body = []
        for domain in DOMAINS:
            (row,) = [
                r
                for r in shift[domain]["rows"]
                if r.get("slices") and (r["score"], r["convention"]) == ("A1", "abstain_allowed")
            ]
            body.append(
                (
                    domain,
                    *(
                        f"{coverage(s, 3)}, answered {s['n_answered']}/{s['n_total']}"
                        for _, s in sorted(row["slices"][key].items())
                    ),
                )
            )
        width = max(len(cells) for cells in body)
        header = ("domain", *(f"bin {i}" for i in range(width - 1)))
        out += [title + ":", ""]
        out += table(header, ((*cells, *["-"] * (width - len(cells))) for cells in body))
    return out


def in_distribution(results: Path) -> list[str]:
    out = [
        "## Repeated splits of the synthetic calibration and test frames",
        "",
        "1,000 random re-splits, compared with the exact law of split conformal coverage. "
        "Degenerate cells have an infinite quantile because the PnP failure rate exceeds α.",
        "",
    ]
    body = []
    for name in ("level_a", "level_b", "level_c", "level_c_s2026"):
        rows = read_result(results / f"{name}.json")["rows"]
        count = Counter(r["resplits"]["law_check"] for r in rows)
        scores = ", ".join(sorted({r["score"] for r in rows}))
        if name == "level_c_s2026":
            scores += " (second variance head)"
        body.append((scores, *(str(count[v]) for v in ("consistent", "degenerate", "deviates"))))
    out += table(("scores", "consistent", "degenerate", "deviating"), body)
    out += ["## Variance head on synthetic val_test", ""]
    body = []
    first, second = (
        read_result(results / f"{name}.json")["head_quality"]["val_test"]
        for name in ("level_c", "level_c_s2026")
    )
    for label, block in (
        ("variance head, seed 1337", first["learned"]),
        ("variance head, seed 2026", second["learned"]),
        ("heatmap moments", first["heatmap_moment"]),
    ):
        body.append(
            (
                label,
                num(block["nll_mean"], 3),
                num(block["spearman_sigma_vs_error"], 3),
                num(block["coverage_1sigma"], 3),
                num(block["coverage_2sigma"], 3),
            )
        )
    out += table(
        ("covariance", "NLL (nats/keypoint)", "Spearman(sigma, error)", "in 1σ (Gaussian 0.393)",
         "in 2σ (Gaussian 0.865)"),
        body,
    )  # fmt: skip
    return out


def deployment(results: Path) -> list[str]:
    latency = read_result(results / "latency.json")
    parity = read_result(results / "onnx_parity.json")
    out = [
        "## Latency",
        "",
        f"{latency['gpu']}, {latency['warmup_iters']} warmup and {latency['timed_iters']} timed "
        f"iterations. The set and full-frame timings cycle over {latency['n_frames']} synthetic val_test "
        "frames.",
        "",
    ]
    stage = {
        (r["provider"], r["precision"], r["batch_size"], r["role"]): r
        for r in latency["keypoint_stage"]
    }
    out += table(
        ("keypoint network", "precision", "batch", "head off p50 / p99 (ms)",
         "head on p50 / p99 (ms)"),
        (
            (key[0].removesuffix("ExecutionProvider"), key[1], str(key[2]),
             *(f"{num(stage[*key, role]['p50_ms'], 3)} / {num(stage[*key, role]['p99_ms'], 3)}"
               for role in ("head_off", "head_on")))
            for key in dict.fromkeys(k[:3] for k in stage)
        ),
    )  # fmt: skip
    out += table(
        ("`ConformalPoseHead.predict` (CPU)", "p50 (ms)", "p99 (ms)"),
        (
            (name.removeprefix("predict_"), num(t["p50_ms"], 3), num(t["p99_ms"], 3))
            for name, t in latency["postprocess"].items()
        ),
    )
    stages = ("preprocess", "detect", "crop", "keypoints", "pnp", "postprocess", "uncertainty",
              "total")  # fmt: skip
    out += table(
        ("full frame, p50 / p99 (ms)", *stages),
        (
            (name.replace("_", " ", 1),
             *(f"{num(b[f'{s}_p50_ms'], 2)} / {num(b[f'{s}_p99_ms'], 2)}"
               if f"{s}_p50_ms" in b else "-" for s in stages))
            for name, b in latency["frame_budget"].items()
        ),
    )  # fmt: skip
    out += [
        "## ONNX Runtime (CUDA) against PyTorch",
        "",
        f"{parity['samples']} synthetic val_test crops (true boxes), TF32 off, largest differences.",
        "",
    ]
    out += table(
        ("graph", "Cholesky factor (crop px)", "covariance (px²)", "C1 radius (relative)",
         "coordinates (crop px)"),
        (
            (name, f"{b['cov_chol_px']['max']:.3g}", f"{b['cov_px2']['max']:.3g}",
             f"{b['c1_radius_relative']['max']:.3g}", f"{b['coords_px']['max']:.3g}")
            for name, b in parity["backends"].items()
        ),
    )  # fmt: skip
    return out


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    shift = {d: read_result(args.results / "shift" / f"{d}.json") for d in DOMAINS}
    true_box = read_result(args.results / "shift" / "true_box.json")["rows"]
    lines = [
        "# Tables",
        "",
        "Written by `scripts/make_tables.py`. α = 0.10 and predicted crops unless stated. "
        "Synthetic rows are val_test; lightbox and sunlamp rows are poolB. Translation radii are "
        "in % of the predicted range. Under `abstain_allowed` a frame without a pose counts as "
        "covered, so read coverage with the number of answered frames.",
        "",
        *shift_tables(shift, true_box),
        *slice_tables(shift),
        *in_distribution(args.results),
        *deployment(args.results),
    ]
    args.out.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
