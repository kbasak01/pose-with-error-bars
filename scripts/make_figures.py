"""Figures from `results/shift/`. `domain_tour` also needs SPEED+ and the prediction dumps."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from PIL import Image  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

from poseconf.baseline import (  # noqa: E402
    local_paths,
    pose_quaternion_order,
    projection_geometry,
    wireframe_edges,
)
from poseconf.conformal.propagate import project  # noqa: E402
from poseconf.conformal.scores import score_a1  # noqa: E402
from poseconf.conformal.so3 import quat_to_matrix  # noqa: E402
from poseconf.data.dump import dump_file, load_dump, load_dump_labels  # noqa: E402
from poseconf.data.splits import load_split  # noqa: E402
from poseconf.engine.level_b import KeypointFrames, join_dump  # noqa: E402
from poseconf.results import read_result  # noqa: E402

DOMAINS = {
    "synthetic": "synthetic val_test",
    "lightbox": "lightbox poolB",
    "sunlamp": "sunlamp poolB",
}
COLOURS = ("#2a78d6", "#eb6834")
MARKERS = ("o", "s")
TEXT, TEXT_2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
NO_POSE, MISSED = "#b9b8b1", "#eda100"
OUTCOMES = ("covered", "no_pose", "missed")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--figure",
        nargs="+",
        choices=list(FIGURES),
        default=[f for f in FIGURES if f != "domain_tour"],
    )
    parser.add_argument("--shift-dir", type=Path, default=Path("results/shift"))
    parser.add_argument("--out-dir", type=Path, default=Path("assets"))
    parser.add_argument("--config", type=Path, default=Path("configs/conformal.yaml"))
    parser.add_argument("--paths", type=Path, default=Path("configs/paths.local.yaml"))
    parser.add_argument("--seed", type=int, default=1337)
    return parser.parse_args(argv)


def pick(args: argparse.Namespace, domain: str, **want) -> list[dict]:
    """Rows of one domain's result file that match `want`."""
    rows = read_result(args.shift_dir / f"{domain}.json")["rows"]
    return [r for r in rows if all(r[k] == v for k, v in want.items())]


def light_figure(nrows: int, ncols: int, size: tuple[float, float]):
    fig, axes = plt.subplots(nrows, ncols, figsize=size, squeeze=False)
    fig.patch.set_facecolor(SURFACE)
    for ax in axes.ravel():
        ax.set_facecolor(SURFACE)
        ax.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(TEXT_2)
        ax.tick_params(colors=TEXT_2, labelsize=8.5)
    return fig, axes


def save(fig: plt.Figure, args: argparse.Namespace, name: str) -> Path:
    args.out_dir.mkdir(parents=True, exist_ok=True)
    path = args.out_dir / name
    fig.savefig(path, dpi=130, facecolor=fig.get_facecolor(), metadata={"Software": None})
    plt.close(fig)
    return path


def outcome_counts(row: dict) -> dict[str, int]:
    """Frames answered and covered, without a pose, and answered and missed."""
    no_pose = row["n_total"] - row["n_answered"]
    missed = round(row["silent_failure_rate"] * row["n_total"])
    return {"covered": row["n_answered"] - missed, "no_pose": no_pose, "missed": missed}


def headline(args: argparse.Namespace) -> Path:
    """Every evaluated frame by outcome: A1, one synthetic quantile, alpha = 0.10."""
    fig, axes = light_figure(2, 1, (11.0, 6.4))
    colours = {"covered": COLOURS[0], "no_pose": NO_POSE, "missed": MISSED}
    titles = {
        "abstain_allowed": "abstain_allowed: no pose is an abstention and counts as covered",
        "answer_required": "answer_required: no pose is a miss",
    }
    for ax, (convention, title) in zip(axes[:, 0], titles.items(), strict=True):
        labels = []
        for d, (domain, label) in enumerate(DOMAINS.items()):
            (row,) = pick(args, domain, score="A1", arm="split", alpha=0.1, convention=convention)
            y, left = len(DOMAINS) - 1 - d, 0.0
            for name, count in outcome_counts(row).items():
                width = count / row["n_total"]
                hatch = "///" if name == "missed" else None
                ax.barh(y, width, left=left, height=0.62, color=colours[name], hatch=hatch,
                        edgecolor=SURFACE, linewidth=2)  # fmt: skip
                if width >= 0.05:
                    ink = "#ffffff" if name == "covered" else TEXT
                    ax.text(left + width / 2, y, f"{width:.3f}", ha="center", va="center",
                            fontsize=8.5, color=ink, zorder=6,
                            bbox={"facecolor": colours[name], "edgecolor": "none", "pad": 1.5})  # fmt: skip
                left += width
            cov, (lo, hi) = row["coverage"], row["coverage_ci95"]
            ax.errorbar(cov, y + 0.42, xerr=[[cov - lo], [hi - cov]], fmt="v", color=TEXT,
                        markersize=7, elinewidth=1.4, capsize=3, zorder=5)  # fmt: skip
            ax.text(1.015, y, f"coverage {cov:.3f}\n[{lo:.3f}, {hi:.3f}]", va="center",
                    fontsize=8.5, color=TEXT, transform=ax.get_yaxis_transform())  # fmt: skip
            labels.append(f"{label}\nn = {row['n_total']:,}, answer rate {row['answer_rate']:.3f}")
        ax.axvline(0.9, color=TEXT, linestyle="--", linewidth=1.1, zorder=4)
        ax.set_yticks(range(len(DOMAINS)), labels[::-1], color=TEXT, fontsize=9)
        ax.set_xlim(0, 1)
        ax.set_ylim(-0.5, len(DOMAINS) - 0.2)
        ax.grid(False)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.set_title(title, fontsize=10, loc="left", color=TEXT)
    axes[-1, 0].set_xlabel("fraction of evaluated frames", color=TEXT)
    handles = [
        Patch(facecolor=COLOURS[0], label="true pose in the set"),
        Patch(facecolor=NO_POSE, label="no pose (PnP failed)"),
        Patch(facecolor=MISSED, hatch="///", edgecolor=SURFACE,
              label="true pose outside the set (silent failure)"),
        Line2D([], [], marker="v", color=TEXT, linestyle="", markersize=7,
               label="coverage, 95% Clopper-Pearson interval"),
        Line2D([], [], color=TEXT, linestyle="--", label="nominal 0.90"),
    ]  # fmt: skip
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=8.5)
    fig.subplots_adjust(left=0.2, right=0.87, top=0.95, bottom=0.18, hspace=0.42)
    return save(fig, args, "headline_outcomes.png")


def few_label_recovery(args: argparse.Namespace) -> Path:
    """Coverage and rotation radius against the number of labelled poolA calibration frames."""
    fig, axes = light_figure(2, 2, (12.0, 7.2))
    for column, domain in enumerate(("lightbox", "sunlamp")):
        top, bottom = axes[:, column]
        for i, score in enumerate(("A1", "C2")):
            rows = pick(args, domain, score=score, convention="abstain_allowed", alpha=0.1)
            (split,) = [r for r in rows if r["arm"] == "split"]
            oracle = [r for r in rows if r["arm"].startswith("oracle")]
            n = [r["n_cal"] for r in oracle]
            style = {"color": COLOURS[i], "linewidth": 2, "marker": MARKERS[i], "markersize": 7,
                     "markeredgecolor": SURFACE}  # fmt: skip
            top.fill_between(n, [r["coverage_min"] for r in oracle],
                             [r["coverage_max"] for r in oracle], color=COLOURS[i], alpha=0.18,
                             linewidth=0)  # fmt: skip
            top.plot(n, [r["coverage"] for r in oracle], **style,
                     label=f"{score}, n poolA labels: mean and range of 5 draws")  # fmt: skip
            top.axhline(split["coverage"], color=COLOURS[i], linestyle=":", linewidth=1.6,
                        label=f"{score}, synthetic calibration ({split['coverage']:.3f})")  # fmt: skip
            radius = [r["set_size"]["rot_deg"]["median"] if r["set_size"] else np.nan
                      for r in oracle]  # fmt: skip
            bottom.plot(n, radius, **style, label=f"{score}, n poolA labels")
            bottom.axhline(split["set_size"]["rot_deg"]["median"], color=COLOURS[i],
                           linestyle=":", linewidth=1.6, label=f"{score}, synthetic calibration")  # fmt: skip
            if score == "A1":
                for r in oracle:
                    top.text(r["n_cal"], 0.03, f"answers\n{r['answer_rate']:.3f}", ha="center",
                             fontsize=7.5, color=TEXT_2,
                             transform=top.get_xaxis_transform())  # fmt: skip
        top.axhline(0.9, color=TEXT_2, linestyle="--", linewidth=1.0)
        top.set_title(f"{DOMAINS[domain]} (n = {split['n_total']:,})", fontsize=10.5, color=TEXT)
        top.set_ylim(0.6, 1.0)
        bottom.set_xlabel("labelled poolA frames used for calibration", color=TEXT)
        for ax, anchor, loc in ((top, (1.0, 0.13), "lower right"), (bottom, None, "upper right")):
            ax.set_xscale("log")
            ax.set_xticks(n, [str(value) for value in n])
            ax.legend(frameon=False, fontsize=7.8, loc=loc, bbox_to_anchor=anchor)
    axes[0, 0].set_ylabel("measured coverage", color=TEXT)
    axes[1, 0].set_ylabel("median rotation radius (deg)", color=TEXT)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.95, bottom=0.08, hspace=0.18, wspace=0.12)
    return save(fig, args, "few_label_recovery.png")


# --- domain tour (GIF on SPEED+ images)

DARK, LIGHT_TEXT, LIGHT_TEXT_2 = "#1a1a19", "#ffffff", "#c3c2b7"
SET_COLOUR, TRUTH_COLOUR = "#3987e5", "#d95926"
DARK_NO_POSE, DARK_MISSED = "#6f6e69", "#c98500"
FRAMES_PER_DOMAIN = 6
BOUNDARY_POSES = 24
FRAME_MS = 2200
STAMPS = {
    "covered": ("✓ COVERED", "answered; the true pose is inside the set"),
    "missed": ("✗ MISSED: silent failure", "answered; the true pose is outside the set"),
    "no_pose": ("○ NO POSE: abstained", "PnP failed: no estimate, no set"),
}


def allocate(counts: dict[str, int], total: int) -> dict[str, int]:
    """Frames per outcome in proportion to `counts` (largest remainder), at least one each."""
    present = [k for k in OUTCOMES if counts[k] > 0]
    spare = total - len(present)
    exact = {k: spare * counts[k] / sum(counts.values()) for k in present}
    alloc = {k: 1 + int(exact[k]) for k in present}
    by_remainder = sorted(present, key=lambda k: exact[k] - int(exact[k]), reverse=True)
    for k in by_remainder[: total - sum(alloc.values())]:
        alloc[k] += 1
    return alloc


def draw_wireframe(ax: plt.Axes, points: np.ndarray, visible: np.ndarray, **style) -> None:
    for a, b in wireframe_edges():
        if visible[a] and visible[b]:
            ax.plot(*np.stack([points[a], points[b]]).T, **style)


def boundary_poses(
    rotation: np.ndarray, t: np.ndarray, r_rot: float, r_t: float, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Random poses on the set boundary: angle r_rot (rad) and offset r_t (m) from the estimate."""
    rng = np.random.default_rng(seed)
    axes, dirs = rng.normal(size=(BOUNDARY_POSES, 3)), rng.normal(size=(BOUNDARY_POSES, 3))
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    return Rotation.from_rotvec(axes * r_rot).as_matrix() @ rotation, t + dirs * r_t


def draw_frame(
    ax: plt.Axes, image: np.ndarray, box: np.ndarray, kp: KeypointFrames, i: int, geometry, order,
    *, r_rot: float, c_trans: float, seed: int,
) -> None:  # fmt: skip
    """Image crop with the estimate, poses on the set boundary (blue) and the true pose (orange)."""
    ax.imshow(image, cmap="gray", vmin=0, vmax=255)
    x0, y0, x1, y1 = box
    half = 0.65 * max(x1 - x0, y1 - y0)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    ax.set(xlim=(cx - half, cx + half), ylim=(cy + half, cy - half), xticks=[], yticks=[])
    ax.spines[:].set_edgecolor(LIGHT_TEXT_2)
    if kp.valid[i]:
        rotation = quat_to_matrix(kp.q_hat[i][None], order)
        r_t = c_trans * float(np.linalg.norm(kp.t_hat[i]))
        poses = boundary_poses(rotation[0], kp.t_hat[i], r_rot, r_t, seed)
        for points, visible in zip(*project(*poses, geometry), strict=True):
            draw_wireframe(ax, points, visible, color=SET_COLOUR, linewidth=0.7, alpha=0.4)
        points, visible = project(rotation, kp.t_hat[i][None], geometry)
        draw_wireframe(ax, points[0], visible[0], color=SET_COLOUR, linewidth=1.8)
    points, visible = project(quat_to_matrix(kp.q_gt[i][None], order), kp.t_gt[i][None], geometry)
    draw_wireframe(ax, points[0], visible[0], color=TRUTH_COLOUR, linewidth=1.4, linestyle="--")


def outcome_bar(ax: plt.Axes, counts: dict[str, int], n: int, highlight: str) -> None:
    """All frames of a domain by outcome, with the shown frame's outcome opaque."""
    colours = {"covered": SET_COLOUR, "no_pose": DARK_NO_POSE, "missed": DARK_MISSED}
    left = 0.0
    for name in OUTCOMES:
        width = counts[name] / n
        ax.barh(0, width, left=left, height=0.8, color=colours[name], edgecolor=DARK, linewidth=2,
                hatch="///" if name == "missed" else None,
                alpha=1.0 if name == highlight else 0.35)  # fmt: skip
        if width >= 0.08:
            ax.text(left + width / 2, 0, f"{width:.2f}", ha="center", va="center", fontsize=8,
                    color=LIGHT_TEXT)  # fmt: skip
        left += width
    ax.axvline(0.9, color=LIGHT_TEXT, linestyle="--", linewidth=1.0)
    ax.set(xlim=(0, 1), ylim=(-0.5, 0.5), xticks=[], yticks=[], facecolor=DARK)
    ax.spines[:].set_visible(False)


def domain_tour(args: argparse.Namespace) -> Path:
    """GIF of the synthetic-calibrated A1 set on seeded frames of the three domains."""
    run = yaml.safe_load(args.config.read_text("utf-8"))["run"]
    fit = read_result(args.shift_dir / "fit.json")["level_a"]
    c_r, c_t = fit["c_R_rad"], fit["c_t"]
    paths = local_paths(args.paths)
    geometry, order = projection_geometry(run, paths=paths), pose_quaternion_order(run)
    images = []
    for d, (domain, label) in enumerate(DOMAINS.items()):
        (row,) = pick(
            args, domain, score="A1", arm="split", alpha=0.1, convention="abstain_allowed"
        )
        q, counts, (lo, hi) = row["quantile"], outcome_counts(row), row["coverage_ci95"]
        subset, pool = ("val_test", "all") if domain == "synthetic" else ("poolB", "poolB")
        dump, _ = load_dump(dump_file(paths.dumps_root, run, domain, "predicted_crop"))
        labels, _ = load_dump_labels(paths.dumps_root, run, domain, pool, tag=None)
        kp = join_dump(dump, labels, load_split(f"{domain}_{subset}"), geometry, order)
        used_box = dict(zip(dump["filename"], dump["bbox_used"], strict=True))
        true_box = dict(zip(labels["filename"], labels["bbox_gt"], strict=True))
        scores = score_a1(kp.q_hat, kp.t_hat, kp.q_gt, kp.t_gt, kp.valid, c_R=c_r, c_t=c_t,
                          convention="abstain_allowed")  # fmt: skip
        outcome = np.where(~kp.valid, "no_pose", np.where(scores <= q, "covered", "missed"))
        note = (
            "the marginal ≥ 0.90 guarantee applies (exchangeable with val_cal)"
            if domain == "synthetic"
            else "HIL: measured, not guaranteed"
        )
        rng = np.random.default_rng(args.seed + d)
        picks = [
            (name, int(i))
            for name, size in allocate(counts, FRAMES_PER_DOMAIN).items()
            for i in np.sort(rng.choice(np.flatnonzero(outcome == name), size, replace=False))
        ]
        for name, i in picks:
            file = str(kp.filenames[i])
            boxes = np.array([b for b in (true_box[file], used_box[file]) if np.isfinite(b).all()])
            box = np.r_[boxes[:, :2].min(axis=0), boxes[:, 2:].max(axis=0)]
            image = cv2.imread(
                str(paths.speedplus_root / domain / "images" / file), cv2.IMREAD_GRAYSCALE
            )
            fig = plt.figure(figsize=(11.0, 6.0), facecolor=DARK)
            draw_frame(fig.add_axes((0.01, 0.1, 0.5, 0.82), facecolor=DARK), image, box, kp, i,
                       geometry, order, r_rot=q * c_r, c_trans=q * c_t, seed=args.seed + i)  # fmt: skip
            outcome_bar(fig.add_axes((0.54, 0.43, 0.42, 0.06)), counts, row["n_total"], name)
            title, detail = STAMPS[name]
            number = len(images) + 1
            texts = [
                (0.54, 0.86, label, 17, LIGHT_TEXT),
                (0.54, 0.79, file, 10, LIGHT_TEXT_2),
                (0.54, 0.69, title, 16, DARK_MISSED if name == "missed" else LIGHT_TEXT),
                (0.54, 0.64, detail, 10, LIGHT_TEXT_2),
                (0.54, 0.51, "Over all frames of this domain (A1, split, α = 0.10, "
                 "abstain_allowed):", 9.5, LIGHT_TEXT),
                (0.54, 0.38, f"coverage {row['coverage']:.3f} [{lo:.3f}, {hi:.3f}] · "
                 f"n = {row['n_total']:,} · answer rate {row['answer_rate']:.3f}", 9.5, LIGHT_TEXT),
                (0.54, 0.1, f"Seeded frames: {FRAMES_PER_DOMAIN} per domain, split across outcomes "
                 "in proportion to the\nmeasured rates (at least one each). Not a coverage "
                 f"sample.   {number}/{FRAMES_PER_DOMAIN * len(DOMAINS)}", 8, LIGHT_TEXT_2),
                (0.01, 0.03, f"{run}, predicted_crop · SPEED+ imagery, CC BY-NC-SA 4.0 "
                 "(Park et al. 2022)", 8, LIGHT_TEXT_2),
            ]  # fmt: skip
            if name != "no_pose":
                score = f"A1 score {scores[i]:.2f}  vs  q = {q:.2f}"
                texts.append((0.54, 0.59, score, 10, LIGHT_TEXT_2))
            for x, y, text, size, colour in texts:
                weight = "bold" if size >= 16 else "normal"
                fig.text(x, y, text, fontsize=size, color=colour, weight=weight)
            fig.text(0.54, 0.34, f"silent-failure rate {row['silent_failure_rate']:.3f}\n{note}",
                     fontsize=9, color=LIGHT_TEXT_2, va="top")  # fmt: skip
            fig.text(0.54, 0.25,
                     "blue = estimate + set boundary (one synthetic q, every domain)\n"
                     "orange dashed = true pose   ·   bar: covered | no pose | missed (hatched)\n"
                     "dashed line = nominal 0.90",
                     fontsize=8.5, color=LIGHT_TEXT_2, va="top")  # fmt: skip
            fig.set_dpi(90)
            fig.canvas.draw()
            frame = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
            images.append(frame.quantize(colors=96, dither=Image.Dither.NONE))
            plt.close(fig)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / "domain_tour.gif"
    images[0].save(out, save_all=True, append_images=images[1:], duration=FRAME_MS, loop=0,
                   optimize=True)  # fmt: skip
    return out


FIGURES = {
    "headline": headline,
    "few_label_recovery": few_label_recovery,
    "domain_tour": domain_tour,
}


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    for name in args.figure:
        print(f"wrote {FIGURES[name](args)}")


if __name__ == "__main__":
    main()
