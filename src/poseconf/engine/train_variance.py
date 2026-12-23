"""Beta-NLL training of the variance head on the frozen keypoint network."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from poseconf import baseline
from poseconf.engine.head_metrics import head_quality
from poseconf.models.variance_head import (
    HeadConfig,
    VarianceHead,
    VarianceKeypointNet,
    chol_to_cov,
    refine_weights,
)

_LOG_TWO_PI = math.log(2.0 * math.pi)
AMP_DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16}


def gaussian_nll(chol: Tensor, residual: Tensor) -> Tensor:
    """Per-keypoint 2-D Gaussian NLL (nats) from the lower Cholesky factor (l0, l1, l2)."""
    l0, l1, l2 = chol.unbind(-1)
    z0 = residual[..., 0] / l0
    z1 = (residual[..., 1] - l1 * z0) / l2
    log_det = 2.0 * (torch.log(l0) + torch.log(l2))
    return 0.5 * (z0 * z0 + z1 * z1 + log_det) + _LOG_TWO_PI


def beta_nll(chol: Tensor, residual: Tensor, beta: float) -> Tensor:
    """NLL weighted by stopgrad(det(cov)^(beta/2)) (Seitzer et al. 2022); beta = 0 is the NLL."""
    nll = gaussian_nll(chol, residual)
    if beta == 0.0:
        return nll
    return (chol[..., 0] * chol[..., 2]).detach().pow(beta) * nll


def masked_mean(values: Tensor, mask: Tensor) -> Tensor:
    """Mean over the (B, K) entries selected by `mask`."""
    weights = mask.to(values.dtype)
    return (values * weights).sum() / weights.sum().clamp_min(1.0)


@dataclass(frozen=True)
class EvalArrays:
    """One pass over an evaluation loader."""

    chol: NDArray[np.float64]
    residual: NDArray[np.float64]
    mask: NDArray[np.bool_]
    confidence: NDArray[np.float64]


def _autocast(device: torch.device, dtype: torch.dtype) -> Any:
    return torch.autocast(device_type=device.type, dtype=dtype, enabled=device.type == "cuda")


@torch.no_grad()
def collect(
    net: VarianceKeypointNet, loader: Iterable[dict[str, Any]], device: torch.device, amp: Any
) -> EvalArrays:
    """Cholesky factors and residuals (crop px); empty heatmap channels are masked out."""
    net.eval()
    parts: dict[str, list[Any]] = {key: [] for key in EvalArrays.__dataclass_fields__}
    for batch in loader:
        with _autocast(device, amp):
            coords, confidence, heatmaps, chol = net(batch["image"].to(device, non_blocking=True))
        _, empty = refine_weights(heatmaps, net.base.head)
        target = batch["keypoints"].to(device).float()
        parts["chol"].append(chol.double().cpu().numpy())
        parts["residual"].append((coords.float() - target).double().cpu().numpy())
        parts["mask"].append(batch["mask"].numpy() & ~empty.cpu().numpy())
        parts["confidence"].append(confidence.float().double().cpu().numpy())
    return EvalArrays(**{key: np.concatenate(value) for key, value in parts.items()})


def evaluate(arrays: EvalArrays) -> dict[str, Any]:
    """Selection metric (`nll`) and calibration diagnostics on one collected split."""
    chol = torch.from_numpy(arrays.chol)
    nll = masked_mean(
        gaussian_nll(chol, torch.from_numpy(arrays.residual)), torch.from_numpy(arrays.mask)
    )
    quality = head_quality(
        chol_to_cov(chol).numpy(), arrays.residual, arrays.mask, confidence=arrays.confidence
    )
    return {
        "nll": float(nll),
        "coverage_1sigma": quality["coverage_1sigma"],
        "coverage_2sigma": quality["coverage_2sigma"],
        "spearman_sigma_vs_error": quality["spearman_sigma_vs_error"],
    }


def _step(
    net: VarianceKeypointNet,
    batch: dict[str, Any],
    optimiser: torch.optim.Optimizer,
    *,
    device: torch.device,
    amp: Any,
    beta: float,
    grad_clip: float,
) -> tuple[float, float]:
    """One optimiser step; returns the masked mean beta-NLL and NLL."""
    images = batch["image"].to(device, non_blocking=True)
    target = batch["keypoints"].to(device, non_blocking=True).float()
    mask = batch["mask"].to(device, non_blocking=True)
    with _autocast(device, amp):
        coords, _, _, chol = net(images)
    residual = coords.float() - target
    loss = masked_mean(beta_nll(chol, residual, beta), mask)
    optimiser.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.head.parameters(), grad_clip)
    optimiser.step()
    with torch.no_grad():
        plain = masked_mean(gaussian_nll(chol.detach(), residual), mask)
    return float(loss.detach()), float(plain)


def train_head(
    net: VarianceKeypointNet,
    train_loader: Any,
    val_loader: Any,
    *,
    config: dict[str, Any],
    device: torch.device,
    out_dir: Path,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Train the head and keep the epoch with the lowest `val_tune` NLL in `best.pt`."""
    train_cfg = config["train"]
    amp = AMP_DTYPES[train_cfg["amp_dtype"]]
    epochs = int(train_cfg["epochs"])
    optimiser = torch.optim.AdamW(
        net.head.parameters(),
        lr=float(train_cfg["lr"]),
        weight_decay=float(train_cfg["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.ExponentialLR(
        optimiser, gamma=float(train_cfg["lr_gamma"])
    )
    best_nll, best_epoch, history = math.inf, -1, []
    for epoch in range(1, epochs + 1):
        net.train()
        sums = np.zeros(2)
        steps = 0
        for batch in train_loader:
            losses = _step(
                net,
                batch,
                optimiser,
                device=device,
                amp=amp,
                beta=float(config["loss"]["beta"]),
                grad_clip=float(train_cfg["grad_clip"]),
            )
            if not all(math.isfinite(value) for value in losses):
                raise FloatingPointError(f"non-finite loss at epoch {epoch} step {steps}")
            sums += losses
            steps += 1
        lr = optimiser.param_groups[0]["lr"]
        scheduler.step()

        val = evaluate(collect(net, val_loader, device, amp))
        record = {
            "epoch": epoch,
            "lr": lr,
            "train_beta_nll": sums[0] / steps,
            "train_nll": sums[1] / steps,
            "val_tune": val,
        }
        history.append(record)
        with (out_dir / "metrics.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        state = {
            "head": net.head.state_dict(),
            "head_config": config["head"],
            "keypoint_run": config["keypoint_run"],
            "run_name": config["run_name"],
            "epoch": epoch,
            "val_tune_nll": val["nll"],
        }
        torch.save(state, out_dir / "last.pt")
        improved = val["nll"] < best_nll
        if improved:
            best_nll, best_epoch = val["nll"], epoch
            torch.save(state, out_dir / "best.pt")
        log(
            f"epoch {epoch}/{epochs}: train NLL {record['train_nll']:.4f} | "
            f"val_tune NLL {val['nll']:.4f} {'*' if improved else ''}"
        )
    return {"best_epoch": best_epoch, "best_val_tune_nll": best_nll, "history": history}


def load_variance_net(
    checkpoint: Path, *, paths: baseline.LocalPaths, device: torch.device
) -> tuple[VarianceKeypointNet, dict[str, Any]]:
    """The keypoint network with a trained head, and the checkpoint's metadata."""
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = baseline.load_keypoint_model(state["keypoint_run"], paths=paths)
    head = VarianceHead(HeadConfig.from_dict(state["head_config"]))
    head.load_state_dict(state.pop("head"))
    return VarianceKeypointNet(model, head).to(device).eval(), state
