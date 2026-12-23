"""Variance head: a 2x2 covariance per keypoint, read from the frozen keypoint network."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn

# Parameters predicted per keypoint: log sx, log sy, atanh rho.
PARAMS_PER_KEYPOINT = 3


@dataclass(frozen=True)
class HeadConfig:
    """Architecture and output clamps, from the `head` block of `configs/variance_head.yaml`."""

    in_channels: int
    hidden_channels: int
    num_keypoints: int
    sigma_min: float
    sigma_max: float
    rho_max: float
    sigma_init: float

    def __post_init__(self) -> None:
        if not 0.0 < self.sigma_min < self.sigma_init < self.sigma_max:
            raise ValueError("need 0 < sigma_min < sigma_init < sigma_max")
        if not 0.0 < self.rho_max < 1.0:
            raise ValueError("rho_max must lie in (0, 1)")

    @classmethod
    def from_dict(cls, block: dict[str, Any]) -> HeadConfig:
        """Build from the config's `head` block."""
        return cls(
            in_channels=int(block["in_channels"]),
            hidden_channels=int(block["hidden_channels"]),
            num_keypoints=int(block["num_keypoints"]),
            sigma_min=float(block["sigma_min"]),
            sigma_max=float(block["sigma_max"]),
            rho_max=float(block["rho_max"]),
            sigma_init=float(block["sigma_init"]),
        )


def refine_weights(heatmaps: Tensor, head: Any) -> tuple[Tensor, Tensor]:
    """The normalised window the soft-argmax takes its coordinate from, and the empty channels."""
    maps = heatmaps.detach().float()
    height, width = maps.shape[-2:]
    xs = torch.arange(width, dtype=maps.dtype, device=maps.device)
    ys = torch.arange(height, dtype=maps.dtype, device=maps.device)
    rectified = torch.relu(maps)
    locate = head._centroid(rectified.pow(head.locate_exponent), xs, ys)
    two_sigma_squared = 2.0 * head.window_sigma * head.window_sigma
    offset_x = xs.view(1, 1, 1, width) - locate[..., 0].unsqueeze(-1).unsqueeze(-1)
    offset_y = ys.view(1, 1, height, 1) - locate[..., 1].unsqueeze(-1).unsqueeze(-1)
    window = torch.exp(-(offset_x * offset_x + offset_y * offset_y) / two_sigma_squared)
    weights = rectified.pow(head.refine_exponent) * window
    mass = weights.sum(dim=(-2, -1), keepdim=True)
    probability = weights / mass.clamp_min(torch.finfo(weights.dtype).tiny)
    return probability, mass.squeeze(-1).squeeze(-1) == 0


def chol_to_cov(chol: Tensor) -> Tensor:
    """(..., 3) lower Cholesky factors to (..., 2, 2) covariances L L^T."""
    l0, l1, l2 = chol.unbind(-1)
    cxx = l0 * l0
    cxy = l0 * l1
    cyy = l1 * l1 + l2 * l2
    return torch.stack((torch.stack((cxx, cxy), -1), torch.stack((cxy, cyy), -1)), -2)


class VarianceHead(nn.Module):
    """3x3 conv, ReLU, 1x1 conv to per-pixel `(log sx, log sy, atanh rho)`, heatmap-weighted."""

    def __init__(self, config: HeadConfig) -> None:
        super().__init__()
        self.config = config
        k = config.num_keypoints
        self.conv = nn.Conv2d(config.in_channels, config.hidden_channels, 3, padding=1)
        self.relu = nn.ReLU()
        self.out = nn.Conv2d(config.hidden_channels, PARAMS_PER_KEYPOINT * k, 1)
        # Zero weights and this bias start every sigma at sigma_init.
        nn.init.zeros_(self.out.weight)
        bias = torch.zeros(k, PARAMS_PER_KEYPOINT)
        bias[:, 0] = bias[:, 1] = math.log(config.sigma_init)
        with torch.no_grad():
            self.out.bias.copy_(bias.reshape(-1))
        self.log_sigma_min = math.log(config.sigma_min)
        self.log_sigma_max = math.log(config.sigma_max)

    def forward(self, features: Tensor, heatmaps: Tensor, soft_argmax: Any) -> Tensor:
        """Predict each keypoint's Cholesky factor."""
        batch, _, height, width = features.shape
        k = self.config.num_keypoints
        raw = self.out(self.relu(self.conv(features))).float()
        raw = raw.view(batch, k, PARAMS_PER_KEYPOINT, height, width)
        probability, _ = refine_weights(heatmaps, soft_argmax)
        params = (raw * probability.unsqueeze(2)).sum(dim=(-2, -1))
        log_sx = params[..., 0].clamp(self.log_sigma_min, self.log_sigma_max)
        log_sy = params[..., 1].clamp(self.log_sigma_min, self.log_sigma_max)
        rho = torch.tanh(params[..., 2]).clamp(-self.config.rho_max, self.config.rho_max)
        sx, sy = torch.exp(log_sx), torch.exp(log_sy)
        return torch.stack((sx, rho * sy, sy * torch.sqrt(1.0 - rho * rho)), dim=-1)


class VarianceKeypointNet(nn.Module):
    """The frozen keypoint network plus a `VarianceHead`; its own outputs are unchanged."""

    def __init__(self, base_model: nn.Module, head: VarianceHead) -> None:
        super().__init__()
        final = base_model.decoder[-1]
        if not isinstance(final, nn.Conv2d) or final.kernel_size != (1, 1):
            raise TypeError(f"expected KeypointNet.decoder to end in a 1x1 Conv2d, got {final}")
        if final.out_channels != head.config.num_keypoints:
            raise ValueError("head and keypoint network disagree on the number of keypoints")
        self.base = base_model
        self.head = head
        for parameter in self.base.parameters():
            parameter.requires_grad_(False)
        self.base.eval()

    def train(self, mode: bool = True) -> VarianceKeypointNet:
        """Set the head's mode; the trunk stays in eval mode (frozen BatchNorm statistics)."""
        super().train(mode)
        self.base.eval()
        return self

    def forward(self, images: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Returns coords, confidence, heatmaps and one Cholesky factor per keypoint."""
        captured: list[Tensor] = []

        def on_final_conv(_module: nn.Module, inputs: tuple[Tensor, ...]) -> None:
            captured.append(inputs[0])

        handle = self.base.decoder[-1].register_forward_pre_hook(on_final_conv)
        try:
            with torch.no_grad():
                coords, confidence, heatmaps = self.base(images)
        finally:
            handle.remove()
        cov_chol = self.head(captured[0].detach(), heatmaps.detach(), self.base.head)
        return coords, confidence, heatmaps, cov_chol
