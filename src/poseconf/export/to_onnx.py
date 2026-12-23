"""Export wrapper of the keypoint network with the variance head."""

from __future__ import annotations

from torch import Tensor, nn

from poseconf.models.variance_head import VarianceKeypointNet, refine_weights

# Output names of the exported variance graph, in forward order.
VARIANCE_OUTPUTS = ("coords", "confidence", "cov_chol", "keypoint_empty")


class VarianceExportNet(nn.Module):
    """`VarianceKeypointNet` with the export signature: heatmaps dropped, empty mask added."""

    def __init__(self, net: VarianceKeypointNet) -> None:
        super().__init__()
        self.net = net

    def forward(self, images: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        coords, confidence, heatmaps, cov_chol = self.net(images)
        _, empty = refine_weights(heatmaps, self.net.base.head)
        return coords, confidence, cov_chol, empty
