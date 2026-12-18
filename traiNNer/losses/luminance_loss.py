"""Mean-luminance (exposure) loss — teaches the photometric head directly.

A plain Charbonnier learns global exposure only implicitly. With a wide
gain range (stylist models, ±3 EV) an explicit small-weight match of the
mean BT.601 luma stabilizes early training and anchors the dial at the
right overall brightness, while Charbonnier keeps the pixel detail.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from traiNNer.utils.registry import LOSS_REGISTRY


@LOSS_REGISTRY.register()
class LuminanceLoss(nn.Module):
    """|mean_luma(pred) - mean_luma(gt)|^1 (L1 on the global exposure).

    Args:
        loss_weight: overall loss weight (keep small, e.g. 0.05-0.1).
    """

    def __init__(self, loss_weight: float = 1.0) -> None:
        super().__init__()
        self.loss_weight = loss_weight

    def _mean_luma(self, x: Tensor) -> Tensor:
        # BT.601 luma in [0, 1], averaged over the whole batch/image
        r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
        return ((16.0 + 65.481 * r + 128.553 * g + 24.966 * b) / 255.0).mean()

    def forward(self, x: Tensor, gt: Tensor) -> Tensor:
        return self.loss_weight * (self._mean_luma(x) - self._mean_luma(gt)).abs()
