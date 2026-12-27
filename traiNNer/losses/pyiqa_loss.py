"""PyiqaLoss — wrap any differentiable pyiqa FR metric as a training loss.

pyiqa's `as_loss=True` mode returns a scalar differentiable in the target
(e.g. jld/jld_fast, DINOv2-S/14 Jacobian distances — chosen for the 2026-12
loss-screening arm). The metric is created on first construction; weights
are calibrated so the gradient norm lands in the same band as the existing
perceptual losses (jld_fast grad-norm 0.025 at w=1 vs convnext_nano 0.0285
at w=0.25, measured on random 192px pairs).
"""

import torch
from torch import Tensor, nn

from traiNNer.utils.registry import LOSS_REGISTRY


@LOSS_REGISTRY.register()
class PyiqaLoss(nn.Module):
    def __init__(self, loss_weight: float = 1.0, metric_name: str = "jld_fast") -> None:
        super().__init__()
        self.loss_weight = loss_weight
        import pyiqa

        self.metric = pyiqa.create_metric(metric_name, as_loss=True)

    def forward(self, pred: Tensor, target: Tensor) -> Tensor:
        # bf16 autocast NaN'd the DINOv2/Jacobian path at iter ~780
        # (S2 screening 2026-12-27); jld losses run fp32 unconditionally.
        with torch.autocast("cuda", enabled=False):
            return self.metric(pred.float(), target.float())
