# NERVE-S — NERVE with a restoration-strength dial for 1x photo cleanup.
#
# NERVE itself is untouched (proven baseline); this wrapper adds an optional
# `strength` argument to forward: out = x + strength * res. The framework's
# strength conditioning (sr_model.py) then trains the full dial — strength 0
# reproduces the input, strength 1 the full cleanup — instead of the model
# learning only one point on it. Structurally identical to NERVE at strength 1.

from __future__ import annotations

import torch
from spandrel.util import store_hyperparameters
from torch import Tensor, nn
from torch.nn import functional as F  # noqa: N812

from traiNNer.utils.registry import ARCH_REGISTRY, SPANDREL_REGISTRY
from traiNNer.archs.nerve_arch import NerveBlock, _icnr_init


@store_hyperparameters()
class NerveStrength(nn.Module):
    """NERVE trunk with residual strength dial: out = x + strength * res."""

    hyperparameters = {}  # noqa: RUF012

    def __init__(
        self,
        *,
        in_ch: int = 3,
        out_ch: int = 3,
        dim: int = 64,
        n_blocks: int = 24,
        upscale: int = 1,
    ) -> None:
        super().__init__()
        if upscale != 1:
            raise ValueError("NerveStrength is 1x only")
        self.upscale = upscale

        self.stem = nn.Conv2d(in_ch, dim, 5, padding=2, bias=False)
        self.blocks = nn.Sequential(*[NerveBlock(dim) for _ in range(n_blocks)])
        head = nn.Conv2d(dim, out_ch * upscale**2, 3, padding=1, bias=False)
        self.upsampler = nn.Sequential(head, nn.PixelShuffle(upscale))
        _icnr_init(head, upscale)

    def forward(
        self, x: Tensor, strength: Tensor | None = None, thumb: Tensor | None = None
    ) -> Tensor:
        feat = self.stem(x)
        out = feat + self.blocks(feat)
        res = self.upsampler(out)
        if strength is None:
            strength = x.new_full((x.size(0), 1), 1.0)
        return x + strength.view(-1, 1, 1, 1) * res


@SPANDREL_REGISTRY.register()
@ARCH_REGISTRY.register()
def nerve_strength(
    scale: int = 1,
    *,
    in_ch: int = 3,
    out_ch: int = 3,
    dim: int = 64,
    n_blocks: int = 24,
) -> NerveStrength:
    return NerveStrength(
        in_ch=in_ch, out_ch=out_ch, dim=dim, n_blocks=n_blocks, upscale=scale
    )
