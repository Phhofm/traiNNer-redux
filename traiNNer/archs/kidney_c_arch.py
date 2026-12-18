# Kidney-C — NERVE trunk + explicit photometric head ("C+D combination").
#
# Screening round 1 finding: NERVE's trunk had the best SSIM (0.808), the
# explicit photometric GlobalContext head had the best PSNR (27.04). This arch
# grafts the D head (scale-invariant per-channel stats -> bounded per-channel
# gain + scalar offset + FiLM) onto the proven NERVE trunk: the photometric
# correction is applied to the trunk input, the trunk cleans the residual
# detail, and the strength dial scales the TOTAL correction — so strength 0
# is the exact identity and strength 1 is full correction + cleanup, matching
# the framework's target blending (strength*GT + (1-strength)*LQ).

from __future__ import annotations

import torch
from torch import Tensor, nn

from traiNNer.utils.registry import ARCH_REGISTRY, SPANDREL_REGISTRY
from traiNNer.archs.nerve_arch import NerveBlock, _icnr_init
from traiNNer.archs.kidney_v2_arch import GlobalContext


class KidneyC(nn.Module):
    """NERVE trunk + GlobalContext explicit photometric head + strength dial."""

    def __init__(
        self,
        *,
        in_ch: int = 3,
        out_ch: int = 3,
        dim: int = 96,
        n_blocks: int = 16,
        gain_range: float = 0.5,
        gamma_range: float = 0.0,
    ) -> None:
        super().__init__()
        self.context = GlobalContext(
            dim, n_blocks, photometric="explicit", gain_range=gain_range,
            gamma_range=gamma_range,
        )
        self.stem = nn.Conv2d(in_ch, dim, 5, padding=2, bias=False)
        self.blocks = nn.ModuleList([NerveBlock(dim) for _ in range(n_blocks)])
        self.head = nn.Conv2d(dim, out_ch, 3, padding=1, bias=False)
        _icnr_init(self.head, 1)

    def forward(
        self, x: Tensor, strength: Tensor | None = None, thumb: Tensor | None = None
    ) -> Tensor:
        b = x.size(0)
        if strength is None:
            strength = x.new_full((b, 1), 1.0)
        gain, gamma, offset, film = self.context(x, strength)
        g = (x.clamp(1e-4, 1.0) ** gamma.view(b, 1, 1, 1)) * gain.view(b, 3, 1, 1) + offset.view(b, 1, 1, 1)
        feat = self.stem(g)
        for i, block in enumerate(self.blocks):
            feat = block(feat)
            scale = film[:, i, 0].view(b, 1, 1, 1)
            shift = film[:, i, 1].view(b, 1, 1, 1)
            feat = feat * (1.0 + scale) + shift
        res = self.head(feat)
        dial = strength.view(-1, 1, 1, 1)
        return x + dial * ((g - x) + res)


@SPANDREL_REGISTRY.register()
@ARCH_REGISTRY.register()
def kidneyc(
    scale: int = 1,
    *,
    in_ch: int = 3,
    out_ch: int = 3,
    dim: int = 96,
    n_blocks: int = 16,
    gain_range: float = 0.5,
    gamma_range: float = 0.0,
) -> KidneyC:
    if scale != 1:
        raise ValueError("KidneyC is 1x only")
    return KidneyC(
        in_ch=in_ch, out_ch=out_ch, dim=dim, n_blocks=n_blocks,
        gain_range=gain_range, gamma_range=gamma_range,
    )
