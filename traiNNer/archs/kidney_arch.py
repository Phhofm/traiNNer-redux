from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from traiNNer.utils.registry import ARCH_REGISTRY


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))

    def forward(self, x: Tensor) -> Tensor:
        norm_x = x.norm(2, dim=1, keepdim=True)
        d_x = x.size(1)
        rms_x = norm_x * (d_x**-0.5)
        x_normed = x / (rms_x + self.eps)
        return self.weight[..., None, None] * x_normed + self.bias[..., None, None]


class Conv3XC(nn.Module):
    def __init__(self, c_in: int, c_out: int, gain: int = 2, bias: bool = True) -> None:
        super().__init__()
        self.sk = nn.Conv2d(c_in, c_out, 1, padding=0, bias=bias)
        hidden = c_out * gain
        self.conv = nn.Sequential(
            nn.Conv2d(c_in, hidden, 1, padding=0, bias=bias),
            nn.Conv2d(hidden, hidden, 3, padding=0, bias=bias),
            nn.Conv2d(hidden, c_out, 1, padding=0, bias=bias),
        )
        self.eval_conv = nn.Conv2d(c_in, c_out, 3, padding=1, bias=bias)
        self.fused = False
        self._init()

    def _init(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def fuse(self) -> None:
        w1 = self.conv[0].weight.data.detach().clone()
        b1 = self.conv[0].bias.data.detach().clone() if self.conv[0].bias is not None else None
        w2 = self.conv[1].weight.data.detach().clone()
        b2 = self.conv[1].bias.data.detach().clone() if self.conv[1].bias is not None else None
        w3 = self.conv[2].weight.data.detach().clone()
        b3 = self.conv[2].bias.data.detach().clone() if self.conv[2].bias is not None else None

        w = F.conv2d(w1.flip(2, 3).permute(1, 0, 2, 3), w2, padding=2, stride=1)
        w = w.flip(2, 3).permute(1, 0, 2, 3)
        w = F.conv2d(w.flip(2, 3).permute(1, 0, 2, 3), w3, padding=0, stride=1)
        w = w.flip(2, 3).permute(1, 0, 2, 3)

        sk_w = F.pad(self.sk.weight.data.detach().clone(), [1, 1, 1, 1])
        w = w + sk_w

        if b1 is not None and b2 is not None:
            b = (w2 * b1.reshape(1, -1, 1, 1)).sum((1, 2, 3)) + b2
            b = (w3 * b.reshape(1, -1, 1, 1)).sum((1, 2, 3)) + b3
            sk_b = self.sk.bias.data.detach().clone()
            b = b + sk_b
        else:
            b = None

        self.eval_conv.weight.data = w
        if b is not None:
            self.eval_conv.bias.data = b
        self.fused = True

    def train(self, mode: bool = True) -> None:
        super().train(mode)
        if not mode and not self.fused:
            self.fuse()

    def forward(self, x: Tensor) -> Tensor:
        if self.training:
            x_pad = F.pad(x, (1, 1, 1, 1), "constant", 0)
            return self.conv(x_pad) + self.sk(x)
        return self.eval_conv(x)


class SPABGate(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.c1 = Conv3XC(dim, dim, gain=2, bias=False)
        self.c2 = Conv3XC(dim, dim, gain=2, bias=False)
        self.c3 = Conv3XC(dim, dim, gain=2, bias=False)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: Tensor) -> Tensor:
        out1 = self.act(self.c1(x))
        out2 = self.act(self.c2(out1))
        out3 = self.c3(out2)
        sim_att = torch.sigmoid(out3) - 0.5
        return (out3 + x) * sim_att


class KidneyBlock(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.norm = RMSNorm(dim)
        self.conv = Conv3XC(dim, dim)
        self.act = nn.SiLU(inplace=True)
        self.gate = SPABGate(dim)

    def forward(self, x: Tensor, scale: Tensor, shift: Tensor) -> Tensor:
        n = self.norm(x)
        n = n * (1.0 + scale) + shift
        out = self.act(self.conv(n))
        return x + self.gate(out)


class Kidney(nn.Module):
    def __init__(
        self,
        in_ch: int = 3,
        out_ch: int = 3,
        dim: int = 48,
        n_blocks: int = 10,
        scale: int = 1,
    ) -> None:
        super().__init__()
        if scale != 1:
            raise ValueError("Kidney is 1x only")
        self.scale = scale
        self.in_to_dim = nn.Conv2d(in_ch, dim, 3, 1, 1)
        self.strength_mlp = nn.Sequential(
            nn.Linear(1, dim),
            nn.SiLU(),
            nn.Linear(dim, n_blocks * 2),
        )
        self.blocks = nn.ModuleList([KidneyBlock(dim) for _ in range(n_blocks)])
        self.head = Conv3XC(dim, out_ch)
        self.gamma = nn.Parameter(torch.ones(1, out_ch, 1, 1) * 0.1)

    def forward(self, x: Tensor, strength: Tensor | None = None) -> Tensor:
        if strength is None:
            strength = x.new_full((x.size(0), 1), 0.5)
        cond = self.strength_mlp(strength)
        cond = cond.view(x.size(0), len(self.blocks), 2, 1, 1)
        feat = self.in_to_dim(x)
        for i, block in enumerate(self.blocks):
            scale = (torch.sigmoid(cond[:, i, 0]) * 2.0 - 1.0).unsqueeze(-1)
            shift = torch.tanh(cond[:, i, 1]).unsqueeze(-1)
            feat = block(feat, scale, shift)
        out = self.head(feat)
        return out * self.gamma + x


@ARCH_REGISTRY.register()
def kidney(
    scale: int = 1,
    *,
    in_ch: int = 3,
    out_ch: int = 3,
    dim: int = 48,
    n_blocks: int = 10,
) -> Kidney:
    return Kidney(in_ch=in_ch, out_ch=out_ch, dim=dim, n_blocks=n_blocks, scale=scale)
