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
        var = torch.mean(x * x, dim=1, keepdim=True)
        rms = torch.rsqrt(var + self.eps)
        return self.weight[..., None, None] * (x * rms) + self.bias[..., None, None]


class Conv3XC(nn.Module):
    """1x1 -> 3x3 -> 1x1 conv sequence plus 1x1 skip, fused into a single 3x3 conv for eval.

    The fused weights are BUFFERS, not parameters: traiNNer EMA-averages all parameters over
    training, and averaging the derived fused weights (EMA-of-fuse) diverges from
    fuse(EMA-weights) as training progresses — this silently corrupted EMA validation
    (apparent PSNR collapse) in earlier KidneyV2 runs. Buffers are excluded from EMA and
    optimizer; fuse() recomputes them from the current conv weights on every eval switch.
    """

    def __init__(self, c_in: int, c_out: int, bias: bool = True) -> None:
        super().__init__()
        self.sk = nn.Conv2d(c_in, c_out, 1, padding=0, bias=bias)
        hidden = c_out * 2
        self.conv = nn.Sequential(
            nn.Conv2d(c_in, hidden, 1, padding=0, bias=False),
            nn.Conv2d(hidden, hidden, 3, padding=0, bias=False),
            nn.Conv2d(hidden, c_out, 1, padding=0, bias=bias),
        )
        self.register_buffer("eval_w", torch.zeros(c_out, c_in, 3, 3))
        self.register_buffer("eval_b", torch.zeros(c_out))
        self.fused = False
        self._init()
        self.fuse()

    def _init(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def fuse(self) -> None:
        w1 = self.conv[0].weight.data.detach().clone()
        w2 = self.conv[1].weight.data.detach().clone()
        w3 = self.conv[2].weight.data.detach().clone()
        w = F.conv2d(w1.flip(2, 3).permute(1, 0, 2, 3), w2, padding=2, stride=1)
        w = w.flip(2, 3).permute(1, 0, 2, 3)
        w = F.conv2d(w.flip(2, 3).permute(1, 0, 2, 3), w3, padding=0, stride=1)
        w = w.flip(2, 3).permute(1, 0, 2, 3)
        sk_w = F.pad(self.sk.weight.data.detach().clone(), [1, 1, 1, 1])
        w = w + sk_w
        b3 = self.conv[2].bias
        sk_b = self.sk.bias
        if b3 is not None or sk_b is not None:
            b = (b3.data.detach().clone() if b3 is not None else 0.0) + (
                sk_b.data.detach().clone() if sk_b is not None else 0.0
            )
            b = torch.as_tensor(b, dtype=w.dtype, device=w.device)
        else:
            b = torch.zeros(w.size(0), dtype=w.dtype, device=w.device)
        self.eval_w.copy_(w)
        self.eval_b.copy_(b)
        self.fused = True

    def train(self, mode: bool = True) -> None:
        super().train(mode)
        if mode:
            self.fused = False
        else:
            self.fuse()

    def forward(self, x: Tensor) -> Tensor:
        if self.training:
            x_pad = F.pad(x, (1, 1, 1, 1), "constant", 0)
            return self.conv(x_pad) + self.sk(x)
        return F.conv2d(x, self.eval_w, self.eval_b, padding=1)


class NAFBlock(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.conv1 = Conv3XC(dim, dim)
        self.act = nn.SiLU(inplace=True)
        self.conv2 = nn.Conv2d(dim, dim * 2, 1, bias=False)
        self.sca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim, dim, 1, bias=True),
            nn.Sigmoid(),
        )
        self.conv3 = nn.Conv2d(dim, dim, 1, bias=True)
        self.beta1 = nn.Parameter(torch.full((dim,), 0.1))
        self.norm2 = RMSNorm(dim)
        self.conv4 = nn.Conv2d(dim, dim * 2, 1, bias=False)
        self.conv5 = nn.Conv2d(dim, dim, 1, bias=True)
        self.beta2 = nn.Parameter(torch.full((dim,), 0.1))

    def forward(self, x: Tensor, scale: Tensor, shift: Tensor) -> Tensor:
        n = self.norm1(x)
        n = n * (1.0 + scale) + shift
        n = self.conv1(n)
        n = self.act(n)
        n = self.conv2(n)
        n1, n2 = n.chunk(2, dim=1)
        n = n1 * n2
        n = n * self.sca(n)
        n = self.conv3(n)
        x = x + self.beta1.view(1, -1, 1, 1) * n
        n = self.norm2(x)
        n = self.conv4(n)
        n1, n2 = n.chunk(2, dim=1)
        n = n1 * n2
        n = self.conv5(n)
        x = x + self.beta2.view(1, -1, 1, 1) * n
        return x


QUANTILE_LEVELS = (0.02, 0.10, 0.25, 0.50, 0.75, 0.90, 0.98)


class GlobalContext(nn.Module):
    """Scale-invariant global conditioning from per-channel pixel statistics of x itself.

    Statistics are computed on a strided (non-averaging) subsample of the native-resolution
    input, so they do not depend on input size: a 192px training crop and a 512px validation
    image of the same scene yield comparable stats. Strided subsampling (vs. resize) also
    preserves the native noise distribution instead of smoothing it by an amount that
    depends on the downscale factor. Quantiles via sort+gather replace the old conv encoder
    + amax/amin, whose extreme-value stats shifted with thumbnail scale and single pixels.

    photometric="poly": free bounded cubic tone curve (3x4 weights) + 3x3 color matrix.
    photometric="explicit": per-channel gain (bounded exponential around 1.0) + scalar
    offset — fewer failure modes, interpretable knobs.
    """

    def __init__(self, dim: int, n_blocks: int, photometric: str = "poly", gain_range: float = 0.5,
                 gamma_range: float = 0.0) -> None:
        super().__init__()
        if photometric not in ("poly", "explicit"):
            raise ValueError(f"unknown photometric mode: {photometric}")
        self.photometric = photometric
        # gain_range: max |log2 gain| the explicit photometric head can apply.
        # 0.5 -> gain [0.61, 1.65] (~±0.7 EV, conservative restoration); larger
        # values unlock stylist-level exposure correction (2.1 -> ±3 EV).
        self.gain_range = gain_range
        # gamma_range: max |log gamma| for y = gain * x^gamma (gamma_range 0 =
        # exact identity gamma 1). gamma lifts shadows without blowing
        # highlights — the transform Lightroom's shadow slider applies and
        # that a pure global gain cannot express (R50 real-photo finding).
        self.gamma_range = gamma_range
        self.n_stats = 3 * (2 + len(QUANTILE_LEVELS))
        self.n_photo = 12 if photometric == "poly" else (4 if gamma_range == 0.0 else 5)
        # explicit layout: legacy (gamma_range=0) is [gain(3), offset(1)] so all
        # pre-gamma checkpoints load strict; gamma_range>0 adds a gamma slot.
        out_dim = self.n_photo + n_blocks * 2
        self.mlp = nn.Sequential(
            nn.Linear(self.n_stats + 1, dim),
            nn.SiLU(),
            nn.Linear(dim, out_dim),
        )
        self.n_blocks = n_blocks
        self.dim = dim
        with torch.no_grad():
            self.mlp[-1].weight.zero_()
            self.mlp[-1].bias.zero_()

    def forward(self, x: Tensor, strength: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        _, _, h, w = x.shape
        stride = max(1, -(-max(h, w) // 160))
        s = x.clamp(0.0, 1.0)[:, :, ::stride, ::stride]
        b, c, _, _ = s.shape
        flat = s.reshape(b, c, -1)
        n = flat.size(-1)
        mean = flat.mean(dim=-1)
        var = ((flat - mean.unsqueeze(-1)) ** 2).mean(dim=-1)
        std = torch.sqrt(var + 1e-6)
        sorted_flat, _ = torch.sort(flat, dim=-1)
        idx = [round(q * (n - 1)) for q in QUANTILE_LEVELS]
        quantiles = sorted_flat[:, :, idx]
        stats = torch.cat([mean.unsqueeze(-1), std.unsqueeze(-1), quantiles], dim=-1)
        inp = torch.cat([stats.reshape(b, -1), strength], dim=1)
        out = self.mlp(inp)
        if self.photometric == "poly":
            tone_id = out.new_tensor([0.0, 1.0, 0.0, 0.0] * 3).view(1, 3, 4).expand(out.size(0), 3, 4)
            color_id = torch.eye(3, device=out.device, dtype=out.dtype).view(1, 3, 3).expand(out.size(0), 3, 3)
            tone = tone_id + 0.35 * torch.tanh(out[:, 0:12].view(-1, 3, 4) - tone_id)
            color = color_id + 0.25 * torch.tanh(out[:, 12:21].view(-1, 3, 3) - color_id)
            film = torch.tanh(out[:, self.n_photo :].view(-1, self.n_blocks, 2))
            return tone, color, film
        if self.gamma_range == 0.0:
            # legacy layout: [gain(3), offset(1)] — no gamma parameter;
            # gamma returns ones so consumers can unpack uniformly
            gain = torch.exp(self.gain_range * torch.tanh(out[:, 0:3]))  # log2 gain bounded by ±gain_range
            offset = 0.1 * torch.tanh(out[:, 3:4])
            film = torch.tanh(out[:, 4:].view(-1, self.n_blocks, 2))
            return gain, out.new_ones(b, 1), offset, film
        gain = torch.exp(self.gain_range * torch.tanh(out[:, 0:3]))  # log2 gain bounded by ±gain_range
        gamma = torch.exp(self.gamma_range * torch.tanh(out[:, 3:4]))  # tone curve, 1 = identity
        offset = 0.1 * torch.tanh(out[:, 4:5])
        film = torch.tanh(out[:, 5:].view(-1, self.n_blocks, 2))
        return gain, gamma, offset, film


def apply_tone(x: Tensor, tone_w: Tensor) -> Tensor:
    b, c, _, _ = x.shape
    x_c = x.clamp(0.0, 1.0)
    x2 = x_c * x_c
    x3 = x2 * x_c
    w0 = tone_w[:, :, 0:1].view(b, c, 1, 1)
    w1 = tone_w[:, :, 1:2].view(b, c, 1, 1)
    w2 = tone_w[:, :, 2:3].view(b, c, 1, 1)
    w3 = tone_w[:, :, 3:4].view(b, c, 1, 1)
    return w0 + w1 * x_c + w2 * x2 + w3 * x3


def apply_color(x: Tensor, color_w: Tensor) -> Tensor:
    b, _, h, w = x.shape
    xf = x.permute(0, 2, 3, 1).reshape(b, h * w, 3)
    out = torch.bmm(xf, color_w.transpose(1, 2))
    return out.reshape(b, h, w, 3).permute(0, 3, 1, 2)


class KidneyV2(nn.Module):
    def __init__(
        self,
        in_ch: int = 3,
        out_ch: int = 3,
        dim: int = 32,
        n_blocks_stage: tuple[int, int, int, int, int] = (2, 3, 4, 2, 2),
        scale: int = 1,
        use_context: bool = True,
        photometric: str = "poly",
    ) -> None:
        super().__init__()
        if scale != 1:
            raise ValueError("KidneyV2 is 1x only")
        self.scale = scale
        self.dim = dim
        self.use_context = use_context
        self.photometric = photometric if use_context else "none"
        d1, d2, d3 = dim, dim * 2, dim * 4
        n_total = sum(n_blocks_stage) + 2
        self.context = GlobalContext(dim, n_total, photometric=photometric)
        self.stem = nn.Conv2d(in_ch, dim, 3, 1, 1)
        self.enc1 = nn.ModuleList([NAFBlock(dim) for _ in range(n_blocks_stage[0])])
        self.down1 = nn.Sequential(
            nn.PixelUnshuffle(2),
            nn.Conv2d(dim * 4, d2, 1, bias=False),
        )
        self.enc2 = nn.ModuleList([NAFBlock(d2) for _ in range(n_blocks_stage[1])])
        self.down2 = nn.Sequential(
            nn.PixelUnshuffle(2),
            nn.Conv2d(d2 * 4, d3, 1, bias=False),
        )
        self.bottleneck = nn.ModuleList([NAFBlock(d3) for _ in range(n_blocks_stage[2])])
        self.up1_block = NAFBlock(d3)
        self.up1_conv = nn.Sequential(
            nn.Conv2d(d3, d2 * 4, 1, bias=False),
            nn.PixelShuffle(2),
        )
        self.fuse1 = nn.Conv2d(d2 * 2, d2, 1, bias=True)
        self.dec1 = nn.ModuleList([NAFBlock(d2) for _ in range(n_blocks_stage[3])])
        self.up2_block = NAFBlock(d2)
        self.up2_conv = nn.Sequential(
            nn.Conv2d(d2, d1 * 4, 1, bias=False),
            nn.PixelShuffle(2),
        )
        self.fuse2 = nn.Conv2d(d1 * 2, d1, 1, bias=True)
        self.dec2 = nn.ModuleList([NAFBlock(d1) for _ in range(n_blocks_stage[4])])
        self.head = nn.Conv2d(dim, out_ch, 3, 1, 1)
        self.gamma = nn.Parameter(torch.ones(1, out_ch, 1, 1) * 0.1)

    def _blocks(self, blocks: nn.ModuleList, feat: Tensor, film: Tensor, idx0: int) -> Tensor:
        for i, block in enumerate(blocks):
            scale = film[:, idx0 + i, 0].view(feat.size(0), 1, 1, 1)
            shift = film[:, idx0 + i, 1].view(feat.size(0), 1, 1, 1)
            feat = block(feat, scale, shift)
        return feat

    def forward(
        self,
        x: Tensor,
        strength: Tensor | None = None,
        thumb: Tensor | None = None,
    ) -> Tensor:
        b, _, h, w = x.shape
        pad_h = (4 - h % 4) % 4
        pad_w = (4 - w % 4) % 4
        x = F.pad(x, (0, pad_w, 0, pad_h))
        if strength is None:
            strength = x.new_full((b, 1), 0.5)
        if self.use_context:
            cond = self.context(x, strength)
        else:
            cond = (x.new_ones(b, 3), x.new_zeros(b, 1), x.new_zeros(b, self.context.n_blocks, 2))
        if self.photometric == "poly":
            tone, color, film = cond
            g = apply_tone(x, tone)
            g = apply_color(g, color)
        elif self.photometric == "explicit":
            gain, gamma, offset, film = cond
            g = (x.clamp(1e-4, 1.0) ** gamma.view(b, 1, 1, 1)) * gain.view(b, 3, 1, 1) + offset.view(b, 1, 1, 1)
            g = x * gain.view(b, 3, 1, 1) + offset.view(b, 1, 1, 1)
        else:
            _, _, film = cond
            g = x
        s1 = self.stem(x)
        n1 = len(self.enc1)
        e1 = self._blocks(self.enc1, s1, film, 0)
        d1 = self.down1(e1)
        n2 = len(self.enc2)
        e2 = self._blocks(self.enc2, d1, film, n1)
        d2 = self.down2(e2)
        boff = n1 + n2
        nb = len(self.bottleneck)
        bn = self._blocks(self.bottleneck, d2, film, boff)
        u1b = self.up1_block(bn, film[:, boff + nb, 0].view(b, 1, 1, 1), film[:, boff + nb, 1].view(b, 1, 1, 1))
        u1 = self.up1_conv(u1b)
        u1 = torch.cat([u1, e2], dim=1)
        u1 = self.fuse1(u1)
        off = boff + nb + 1
        d1o = self._blocks(self.dec1, u1, film, off)
        u2b = self.up2_block(d1o, film[:, off + len(self.dec1), 0].view(b, 1, 1, 1), film[:, off + len(self.dec1), 1].view(b, 1, 1, 1))
        u2 = self.up2_conv(u2b)
        u2 = torch.cat([u2, e1], dim=1)
        u2 = self.fuse2(u2)
        off2 = off + len(self.dec1) + 1
        d2o = self._blocks(self.dec2, u2, film, off2)
        res = self.head(d2o)
        out = g + res * self.gamma
        return out[:, :, :h, :w]

    def forward_onnx(self, x: Tensor, strength: Tensor, thumb: Tensor) -> Tensor:
        """ONNX-exportable wrapper: explicit strength/thumb (thumb kept for signature compat,
        ignored since GlobalContext now reads statistics from x directly). Output clamped to
        [0, 1]; plain forward() stays unclamped for training."""
        return self.forward(x, strength=strength, thumb=thumb).clamp(0.0, 1.0)


@ARCH_REGISTRY.register()
def kidneyv2(
    scale: int = 1,
    *,
    in_ch: int = 3,
    out_ch: int = 3,
    dim: int = 32,
    n_blocks_stage: tuple[int, int, int, int, int] = (2, 3, 4, 2, 2),
    use_context: bool = True,
    photometric: str = "poly",
    gain_range: float = 0.5,
    gamma_range: float = 0.0,
) -> KidneyV2:
    return KidneyV2(
        in_ch=in_ch,
        out_ch=out_ch,
        dim=dim,
        n_blocks_stage=n_blocks_stage,
        scale=scale,
        use_context=use_context,
        photometric=photometric,
        gain_range=gain_range,
        gamma_range=gamma_range,
    )
