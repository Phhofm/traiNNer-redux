"""PyiqaLoss: wrap a differentiable pyiqa FR metric (e.g. jld_fast) as loss."""
import torch
import pytest


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA (DINOv2)")
def test_pyiaqa_loss_jld_fast_differentiable() -> None:
    from traiNNer.losses.pyiqa_loss import PyiqaLoss

    loss = PyiqaLoss(loss_weight=0.25, metric_name="jld_fast").cuda()
    x = torch.rand(1, 3, 96, 96, device="cuda", requires_grad=True)
    ref = torch.rand(1, 3, 96, 96, device="cuda")
    out = loss(x, ref)
    assert torch.isfinite(out).all()
    (g,) = torch.autograd.grad(out, x, allow_unused=True)
    assert g is not None
    assert torch.isfinite(g).all()
    assert float(g.abs().sum()) > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA (DINOv2)")
def test_pyiaqa_loss_registry_build() -> None:
    from traiNNer.losses import build_loss

    loss = build_loss({
        "type": "pyiqaloss",
        "loss_weight": 0.25,
        "metric_name": "jld_fast",
    })
    x = torch.rand(1, 3, 96, 96, device="cuda")
    ref = torch.rand(1, 3, 96, 96, device="cuda")
    val = loss(x.cuda(), ref.cuda())
    assert torch.isfinite(val).all()
    assert loss.loss_weight == 0.25
