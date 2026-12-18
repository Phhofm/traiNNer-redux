import pytest
import torch

from traiNNer.losses.luminance_loss import LuminanceLoss


def test_identity_when_exposure_matches():
    x = torch.rand(1, 3, 16, 16)
    fn = LuminanceLoss(loss_weight=1.0)
    assert float(fn(x, x)) == pytest.approx(0.0, abs=1e-6)


def test_penalizes_global_exposure_error():
    fn = LuminanceLoss(loss_weight=1.0)
    img = torch.rand(1, 3, 16, 16)
    darker = img * 0.5
    brighter = (img + 0.2).clamp(0, 1)
    d_dark = float(fn(darker, img))
    d_bright = float(fn(brighter, img))
    assert d_dark > 0.01 and d_bright > 0.01


def test_bigger_exposure_error_bigger_loss():
    fn = LuminanceLoss(loss_weight=1.0)
    img = torch.rand(1, 3, 16, 16)
    assert float(fn(img * 0.5, img)) > float(fn(img * 0.8, img))


def test_gradient_flows_to_prediction():
    fn = LuminanceLoss(loss_weight=1.0)
    x = (torch.rand(1, 3, 8, 8) * 0.5).requires_grad_(True)
    gt = torch.ones_like(x)
    fn(x, gt).backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_weight_scales_loss():
    img = torch.rand(1, 3, 16, 16)
    a = float(LuminanceLoss(loss_weight=1.0)((img * 0.5).clamp(0, 1), img))
    b = float(LuminanceLoss(loss_weight=4.0)((img * 0.5).clamp(0, 1), img))
    assert b == pytest.approx(4 * a)
