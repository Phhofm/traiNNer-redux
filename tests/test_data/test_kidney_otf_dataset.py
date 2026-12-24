"""KidneyOtfDataset tests (CPU, headless, tiny fixture)."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from traiNNer.data.kidney_otf_dataset import KidneyOtfDataset
from traiNNer.utils.redux_options import DatasetOptions


@pytest.fixture(scope="module")
def gt_dir(tmp_path_factory) -> Path:
    d = tmp_path_factory.mktemp("gt")
    rng = np.random.default_rng(0)
    for i in range(4):
        arr = np.clip(rng.normal(128, 40, (128, 128, 3)), 0, 255).astype(np.uint8)
        Image.fromarray(arr).save(d / f"{i:04d}.png")
    return d


def _opt(gt_dir: Path, recipe: str) -> DatasetOptions:
    opt_str = f"""
name: TestOtf
type: kidneyotfdataset
dataroot_gt: [{gt_dir}]
recipe: {recipe}
io_backend:
    type: disk

scale: 1
gt_size: 64
lq_size: 64
use_hflip: true
use_rot: true
phase: train
"""
    return msgspec.yaml.decode(opt_str, type=DatasetOptions, strict=True)


import msgspec  # noqa: E402


class TestKidneyOtfDataset:
    def test_mixed_recipe_applies_degradation(self, gt_dir: Path) -> None:
        ds = KidneyOtfDataset(_opt(gt_dir, "mix"))
        assert len(ds) == 4
        sample = ds[0]
        lq = sample["lq"].numpy().transpose(1, 2, 0)
        gt = sample["gt"].numpy().transpose(1, 2, 0)
        assert lq.shape == (64, 64, 3)
        assert not np.array_equal(lq, gt)  # degradation applied

    def test_fresh_randomness_per_draw(self, gt_dir: Path) -> None:
        """The core OTF property: the same index yields a DIFFERENT
        degradation on every draw (unlimited strength diversity)."""
        ds = KidneyOtfDataset(_opt(gt_dir, "decast"))
        lq1 = ds[1]["lq"].numpy()
        lq2 = ds[1]["lq"].numpy()
        assert not np.array_equal(lq1, lq2)

    def test_specific_recipe_known_kind(self, gt_dir: Path) -> None:
        # 10% of draws are clean pairs by design — with 5 draws the chance of
        # ALL being clean is 1e-5
        ds = KidneyOtfDataset(_opt(gt_dir, "deimpulse"))
        draws = [ds[2]["lq"].numpy() for _ in range(5)]
        gt_img = ds[2]["gt"].numpy()
        assert any(not np.array_equal(lq, gt_img) for lq in draws)

    def test_val_phase_rejected(self, gt_dir: Path) -> None:
        opt_str = f"""
name: TestOtfVal
type: kidneyotfdataset
dataroot_gt: [{gt_dir}]
recipe: mix
io_backend:
    type: disk

scale: 1
gt_size: 64
lq_size: 64
phase: val
"""
        opt = msgspec.yaml.decode(opt_str, type=DatasetOptions, strict=True)
        with pytest.raises(AssertionError, match="train-only"):
            KidneyOtfDataset(opt)
