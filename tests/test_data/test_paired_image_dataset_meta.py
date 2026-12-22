"""Regression test: PairedImageDataset with meta_info file.

The meta_info path builder passed `input_key`/`gt_key` strings directly to
ThreadPoolExecutor.map, which iterates them character-wise — the produced
dict keys were 'l_path'/'g_path' instead of 'lq_path'/'gt_path', and every
__getitem__ crashed with KeyError: 'gt_path'.
"""

from pathlib import Path

import msgspec
import pytest
from PIL import Image
from traiNNer.data.paired_image_dataset import PairedImageDataset
from traiNNer.utils.redux_options import DatasetOptions


@pytest.fixture
def meta_path(tmp_path: Path) -> Path:
    hr, lr = tmp_path / "hr", tmp_path / "lr"
    hr.mkdir(), lr.mkdir()
    img = Image.new("RGB", (8, 8), (128, 64, 32))
    for i in (1, 2, 3):
        img.save(hr / f"{i}.png")
        img.save(lr / f"{i}.png")
    meta = tmp_path / "meta.txt"
    meta.write_text("\n".join(f"{i}.png (8,8,3)" for i in (1, 2, 3)) + "\n")
    return meta


def _dataset(meta_path: Path, tmp_path: Path, phase: str) -> PairedImageDataset:
    opt_str = f"""
name: TestMeta
type: PairedImageDataset
dataroot_gt: [{tmp_path / 'hr'}]
dataroot_lq: [{tmp_path / 'lr'}]
meta_info: {meta_path}
filename_tmpl: '{{}}'
io_backend:
    type: disk

scale: 1
gt_size: 8
lq_size: 8
phase: {phase}
"""
    opt = msgspec.yaml.decode(opt_str, type=DatasetOptions, strict=True)
    return PairedImageDataset(opt)


def test_meta_info_paths_have_correct_keys(tmp_path: Path, meta_path: Path) -> None:
    dataset = _dataset(meta_path, tmp_path, "val")
    assert len(dataset) == 3
    assert set(dataset.paths[0]) == {"lq_path", "gt_path"}
    assert dataset.paths[0]["gt_path"].endswith("hr/1.png")
    assert dataset.paths[0]["lq_path"].endswith("lr/1.png")


def test_meta_info_getitem_loads_paired_images(tmp_path: Path, meta_path: Path) -> None:
    dataset = _dataset(meta_path, tmp_path, "val")
    sample = dataset[0]
    assert sample is not None  # loading must not crash with KeyError: gt_path
