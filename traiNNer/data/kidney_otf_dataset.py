"""On-the-fly degradation dataset for KIDNEY recipes.

GT tiles only - degradations are applied per sample with FRESH random
strengths on every draw, so training can run arbitrarily long while the
strength distribution never repeats (the core limitation of pre-generated
LQ sets). Val stays pre-generated (fixed seed) for comparability.

Requires the kidney package on sys.path (sisr-private checkout);
override the location with the KIDNEY_PATH env var.
"""

import os
import random
import sys
from pathlib import Path

import numpy as np
from traiNNer.data.base_dataset import BaseDataset
from traiNNer.data.transforms import augment_vips_pair, paired_random_crop_vips
from traiNNer.utils import img2tensor
from traiNNer.utils.img_util import vipsimfrompath
from traiNNer.utils.registry import DATASET_REGISTRY
from traiNNer.utils.redux_options import DatasetOptions
from traiNNer.utils.types import DataFeed

_KIDNEY_PATH = os.environ.get("KIDNEY_PATH", "/home/phips/Documents/sisr-private")
if _KIDNEY_PATH not in sys.path:
    sys.path.insert(0, _KIDNEY_PATH)

_MIX_RECIPES = ("deblur", "decast", "dehalo", "deimpulse", "debanding", "decompress")


@DATASET_REGISTRY.register()
class KidneyOtfDataset(BaseDataset):
    """Degradation-on-the-fly dataset: applies a KIDNEY recipe to a GT tile
    per sample with fresh random strengths every draw.

    Args (opt): dataroot_gt (folder of GT tiles), recipe ("mix" or a focused
    recipe name), gt_size, use_hflip, use_rot, phase ("train" only).
    """

    def __init__(self, opt: DatasetOptions) -> None:
        super().__init__(opt)
        assert opt.phase == "train", "KidneyOtfDataset is train-only (val stays pre-generated)"
        assert opt.recipe is not None, f"recipe required for KidneyOtfDataset {opt.name}"
        self.recipe = opt.recipe
        self.gt_folder = opt.dataroot_gt[0] if isinstance(opt.dataroot_gt, list) else opt.dataroot_gt
        self.tiles = sorted(Path(self.gt_folder).glob("*.png"))
        assert self.tiles, f"no GT tiles in {self.gt_folder}"

    def __getitem__(self, index: int) -> DataFeed:
        gt_path = str(self.tiles[index % len(self.tiles)])
        vips_gt = vipsimfrompath(gt_path)

        # flip/rot + random crop FIRST (vips, fast), then degrade the crop
        # augment_vips_pair requires exactly two images; pass the GT twice
        vips_gt, _ = augment_vips_pair((vips_gt, vips_gt), self.opt.use_hflip, self.opt.use_rot, self.opt.use_rot)
        img_gt, _ = paired_random_crop_vips(
            vips_gt, vips_gt, self.opt.gt_size, self.opt.scale, gt_path, gt_path
        )
        img_gt = np.ascontiguousarray(img_gt)

        recipe = self.recipe
        if recipe == "mix":
            recipe = random.choice(_MIX_RECIPES)

        from kidney.generate_lq import apply_recipe
        from kidney.sampling import sample_params

        params = sample_params(Path(gt_path).stem, seed=random.randint(0, 2**31 - 1), recipe=recipe)
        if params.get("clean"):
            # ~10% clean identity pairs by design (the dial must learn to pass through)
            img_lq = img_gt.copy()
        else:
            img_lq = apply_recipe(None, img_gt, params, tile_seed=random.randint(0, 2**31 - 1))

        img_gt_tensor = img2tensor(img_gt, float32=True, from_bgr=False)
        img_lq_tensor = img2tensor(np.ascontiguousarray(img_lq), float32=True, from_bgr=False)
        return {
            "lq": img_lq_tensor,
            "gt": img_gt_tensor,
            "lq_path": gt_path,
            "gt_path": gt_path,
        }

    def __len__(self) -> int:
        return len(self.tiles)

    @property
    def label(self) -> str:
        return f"kidney otf ({self.recipe})"
