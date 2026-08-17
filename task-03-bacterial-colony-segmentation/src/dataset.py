"""
dataset.py
----------
PyTorch Dataset + augmentation pipelines for the cleaned bacterial-colony
segmentation dataset produced by 01_prepare_dataset.py.

Design notes specific to this dataset (petri-dish colony photos, classes
distinguished largely by colony COLOR on the agar):

  * Geometric augmentation is used aggressively - colonies are round/blob
    shaped and rotation/flip/elastic-warp invariant, and the dataset is
    small (115 train images) so we lean on augmentation hard.
  * Photometric augmentation is deliberately RESTRAINED. Several of these
    species are only distinguishable by colony pigment / colour on the
    media (e.g. Pseudomonas' greenish sheen vs. Proteus' pale swarming
    colonies). Aggressive hue/saturation jitter can destroy exactly the
    signal the model needs, so hue shift is disabled by default and
    brightness/contrast jitter is kept small. Loosen this only if you've
    confirmed color isn't diagnostic for your classes, or if your training
    images come from multiple cameras/lighting setups and you need the
    model to generalize across them.
  * All resizing uses INTER_NEAREST for the mask and INTER_LINEAR for the
    image - never resize a class-index mask with anything but nearest
    neighbor, or you will invent new "blended" class indices along colony
    boundaries.
  * Images are padded/resized to a multiple of 32 (default 448) because
    encoder backbones (ResNet/EfficientNet) downsample 5x by /2, and U-Net
    style decoders need the input divisible by 32 for the skip connections
    to line up. The native 432x432 export is NOT divisible by 32.
"""
import json
import os

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch
from albumentations.pytorch import ToTensorV2
from torch.utils.data import Dataset

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def get_train_transforms(net_size=448, allow_hue_jitter=False):
    tfms = [
        A.Resize(net_size, net_size, interpolation=cv2.INTER_LINEAR),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.Affine(translate_percent=0.05, scale=(0.85, 1.15), rotate=(-25, 25),
                 border_mode=cv2.BORDER_CONSTANT, fill=0, fill_mask=0, p=0.5),
        A.OneOf([
            A.ElasticTransform(alpha=40, sigma=6, border_mode=cv2.BORDER_CONSTANT,
                                fill=0, fill_mask=0),
            A.GridDistortion(border_mode=cv2.BORDER_CONSTANT, fill=0, fill_mask=0),
        ], p=0.25),
        # Photometric: kept mild on purpose, see module docstring.
        A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.5),
        A.OneOf([
            A.GaussNoise(std_range=(0.02, 0.08)),
            A.GaussianBlur(blur_limit=(3, 5)),
        ], p=0.2),
    ]
    if allow_hue_jitter:
        tfms.append(A.HueSaturationValue(hue_shift_limit=8, sat_shift_limit=15,
                                          val_shift_limit=10, p=0.3))
    tfms += [
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ]
    return A.Compose(tfms)


def get_eval_transforms(net_size=448):
    return A.Compose([
        A.Resize(net_size, net_size, interpolation=cv2.INTER_LINEAR),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])


class BacterialSegDataset(Dataset):
    """Reads (image, mask) pairs from the manifest.csv written by 01_prepare_dataset.py."""

    def __init__(self, manifest_path, classes_json_path, split, transforms=None):
        df = pd.read_csv(manifest_path)
        self.df = df[df["split"] == split].reset_index(drop=True)
        if len(self.df) == 0:
            raise ValueError(f"No rows found for split='{split}' in {manifest_path}")
        with open(classes_json_path) as f:
            meta = json.load(f)
        self.num_classes = meta["num_classes"]
        self.id_to_name = meta["id_to_name"]
        self.class_weights = torch.tensor(meta["class_weights"], dtype=torch.float32)
        self.transforms = transforms

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image = cv2.cvtColor(cv2.imread(row["image"], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        mask = cv2.imread(row["mask"], cv2.IMREAD_UNCHANGED)
        if mask.ndim == 3:
            mask = mask[:, :, 0]
        mask = mask.astype(np.int64)

        if self.transforms is not None:
            out = self.transforms(image=image, mask=mask)
            image, mask = out["image"], out["mask"]
        mask = mask.long()
        return image, mask, os.path.basename(row["image"])


if __name__ == "__main__":
    # quick smoke test: python dataset.py <clean_dataset_dir>
    import sys
    root = sys.argv[1] if len(sys.argv) > 1 else "/home/claude/clean_dataset"
    ds = BacterialSegDataset(
        os.path.join(root, "manifest.csv"),
        os.path.join(root, "classes.json"),
        split="train",
        transforms=get_train_transforms(),
    )
    img, mask, name = ds[0]
    print(name, img.shape, img.dtype, mask.shape, mask.dtype, mask.unique())
    print(f"{len(ds)} training samples, {ds.num_classes} classes, "
          f"class_weights={ds.class_weights}")
