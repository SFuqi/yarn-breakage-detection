"""Input layout, binary mask pairing and preprocessing."""

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

TILE_SIZE = 256
EXTENSIONS = {".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def list_images(folder):
    if not folder.is_dir():
        raise FileNotFoundError(f"Missing image directory: {folder}")
    files = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS)
    if not files:
        raise ValueError(f"No images in {folder}")
    return files


def mask_for(root, image):
    folder = root / "ground_truth" / image.parent.name
    candidates = [image.stem]
    if image.stem.endswith("_duansha"):
        candidates.append(image.stem.removesuffix("_duansha"))
    for stem in candidates:
        path = folder / f"{stem}_mask.png"
        if path.is_file():
            return path
    raise FileNotFoundError(
        f"Missing mask for {image.name}. Expected {folder / (image.stem + '_mask.png')}."
    )


def decode(path, mode):
    with Image.open(path) as source:
        if source.size != (TILE_SIZE, TILE_SIZE):
            raise ValueError(f"Expected a {TILE_SIZE} x {TILE_SIZE} tile or mask: {path.name}")
        return torch.from_numpy(np.array(source.convert(mode)))


class YarnDataset(Dataset):
    def __init__(self, root, split):
        root = Path(root)
        self.training = split == "train"
        self.samples = []
        classes = ["0_good"] if self.training else ["0_good", "1_duansha"]
        for label, name in enumerate(classes):
            for path in list_images(root / split / name):
                mask = mask_for(root, path) if label else None
                self.samples.append((path, label, mask))
        masks = [m for _, _, m in self.samples if m is not None]
        if len(set(masks)) != len(masks):
            raise ValueError("Multiple test images refer to the same mask. Check file stems.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label, mask_path = self.samples[idx]
        image = decode(path, "RGB").permute(2, 0, 1)
        if self.training:
            return image, idx
        mask = (decode(mask_path, "L") if mask_path is not None
                else torch.zeros(TILE_SIZE, TILE_SIZE, dtype=torch.uint8))
        return image, label, mask
