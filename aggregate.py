"""Convert one chronologically ordered, aligned camera sequence into square tiles."""

import argparse
import re
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from dataset import TILE_SIZE, list_images


def project(frames, top, bottom, sigma):
    """Return one row per frame, averaging each ROI column with Gaussian weights."""
    roi = frames[:, top:bottom].float()
    rows = torch.arange(bottom - top, device=frames.device, dtype=torch.float32)
    weights = torch.softmax(-0.5 * ((rows - rows.mean()) / sigma).square(), dim=0)
    return (roi * weights[None, :, None]).sum(dim=1)


def aggregate(folder, target, top, bottom, sigma):
    window = TILE_SIZE
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for temporal projection.")
    paths = sorted(list_images(folder), key=lambda p: [
        int(s) if s.isdigit() else s.lower() for s in re.split(r"(\d+)", p.name)
    ])
    if len(paths) < window:
        raise ValueError(f"At least {window} frames are required.")
    with Image.open(paths[0]) as first:
        width, height = first.size
    if not (0 <= top < bottom <= height) or not (np.isfinite(sigma) and sigma > 0):
        raise ValueError("Check ROI row bounds and positive sigma (pixels).")
    if width % window:
        raise ValueError("Frame width must be a multiple of the window length for square tiles.")
    target.mkdir(parents=True, exist_ok=True)
    if any(target.iterdir()):
        raise FileExistsError(f"Choose a new or empty tile directory: {target}")
    complete = len(paths) // window
    for block in range(complete):
        rows = []
        for path in paths[block * window:(block + 1) * window]:
            with Image.open(path) as frame:
                if frame.size != (width, height):
                    raise ValueError(f"Frame dimensions changed at {path.name}")
                rows.append(np.asarray(frame.convert("L")))
        frames = torch.from_numpy(np.stack(rows)).to("cuda")
        stacked = project(frames, top, bottom, sigma).round().clamp_(0, 255).byte()
        for col, tile in enumerate(stacked.split(window, dim=1)):
            Image.fromarray(tile.cpu().numpy()).save(target / f"window_{block:06d}_tile_{col:03d}.png")
    print(f"{complete} windows, {complete * (width // window)} tiles, "
          f"{len(paths) % window} trailing frames omitted.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--top", type=int, required=True, help="First ROI row (zero-based).")
    parser.add_argument("--bottom", type=int, required=True, help="First excluded row.")
    parser.add_argument("--sigma", type=float, required=True, help="Gaussian width in pixels.")
    aggregate(**vars(parser.parse_args()))
