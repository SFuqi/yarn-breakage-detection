"""Generate deterministic toy textures locally to exercise the pipeline without private data."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image


def generate(target):
    size = 256
    target.mkdir(parents=True, exist_ok=True)
    if any(target.iterdir()):
        raise FileExistsError(f"Use an empty directory for generated examples: {target}")
    rng = np.random.default_rng(17)
    y, x = np.indices((size, size))
    for folder, count in [("train/0_good", 12), ("test/0_good", 6), ("test/1_duansha", 6)]:
        (target / folder).mkdir(parents=True)
        for index in range(count):
            signal = 110 + 19 * np.cos(2 * np.pi * x / 5 + rng.uniform(-0.25, 0.25))
            signal += 4 * np.sin(y * 0.2) + rng.normal(0, 2, x.shape)
            if folder == "test/1_duansha":
                center = rng.integers(size // 5, size * 4 // 5)
                mask = (np.abs(x - center) <= 2) & (y > rng.integers(size // 2))
                signal[mask] -= 54
                destination = target / "ground_truth/1_duansha"
                destination.mkdir(parents=True, exist_ok=True)
                Image.fromarray(np.uint8(mask) * 255).save(destination / f"{index:03d}_mask.png")
            image = np.clip(signal, 0, 255).astype(np.uint8)
            Image.fromarray(image).save(target / folder / f"{index:03d}.png")
    print(f"Created procedural test fixtures in {target}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    generate(**vars(parser.parse_args()))
