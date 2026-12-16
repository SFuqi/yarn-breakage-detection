"""Fit the complete MWSA detector on normal tiles and report two AUROCs."""

import argparse
from copy import deepcopy
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from dataset import MEAN, STD, TILE_SIZE, YarnDataset
from localization import localize
from memory import (
    FEATURE_DIM, PROJECTION_DIM, patch_scores, projection_matrix, select_rows,
)
from mwsa import MultiScaleWaveletAttention, embed, fusion_weight_loss, make_backbone


EPOCHS = 2
PATCH_SIDE = TILE_SIZE // 16


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset_path", type=Path, required=True, help="Root of a single dataset.")
    parser.add_argument("--batch_size", type=int, default=16, help="Training batch size (default 16).")
    parser.add_argument("--seed", type=int, default=0, help="Shuffle and coreset seed (default 0).")
    parser.add_argument("--workers", type=int, default=0, help="Data loader workers (default 0).")
    args = parser.parse_args()
    if not 0 <= args.seed < 2**32 or args.batch_size < 1 or args.workers < 0:
        parser.error("Use a 32-bit unsigned seed, positive batch size and nonnegative worker count.")
    return args


def batch_features(batch, backbone, fusion, mean, std):
    rgb = batch.to(mean.device, non_blocking=True).float() / 255
    return embed((rgb - mean) / std, backbone, fusion)


def flatten(features):
    return features.detach().permute(0, 2, 3, 1).reshape(-1, FEATURE_DIM)


@torch.no_grad()
def recover_bank(dataset, order, snapshots, indices, backbone, fusion, mean, std, workers):
    """Replay the final epoch with each batch's original logits to bound GPU memory."""
    replay = deepcopy(fusion).eval()
    loader = DataLoader(dataset, batch_sampler=order, num_workers=workers, pin_memory=True)
    bank = torch.empty(len(indices), FEATURE_DIM, device=mean.device)
    sorted_indices, locations = indices.sort()
    ends = torch.tensor([len(batch) for batch in order], device=mean.device).cumsum(0) * PATCH_SIDE**2
    limits = torch.searchsorted(sorted_indices, ends).tolist()
    start = offset = 0
    for (batch, _), logits, stop in zip(loader, snapshots, limits):
        if stop > start:
            replay.fusion_logits.copy_(logits)
            rows = flatten(batch_features(batch, backbone, replay, mean, std))
            bank[locations[start:stop]] = rows[sorted_indices[start:stop] - offset]
        offset += len(batch) * PATCH_SIDE**2
        start = stop
    return bank


def train(args, dataset, backbone, fusion, mean, std):
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, pin_memory=True,
                        num_workers=args.workers, persistent_workers=args.workers > 0)
    device = mean.device
    generator = torch.Generator(device=device).manual_seed(args.seed)
    optimizer = torch.optim.Adam([fusion.fusion_logits], lr=0.01)
    n = len(dataset) * PATCH_SIDE**2
    projection = projection_matrix(device, generator)
    projected = torch.empty(n, PROJECTION_DIM, device=device)
    original = None
    order, snapshots = [], []
    offset = 0
    for epoch in range(EPOCHS):
        collecting = epoch == EPOCHS - 1
        if collecting:
            # Estimate remaining space after the first epoch's activation allocations.
            free, _ = torch.cuda.mem_get_info(device)
            if n * FEATURE_DIM * 4 + 512 * 1024**2 < free:
                original = torch.empty(n, FEATURE_DIM, device=device)
        for batch, ids in loader:
            optimizer.zero_grad(set_to_none=True)
            features = batch_features(batch, backbone, fusion, mean, std)
            # Collect final-epoch descriptors before updating this batch's logits.
            if collecting:
                rows = flatten(features)
                stop = offset + len(rows)
                projected[offset:stop] = rows @ projection
                if original is None:
                    order.append(ids.tolist())
                    snapshots.append(fusion.fusion_logits.detach().clone())
                else:
                    original[offset:stop] = rows
                offset = stop
            loss = fusion_weight_loss(features, fusion)
            loss.backward()
            optimizer.step()
    if offset != n:
        raise RuntimeError(f"Expected {n} embeddings, received {offset}.")
    indices = select_rows(projected, generator)
    if original is not None:
        return original[indices]
    del projected
    return recover_bank(dataset, order, snapshots, indices, backbone, fusion, mean, std, args.workers)


def auroc(scores, positive):
    """Exact pairwise ranking probability, giving half credit for ties."""
    scores = scores.reshape(-1)
    positive = positive.reshape(-1).bool()
    if not torch.isfinite(scores).all():
        raise ValueError("Non-finite anomaly score.")
    reference = scores[positive].sort().values
    n_pos = reference.numel()
    n_neg = scores.numel() - n_pos
    if not n_pos or not n_neg:
        raise ValueError("AUROC requires both positive and negative examples.")
    # A small foreground permits an exact pixel AUROC without sorting all pixels.
    twice_wins = torch.zeros((), device=scores.device, dtype=torch.int64)
    for part, foreground in zip(scores.split(2**21), positive.split(2**21)):
        negatives = part[~foreground]
        lower = torch.searchsorted(reference, negatives)
        upper = torch.searchsorted(reference, negatives, right=True)
        twice_wins += (2 * n_pos - lower - upper).sum()
    return twice_wins.double() / (2 * n_pos * n_neg)


@torch.no_grad()
def evaluate(dataset, backbone, fusion, bank, mean, std, workers):
    loader = DataLoader(dataset, batch_size=1, shuffle=False, pin_memory=True, num_workers=workers)
    device = bank.device
    image_scores = torch.empty(len(dataset), device=device)
    labels = torch.empty_like(image_scores, dtype=torch.bool)
    pixel_scores = torch.empty(len(dataset), TILE_SIZE, TILE_SIZE, device=device)
    masks = torch.empty_like(pixel_scores, dtype=torch.bool)
    for i, (image, label, mask) in enumerate(loader):
        rgb = image.to(device, non_blocking=True).float() / 255
        features = embed((rgb - mean) / std, backbone, fusion)
        patches = features[0].permute(1, 2, 0).reshape(-1, FEATURE_DIM)
        grid = patch_scores(patches, bank).view(PATCH_SIDE, PATCH_SIDE)
        image_scores[i] = grid.max()
        pixel_scores[i] = localize(grid, rgb[0])
        labels[i] = label.to(device, non_blocking=True)[0]
        raw = mask.to(device, non_blocking=True)[0]
        masks[i] = raw > torch.where(raw.max() <= 1, 0, 127)

    invalid = labels & ~masks.flatten(1).any(dim=1)
    if invalid.any():
        index = invalid.nonzero()[0].item()
        raise ValueError(f"Empty defect mask: {dataset.samples[index][2]}")
    return auroc(image_scores, labels), auroc(pixel_scores, masks)


def run(args):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required. Install a CUDA build of PyTorch and check the GPU driver.")
    torch.manual_seed(args.seed)
    device = torch.device("cuda", torch.cuda.current_device())
    train_set = YarnDataset(args.dataset_path, "train")
    test_set = YarnDataset(args.dataset_path, "test")
    if len(train_set) < 2:
        raise ValueError("Use at least two training tiles for 1% sampling and 3-NN.")
    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 3, 1, 1)
    fusion = MultiScaleWaveletAttention().to(device)
    backbone = make_backbone().to(device)
    bank = train(args, train_set, backbone, fusion, mean, std)
    return evaluate(test_set, backbone, fusion.eval(), bank, mean, std, args.workers)


if __name__ == "__main__":
    image_auc, pixel_auc = run(arguments())
    print(f"I-AUROC: {image_auc.item():.2%}")
    print(f"P-AUROC: {pixel_auc.item():.2%}")
