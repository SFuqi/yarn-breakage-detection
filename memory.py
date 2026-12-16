"""CUDA sparse random projection, batched k-center selection and 3-NN scoring."""

import torch


FEATURE_DIM = 1536
PROJECTION_DIM = 128
NEIGHBORS = 3
CENTER_BATCH = 64
CHUNK = 50000


def projection_matrix(device, generator):
    """Sample a signed sparse projection at density 1 / sqrt(feature dimension)."""
    density = FEATURE_DIM ** -0.5
    u = torch.rand(FEATURE_DIM, PROJECTION_DIM, generator=generator, device=device)
    signs = (u < density / 2).float() - (u >= 1 - density / 2).float()
    return signs * (density * PROJECTION_DIM) ** -0.5


def farthest_first(features, count, generator):
    """Update squared distances to each batch of 64 new centers in chunks."""
    n = len(features)
    norms = torch.empty(n, device=features.device)
    for start in range(0, n, CHUNK):
        norms[start:start + CHUNK] = features[start:start + CHUNK].square().sum(dim=1)
    nearest = torch.full_like(norms, torch.inf)
    chosen = torch.empty(count, device=features.device, dtype=torch.long)
    chosen[:1] = torch.randint(n, (1,), device=features.device, generator=generator)
    begin, end = 0, 1
    while end < count:
        indices = chosen[begin:end]
        centers = features[indices]
        center_norms = norms[indices][None, :]
        for start in range(0, n, CHUNK):
            block = slice(start, start + CHUNK)
            distances = torch.addmm(norms[block, None] + center_norms,
                                    features[block], centers.T, alpha=-2.0)
            closest = distances.amin(dim=1).clamp_min_(0)
            nearest[block] = torch.minimum(nearest[block], closest)
        # Mark selected points even when several embeddings coincide.
        nearest[indices] = -torch.inf
        begin, end = end, min(end + CENTER_BATCH, count)
        chosen[begin:end] = nearest.topk(end - begin).indices
    return chosen


def select_rows(projected, generator):
    """Select one percent of rows by their projected distances."""
    count = int(len(projected) * 0.01)
    if count < NEIGHBORS:
        raise ValueError("Need at least 300 training patches for 1% sampling and 3-NN.")
    return farthest_first(projected, count, generator)


def patch_scores(patches, bank):
    """Mean distance to the three closest vectors in the original feature space."""
    nearest = patches.new_empty((len(patches), 0))
    for block in bank.split(16384):
        distances = torch.cdist(patches, block)
        merged = torch.cat((nearest, distances), dim=1)
        nearest = merged.topk(NEIGHBORS, largest=False).values
    return nearest.mean(dim=1)
