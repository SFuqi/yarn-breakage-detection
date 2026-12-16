"""Frozen Wide ResNet features and multiscale wavelet-based salient attention."""

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import Wide_ResNet50_2_Weights, wide_resnet50_2


class MultiScaleWaveletAttention(nn.Module):
    """Shared wavelet attention for the two backbone stages."""

    def __init__(self):
        super().__init__()

        self.channel_strength = 0.25
        self.spatial_strength = 0.35
        self.contrast_weight = 0.10
        self.hf_weight = 0.08
        init_weights = torch.tensor([0.34, 0.33, 0.33], dtype=torch.float32)
        self.fusion_logits = nn.Parameter(torch.log(init_weights))

    def fusion_weights(self):
        return torch.softmax(self.fusion_logits, dim=0)

    @staticmethod
    def _standardize(x, dims, eps=1e-6):
        mean = x.mean(dim=dims, keepdim=True)
        std = x.std(dim=dims, keepdim=True, unbiased=False)
        return (x - mean) / (std + eps)

    @staticmethod
    def _haar_dwt2(feature):
        h_even = feature.shape[-2] - feature.shape[-2] % 2
        w_even = feature.shape[-1] - feature.shape[-1] % 2
        feature = feature[..., :h_even, :w_even]

        x00 = feature[..., 0::2, 0::2]
        x01 = feature[..., 0::2, 1::2]
        x10 = feature[..., 1::2, 0::2]
        x11 = feature[..., 1::2, 1::2]

        ll = (x00 + x01 + x10 + x11) * 0.5
        lh = (x00 - x01 + x10 - x11) * 0.5
        hl = (x00 + x01 - x10 - x11) * 0.5
        hh = (x00 - x01 - x10 + x11) * 0.5
        return ll, lh, hl, hh

    def forward(self, feature):
        ll, lh, hl, hh = self._haar_dwt2(feature)
        hf_energy = torch.sqrt(lh.square() + hl.square() + hh.square() + 1e-6)

        local_mean = F.avg_pool2d(ll, kernel_size=5, stride=1, padding=2, count_include_pad=False)
        local_contrast = self._standardize(ll - local_mean, dims=(-2, -1))

        channel_score = hf_energy.mean(dim=(-2, -1)) + 0.5 * local_contrast.abs().mean(dim=(-2, -1))
        channel_score = self._standardize(channel_score, dims=(1,))
        channel_att = 1.0 + self.channel_strength * torch.sigmoid(channel_score).unsqueeze(-1).unsqueeze(-1)

        spatial_score = hf_energy.mean(dim=1, keepdim=True) + local_contrast.abs().mean(dim=1, keepdim=True)
        spatial_att = torch.sigmoid(self._standardize(spatial_score, dims=(-2, -1)))

        alpha, beta, gamma = self.fusion_weights()
        hf_gate = torch.sigmoid(self._standardize(hf_energy, dims=(-2, -1)))
        hf_enhancement = self._standardize(hf_gate * hf_energy, dims=(-2, -1))

        channel_component = ll * channel_att
        spatial_component = ll * (1.0 + self.spatial_strength * spatial_att)
        hf_component = ll + self.contrast_weight * local_contrast + self.hf_weight * hf_enhancement

        fused = alpha * channel_component + beta * spatial_component + gamma * hf_component
        return fused


def fusion_weight_loss(embedding, fusion, max_patches=4096, entropy_weight=0.01):
    """Normal-patch compactness with a negative entropy regularizer."""
    flat = embedding.permute(0, 2, 3, 1).reshape(-1, embedding.shape[1])
    if flat.shape[0] > max_patches:
        idx = torch.randperm(flat.shape[0], device=flat.device)[:max_patches]
        flat = flat[idx]

    flat = F.normalize(flat, dim=1)
    center = flat.mean(dim=0, keepdim=True).detach()
    compact_loss = (flat - center).pow(2).sum(dim=1).mean()

    weights = fusion.fusion_weights()
    entropy_regularizer = (weights * torch.log(weights + 1e-8)).sum()
    return compact_loss + entropy_weight * entropy_regularizer


def make_backbone():
    weights = Wide_ResNet50_2_Weights.IMAGENET1K_V1
    net = wide_resnet50_2(weights=weights, progress=False)
    # Stop after layer3. The classification head and layer4 do not contribute.
    return nn.Sequential(
        nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool, net.layer1, net.layer2),
        net.layer3,
    ).requires_grad_(False).eval()


def embed(images, backbone, fusion):
    """Return one 1536-D vector per location on the enhanced stage-2 grid."""
    with torch.no_grad():
        x = backbone[0](images)
        y = backbone[1](x)
    fine, coarse = fusion(x), fusion(y)
    aligned = F.interpolate(coarse, size=fine.shape[-2:], mode="nearest")
    return torch.cat((fine, aligned), dim=1)
