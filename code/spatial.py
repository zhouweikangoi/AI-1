"""Spatial summary statistics of one encoder pass.

Everything here is a deterministic, parameter-free reduction of the feature maps
that the shipped network already computes; the pooled global vector used by the
existing readouts is one of the blocks.  The point is to recover the position
and focal information that global average pooling throws away, at zero extra
encoder cost (SPP-Net, He et al. 2014, arXiv:1406.4729, is the reference for
multi-region pooling).
"""
from __future__ import annotations

import torch


def pool_blocks(feat: torch.Tensor, top_frac: float = 0.10) -> torch.Tensor:
    """(B, C, H, W) -> (B, 7C) in the order [gap, regions(4), std, top-k].

    One array per level so downstream code carries a single vector per image;
    `split_blocks` slices it back into the named parts.
    """
    B, C, H, W = feat.shape
    f = feat.float()
    gap = f.mean(dim=(2, 3))                                   # B,C
    h2, w2 = H // 2, W // 2
    # 2x2 regional means; floor/ceil split so no row or column is dropped
    reg = torch.stack([
        f[:, :, :h2, :w2].mean(dim=(2, 3)),
        f[:, :, :h2, w2:].mean(dim=(2, 3)),
        f[:, :, h2:, :w2].mean(dim=(2, 3)),
        f[:, :, h2:, w2:].mean(dim=(2, 3)),
    ], dim=1)                                                  # B,4,C
    std = f.std(dim=(2, 3), unbiased=False)                    # B,C
    k = max(1, int(round(H * W * top_frac)))
    topk = f.flatten(2).topk(k, dim=2).values.mean(dim=2)      # B,C
    return torch.cat([gap, reg.flatten(1), std, topk], dim=1)


def block_sizes(c: int) -> dict[str, int]:
    return {"gap": c, "reg": 4 * c, "std": c, "topk": c}


def split_blocks(vec: torch.Tensor | "object", c: int) -> dict[str, "object"]:
    """Slice the concatenated vector back into named blocks."""
    n = 7 * c
    assert vec.shape[-1] == n, (vec.shape, n)
    gap = vec[..., :c]
    reg = vec[..., c:5 * c].reshape(*vec.shape[:-1], 4, c)
    std = vec[..., 5 * c:6 * c]
    topk = vec[..., 6 * c:]
    return {"gap": gap, "reg": reg, "std": std, "topk": topk}


def stage2_vector(feat: torch.Tensor) -> torch.Tensor:
    """(B, C2, H, W) at the 40x40 level -> (B, 5*C2) = [gap, 2x2 regions].

    This is the block the fold-0 screen ranked first: it is the highest-resolution
    map the encoder still produces before the last downsampling, so it retains
    the focal and positional detail that global pooling of the final map removes.
    """
    B, C, H, W = feat.shape
    f = feat.float()
    gap = f.mean(dim=(2, 3))
    h2, w2 = H // 2, W // 2
    reg = torch.stack([
        f[:, :, :h2, :w2].mean(dim=(2, 3)),
        f[:, :, :h2, w2:].mean(dim=(2, 3)),
        f[:, :, h2:, :w2].mean(dim=(2, 3)),
        f[:, :, h2:, w2:].mean(dim=(2, 3)),
    ], dim=1)
    return torch.cat([gap, reg.flatten(1)], dim=1)
