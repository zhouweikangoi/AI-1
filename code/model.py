"""Model: ConvNeXt backbone + ML-Decoder style label-query head + metadata bias.

Two design decisions worth recording:

1. Label-query decoder (ML-Decoder / Query2Label lineage).  Global-average-pool +
   FC treats classes independently and dilutes localised evidence.  With 10
   classes that co-occur heavily (2 labels: 19.8%, 3 labels: 11.9% of studies,
   and class 10 is the complement of the rest), a small set of label queries with
   cross-attention is strictly more expressive at negligible cost (10 x 768
   parameters, <1 ms).

2. Metadata bias.  ViewPosition is not a nuisance variable here: AP films,
   especially portable/recumbent ones, magnify the cardiomediastinal silhouette
   and inflate "Enlarged Cardiomediastinum" calls.  Feeding the view and
   orientation as a per-class logit offset lets the model absorb that base-rate
   shift.  The offset is a property of the sample, so it does change within-class
   ranking -- unlike a global per-class constant, which would be a monotonic
   transform and therefore have zero effect on AUC.
"""
from __future__ import annotations

import timm
import torch
import torch.nn as nn


class MLDecoder(nn.Module):
    def __init__(self, dim: int, num_classes: int, heads: int = 8, drop: float = 0.1,
                 layers: int = 1) -> None:
        super().__init__()
        self.q = nn.Parameter(torch.randn(num_classes, dim) * 0.02)
        self.self_blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(dim, heads, dim * 2, dropout=drop,
                                       batch_first=True, norm_first=True)
            for _ in range(layers)
        ])
        self.cross = nn.MultiheadAttention(dim, heads, dropout=drop, batch_first=True)
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.LayerNorm(dim), nn.Linear(dim, dim * 2), nn.GELU(), nn.Dropout(drop),
            nn.Linear(dim * 2, dim),
        )
        self.out = nn.Linear(dim, 1)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        b = tokens.shape[0]
        q = self.q[None].expand(b, -1, -1)
        for blk in self.self_blocks:
            q = blk(q)
        kv = self.norm_kv(tokens)
        attn, _ = self.cross(self.norm_q(q), kv, kv, need_weights=False)
        q = q + attn
        q = q + self.ffn(q)
        return self.out(q).squeeze(-1)  # (B, C)


class CXRNet(nn.Module):
    def __init__(
        self,
        backbone: str = "convnext_small.fb_in22k_ft_in1k",
        num_classes: int = 10,
        n_views: int = 5,
        n_orient: int = 3,
        meta_dim: int = 16,
        decoder_dim: int = 768,
        use_decoder: bool = True,
        use_meta: bool = True,
        drop: float = 0.1,
        drop_path: float = 0.1,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone
        self.backbone = timm.create_model(
            backbone, pretrained=pretrained, num_classes=0, global_pool="",
            drop_path_rate=drop_path,
        )
        c = self.backbone.num_features
        self.use_decoder = use_decoder
        self.use_meta = use_meta

        self.neck = nn.Sequential(
            nn.Conv2d(c, decoder_dim, 1, bias=False),
            nn.GroupNorm(32, decoder_dim),
            nn.GELU(),
        )
        self.head = MLDecoder(decoder_dim, num_classes, drop=drop) if use_decoder \
            else nn.Linear(decoder_dim, num_classes)
        self.drop = nn.Dropout(drop)

        if use_meta:
            self.view_emb = nn.Embedding(n_views, meta_dim)
            self.ori_emb = nn.Embedding(n_orient, meta_dim)
            self.meta_bias = nn.Sequential(
                nn.Linear(2 * meta_dim, 64), nn.GELU(), nn.Linear(64, num_classes),
            )
            nn.init.zeros_(self.meta_bias[-1].weight)
            nn.init.zeros_(self.meta_bias[-1].bias)

    # ------------------------------------------------------------------
    def features(self, x: torch.Tensor) -> torch.Tensor:
        f = self.backbone(x)
        if f.dim() == 2:  # pooled ViT output
            f = f[:, :, None, None]
        return self.neck(f).flatten(2).transpose(1, 2)  # B,N,D

    def forward(self, x: torch.Tensor, view: torch.Tensor | None = None,
                orient: torch.Tensor | None = None) -> torch.Tensor:
        t = self.features(x)
        if self.use_decoder:
            logits = self.head(t)
        else:
            logits = self.head(self.drop(t.mean(dim=1)))
        if self.use_meta and view is not None and orient is not None:
            m = torch.cat([self.view_emb(view), self.ori_emb(orient)], dim=-1)
            logits = logits + self.meta_bias(m)
        return logits

    # ------------------------------------------------------------------
    def set_backbone_trainable(self, flag: bool) -> None:
        for p in self.backbone.parameters():
            p.requires_grad = flag

    def param_groups(self, lr_backbone: float, lr_head: float, wd: float):
        bb, hd = [], []
        for n, p in self.named_parameters():
            if not p.requires_grad:
                continue
            (bb if n.startswith("backbone.") else hd).append(p)
        groups = []
        if bb:
            groups.append({"params": bb, "lr": lr_backbone, "weight_decay": wd})
        if hd:
            groups.append({"params": hd, "lr": lr_head, "weight_decay": wd})
        return groups


def build_model(name: str, num_classes: int = 10, **kw) -> CXRNet:
    return CXRNet(backbone=name, num_classes=num_classes, **kw)
