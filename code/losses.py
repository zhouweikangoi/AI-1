"""Losses.

Primary: Asymmetric Loss (ASL, Ridnik et al., ICCV 2021).

Why ASL is the right default here, beyond "it is the de-facto multi-label loss":
the competition's annotation protocol is "positively mentioned in the report AND
visible in the image", i.e. high precision / low recall.  A finding that exists
but was not mentioned is labelled negative, so the negative set carries
systematic label noise.  ASL's asymmetric hard clipping exists precisely to drop
easy/probably-mislabeled negatives, which matches that noise structure.

Optional: a pairwise AUC surrogate applied to the rarest classes only.  It is a
cheap stand-in for full Deep AUC Maximisation (Yuan et al., ICCV 2021) -- the
method that won the CheXpert competition -- without the min-max instability that
would be risky to tune inside a 7-day window.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class AsymmetricLoss(nn.Module):
    def __init__(
        self,
        gamma_neg: float = 4.0,
        gamma_pos: float = 0.0,
        clip: float = 0.05,
        eps: float = 1e-8,
        class_weights: torch.Tensor | None = None,
        label_smooth: float = 0.0,
    ) -> None:
        super().__init__()
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip = clip
        self.eps = eps
        self.label_smooth = label_smooth
        if class_weights is not None:
            self.register_buffer("class_weights", class_weights.float())
        else:
            self.class_weights = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if self.label_smooth > 0:
            targets = targets * (1 - self.label_smooth) + 0.5 * self.label_smooth

        p = torch.sigmoid(logits)
        p_neg = torch.clamp(p - self.clip, min=0.0)

        log_pos = torch.log(torch.clamp(p, min=self.eps))
        log_neg = torch.log(torch.clamp(1.0 - p_neg, min=self.eps))

        loss_pos = targets * log_pos * torch.pow(1.0 - p, self.gamma_pos)
        loss_neg = (1.0 - targets) * log_neg * torch.pow(p_neg, self.gamma_neg)

        loss = -(loss_pos + loss_neg)
        if self.class_weights is not None:
            loss = loss * self.class_weights
        return loss.sum(dim=1).mean()


class PairwiseAUCLoss(nn.Module):
    """Differentiable AUC surrogate for one binary column.

    Maximising AUC means every positive should outrank every negative.  With a
    batch of B we have B+ x B- pairs, which is cheap enough when only applied to
    a few rare classes.  Uses the logistic surrogate: loss = mean softplus(-(s+ - s-)).
    """

    def __init__(self, margin: float = 0.0, max_pairs: int = 8192) -> None:
        super().__init__()
        self.margin = margin
        self.max_pairs = max_pairs

    def forward(self, score: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pos = score[target > 0.5]
        neg = score[target <= 0.5]
        if pos.numel() == 0 or neg.numel() == 0:
            return score.new_zeros(())
        n = min(pos.numel() * neg.numel(), self.max_pairs)
        d = (pos[:, None] - neg[None, :]).reshape(-1)
        if d.numel() > n:
            idx = torch.randint(0, d.numel(), (n,), device=d.device)
            d = d[idx]
        return F.softplus(-(d - self.margin)).mean()


class CombinedLoss(nn.Module):
    """ASL over all classes + optional pairwise-AUC term on selected classes."""

    def __init__(
        self,
        asl: AsymmetricLoss,
        auc_classes: list[int] | None = None,
        auc_weight: float = 0.0,
    ) -> None:
        super().__init__()
        self.asl = asl
        self.auc_classes = auc_classes or []
        self.auc_weight = auc_weight
        self.auc = PairwiseAUCLoss()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> tuple[torch.Tensor, dict]:
        base = self.asl(logits, targets)
        parts = {"asl": float(base.detach())}
        if self.auc_weight > 0 and self.auc_classes:
            extra = logits.new_zeros(())
            for c in self.auc_classes:
                extra = extra + self.auc(logits[:, c], targets[:, c])
            extra = extra / len(self.auc_classes)
            parts["auc"] = float(extra.detach())
            return base + self.auc_weight * extra, parts
        return base, parts


def build_asl_from_labels(labels, gamma_neg=4.0, gamma_pos=0.0, clip=0.05,
                          power=0.5, label_smooth=0.0) -> AsymmetricLoss:
    """Class weights = (1/freq) ** power, normalised to mean 1.

    power=0 disables weighting; power=1 fully equalises class contributions.
    We use a partial power because AUC is computed per class and does not need
    the classes to be equally frequent, only to have enough signal.
    """
    import numpy as np

    freq = np.clip(np.asarray(labels, dtype=np.float64).mean(axis=0), 1e-4, None)
    w = (1.0 / freq) ** power
    w = w / w.mean()
    return AsymmetricLoss(
        gamma_neg=gamma_neg, gamma_pos=gamma_pos, clip=clip,
        class_weights=torch.tensor(w, dtype=torch.float32), label_smooth=label_smooth,
    )
