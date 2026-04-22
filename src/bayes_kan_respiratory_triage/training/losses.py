from __future__ import annotations

import torch
from torch import nn


def weighted_cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    class_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    return nn.functional.cross_entropy(logits, targets, weight=class_weights)


def linear_beta_schedule(
    *,
    epoch: int,
    start: float,
    end: float,
    warmup_epochs: int,
) -> float:
    if warmup_epochs <= 0:
        return end
    progress = min(max(epoch, 0), warmup_epochs) / warmup_epochs
    return start + (end - start) * progress


def elbo_loss(
    *,
    logits: torch.Tensor,
    targets: torch.Tensor,
    kl_divergence: torch.Tensor,
    beta: float,
    class_weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    ce = weighted_cross_entropy(logits, targets, class_weights=class_weights)
    loss = ce + beta * kl_divergence
    return loss, ce, kl_divergence

