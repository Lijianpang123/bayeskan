from __future__ import annotations

import torch


def monte_carlo_probabilities(
    model,
    *,
    mfcc: torch.Tensor,
    chroma: torch.Tensor,
    mel: torch.Tensor,
    num_samples: int,
) -> torch.Tensor:
    probabilities = []
    for _ in range(num_samples):
        logits = model(mfcc=mfcc, chroma=chroma, mel=mel, stochastic=True)
        probabilities.append(torch.softmax(logits, dim=-1))
    return torch.stack(probabilities, dim=0)


def predictive_entropy(probabilities: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    mean_prob = probabilities.mean(dim=0)
    return -(mean_prob * (mean_prob + eps).log()).sum(dim=-1)


def expected_entropy(probabilities: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    sample_entropies = -(probabilities * (probabilities + eps).log()).sum(dim=-1)
    return sample_entropies.mean(dim=0)


def mutual_information(probabilities: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    pe = predictive_entropy(probabilities, eps=eps)
    ee = expected_entropy(probabilities, eps=eps)
    return pe - ee

