from __future__ import annotations

import torch

from bayes_kan_respiratory_triage.training.inference import (
    expected_entropy,
    monte_carlo_probabilities,
    mutual_information,
    predictive_entropy,
)


@torch.no_grad()
def predict_with_uncertainty(
    model,
    *,
    mfcc: torch.Tensor,
    chroma: torch.Tensor,
    mel: torch.Tensor,
    num_samples: int = 30,
) -> dict[str, torch.Tensor]:
    probabilities = monte_carlo_probabilities(
        model,
        mfcc=mfcc,
        chroma=chroma,
        mel=mel,
        num_samples=num_samples,
    )
    mean_prob = probabilities.mean(dim=0)
    return {
        "mean_probability": mean_prob,
        "predictive_entropy": predictive_entropy(probabilities),
        "expected_entropy": expected_entropy(probabilities),
        "mutual_information": mutual_information(probabilities),
    }

