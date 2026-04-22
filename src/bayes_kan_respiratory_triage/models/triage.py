from __future__ import annotations

import torch
from torch import nn

from bayes_kan_respiratory_triage.config import ModelConfig
from bayes_kan_respiratory_triage.models.bayes_kan import BayesKANHead
from bayes_kan_respiratory_triage.models.encoder import TriBranchEncoder


class BayesKANTriageModel(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.encoder = TriBranchEncoder(
            config.encoder_channels,
            embedding_dim=config.branch_embedding_dim,
            dropout=config.encoder_dropout,
        )
        self.classifier = BayesKANHead(
            in_features=config.fused_dim,
            hidden_features=config.kan_hidden_dim,
            out_features=config.num_classes,
            grid_size=config.spline_grid_size,
            spline_order=config.spline_order,
        )

    def forward(
        self,
        *,
        mfcc: torch.Tensor,
        chroma: torch.Tensor,
        mel: torch.Tensor,
        stochastic: bool = True,
    ) -> torch.Tensor:
        fused = self.encoder(mfcc=mfcc, chroma=chroma, mel=mel)
        return self.classifier(fused, stochastic=stochastic)

    def kl_divergence(self) -> torch.Tensor:
        return self.classifier.kl_divergence()

