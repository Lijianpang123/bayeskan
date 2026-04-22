from __future__ import annotations

import torch
from torch import nn


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, dropout: float) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Dropout2d(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class FeatureBranchEncoder(nn.Module):
    def __init__(
        self,
        channels: list[int],
        *,
        embedding_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        blocks: list[nn.Module] = []
        in_channels = 1
        for index, out_channels in enumerate(channels):
            block_dropout = dropout if index >= 1 else 0.0
            blocks.append(ConvBlock(in_channels, out_channels, block_dropout))
            in_channels = out_channels
        self.backbone = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.projection = nn.Linear(channels[-1], embedding_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.backbone(x)
        x = self.pool(x).flatten(start_dim=1)
        return self.projection(x)


class TriBranchEncoder(nn.Module):
    def __init__(
        self,
        channels: list[int],
        *,
        embedding_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.mfcc_branch = FeatureBranchEncoder(
            channels,
            embedding_dim=embedding_dim,
            dropout=dropout,
        )
        self.chroma_branch = FeatureBranchEncoder(
            channels,
            embedding_dim=embedding_dim,
            dropout=dropout,
        )
        self.mel_branch = FeatureBranchEncoder(
            channels,
            embedding_dim=embedding_dim,
            dropout=dropout,
        )

    def forward(
        self,
        *,
        mfcc: torch.Tensor,
        chroma: torch.Tensor,
        mel: torch.Tensor,
    ) -> torch.Tensor:
        mfcc_embedding = self.mfcc_branch(mfcc)
        chroma_embedding = self.chroma_branch(chroma)
        mel_embedding = self.mel_branch(mel)
        return torch.cat([mfcc_embedding, chroma_embedding, mel_embedding], dim=-1)

