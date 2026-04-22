from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(slots=True)
class ProjectConfig:
    seed: int = 2026
    experiment_name: str = "pooled_internal_bayes_kan"


@dataclass(slots=True)
class DataConfig:
    manifest_path: str | None = None
    dataset_names: list[str] = field(default_factory=list)
    sample_rate: int = 8000
    segment_seconds: float = 5.0
    segment_overlap: float = 0.5
    bandpass_low_hz: float = 50.0
    bandpass_high_hz: float = 2000.0
    min_duration_seconds: float = 1.0


@dataclass(slots=True)
class ReleaseConfig:
    mode: str = "sample"
    subset_subjects_per_class: int = 4
    subset_dataset: str = "chest_wall"
    subset_val_subjects_per_class: int = 1
    subset_test_subjects_per_class: int = 1


@dataclass(slots=True)
class FeatureConfig:
    n_fft: int = 512
    win_length: int = 200
    hop_length: int = 80
    n_mels: int = 128
    n_mfcc: int = 40
    n_chroma: int = 12
    target_frames: int = 500


@dataclass(slots=True)
class ModelConfig:
    encoder_channels: list[int] = field(default_factory=lambda: [32, 64, 128])
    branch_embedding_dim: int = 128
    encoder_dropout: float = 0.20
    fused_dim: int = 384
    kan_hidden_dim: int = 128
    num_classes: int = 3
    spline_grid_size: int = 8
    spline_order: int = 3


@dataclass(slots=True)
class TrainingConfig:
    batch_size: int = 32
    max_epochs: int = 100
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    gradient_clip_norm: float = 5.0
    early_stopping_patience: int = 15
    lr_scheduler_patience: int = 5
    lr_scheduler_factor: float = 0.5
    min_learning_rate: float = 1e-6
    kl_beta_start: float = 0.01
    kl_beta_end: float = 1.00
    kl_warmup_epochs: int = 20
    mc_samples: int = 30


@dataclass(slots=True)
class ExperimentConfig:
    project: ProjectConfig = field(default_factory=ProjectConfig)
    data: DataConfig = field(default_factory=DataConfig)
    release: ReleaseConfig = field(default_factory=ReleaseConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ExperimentConfig":
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return cls(
            project=ProjectConfig(**raw.get("project", {})),
            data=DataConfig(**raw.get("data", {})),
            release=ReleaseConfig(**raw.get("release", {})),
            features=FeatureConfig(**raw.get("features", {})),
            model=ModelConfig(**raw.get("model", {})),
            training=TrainingConfig(**raw.get("training", {})),
        )


def as_nested_dict(config: ExperimentConfig) -> dict[str, dict[str, Any]]:
    return {
        "project": asdict(config.project),
        "data": asdict(config.data),
        "release": asdict(config.release),
        "features": asdict(config.features),
        "model": asdict(config.model),
        "training": asdict(config.training),
    }
