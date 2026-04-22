from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, WeightedRandomSampler

from bayes_kan_respiratory_triage.config import ExperimentConfig
from bayes_kan_respiratory_triage.data.sample_dataset import (
    CLASS_NAMES,
    SegmentFeatureDataset,
    apply_feature_normalizer,
    build_segment_samples,
    fit_feature_normalizer,
    split_manifest_by_subject,
    summarize_manifest,
)
from bayes_kan_respiratory_triage.data.manifest import load_manifest
from bayes_kan_respiratory_triage.models.triage import BayesKANTriageModel
from bayes_kan_respiratory_triage.training.inference import monte_carlo_probabilities
from bayes_kan_respiratory_triage.training.losses import elbo_loss, linear_beta_schedule
from bayes_kan_respiratory_triage.training.metrics import compute_patient_level_metrics
from bayes_kan_respiratory_triage.utils.seed import set_global_seed


@dataclass(slots=True)
class RunArtifacts:
    train_summary: dict[str, int]
    val_summary: dict[str, int]
    test_summary: dict[str, int]
    best_epoch: int
    val_metrics: dict[str, float]
    test_metrics: dict[str, float]


def _class_weights_from_subjects(manifest) -> torch.Tensor:
    subject_labels = manifest[["subject_id", "label"]].drop_duplicates()
    counts = subject_labels["label"].value_counts()
    weights = []
    for label in CLASS_NAMES:
        count = int(counts.get(label, 0))
        if count == 0:
            weights.append(0.0)
        else:
            weights.append(1.0 / count)
    weight_tensor = torch.tensor(weights, dtype=torch.float32)
    return weight_tensor / weight_tensor.sum() * len(weights)


def _segment_sample_weights(samples: list[dict[str, object]], class_weights: torch.Tensor) -> torch.Tensor:
    weights = []
    for sample in samples:
        label_index = int(sample["label"].item())
        weights.append(float(class_weights[label_index].item()))
    return torch.tensor(weights, dtype=torch.double)


def _create_loader(
    samples: list[dict[str, object]],
    *,
    batch_size: int,
    sample_weights: torch.Tensor | None = None,
    shuffle: bool = False,
) -> DataLoader:
    dataset = SegmentFeatureDataset(samples)
    if sample_weights is not None:
        sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(sample_weights),
            replacement=True,
        )
        return DataLoader(dataset, batch_size=batch_size, sampler=sampler)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def _move_batch(batch: dict[str, object], device: torch.device) -> dict[str, torch.Tensor]:
    return {
        "mfcc": batch["mfcc"].to(device),
        "chroma": batch["chroma"].to(device),
        "mel": batch["mel"].to(device),
        "label": batch["label"].to(device),
    }


@torch.no_grad()
def _evaluate_segment_dataset(
    model: BayesKANTriageModel,
    samples: list[dict[str, object]],
    *,
    batch_size: int,
    mc_samples: int,
    device: torch.device,
) -> dict[str, float]:
    loader = _create_loader(samples, batch_size=batch_size, shuffle=False)
    model.eval()

    per_recording_segments: dict[str, list[np.ndarray]] = defaultdict(list)
    recording_subject: dict[str, str] = {}
    recording_label: dict[str, int] = {}

    for batch in loader:
        tensors = _move_batch(batch, device)
        probabilities = monte_carlo_probabilities(
            model,
            mfcc=tensors["mfcc"],
            chroma=tensors["chroma"],
            mel=tensors["mel"],
            num_samples=mc_samples,
        ).mean(dim=0)

        for row_index, probability in enumerate(probabilities.cpu().numpy()):
            recording_id = batch["recording_id"][row_index]
            per_recording_segments[recording_id].append(probability)
            recording_subject[recording_id] = batch["subject_id"][row_index]
            recording_label[recording_id] = int(batch["label"][row_index].item())

    patient_probs: dict[str, list[np.ndarray]] = defaultdict(list)
    patient_labels: dict[str, int] = {}

    for recording_id, segment_probs in per_recording_segments.items():
        recording_mean = np.mean(np.stack(segment_probs, axis=0), axis=0)
        subject_id = recording_subject[recording_id]
        patient_probs[subject_id].append(recording_mean)
        patient_labels[subject_id] = recording_label[recording_id]

    ordered_subjects = sorted(patient_probs)
    y_true: list[int] = []
    y_prob_rows: list[np.ndarray] = []
    for subject_id in ordered_subjects:
        patient_mean = np.mean(np.stack(patient_probs[subject_id], axis=0), axis=0)
        y_prob_rows.append(patient_mean)
        y_true.append(patient_labels[subject_id])

    y_prob = np.stack(y_prob_rows, axis=0)
    y_pred = y_prob.argmax(axis=1).tolist()
    return compute_patient_level_metrics(y_true=y_true, y_pred=y_pred, y_prob=y_prob)


def run_training_pipeline(
    config: ExperimentConfig,
    *,
    config_path: str | Path,
) -> RunArtifacts:
    set_global_seed(config.project.seed)

    if not config.data.manifest_path:
        raise ValueError("The config must define data.manifest_path for the training run.")

    manifest_path = Path(config.data.manifest_path)
    if not manifest_path.is_absolute():
        manifest_path = Path(config_path).resolve().parent.parent / manifest_path

    manifest = load_manifest(manifest_path)
    train_manifest, val_manifest, test_manifest = split_manifest_by_subject(
        manifest,
        config.release,
        seed=config.project.seed,
    )

    train_samples = build_segment_samples(
        train_manifest,
        manifest_path=manifest_path,
        data_config=config.data,
        feature_config=config.features,
    )
    val_samples = build_segment_samples(
        val_manifest,
        manifest_path=manifest_path,
        data_config=config.data,
        feature_config=config.features,
    )
    test_samples = build_segment_samples(
        test_manifest,
        manifest_path=manifest_path,
        data_config=config.data,
        feature_config=config.features,
    )

    normalizer = fit_feature_normalizer(train_samples)
    train_samples = apply_feature_normalizer(train_samples, normalizer)
    val_samples = apply_feature_normalizer(val_samples, normalizer)
    test_samples = apply_feature_normalizer(test_samples, normalizer)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = BayesKANTriageModel(config.model).to(device)
    optimizer = AdamW(
        model.parameters(),
        lr=config.training.learning_rate,
        weight_decay=config.training.weight_decay,
    )
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=config.training.lr_scheduler_factor,
        patience=config.training.lr_scheduler_patience,
        min_lr=config.training.min_learning_rate,
    )

    class_weights = _class_weights_from_subjects(train_manifest).to(device)
    sample_weights = _segment_sample_weights(train_samples, class_weights.cpu())
    train_loader = _create_loader(
        train_samples,
        batch_size=config.training.batch_size,
        sample_weights=sample_weights,
    )

    best_state = deepcopy(model.state_dict())
    best_epoch = 0
    best_val_metrics = {"macro_f1": float("-inf")}
    epochs_without_improvement = 0

    for epoch in range(config.training.max_epochs):
        model.train()
        beta = linear_beta_schedule(
            epoch=epoch,
            start=config.training.kl_beta_start,
            end=config.training.kl_beta_end,
            warmup_epochs=config.training.kl_warmup_epochs,
        )

        for batch in train_loader:
            tensors = _move_batch(batch, device)
            optimizer.zero_grad()
            logits = model(
                mfcc=tensors["mfcc"],
                chroma=tensors["chroma"],
                mel=tensors["mel"],
                stochastic=True,
            )
            loss, _, _ = elbo_loss(
                logits=logits,
                targets=tensors["label"],
                kl_divergence=model.kl_divergence() / max(len(train_samples), 1),
                beta=beta,
                class_weights=class_weights,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=config.training.gradient_clip_norm,
            )
            optimizer.step()

        val_metrics = _evaluate_segment_dataset(
            model,
            val_samples,
            batch_size=config.training.batch_size,
            mc_samples=config.training.mc_samples,
            device=device,
        )
        scheduler.step(val_metrics["macro_f1"])

        if val_metrics["macro_f1"] > best_val_metrics["macro_f1"]:
            best_state = deepcopy(model.state_dict())
            best_val_metrics = val_metrics
            best_epoch = epoch + 1
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= config.training.early_stopping_patience:
            break

    model.load_state_dict(best_state)
    test_metrics = _evaluate_segment_dataset(
        model,
        test_samples,
        batch_size=config.training.batch_size,
        mc_samples=config.training.mc_samples,
        device=device,
    )

    return RunArtifacts(
        train_summary=summarize_manifest(train_manifest),
        val_summary=summarize_manifest(val_manifest),
        test_summary=summarize_manifest(test_manifest),
        best_epoch=best_epoch,
        val_metrics=best_val_metrics,
        test_metrics=test_metrics,
    )
