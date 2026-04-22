# Uncertainty-Aware Bayesian KAN for Respiratory Triage

This repository is a clean code release for the paper:

`Uncertainty-Aware Bayesian Kolmogorov-Arnold Networks for Triage of Respiratory Diseases from Lung Sounds`

The scope of this repository is intentionally narrow:

- reproduce the audio preprocessing pipeline
- reproduce the feature extraction pipeline
- reproduce the tri-branch encoder and Bayes-KAN classifier
- support patient-level training, inference, calibration, and uncertainty estimation

The repository does not aim to include manuscript-only assets such as:

- figure-generation notebooks
- paper tables in manuscript format
- journal submission files

## Release scope

The repository is designed to ship with:

- a minimal runnable dataset setup
- a bundled synthetic sample audio subset
- a patient-level sample manifest
- the full preprocessing and model code needed to run the pipeline end to end

The repository is not designed to bundle the full multi-database paper reproduction workflow as the default public entry point.

The repository now includes a bundled synthetic demo subset with 72 recordings so that users can run the pipeline immediately after cloning.

This bundled subset is:

- synthetic
- balanced across the three triage classes
- 72 recordings in total
- 24 subjects per class
- meant only for smoke testing and onboarding

It is not the dataset used to produce the manuscript results.

For a public-data release, we still recommend using a very small patient-level subset drawn from the Chest-wall lung sound dataset because:

- it is operationally simpler than the full pooled setup
- it supports the three-class triage label space used in the paper
- it is suitable for a smoke test and quickstart walkthrough

See [docs/data_release_strategy.md](./docs/data_release_strategy.md) for the proposed data policy.

## Planned workflow

1. Prepare a patient-level sample manifest with the required columns.
2. Apply patient-level splitting before any segmentation or augmentation.
3. Preprocess audio and extract MFCC, log-Mel, and chroma features.
4. Train the tri-branch encoder with the Bayes-KAN head.
5. Run Monte Carlo posterior inference for patient-level triage and uncertainty.

## Sample dataset layout

The expected manifest format is documented in:

- [manifests/sample_manifest_example.csv](./manifests/sample_manifest_example.csv)

The recommended sample folder layout is:

```text
sample_data/
|-- audio/
|   |-- healthy_s001_r01.wav
|   |-- copd_s101_r01.wav
|   `-- ...
`-- sample_manifest.csv
```

Required manifest columns:

- `dataset`
- `subject_id`
- `recording_id`
- `audio_path`
- `label`

Recommended triage labels:

- `Healthy`
- `COPD`
- `Other abnormal respiratory disease`

Bundled sample scale:

- 24 subjects per class
- 72 subjects total
- 1 recording per subject

## Quickstart

Run the bundled sample package directly:

```bash
python scripts/train.py --config configs/sample_pack.yaml
```

Build a Chest-wall manifest from an extracted dataset folder:

```bash
python scripts/build_chest_wall_manifest.py \
  --dataset-root /path/to/chest-wall-audio \
  --output-manifest manifests/chest_wall_full.csv \
  --absolute-paths
```

Create a small patient-level subset manifest:

```bash
python scripts/build_subset.py \
  --input-manifest manifests/chest_wall_full.csv \
  --output-manifest manifests/chest_wall_subset.csv \
  --dataset chest_wall \
  --subjects-per-class 4
```

Run the chest-wall subset training pipeline:

```bash
python scripts/train.py --config configs/chest_wall_subset.yaml
```

## Repository layout

```text
bayes-kan-respiratory-triage/
|-- configs/
|-- scripts/
|-- src/
|   `-- bayes_kan_respiratory_triage/
|       |-- data/
|       |-- features/
|       |-- models/
|       |-- training/
|       |-- inference/
|       `-- utils/
|-- tests/
|-- .gitignore
|-- pyproject.toml
`-- requirements.txt
```

## Current status

This initial scaffold sets up the model-oriented package structure and core modules for:

- waveform preprocessing
- time-frequency feature extraction
- tri-branch convolutional encoding
- Bayesian KAN layers and head
- ELBO-based training utilities
- Monte Carlo predictive uncertainty
- patient-level subset generation from a full manifest

## Next implementation steps

- add a concrete quickstart training runner
- add a concrete quickstart inference runner
- add temperature scaling and selective triage evaluation scripts
- add unit tests for the KAN layer and feature extraction pipeline
