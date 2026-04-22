# Uncertainty-Aware Bayesian KAN for Respiratory Triage

Code release for the paper:

`Uncertainty-Aware Bayesian Kolmogorov-Arnold Networks for Triage of Respiratory Diseases from Lung Sounds`

## Quickstart

Run the bundled demo package:

```bash
python scripts/train.py --config configs/sample_pack.yaml
```

Build a Chest-wall manifest:

```bash
python scripts/build_chest_wall_manifest.py \
  --dataset-root /path/to/chest-wall-audio \
  --output-manifest manifests/chest_wall_full.csv \
  --absolute-paths
```

Build a patient-level subset:

```bash
python scripts/build_subset.py \
  --input-manifest manifests/chest_wall_full.csv \
  --output-manifest manifests/chest_wall_subset.csv \
  --dataset chest_wall \
  --subjects-per-class 4
```

Train on the subset:

```bash
python scripts/train.py --config configs/chest_wall_subset.yaml
```

## Data Format

Required manifest columns:

- `dataset`
- `subject_id`
- `recording_id`
- `audio_path`
- `label`

Labels:

- `Healthy`
- `COPD`
- `Other abnormal respiratory disease`

Example manifest:

- [manifests/sample_manifest_example.csv](./manifests/sample_manifest_example.csv)

Sample layout:

```text
sample_data/
|-- audio/
|-- sample_manifest.csv
```

## Repository Layout

```text
bayeskan/
|-- configs/
|-- scripts/
|-- src/
|-- sample_data/
|-- manifests/
`-- tests/
```
