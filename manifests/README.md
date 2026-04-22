# Manifest Notes

This directory stores manifest files rather than raw audio.

## Required columns

- `dataset`
- `subject_id`
- `recording_id`
- `audio_path`
- `label`

## Label space

For the public release, use the paper's three-class patient-level triage labels:

- `Healthy`
- `COPD`
- `Other abnormal respiratory disease`

## Bundled sample size

- 24 subjects per class
- 72 subjects total
- 1 recording per subject

## File path convention

`audio_path` should point to a waveform file relative to the repository root or to an absolute local path.

The included `sample_manifest_example.csv` is only a format example and does not contain bundled raw audio.
