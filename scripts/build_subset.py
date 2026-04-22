from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from bayes_kan_respiratory_triage.data.manifest import load_manifest
from bayes_kan_respiratory_triage.data.subset import (
    PatientSubsetConfig,
    build_patient_level_subset,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create a patient-level subset manifest from a full manifest."
    )
    parser.add_argument("--input-manifest", required=True, help="Path to the full CSV manifest.")
    parser.add_argument("--output-manifest", required=True, help="Path to the output CSV manifest.")
    parser.add_argument(
        "--dataset",
        default="chest_wall",
        help="Dataset name to retain before subset sampling.",
    )
    parser.add_argument(
        "--subjects-per-class",
        type=int,
        default=4,
        help="Number of subjects per class for the subset.",
    )
    parser.add_argument("--seed", type=int, default=2026, help="Random seed.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = load_manifest(args.input_manifest)
    subset = build_patient_level_subset(
        manifest,
        PatientSubsetConfig(
            subjects_per_class=args.subjects_per_class,
            seed=args.seed,
            dataset_name=args.dataset,
        ),
    )
    output_path = Path(args.output_manifest)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    subset.to_csv(output_path, index=False)
    print(f"Wrote subset manifest to: {output_path}")
    print(f"Patients: {subset['subject_id'].nunique()}")
    print(f"Recordings: {subset['recording_id'].nunique()}")


if __name__ == "__main__":
    main()
