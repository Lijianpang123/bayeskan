from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from bayes_kan_respiratory_triage.data.chest_wall import (
    ChestWallBuildConfig,
    build_chest_wall_manifest,
)
from bayes_kan_respiratory_triage.data.manifest import save_manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a harmonized three-class manifest from the Chest-wall dataset."
    )
    parser.add_argument(
        "--dataset-root",
        required=True,
        help="Path to the extracted Chest-wall dataset audio directory.",
    )
    parser.add_argument(
        "--output-manifest",
        required=True,
        help="Path to the output CSV manifest.",
    )
    parser.add_argument(
        "--absolute-paths",
        action="store_true",
        help="Store absolute audio paths in the manifest.",
    )
    parser.add_argument(
        "--relative-to",
        default=None,
        help="Optional base directory used to store relative audio paths in the manifest.",
    )
    parser.add_argument(
        "--keep-all-filters",
        action="store_true",
        help="Keep all filter-specific replicas instead of retaining only the widest-band version.",
    )
    parser.add_argument(
        "--preferred-filter",
        default="E",
        help="Filter code to retain when keeping only one replica per auscultation event.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_root = Path(args.dataset_root).resolve()
    manifest = build_chest_wall_manifest(
        dataset_root,
        config=ChestWallBuildConfig(
            retain_widest_filter=not args.keep_all_filters,
            preferred_filter=args.preferred_filter,
            relative_to=None if args.absolute_paths else args.relative_to,
        ),
    )
    save_manifest(manifest, args.output_manifest)
    print(f"Wrote manifest to: {Path(args.output_manifest).resolve()}")
    print(f"Patients: {manifest['subject_id'].nunique()}")
    print(f"Recordings: {manifest['recording_id'].nunique()}")
    print("Class counts:")
    print(manifest[['subject_id', 'label']].drop_duplicates()['label'].value_counts().to_string())


if __name__ == "__main__":
    main()
