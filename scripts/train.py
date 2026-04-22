from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the Bayes-KAN training pipeline.")
    parser.add_argument(
        "--config",
        default=str(ROOT / "configs" / "default.yaml"),
        help="Path to the experiment YAML config.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    from bayes_kan_respiratory_triage.config import ExperimentConfig
    from bayes_kan_respiratory_triage.training.sample_pipeline import run_training_pipeline

    config_path = Path(args.config).resolve()
    config = ExperimentConfig.from_yaml(config_path)
    artifacts = run_training_pipeline(config, config_path=config_path)

    print(f"Loaded experiment config: {config.project.experiment_name}")
    print("Split summary:")
    print(f"  train: {artifacts.train_summary['patients']} patients / {artifacts.train_summary['recordings']} recordings")
    print(f"  val:   {artifacts.val_summary['patients']} patients / {artifacts.val_summary['recordings']} recordings")
    print(f"  test:  {artifacts.test_summary['patients']} patients / {artifacts.test_summary['recordings']} recordings")
    print(f"Best epoch: {artifacts.best_epoch}")
    print("Validation metrics:")
    for key, value in artifacts.val_metrics.items():
        print(f"  {key}: {value:.4f}")
    print("Test metrics:")
    for key, value in artifacts.test_metrics.items():
        print(f"  {key}: {value:.4f}")


if __name__ == "__main__":
    main()
