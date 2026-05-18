"""Command-line entry point for project training runs."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.training.pipeline import run_training
from src.utils.config import load_config
from src.utils.seed import set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a sarcasm detection experiment.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="Path to the experiment configuration file.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    set_seed(config["project"]["random_seed"])
    run_training(config)


if __name__ == "__main__":
    main()
