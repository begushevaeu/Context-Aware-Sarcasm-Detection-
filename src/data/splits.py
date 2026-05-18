"""Stratified dataset splitting helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


@dataclass(frozen=True)
class DatasetSplits:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame


def create_stratified_splits(
    frame: pd.DataFrame,
    label_column: str,
    validation_size: float,
    test_size: float,
    random_seed: int,
) -> DatasetSplits:
    train_validation, test = train_test_split(
        frame,
        test_size=test_size,
        stratify=frame[label_column],
        random_state=random_seed,
    )

    adjusted_validation_size = validation_size / (1.0 - test_size)
    train, validation = train_test_split(
        train_validation,
        test_size=adjusted_validation_size,
        stratify=train_validation[label_column],
        random_state=random_seed,
    )

    return DatasetSplits(train=train, validation=validation, test=test)


def save_splits(splits: DatasetSplits, output_dir: str | Path) -> None:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    splits.train.to_csv(output_path / "train.csv", index=False)
    splits.validation.to_csv(output_path / "validation.csv", index=False)
    splits.test.to_csv(output_path / "test.csv", index=False)
