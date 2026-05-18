"""Dataset loading helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd


def load_csv_dataset(path: str | Path, required_columns: Iterable[str]) -> pd.DataFrame:
    dataset_path = Path(path)
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {dataset_path}. Place the raw SARC file in data/raw/ "
            "or update configs/default.yaml."
        )

    frame = pd.read_csv(dataset_path)
    missing_columns = [column for column in required_columns if column not in frame.columns]
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {missing_columns}")

    return frame
