"""Reusable training pipeline entry points."""

from __future__ import annotations

import json
from pathlib import Path

import joblib

from src.data.io import load_csv_dataset
from src.data.splits import create_stratified_splits, save_splits
from src.evaluation.metrics import classification_metrics
from src.models.registry import build_baseline_model
from src.preprocessing.text import preprocess_text


def run_training(config: dict) -> None:
    if config["model"]["family"] != "baseline":
        raise NotImplementedError("Transformer training will be added in a later roadmap step.")

    data_config = config["data"]
    required_columns = [data_config["text_column"], data_config["label_column"]]
    frame = load_csv_dataset(config["paths"]["raw_data"], required_columns)
    frame = frame.dropna(subset=required_columns).copy()
    frame["processed_text"] = frame[data_config["text_column"]].map(
        lambda value: preprocess_text(value, config["preprocessing"]["pipeline"])
    )

    splits = create_stratified_splits(
        frame=frame,
        label_column=data_config["label_column"],
        validation_size=data_config["validation_size"],
        test_size=data_config["test_size"],
        random_seed=config["project"]["random_seed"],
    )
    save_splits(splits, config["paths"]["processed_dir"])

    model = build_baseline_model(config)
    model.fit(splits.train["processed_text"], splits.train[data_config["label_column"]])

    validation_predictions = model.predict(splits.validation["processed_text"])
    validation_metrics = classification_metrics(
        y_true=splits.validation[data_config["label_column"]],
        y_pred=validation_predictions,
    )

    model_dir = Path(config["paths"]["baseline_model_dir"])
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_dir / f"{config['model']['name']}.joblib")

    tables_dir = Path(config["paths"]["tables_dir"])
    tables_dir.mkdir(parents=True, exist_ok=True)
    (tables_dir / f"{config['model']['name']}_validation_metrics.json").write_text(
        json.dumps(validation_metrics, indent=2),
        encoding="utf-8",
    )
