"""Prediction helpers for saved models."""

from __future__ import annotations

from pathlib import Path

import joblib


def load_model(path: str | Path):
    return joblib.load(Path(path))


def predict_texts(model, texts: list[str]):
    return model.predict(texts)
