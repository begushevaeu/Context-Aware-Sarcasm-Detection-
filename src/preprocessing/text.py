"""Reusable text preprocessing functions."""

from __future__ import annotations

import re
import string

URL_PATTERN = re.compile(r"https?://\S+|www\.\S+")
WHITESPACE_PATTERN = re.compile(r"\s+")


def normalize_whitespace(text: str) -> str:
    return WHITESPACE_PATTERN.sub(" ", text).strip()


def remove_urls(text: str) -> str:
    return URL_PATTERN.sub("", text)


def minimal_preprocess(text: str) -> str:
    text = remove_urls(str(text))
    return normalize_whitespace(text.lower())


def aggressive_preprocess(text: str, stopwords: set[str] | None = None) -> str:
    text = minimal_preprocess(text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    tokens = text.split()
    if stopwords:
        tokens = [token for token in tokens if token not in stopwords]
    return " ".join(tokens)


def preprocess_text(text: str, pipeline: str) -> str:
    if pipeline == "minimal":
        return minimal_preprocess(text)
    if pipeline == "aggressive":
        return aggressive_preprocess(text)
    raise ValueError(f"Unknown preprocessing pipeline: {pipeline}")
