"""Model factory functions."""

from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


def build_baseline_model(config: dict) -> Pipeline:
    training_config = config["training"]
    model_name = config["model"]["name"]

    vectorizer = TfidfVectorizer(
        max_features=training_config["max_features"],
        ngram_range=tuple(training_config["ngram_range"]),
    )

    if model_name == "tfidf_logreg":
        classifier = LogisticRegression(
            max_iter=1000,
            class_weight=training_config.get("class_weight"),
            n_jobs=-1,
        )
    elif model_name == "tfidf_linear_svm":
        classifier = LinearSVC(class_weight=training_config.get("class_weight"))
    else:
        raise ValueError(f"Unknown baseline model: {model_name}")

    return Pipeline(
        steps=[
            ("tfidf", vectorizer),
            ("classifier", classifier),
        ]
    )
