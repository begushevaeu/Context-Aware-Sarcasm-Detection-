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


def build_tfidf_logreg_pipeline(
    *,
    max_features: int = 50_000,
    ngram_range: tuple[int, int] = (1, 2),
    class_weight: str | dict | None = "balanced",
    random_seed: int = 42,
) -> Pipeline:
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=max_features,
                    ngram_range=ngram_range,
                    min_df=2,
                    max_df=0.95,
                    sublinear_tf=True,
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    solver="liblinear",
                    max_iter=1000,
                    class_weight=class_weight,
                    random_state=random_seed,
                ),
            ),
        ]
    )


def build_tfidf_linear_svm_pipeline(
    *,
    max_features: int = 50_000,
    ngram_range: tuple[int, int] = (1, 2),
    class_weight: str | dict | None = "balanced",
    random_seed: int = 42,
) -> Pipeline:
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=max_features,
                    ngram_range=ngram_range,
                    min_df=2,
                    max_df=0.95,
                    sublinear_tf=True,
                ),
            ),
            (
                "classifier",
                LinearSVC(
                    class_weight=class_weight,
                    random_state=random_seed,
                    max_iter=5000,
                    dual="auto",
                ),
            ),
        ]
    )


def build_baseline_pipeline(
    model_name: str,
    *,
    max_features: int = 50_000,
    ngram_range: tuple[int, int] = (1, 2),
    class_weight: str | dict | None = "balanced",
    random_seed: int = 42,
) -> Pipeline:
    if model_name == "tfidf_logreg":
        return build_tfidf_logreg_pipeline(
            max_features=max_features,
            ngram_range=ngram_range,
            class_weight=class_weight,
            random_seed=random_seed,
        )
    if model_name == "tfidf_linear_svm":
        return build_tfidf_linear_svm_pipeline(
            max_features=max_features,
            ngram_range=ngram_range,
            class_weight=class_weight,
            random_seed=random_seed,
        )
    raise ValueError(f"Unknown baseline model: {model_name}")


def baseline_param_grid(model_name: str) -> dict[str, list[float]]:
    if model_name in {"tfidf_logreg", "tfidf_linear_svm"}:
        return {"classifier__C": [0.5, 1.0, 2.0]}
    raise ValueError(f"Unknown baseline model: {model_name}")
