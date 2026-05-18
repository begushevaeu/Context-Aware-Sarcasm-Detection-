"""Step 3: train and evaluate classical TF-IDF baselines."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import GridSearchCV, StratifiedShuffleSplit

from src.evaluation.metrics import classification_metrics
from src.models.registry import baseline_param_grid, build_baseline_pipeline

PIPELINES = ("minimal", "aggressive")
MODELS = ("tfidf_logreg", "tfidf_linear_svm")
SPLITS = ("train", "validation", "test")
TEXT_COLUMN = "comment_processed"
LABEL_COLUMN = "label"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train TF-IDF baseline models.")
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--model-dir", type=Path, default=Path("models/baselines"))
    parser.add_argument("--tables-dir", type=Path, default=Path("reports/tables"))
    parser.add_argument("--figures-dir", type=Path, default=Path("reports/figures"))
    parser.add_argument("--pipelines", nargs="+", default=list(PIPELINES), choices=PIPELINES)
    parser.add_argument("--models", nargs="+", default=list(MODELS), choices=MODELS)
    parser.add_argument("--tuning-sample-size", type=int, default=100_000)
    parser.add_argument("--cv", type=int, default=3)
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--max-features", type=int, default=50_000)
    parser.add_argument("--ngram-max", type=int, default=2)
    return parser.parse_args()


def load_processed_split(processed_dir: Path, pipeline: str, split: str) -> pd.DataFrame:
    path = processed_dir / pipeline / f"{split}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Processed split not found: {path}. Run Step 2 first.")
    return pd.read_csv(path, usecols=[LABEL_COLUMN, TEXT_COLUMN]).fillna({TEXT_COLUMN: ""})


def sample_for_tuning(
    train_frame: pd.DataFrame,
    sample_size: int,
    random_seed: int,
) -> pd.DataFrame:
    if sample_size <= 0 or sample_size >= len(train_frame):
        return train_frame

    splitter = StratifiedShuffleSplit(n_splits=1, train_size=sample_size, random_state=random_seed)
    sample_indices, _ = next(splitter.split(train_frame[TEXT_COLUMN], train_frame[LABEL_COLUMN]))
    return train_frame.iloc[sample_indices].reset_index(drop=True)


def decision_scores(model, texts: pd.Series):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(texts)[:, 1]
    if hasattr(model, "decision_function"):
        return model.decision_function(texts)
    return None


def evaluate_model(model, frame: pd.DataFrame, split: str, pipeline: str, model_name: str) -> dict:
    predictions = model.predict(frame[TEXT_COLUMN])
    scores = decision_scores(model, frame[TEXT_COLUMN])
    metrics = classification_metrics(frame[LABEL_COLUMN], predictions, scores)
    return {
        "preprocessing_pipeline": pipeline,
        "model": model_name,
        "split": split,
        "rows": int(len(frame)),
        **metrics,
    }


def save_confusion_matrix(
    model,
    frame: pd.DataFrame,
    split: str,
    pipeline: str,
    model_name: str,
    tables_dir: Path,
    figures_dir: Path,
) -> None:
    predictions = model.predict(frame[TEXT_COLUMN])
    matrix = confusion_matrix(frame[LABEL_COLUMN], predictions, labels=[0, 1])
    matrix_frame = pd.DataFrame(
        matrix,
        index=["actual_0", "actual_1"],
        columns=["predicted_0", "predicted_1"],
    )
    csv_path = tables_dir / f"confusion_matrix_{pipeline}_{model_name}_{split}.csv"
    matrix_frame.to_csv(csv_path)

    plt.figure(figsize=(5.5, 4.5))
    sns.heatmap(matrix_frame, annot=True, fmt="d", cmap="Blues", cbar=False)
    plt.title(f"{pipeline} {model_name} {split}")
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.tight_layout()
    plt.savefig(figures_dir / f"confusion_matrix_{pipeline}_{model_name}_{split}.png", dpi=160)
    plt.close()


def train_with_grid_search(
    train_frame: pd.DataFrame,
    model_name: str,
    args: argparse.Namespace,
) -> GridSearchCV:
    estimator = build_baseline_pipeline(
        model_name,
        max_features=args.max_features,
        ngram_range=(1, args.ngram_max),
        random_seed=args.random_seed,
    )
    grid = GridSearchCV(
        estimator=estimator,
        param_grid=baseline_param_grid(model_name),
        scoring="f1",
        cv=args.cv,
        n_jobs=1,
        refit=True,
        verbose=1,
        return_train_score=True,
    )
    tuning_frame = sample_for_tuning(train_frame, args.tuning_sample_size, args.random_seed)
    grid.fit(tuning_frame[TEXT_COLUMN], tuning_frame[LABEL_COLUMN])
    return grid


def save_model(model, model_dir: Path, pipeline: str, model_name: str) -> Path:
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / f"{pipeline}_{model_name}.joblib"
    joblib.dump(model, model_path)
    return model_path


def save_summary(metrics_frame: pd.DataFrame, tables_dir: Path) -> None:
    test_metrics = metrics_frame[metrics_frame["split"] == "test"].copy()
    test_metrics = test_metrics.sort_values(["f1", "roc_auc"], ascending=False)

    best = test_metrics.iloc[0]
    summary = [
        "# Step 3 Classical Baselines Summary",
        "",
        "Classical TF-IDF baselines were trained for both preprocessing variants.",
        "",
        "## Best Test Result",
        "",
        f"- Pipeline: {best['preprocessing_pipeline']}",
        f"- Model: {best['model']}",
        f"- Accuracy: {best['accuracy']:.4f}",
        f"- Precision: {best['precision']:.4f}",
        f"- Recall: {best['recall']:.4f}",
        f"- F1-score: {best['f1']:.4f}",
        f"- ROC-AUC: {best['roc_auc']:.4f}",
        "",
        "## Test Metrics",
        "",
    ]
    for _, row in test_metrics.iterrows():
        summary.append(
            "- "
            f"{row['preprocessing_pipeline']} / {row['model']}: "
            f"F1={row['f1']:.4f}, ROC-AUC={row['roc_auc']:.4f}, "
            f"Accuracy={row['accuracy']:.4f}"
        )

    summary.extend(
        [
            "",
            "Models are saved locally in `models/baselines/`.",
            "Metrics and confusion matrices are saved in `reports/tables/` and `reports/figures/`.",
            "",
        ]
    )
    (tables_dir / "baseline_summary.md").write_text("\n".join(summary), encoding="utf-8")
    (tables_dir / "baseline_summary.json").write_text(
        json.dumps(test_metrics.to_dict(orient="records"), indent=2),
        encoding="utf-8",
    )


def main() -> None:
    args = parse_args()
    args.model_dir.mkdir(parents=True, exist_ok=True)
    args.tables_dir.mkdir(parents=True, exist_ok=True)
    args.figures_dir.mkdir(parents=True, exist_ok=True)

    metric_rows = []
    grid_rows = []

    for pipeline in args.pipelines:
        split_frames = {
            split: load_processed_split(args.processed_dir, pipeline, split) for split in SPLITS
        }
        train_frame = split_frames["train"]

        for model_name in args.models:
            grid = train_with_grid_search(train_frame, model_name, args)
            best_model = grid.best_estimator_

            best_model.fit(train_frame[TEXT_COLUMN], train_frame[LABEL_COLUMN])
            save_model(best_model, args.model_dir, pipeline, model_name)

            cv_results = pd.DataFrame(grid.cv_results_)
            cv_results["preprocessing_pipeline"] = pipeline
            cv_results["model"] = model_name
            grid_rows.append(cv_results)

            for split in ("validation", "test"):
                metric_rows.append(
                    evaluate_model(best_model, split_frames[split], split, pipeline, model_name)
                )
                save_confusion_matrix(
                    best_model,
                    split_frames[split],
                    split,
                    pipeline,
                    model_name,
                    args.tables_dir,
                    args.figures_dir,
                )

    metrics_frame = pd.DataFrame(metric_rows)
    metrics_frame.to_csv(args.tables_dir / "baseline_metrics.csv", index=False)

    grid_frame = pd.concat(grid_rows, ignore_index=True)
    grid_columns = [
        "preprocessing_pipeline",
        "model",
        "params",
        "mean_test_score",
        "std_test_score",
        "rank_test_score",
        "mean_train_score",
        "std_train_score",
    ]
    grid_frame[grid_columns].to_csv(args.tables_dir / "baseline_grid_search_results.csv", index=False)
    save_summary(metrics_frame, args.tables_dir)

    print(json.dumps({"trained_models": len(args.pipelines) * len(args.models)}, indent=2))


if __name__ == "__main__":
    main()
