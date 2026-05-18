"""Step 2: create and compare minimal and aggressive preprocessing pipelines."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.preprocessing.text import aggressive_preprocess, minimal_preprocess

SPLIT_NAMES = ("train", "validation", "test")
PIPELINE_NAMES = ("minimal", "aggressive")
TEXT_COLUMNS = ("comment", "parent_comment")
OUTPUT_COLUMNS = {
    "comment": "comment_processed",
    "parent_comment": "parent_comment_processed",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Apply minimal and aggressive preprocessing to SARC splits."
    )
    parser.add_argument("--input-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--tables-dir", type=Path, default=Path("reports/tables"))
    parser.add_argument("--figures-dir", type=Path, default=Path("reports/figures"))
    parser.add_argument("--examples", type=int, default=12)
    return parser.parse_args()


def load_split(input_dir: Path, split_name: str) -> pd.DataFrame:
    path = input_dir / f"{split_name}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Split file not found: {path}. Run Step 1 first.")
    return pd.read_csv(path)


def preprocess_series(series: pd.Series, pipeline: str) -> pd.Series:
    preprocessor = minimal_preprocess if pipeline == "minimal" else aggressive_preprocess
    return series.fillna("").astype(str).map(preprocessor)


def add_preprocessed_columns(frame: pd.DataFrame, pipeline: str) -> pd.DataFrame:
    processed = frame.copy()
    for source_column, output_column in OUTPUT_COLUMNS.items():
        if source_column in processed.columns:
            processed[output_column] = preprocess_series(processed[source_column], pipeline)

    processed["context_text"] = (
        processed["parent_comment_processed"].fillna("")
        + " [SEP] "
        + processed["comment_processed"].fillna("")
    ).str.strip()
    processed["preprocessing_pipeline"] = pipeline
    return processed


def save_pipeline_split(
    frame: pd.DataFrame,
    output_dir: Path,
    pipeline: str,
    split_name: str,
) -> Path:
    pipeline_dir = output_dir / pipeline
    pipeline_dir.mkdir(parents=True, exist_ok=True)
    output_path = pipeline_dir / f"{split_name}.csv"
    frame.to_csv(output_path, index=False)
    return output_path


def text_stats(frame: pd.DataFrame, split_name: str, pipeline: str) -> list[dict]:
    rows = []
    for source_column, processed_column in OUTPUT_COLUMNS.items():
        raw_text = frame[source_column].fillna("").astype(str)
        processed_text = frame[processed_column].fillna("").astype(str)
        raw_word_count = raw_text.str.split().str.len()
        processed_word_count = processed_text.str.split().str.len()

        rows.append(
            {
                "split": split_name,
                "pipeline": pipeline,
                "text_column": source_column,
                "rows": int(len(frame)),
                "avg_raw_char_length": float(raw_text.str.len().mean()),
                "avg_processed_char_length": float(processed_text.str.len().mean()),
                "avg_raw_word_count": float(raw_word_count.mean()),
                "avg_processed_word_count": float(processed_word_count.mean()),
                "empty_processed_rows": int((processed_text.str.len() == 0).sum()),
                "avg_char_retention_ratio": float(
                    (processed_text.str.len().sum() / max(raw_text.str.len().sum(), 1))
                ),
                "avg_word_retention_ratio": float(
                    (processed_word_count.sum() / max(raw_word_count.sum(), 1))
                ),
            }
        )
    return rows


def save_examples(
    original_train: pd.DataFrame,
    minimal_train: pd.DataFrame,
    aggressive_train: pd.DataFrame,
    tables_dir: Path,
    example_count: int,
) -> None:
    candidate = original_train[original_train["comment"].fillna("").str.len() > 30].head(example_count)
    examples = pd.DataFrame(
        {
            "label": candidate["label"].values,
            "original_comment": candidate["comment"].values,
            "minimal_comment": minimal_train.loc[candidate.index, "comment_processed"].values,
            "aggressive_comment": aggressive_train.loc[candidate.index, "comment_processed"].values,
            "original_parent_comment": candidate["parent_comment"].values,
            "minimal_parent_comment": minimal_train.loc[
                candidate.index, "parent_comment_processed"
            ].values,
            "aggressive_parent_comment": aggressive_train.loc[
                candidate.index, "parent_comment_processed"
            ].values,
        }
    )
    examples.to_csv(tables_dir / "preprocessing_examples.csv", index=False)


def save_comparison_figure(comparison: pd.DataFrame, figures_dir: Path) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)
    train_comparison = comparison[comparison["split"] == "train"].copy()
    sns.set_theme(style="whitegrid")

    plt.figure(figsize=(10, 6))
    sns.barplot(
        data=train_comparison,
        x="text_column",
        y="avg_processed_word_count",
        hue="pipeline",
        palette=["#4C78A8", "#E15759"],
    )
    plt.xlabel("Text column")
    plt.ylabel("Average processed word count")
    plt.title("Preprocessing Impact on Average Word Count")
    plt.tight_layout()
    plt.savefig(figures_dir / "preprocessing_word_count_comparison.png", dpi=160)
    plt.close()


def save_summary(comparison: pd.DataFrame, tables_dir: Path) -> None:
    train_rows = comparison[comparison["split"] == "train"]
    minimal_comment = train_rows[
        (train_rows["pipeline"] == "minimal") & (train_rows["text_column"] == "comment")
    ].iloc[0]
    aggressive_comment = train_rows[
        (train_rows["pipeline"] == "aggressive") & (train_rows["text_column"] == "comment")
    ].iloc[0]
    aggressive_parent = train_rows[
        (train_rows["pipeline"] == "aggressive") & (train_rows["text_column"] == "parent_comment")
    ].iloc[0]

    payload = {
        "pipelines": {
            "minimal": ["lowercase conversion", "URL removal"],
            "aggressive": [
                "lowercase conversion",
                "URL removal",
                "punctuation removal",
                "English stopword removal",
                "WordNet lemmatization",
            ],
        },
        "train_comment_avg_words": {
            "minimal": float(minimal_comment["avg_processed_word_count"]),
            "aggressive": float(aggressive_comment["avg_processed_word_count"]),
        },
        "train_comment_aggressive_word_retention_ratio": float(
            aggressive_comment["avg_word_retention_ratio"]
        ),
        "train_parent_aggressive_word_retention_ratio": float(
            aggressive_parent["avg_word_retention_ratio"]
        ),
    }
    (tables_dir / "preprocessing_summary.json").write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )

    summary = [
        "# Step 2 Preprocessing Summary",
        "",
        "Two preprocessing pipelines were applied to the Step 1 train, validation, and test splits.",
        "",
        "## Pipelines",
        "",
        "- Minimal: lowercase conversion and URL removal.",
        "- Aggressive: lowercase conversion, URL removal, punctuation removal, English stopword removal, and WordNet lemmatization.",
        "",
        "## Train Split Impact",
        "",
        f"- Minimal comment average word count: {minimal_comment['avg_processed_word_count']:.2f}",
        f"- Aggressive comment average word count: {aggressive_comment['avg_processed_word_count']:.2f}",
        (
            "- Aggressive comment word retention ratio: "
            f"{aggressive_comment['avg_word_retention_ratio']:.3f}"
        ),
        (
            "- Aggressive parent-comment word retention ratio: "
            f"{aggressive_parent['avg_word_retention_ratio']:.3f}"
        ),
        "",
        "Processed split files are saved locally in `data/processed/minimal/` and `data/processed/aggressive/`.",
        "Comparison tables are saved in `reports/tables/`; the comparison figure is saved in `reports/figures/`.",
        "",
    ]
    (tables_dir / "preprocessing_summary.md").write_text("\n".join(summary), encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.tables_dir.mkdir(parents=True, exist_ok=True)

    stats_rows = []
    original_train = None
    minimal_train = None
    aggressive_train = None

    for split_name in SPLIT_NAMES:
        split_frame = load_split(args.input_dir, split_name)
        if split_name == "train":
            original_train = split_frame

        for pipeline in PIPELINE_NAMES:
            processed_frame = add_preprocessed_columns(split_frame, pipeline)
            save_pipeline_split(processed_frame, args.output_dir, pipeline, split_name)
            stats_rows.extend(text_stats(processed_frame, split_name, pipeline))

            if split_name == "train" and pipeline == "minimal":
                minimal_train = processed_frame
            if split_name == "train" and pipeline == "aggressive":
                aggressive_train = processed_frame

    comparison = pd.DataFrame(stats_rows)
    comparison.to_csv(args.tables_dir / "preprocessing_comparison.csv", index=False)
    save_comparison_figure(comparison, args.figures_dir)
    save_summary(comparison, args.tables_dir)

    if original_train is not None and minimal_train is not None and aggressive_train is not None:
        save_examples(
            original_train=original_train,
            minimal_train=minimal_train,
            aggressive_train=aggressive_train,
            tables_dir=args.tables_dir,
            example_count=args.examples,
        )

    print(json.dumps({"rows": len(comparison), "pipelines": PIPELINE_NAMES}, indent=2))


if __name__ == "__main__":
    main()
