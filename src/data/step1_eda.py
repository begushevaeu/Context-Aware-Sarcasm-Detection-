"""Step 1: download the SARC dataset, run EDA, and create stratified splits."""

from __future__ import annotations

import argparse
import json
import re
import shutil
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from wordcloud import WordCloud

from src.data.splits import create_stratified_splits, save_splits
from src.utils.seed import set_seed

DATASET_ID = "danofer/sarcasm"
TRAIN_FILE = "train-balanced-sarcasm.csv"
TEXT_COLUMNS = ["comment", "parent_comment"]
TOKEN_PATTERN = re.compile(r"[A-Za-z][A-Za-z']+")
TEXT_FEATURE_COLUMNS = [
    "comment_char_length",
    "comment_word_count",
    "parent_comment_char_length",
    "parent_comment_word_count",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Step 1 EDA for the Reddit sarcasm dataset.")
    parser.add_argument("--dataset", default=DATASET_ID, help="KaggleHub dataset identifier.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--figures-dir", type=Path, default=Path("reports/figures"))
    parser.add_argument("--tables-dir", type=Path, default=Path("reports/tables"))
    parser.add_argument("--validation-size", type=float, default=0.1)
    parser.add_argument("--test-size", type=float, default=0.1)
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--wordcloud-sample-size", type=int, default=100_000)
    parser.add_argument("--top-n", type=int, default=30)
    return parser.parse_args()


def download_dataset(dataset: str, raw_dir: Path) -> Path:
    raw_dir.mkdir(parents=True, exist_ok=True)
    train_path = raw_dir / TRAIN_FILE
    if train_path.exists():
        return train_path

    import kagglehub

    dataset_path = Path(kagglehub.dataset_download(dataset))
    for source_path in dataset_path.iterdir():
        if source_path.is_file():
            shutil.copy2(source_path, raw_dir / source_path.name)

    if not train_path.exists():
        raise FileNotFoundError(f"Expected {TRAIN_FILE} after downloading {dataset}.")

    return train_path


def load_dataset(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    if "label" not in frame.columns or "comment" not in frame.columns:
        raise ValueError("Dataset must contain at least 'label' and 'comment' columns.")
    return frame


def add_text_features(frame: pd.DataFrame) -> pd.DataFrame:
    enriched = frame.copy()
    for column in TEXT_COLUMNS:
        if column in enriched.columns:
            text = enriched[column].fillna("").astype(str)
            enriched[f"{column}_char_length"] = text.str.len()
            enriched[f"{column}_word_count"] = text.str.split().str.len()
    return enriched


def compute_top_words(texts: pd.Series, top_n: int) -> pd.DataFrame:
    stop_words = set(ENGLISH_STOP_WORDS)
    counter: Counter[str] = Counter()
    for value in texts.dropna().astype(str):
        tokens = TOKEN_PATTERN.findall(value.lower())
        counter.update(token for token in tokens if token not in stop_words and len(token) > 2)

    return pd.DataFrame(counter.most_common(top_n), columns=["word", "count"])


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def save_basic_tables(frame: pd.DataFrame, tables_dir: Path, top_n: int) -> dict:
    tables_dir.mkdir(parents=True, exist_ok=True)
    original_columns = [column for column in frame.columns if column not in TEXT_FEATURE_COLUMNS]

    overview = {
        "rows": int(frame.shape[0]),
        "columns": len(original_columns),
        "column_names": original_columns,
        "analysis_columns": frame.columns.tolist(),
        "duplicate_rows": int(frame.duplicated().sum()),
        "average_comment_char_length": float(frame["comment_char_length"].mean()),
        "average_comment_word_count": float(frame["comment_word_count"].mean()),
        "average_parent_comment_char_length": float(frame["parent_comment_char_length"].mean()),
        "average_parent_comment_word_count": float(frame["parent_comment_word_count"].mean()),
    }
    write_json(tables_dir / "dataset_overview.json", overview)

    frame.isna().sum().rename("missing_count").to_csv(tables_dir / "missing_values.csv")
    frame["label"].value_counts().sort_index().rename("count").to_csv(
        tables_dir / "class_distribution.csv"
    )
    frame["label"].value_counts(normalize=True).sort_index().rename("ratio").to_csv(
        tables_dir / "class_distribution_ratio.csv"
    )

    frame[TEXT_FEATURE_COLUMNS].describe().transpose().to_csv(tables_dir / "text_length_summary.csv")

    if "subreddit" in frame.columns:
        subreddit_counts = frame["subreddit"].value_counts().head(50).rename_axis("subreddit")
        subreddit_counts.rename("count").to_csv(tables_dir / "subreddit_distribution_top50.csv")

        subreddit_ratio = (
            frame.groupby("subreddit")["label"]
            .agg(["count", "mean"])
            .query("count >= 100")
            .sort_values(["mean", "count"], ascending=[False, False])
            .head(50)
            .rename(columns={"mean": "sarcasm_ratio"})
        )
        subreddit_ratio.to_csv(tables_dir / "sarcasm_ratio_by_subreddit_top50.csv")

    top_words = compute_top_words(frame["comment"], top_n=top_n)
    top_words.to_csv(tables_dir / "top_frequent_words.csv", index=False)

    return overview


def save_split_tables(splits, label_column: str, tables_dir: Path) -> None:
    split_rows = []
    for split_name, split_frame in [
        ("train", splits.train),
        ("validation", splits.validation),
        ("test", splits.test),
    ]:
        counts = split_frame[label_column].value_counts().sort_index()
        ratios = split_frame[label_column].value_counts(normalize=True).sort_index()
        split_rows.append(
            {
                "split": split_name,
                "rows": int(len(split_frame)),
                "label_0_count": int(counts.get(0, 0)),
                "label_1_count": int(counts.get(1, 0)),
                "label_0_ratio": float(ratios.get(0, 0.0)),
                "label_1_ratio": float(ratios.get(1, 0.0)),
            }
        )
    pd.DataFrame(split_rows).to_csv(tables_dir / "split_distribution.csv", index=False)


def save_markdown_summary(overview: dict, tables_dir: Path) -> None:
    class_distribution = pd.read_csv(tables_dir / "class_distribution.csv")
    missing_values = pd.read_csv(tables_dir / "missing_values.csv", index_col=0)
    split_distribution = pd.read_csv(tables_dir / "split_distribution.csv")
    top_words = pd.read_csv(tables_dir / "top_frequent_words.csv").head(10)
    top_subreddits = pd.read_csv(tables_dir / "subreddit_distribution_top50.csv").head(10)

    class_lines = [
        f"- label {int(row['label'])}: {int(row['count']):,} comments"
        for _, row in class_distribution.iterrows()
    ]
    split_lines = [
        (
            f"- {row['split']}: {int(row['rows']):,} rows "
            f"({row['label_0_ratio']:.4f} label 0, {row['label_1_ratio']:.4f} label 1)"
        )
        for _, row in split_distribution.iterrows()
    ]
    word_line = ", ".join(top_words["word"].tolist())
    subreddit_line = ", ".join(top_subreddits["subreddit"].tolist())

    summary = [
        "# Step 1 EDA Summary",
        "",
        "Dataset source: Kaggle `danofer/sarcasm`, SARC Reddit sarcasm dataset.",
        "",
        "## Dataset Shape",
        "",
        f"- Rows: {overview['rows']:,}",
        f"- Original columns: {overview['columns']}",
        f"- Duplicate rows: {overview['duplicate_rows']:,}",
        f"- Missing comments: {int(missing_values.loc['comment', 'missing_count']):,}",
        "",
        "## Class Balance",
        "",
        *class_lines,
        "",
        "## Text Length",
        "",
        f"- Average comment length: {overview['average_comment_char_length']:.2f} characters",
        f"- Average comment word count: {overview['average_comment_word_count']:.2f} words",
        (
            "- Average parent comment length: "
            f"{overview['average_parent_comment_char_length']:.2f} characters"
        ),
        (
            "- Average parent comment word count: "
            f"{overview['average_parent_comment_word_count']:.2f} words"
        ),
        "",
        "## Subreddits and Words",
        "",
        f"- Largest subreddits: {subreddit_line}",
        f"- Top frequent words after English stopword removal: {word_line}",
        "",
        "## Stratified Splits",
        "",
        *split_lines,
        "",
        "Figures are saved in `reports/figures/`; machine-readable tables are saved in `reports/tables/`.",
        "",
    ]
    (tables_dir / "eda_summary.md").write_text("\n".join(summary), encoding="utf-8")


def save_barplot(data: pd.DataFrame, x: str, y: str, path: Path, title: str) -> None:
    plt.figure(figsize=(10, 6))
    sns.barplot(data=data, x=x, y=y, color="#4C78A8")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def save_figures(frame: pd.DataFrame, figures_dir: Path, tables_dir: Path, sample_size: int) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    class_counts = frame["label"].value_counts().sort_index().reset_index()
    class_counts.columns = ["label", "count"]
    save_barplot(class_counts, "label", "count", figures_dir / "class_balance.png", "Class Balance")

    plt.figure(figsize=(10, 6))
    sns.histplot(frame["comment_char_length"].clip(upper=1000), bins=60, color="#59A14F")
    plt.xlabel("Comment character length, clipped at 1000")
    plt.title("Comment Length Distribution")
    plt.tight_layout()
    plt.savefig(figures_dir / "comment_length_histogram.png", dpi=160)
    plt.close()

    plt.figure(figsize=(10, 6))
    sns.histplot(frame["parent_comment_char_length"].clip(upper=2000), bins=60, color="#F28E2B")
    plt.xlabel("Parent comment character length, clipped at 2000")
    plt.title("Parent Comment Length Distribution")
    plt.tight_layout()
    plt.savefig(figures_dir / "parent_comment_length_histogram.png", dpi=160)
    plt.close()

    plt.figure(figsize=(8, 6))
    sns.boxplot(data=frame, x="label", y=frame["comment_word_count"].clip(upper=120), color="#76B7B2")
    plt.ylabel("Comment word count, clipped at 120")
    plt.title("Comment Word Count by Class")
    plt.tight_layout()
    plt.savefig(figures_dir / "comment_word_count_by_class.png", dpi=160)
    plt.close()

    subreddit_counts_path = tables_dir / "subreddit_distribution_top50.csv"
    if subreddit_counts_path.exists():
        subreddit_counts = pd.read_csv(subreddit_counts_path).head(20)
        subreddit_counts.columns = ["subreddit", "count"]
        plt.figure(figsize=(10, 8))
        sns.barplot(data=subreddit_counts, x="count", y="subreddit", color="#4C78A8")
        plt.title("Top 20 Subreddits by Comment Count")
        plt.tight_layout()
        plt.savefig(figures_dir / "subreddit_distribution_top20.png", dpi=160)
        plt.close()

    sarcasm_ratio_path = tables_dir / "sarcasm_ratio_by_subreddit_top50.csv"
    if sarcasm_ratio_path.exists():
        subreddit_ratio = pd.read_csv(sarcasm_ratio_path).head(20)
        plt.figure(figsize=(10, 8))
        sns.barplot(data=subreddit_ratio, x="sarcasm_ratio", y="subreddit", color="#E15759")
        plt.title("Top 20 Subreddits by Sarcasm Ratio, min 100 comments")
        plt.tight_layout()
        plt.savefig(figures_dir / "sarcasm_ratio_by_subreddit_top20.png", dpi=160)
        plt.close()

    top_words = pd.read_csv(tables_dir / "top_frequent_words.csv").head(20)
    plt.figure(figsize=(10, 7))
    sns.barplot(data=top_words, x="count", y="word", color="#9C755F")
    plt.title("Top Frequent Words")
    plt.tight_layout()
    plt.savefig(figures_dir / "top_frequent_words.png", dpi=160)
    plt.close()

    sample = frame.sample(n=min(sample_size, len(frame)), random_state=42)
    save_wordcloud(sample["comment"], figures_dir / "wordcloud_all_comments.png")
    save_wordcloud(sample.loc[sample["label"] == 1, "comment"], figures_dir / "wordcloud_sarcastic.png")


def save_wordcloud(texts: pd.Series, path: Path) -> None:
    text = " ".join(texts.dropna().astype(str).tolist())
    cloud = WordCloud(
        width=1400,
        height=800,
        background_color="white",
        stopwords=set(ENGLISH_STOP_WORDS),
        collocations=False,
        max_words=220,
    ).generate(text)

    plt.figure(figsize=(14, 8))
    plt.imshow(cloud, interpolation="bilinear")
    plt.axis("off")
    plt.tight_layout(pad=0)
    plt.savefig(path, dpi=160)
    plt.close()


def create_and_save_splits(
    frame: pd.DataFrame,
    processed_dir: Path,
    tables_dir: Path,
    validation_size: float,
    test_size: float,
    random_seed: int,
) -> None:
    valid_frame = frame.dropna(subset=["label", "comment"]).copy()
    splits = create_stratified_splits(
        frame=valid_frame,
        label_column="label",
        validation_size=validation_size,
        test_size=test_size,
        random_seed=random_seed,
    )
    save_splits(splits, processed_dir)
    save_split_tables(splits, "label", tables_dir)


def main() -> None:
    args = parse_args()
    set_seed(args.random_seed)

    train_path = download_dataset(args.dataset, args.raw_dir)
    frame = add_text_features(load_dataset(train_path))

    overview = save_basic_tables(frame, args.tables_dir, args.top_n)
    save_figures(frame, args.figures_dir, args.tables_dir, args.wordcloud_sample_size)
    create_and_save_splits(
        frame=frame,
        processed_dir=args.processed_dir,
        tables_dir=args.tables_dir,
        validation_size=args.validation_size,
        test_size=args.test_size,
        random_seed=args.random_seed,
    )
    save_markdown_summary(overview, args.tables_dir)

    print(json.dumps(overview, indent=2))


if __name__ == "__main__":
    main()
