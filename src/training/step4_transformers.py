"""Step 4: fine-tune transformer models for sarcasm detection."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
    set_seed,
)

DEFAULT_MODELS = ("bert-base-uncased", "roberta-base", "microsoft/deberta-v3-small")
TEXT_COLUMN = "comment_processed"
LABEL_COLUMN = "label"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune transformer sarcasm classifiers.")
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--pipeline", default="minimal", choices=["minimal", "aggressive"])
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    parser.add_argument("--model-dir", type=Path, default=Path("models/transformers"))
    parser.add_argument("--tables-dir", type=Path, default=Path("reports/tables"))
    parser.add_argument("--figures-dir", type=Path, default=Path("reports/figures"))
    parser.add_argument("--max-sequence-length", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--eval-steps", type=int, default=500)
    parser.add_argument("--logging-steps", type=int, default=100)
    parser.add_argument("--early-stopping-patience", type=int, default=2)
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--max-eval-samples", type=int, default=0)
    parser.add_argument("--max-test-samples", type=int, default=0)
    parser.add_argument("--random-seed", type=int, default=42)
    return parser.parse_args()


def safe_model_name(model_name: str) -> str:
    return model_name.replace("/", "__").replace("-", "_").replace(".", "_")


def load_split(processed_dir: Path, pipeline: str, split: str) -> pd.DataFrame:
    path = processed_dir / pipeline / f"{split}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Processed split not found: {path}. Run Step 2 first.")
    frame = pd.read_csv(path, usecols=[LABEL_COLUMN, TEXT_COLUMN]).fillna({TEXT_COLUMN: ""})
    frame[LABEL_COLUMN] = frame[LABEL_COLUMN].astype(int)
    return frame.rename(columns={LABEL_COLUMN: "labels", TEXT_COLUMN: "text"})


def stratified_sample(frame: pd.DataFrame, sample_size: int, random_seed: int) -> pd.DataFrame:
    if sample_size <= 0 or sample_size >= len(frame):
        return frame.reset_index(drop=True)

    splitter = StratifiedShuffleSplit(n_splits=1, train_size=sample_size, random_state=random_seed)
    indices, _ = next(splitter.split(frame["text"], frame["labels"]))
    return frame.iloc[indices].reset_index(drop=True)


def tokenize_frame(frame: pd.DataFrame, tokenizer, max_sequence_length: int) -> Dataset:
    dataset = Dataset.from_pandas(frame, preserve_index=False)

    def tokenize(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=max_sequence_length,
        )

    return dataset.map(tokenize, batched=True, remove_columns=["text"])


def softmax_scores(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    probabilities = np.exp(shifted) / np.exp(shifted).sum(axis=1, keepdims=True)
    return probabilities[:, 1]


def compute_metrics(eval_prediction) -> dict[str, float]:
    logits, labels = eval_prediction
    predictions = np.argmax(logits, axis=1)
    scores = softmax_scores(logits)
    return {
        "accuracy": accuracy_score(labels, predictions),
        "precision": precision_score(labels, predictions, zero_division=0),
        "recall": recall_score(labels, predictions, zero_division=0),
        "f1": f1_score(labels, predictions, zero_division=0),
        "roc_auc": roc_auc_score(labels, scores),
    }


def save_log_history(log_history: list[dict], tables_dir: Path, run_name: str) -> pd.DataFrame:
    history = pd.DataFrame(log_history)
    path = tables_dir / f"transformer_log_history_{run_name}.csv"
    history.to_csv(path, index=False)
    return history


def save_learning_curves(history: pd.DataFrame, figures_dir: Path, run_name: str) -> None:
    if history.empty:
        return

    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    plt.figure(figsize=(10, 6))
    loss_rows = []
    if "loss" in history.columns:
        loss_rows.append(history[["step", "loss"]].dropna().rename(columns={"loss": "value"}).assign(metric="train_loss"))
    if "eval_loss" in history.columns:
        loss_rows.append(
            history[["step", "eval_loss"]].dropna().rename(columns={"eval_loss": "value"}).assign(metric="eval_loss")
        )
    if loss_rows:
        loss_frame = pd.concat(loss_rows, ignore_index=True)
        sns.lineplot(data=loss_frame, x="step", y="value", hue="metric", marker="o")
        plt.title(f"Learning Curve: {run_name}")
        plt.ylabel("Loss")
        plt.tight_layout()
        plt.savefig(figures_dir / f"transformer_learning_curve_{run_name}.png", dpi=160)
    plt.close()

    if "eval_f1" in history.columns:
        eval_frame = history[["step", "eval_f1"]].dropna()
        if not eval_frame.empty:
            plt.figure(figsize=(10, 6))
            sns.lineplot(data=eval_frame, x="step", y="eval_f1", marker="o", color="#4C78A8")
            plt.title(f"Validation F1: {run_name}")
            plt.ylabel("F1-score")
            plt.tight_layout()
            plt.savefig(figures_dir / f"transformer_validation_f1_{run_name}.png", dpi=160)
            plt.close()


def save_metrics_plot(metrics: pd.DataFrame, figures_dir: Path) -> None:
    if metrics.empty:
        return
    figures_dir.mkdir(parents=True, exist_ok=True)
    test_metrics = metrics[metrics["split"] == "test"].copy()
    if test_metrics.empty:
        return

    plt.figure(figsize=(11, 6))
    sns.barplot(data=test_metrics, x="model", y="f1", hue="preprocessing_pipeline")
    plt.xticks(rotation=20, ha="right")
    plt.title("Transformer Test F1 Comparison")
    plt.tight_layout()
    plt.savefig(figures_dir / "transformer_test_f1_comparison.png", dpi=160)
    plt.close()


def gpu_memory_mb() -> dict[str, float | None]:
    if not torch.cuda.is_available():
        return {"gpu_memory_allocated_mb": None, "gpu_memory_reserved_mb": None}
    return {
        "gpu_memory_allocated_mb": torch.cuda.max_memory_allocated() / (1024**2),
        "gpu_memory_reserved_mb": torch.cuda.max_memory_reserved() / (1024**2),
    }


def evaluate_split(trainer: Trainer, dataset: Dataset, split: str) -> dict[str, float | str | int]:
    output = trainer.predict(dataset)
    metrics = {key.replace("test_", ""): value for key, value in output.metrics.items()}
    return {"split": split, **metrics}


def save_summary(metrics: pd.DataFrame, run_metadata: pd.DataFrame, tables_dir: Path) -> None:
    metrics.to_csv(tables_dir / "transformer_metrics.csv", index=False)
    run_metadata.to_csv(tables_dir / "transformer_training_runs.csv", index=False)

    test_metrics = metrics[metrics["split"] == "test"].sort_values(
        ["f1", "roc_auc"],
        ascending=[False, False],
    )
    lines = [
        "# Step 4 Transformer Models Summary",
        "",
        "Transformer classifiers were fine-tuned with HuggingFace Trainer.",
        "",
    ]

    if not run_metadata.empty:
        first_run = run_metadata.iloc[0]
        sample_limited = (
            int(first_run["max_steps"]) > 0
            or int(first_run["train_rows"]) < 808_000
            or int(first_run["validation_rows"]) < 100_000
        )
        lines.extend(
            [
                "## Run Scope",
                "",
                f"- Device: {first_run['device']}",
                f"- Mixed precision: {bool(first_run['mixed_precision'])}",
                f"- Train rows per model: {int(first_run['train_rows']):,}",
                f"- Validation rows per model: {int(first_run['validation_rows']):,}",
                f"- Test rows per model: {int(first_run['test_rows']):,}",
                f"- Max steps: {int(first_run['max_steps'])}",
            ]
        )
        if sample_limited:
            lines.append(
                "- Note: this artifact was generated from a short/sample-limited run, not a full-scale experiment."
            )
        lines.append("")

    if not test_metrics.empty:
        best = test_metrics.iloc[0]
        lines.extend(
            [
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
        )
        for _, row in test_metrics.iterrows():
            lines.append(
                "- "
                f"{row['preprocessing_pipeline']} / {row['model']}: "
                f"F1={row['f1']:.4f}, ROC-AUC={row['roc_auc']:.4f}, "
                f"Accuracy={row['accuracy']:.4f}"
            )

    lines.extend(
        [
            "",
            "Model checkpoints are saved locally in `models/transformers/`.",
            "Training logs, metrics, and plots are saved in `reports/`.",
            "",
        ]
    )
    (tables_dir / "transformer_summary.md").write_text("\n".join(lines), encoding="utf-8")
    (tables_dir / "transformer_summary.json").write_text(
        json.dumps(test_metrics.to_dict(orient="records"), indent=2),
        encoding="utf-8",
    )


def train_one_model(
    model_name: str,
    train_frame: pd.DataFrame,
    validation_frame: pd.DataFrame,
    test_frame: pd.DataFrame,
    args: argparse.Namespace,
) -> tuple[list[dict], dict]:
    run_name = f"{args.pipeline}_{safe_model_name(model_name)}"
    output_dir = args.model_dir / run_name
    output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    train_dataset = tokenize_frame(train_frame, tokenizer, args.max_sequence_length)
    validation_dataset = tokenize_frame(validation_frame, tokenizer, args.max_sequence_length)
    test_dataset = tokenize_frame(test_frame, tokenizer, args.max_sequence_length)

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=2,
        dtype=torch.float32,
    )
    model.to(dtype=torch.float32)
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
    use_cuda = torch.cuda.is_available()
    if use_cuda:
        torch.cuda.reset_peak_memory_stats()

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.eval_steps,
        save_total_limit=2,
        logging_strategy="steps",
        logging_steps=args.logging_steps,
        logging_first_step=True,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        fp16=use_cuda,
        report_to="none",
        optim="adamw_torch",
        seed=args.random_seed,
        data_seed=args.random_seed,
        disable_tqdm=False,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=args.early_stopping_patience)],
    )

    started_at = time.perf_counter()
    trainer.train()
    training_time_seconds = time.perf_counter() - started_at
    trainer.save_model(str(output_dir / "best_model"))
    tokenizer.save_pretrained(str(output_dir / "best_model"))

    validation_metrics = evaluate_split(trainer, validation_dataset, "validation")
    test_metrics = evaluate_split(trainer, test_dataset, "test")
    metrics = []
    for split_metrics in (validation_metrics, test_metrics):
        metrics.append(
            {
                "preprocessing_pipeline": args.pipeline,
                "model": model_name,
                **split_metrics,
            }
        )

    metadata = {
        "preprocessing_pipeline": args.pipeline,
        "model": model_name,
        "run_name": run_name,
        "train_rows": int(len(train_frame)),
        "validation_rows": int(len(validation_frame)),
        "test_rows": int(len(test_frame)),
        "learning_rate": args.learning_rate,
        "batch_size": args.batch_size,
        "eval_batch_size": args.eval_batch_size,
        "max_sequence_length": args.max_sequence_length,
        "epochs": args.epochs,
        "max_steps": args.max_steps,
        "mixed_precision": bool(use_cuda),
        "device": torch.cuda.get_device_name(0) if use_cuda else "cpu",
        "training_time_seconds": training_time_seconds,
        "output_dir": str(output_dir),
        **gpu_memory_mb(),
    }

    return metrics, metadata


def main() -> None:
    args = parse_args()
    set_seed(args.random_seed)
    if not torch.cuda.is_available():
        torch.backends.mkldnn.enabled = False
    args.model_dir.mkdir(parents=True, exist_ok=True)
    args.tables_dir.mkdir(parents=True, exist_ok=True)
    args.figures_dir.mkdir(parents=True, exist_ok=True)

    train_frame = stratified_sample(
        load_split(args.processed_dir, args.pipeline, "train"),
        args.max_train_samples,
        args.random_seed,
    )
    validation_frame = stratified_sample(
        load_split(args.processed_dir, args.pipeline, "validation"),
        args.max_eval_samples,
        args.random_seed,
    )
    test_frame = stratified_sample(
        load_split(args.processed_dir, args.pipeline, "test"),
        args.max_test_samples,
        args.random_seed,
    )

    metric_rows = []
    run_rows = []
    for model_name in args.models:
        metrics, metadata = train_one_model(
            model_name=model_name,
            train_frame=train_frame,
            validation_frame=validation_frame,
            test_frame=test_frame,
            args=args,
        )
        run_name = metadata["run_name"]
        history = save_log_history(
            TrainerStateLoader.load(args.model_dir / run_name),
            args.tables_dir,
            run_name,
        )
        save_learning_curves(history, args.figures_dir, run_name)
        metric_rows.extend(metrics)
        run_rows.append(metadata)

    metrics_frame = pd.DataFrame(metric_rows)
    run_metadata = pd.DataFrame(run_rows)
    save_summary(metrics_frame, run_metadata, args.tables_dir)
    save_metrics_plot(metrics_frame, args.figures_dir)

    print(json.dumps({"trained_models": len(args.models), "device": "cuda" if torch.cuda.is_available() else "cpu"}, indent=2))


class TrainerStateLoader:
    """Load Trainer state log history after training finishes."""

    @staticmethod
    def load(run_dir: Path) -> list[dict]:
        state_path = run_dir / "trainer_state.json"
        if not state_path.exists():
            checkpoints = sorted(run_dir.glob("checkpoint-*/trainer_state.json"))
            if checkpoints:
                state_path = checkpoints[-1]
        if not state_path.exists():
            return []

        payload = json.loads(state_path.read_text(encoding="utf-8"))
        return payload.get("log_history", [])


if __name__ == "__main__":
    main()
