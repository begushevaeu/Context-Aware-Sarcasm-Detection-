# Experiment Protocol

## Objective

Evaluate whether transformer-based and context-aware models improve sarcasm detection on Reddit compared with classical comment-only baselines.

## Core Research Questions

1. Do transformer models outperform TF-IDF based classical baselines?
2. Does conversational context improve sarcasm detection?
3. Does aggressive preprocessing remove useful sarcasm cues?
4. Which types of sarcastic comments are most difficult to classify?

## Data Handling

- Keep original dataset files in `data/raw/`.
- Save processed train, validation, and test splits in `data/processed/`.
- Use stratified sampling for all splits.
- Fix all random seeds before splitting and training.
- Do not overwrite processed datasets without recording the configuration used to create them.

## Preprocessing Conditions

Two preprocessing variants will be compared:

- Minimal: lowercase conversion and URL removal.
- Aggressive: lowercase conversion, URL removal, punctuation removal, stopword removal, and lemmatization.

The minimal pipeline is expected to preserve stylistic sarcasm signals such as punctuation and capitalization where possible.

## Model Families

- Classical baselines: TF-IDF with Logistic Regression and Linear SVM.
- Transformers: BERT, RoBERTa, and DeBERTa.
- Context-aware models: parent comment plus target comment.

## Evaluation Metrics

Report the following metrics for validation and test sets:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Confusion matrix

## Artifact Policy

- Figures are saved to `reports/figures/`.
- Tables are saved to `reports/tables/`.
- Classical models are saved to `models/baselines/`.
- Transformer checkpoints are saved to `models/transformers/`.
- Configuration files are saved to `configs/`.

## Reproducibility

Each experiment should record:

- configuration file
- random seed
- dataset split paths
- model name
- preprocessing pipeline
- training time
- validation metrics
- test metrics
