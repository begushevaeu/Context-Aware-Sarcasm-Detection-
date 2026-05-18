# Context-Aware Sarcasm Detection on Reddit

This repository contains experiments for sarcasm detection on Reddit discussions using classical machine learning, transformer-based NLP models, and context-aware modeling with parent comments.

The project uses the SARC Reddit sarcasm dataset and compares comment-only approaches against context-aware inputs in the form:

```text
[parent_comment] [SEP] [comment]
```

## Project Structure

```text
data/
  raw/                  # original downloaded dataset files
  processed/            # train, validation, and test splits
notebooks/              # lightweight exploration notebooks only
src/
  data/                 # loading, validation, and splitting utilities
  preprocessing/        # text preprocessing pipelines
  models/               # model builders and registries
  training/             # reusable training pipelines
  evaluation/           # metrics and analysis helpers
  inference/            # prediction utilities
  utils/                # shared config and reproducibility helpers
reports/
  figures/              # plots and visual EDA artifacts
  tables/               # metrics and comparison tables
models/
  baselines/            # saved classical ML models
  transformers/         # saved transformer checkpoints
configs/                # experiment configuration files
```

## Setup

Create a virtual environment and install dependencies:

```bash
python -m venv .venv
python -m pip install -r requirements.txt
```

Download the Reddit sarcasm dataset from Kaggle and place the raw files in `data/raw/`.

## First Training Entry Point

The project is designed around reusable Python modules rather than monolithic notebooks. The training entry point is:

```bash
python train.py --config configs/default.yaml
```

Dataset loading and EDA are handled in the next roadmap step.

## Dataset Loading and EDA

Run the Step 1 pipeline to download the Kaggle dataset, build EDA artifacts, and create stratified splits:

```bash
python -m src.data.step1_eda
```

The pipeline saves raw Kaggle files to `data/raw/`, train/validation/test splits to `data/processed/`, figures to `reports/figures/`, and summary tables to `reports/tables/`.
