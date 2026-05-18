# Step 2 Preprocessing Summary

Two preprocessing pipelines were applied to the Step 1 train, validation, and test splits.

## Pipelines

- Minimal: lowercase conversion and URL removal.
- Aggressive: lowercase conversion, URL removal, punctuation removal, English stopword removal, and WordNet lemmatization.

## Train Split Impact

- Minimal comment average word count: 10.46
- Aggressive comment average word count: 5.51
- Aggressive comment word retention ratio: 0.527
- Aggressive parent-comment word retention ratio: 0.520

Processed split files are saved locally in `data/processed/minimal/` and `data/processed/aggressive/`.
Comparison tables are saved in `reports/tables/`; the comparison figure is saved in `reports/figures/`.
