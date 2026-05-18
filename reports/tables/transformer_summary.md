# Step 4 Transformer Models Summary

Transformer classifiers were fine-tuned with HuggingFace Trainer.

## Run Scope

- Device: cpu
- Mixed precision: False
- Train rows per model: 32
- Validation rows per model: 16
- Test rows per model: 16
- Max steps: 1
- Note: this artifact was generated from a short/sample-limited run, not a full-scale experiment.

## Best Test Result

- Pipeline: minimal
- Model: microsoft/deberta-v3-small
- Accuracy: 0.5000
- Precision: 0.5000
- Recall: 1.0000
- F1-score: 0.6667
- ROC-AUC: 0.6719

## Test Metrics

- minimal / microsoft/deberta-v3-small: F1=0.6667, ROC-AUC=0.6719, Accuracy=0.5000
- minimal / roberta-base: F1=0.6667, ROC-AUC=0.2656, Accuracy=0.5000
- minimal / bert-base-uncased: F1=0.3636, ROC-AUC=0.3906, Accuracy=0.5625

Model checkpoints are saved locally in `models/transformers/`.
Training logs, metrics, and plots are saved in `reports/`.
