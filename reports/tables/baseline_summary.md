# Step 3 Classical Baselines Summary

Classical TF-IDF baselines were trained for both preprocessing variants.

## Best Test Result

- Pipeline: minimal
- Model: tfidf_logreg
- Accuracy: 0.7225
- Precision: 0.7403
- Recall: 0.6853
- F1-score: 0.7118
- ROC-AUC: 0.7947

## Test Metrics

- minimal / tfidf_logreg: F1=0.7118, ROC-AUC=0.7947, Accuracy=0.7225
- minimal / tfidf_linear_svm: F1=0.7075, ROC-AUC=0.7901, Accuracy=0.7178
- aggressive / tfidf_logreg: F1=0.6725, ROC-AUC=0.7514, Accuracy=0.6860
- aggressive / tfidf_linear_svm: F1=0.6682, ROC-AUC=0.7456, Accuracy=0.6812

Models are saved locally in `models/baselines/`.
Metrics and confusion matrices are saved in `reports/tables/` and `reports/figures/`.
