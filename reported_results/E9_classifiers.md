| Group | Method | Runs | Accuracy (%) | Macro-F1 (%) | Balanced acc. (%) |
|---|---|---|---|---|---|
| E9 classifiers | kNN (k=7, distance-weighted) | 15 | 77.83 ± 4.15 | 74.80 ± 3.83 | 75.45 ± 3.89 |
| E9 classifiers | Gaussian naive Bayes | 15 | 63.93 ± 4.88 | 61.84 ± 4.53 | 61.95 ± 4.34 |
| E9 classifiers | LDA (shrinkage) | 15 | 82.32 ± 4.27 | 80.58 ± 4.29 | 81.07 ± 4.37 |
| E9 classifiers | Random forest (300 trees) | 15 | 79.34 ± 5.14 | 77.67 ± 4.85 | 78.19 ± 5.00 |
| E1 leakage | Patient-grouped CV | 15 | 81.98 ± 4.31 | 80.82 ± 4.26 | 82.35 ± 4.39 |
| E5 | PROPOSED: PDFS (tuned) + patient weights | 15 | 81.15 ± 4.26 | 79.42 ± 4.03 | 80.21 ± 3.85 |
