| Group | Method | Runs | Accuracy (%) | Macro-F1 (%) | Balanced acc. (%) |
|---|---|---|---|---|---|
| E1 leakage | Patient-grouped CV | 15 | 81.98 ± 4.31 | 80.82 ± 4.26 | 82.35 ± 4.39 |
| E2 families | Raw pixels 64x64 + PCA(95%) (no feature extraction) | 15 | 79.79 ± 2.67 | 77.05 ± 2.72 | 77.39 ± 2.50 |
| E2 families | First-order only | 15 | 61.71 ± 3.31 | 61.48 ± 3.72 | 64.24 ± 4.21 |
| E2 families | GLCM only | 15 | 70.23 ± 4.43 | 69.43 ± 4.37 | 71.43 ± 4.42 |
| E2 families | LBP only | 15 | 81.18 ± 5.26 | 80.25 ± 5.19 | 82.13 ± 5.16 |
| E2 families | HOG only | 15 | 79.17 ± 2.89 | 76.57 ± 2.48 | 77.07 ± 2.33 |
| E2 families | Gabor only | 15 | 63.41 ± 5.33 | 62.64 ± 4.99 | 64.76 ± 5.46 |
| E2 families | All families, no selection | 15 | 82.36 ± 3.70 | 80.86 ± 3.43 | 81.62 ± 3.33 |
| E3 PDFS | PDFS alpha=1  (= Fisher / ANOVA-F) | 15 | 81.98 ± 4.31 | 80.82 ± 4.26 | 82.35 ± 4.39 |
| E3 PDFS | PDFS alpha=2 | 15 | 81.97 ± 4.48 | 80.89 ± 4.25 | 82.49 ± 4.27 |
| E3 PDFS | PDFS alpha=4 | 15 | 82.16 ± 4.54 | 81.00 ± 4.32 | 82.39 ± 4.35 |
| E3 PDFS | PDFS alpha=8 | 15 | 81.57 ± 4.48 | 80.45 ± 4.43 | 82.09 ± 4.40 |
| E3 PDFS | PDFS alpha=16 | 15 | 81.71 ± 4.43 | 80.55 ± 4.30 | 82.11 ± 4.28 |
| E3 PDFS | PDFS alpha=32 | 15 | 81.63 ± 4.52 | 80.47 ± 4.31 | 81.95 ± 4.30 |
| E3 PDFS | Fisher (alpha=1), k tuned | 15 | 81.51 ± 4.61 | 80.33 ± 4.39 | 81.78 ± 4.36 |
| E3 PDFS | PDFS, alpha and k tuned  [N1] | 15 | 81.34 ± 4.67 | 80.08 ± 4.33 | 81.44 ± 4.12 |
| E4 weights | No weights | 15 | 81.95 ± 3.95 | 80.10 ± 3.71 | 80.65 ± 3.60 |
| E4 weights | Class-balanced weights | 15 | 81.98 ± 4.31 | 80.82 ± 4.26 | 82.35 ± 4.39 |
| E4 weights | Patient-balanced weights  [N2] | 15 | 81.73 ± 4.42 | 80.07 ± 4.31 | 80.94 ± 4.22 |
| E5 | PROPOSED: PDFS (tuned) + patient weights | 15 | 81.15 ± 4.26 | 79.42 ± 4.03 | 80.21 ± 3.85 |
| E6 tuning | Tuned with ORDINARY inner CV (leaky inner loop) | 15 | 82.90 ± 3.50 | 81.16 ± 3.32 | 81.58 ± 3.26 |
| E6 tuning | Tuned with PATIENT-GROUPED inner CV | 15 | 81.34 ± 4.67 | 80.08 ± 4.33 | 81.44 ± 4.12 |
| E8 deep learning | ResNet-18 fine-tuned (5 folds, 8 ep, cuda) | 5 | 92.82 ± 2.61 | 91.83 ± 3.13 | 91.97 ± 3.55 |
| E9 classifiers | kNN (k=7, distance-weighted) | 15 | 77.83 ± 4.15 | 74.80 ± 3.83 | 75.45 ± 3.89 |
| E9 classifiers | Gaussian naive Bayes | 15 | 63.93 ± 4.88 | 61.84 ± 4.53 | 61.95 ± 4.34 |
| E9 classifiers | LDA (shrinkage) | 15 | 82.32 ± 4.27 | 80.58 ± 4.29 | 81.07 ± 4.37 |
| E9 classifiers | Random forest (300 trees) | 15 | 79.34 ± 5.14 | 77.67 ± 4.85 | 78.19 ± 5.00 |
