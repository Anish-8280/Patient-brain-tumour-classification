| A | B | Δ macro-F1 (pp) | p corrected t | p Wilcoxon |
|---|---|---|---|---|
| PROPOSED: PDFS (tuned) + patient weights | Patient-grouped CV | -1.40 | 0.0397 | 0.0006 |
| PDFS, alpha and k tuned  [N1] | Fisher (alpha=1), k tuned | -0.25 | 0.4478 | 0.1386 |
| Patient-balanced weights  [N2] | Class-balanced weights | -0.76 | 0.2995 | 0.0554 |
| Tuned with PATIENT-GROUPED inner CV | Tuned with ORDINARY inner CV (leaky inner loop) | -1.08 | 0.4171 | 0.1240 |
| Patient-grouped CV | Raw pixels 64x64 + PCA(95%) (no feature extraction) | +3.77 | 0.1492 | 0.0084 |
