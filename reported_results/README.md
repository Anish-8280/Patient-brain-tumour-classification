# Reported results (no need to run the code)

These are the outputs of the full run that produced every number, table and figure in the project report.
They let you check the results without running `main.py` (a full run takes about 5 hours on a laptop).

- **Run:** full study (E1–E9, including LOPO and ResNet-18 on a GPU), Kaggle, 5 November 2026.
- **Settings:** see `settings.json` (seed 42, 5-fold × 3 repeats, patient-grouped).
- **Cache omitted:** the run's `cache/` folder is not included, so `main.py` always recomputes everything.

| File | Contents | Report |
|---|---|---|
| `summary_patient_grouped_cv.md` | All methods: accuracy, macro-F1, balanced accuracy (mean ± SD, 15 runs) | Tables IV, V, XIII |
| `E1_leakage_gap.md` | Image-level (leaky) vs. patient-grouped CV | Table IV |
| `E2_feature_families.md` | Raw pixels vs. each feature family vs. all features | Table IV |
| `E3_pdfs.md`, `E3_selected_family_mix.md` | PDFS α sweep, tuned PDFS vs. Fisher, family mix of the top 400 | Tables V, VII, Fig. 6 |
| `E4_weighting.md` | No / class / patient SVM weights | Table V |
| `E5_patient_fusion.md` | Slice- vs. patient-level fusion | Table IX |
| `E6_inner_tuning.md`, `E6_chosen_hyperparameters.md` | Grouped vs. ordinary inner tuning | Tables V, VIII |
| `E7_lopo*.md` | Leave-one-patient-out, per class, patient bootstrap test | Tables XI, XII |
| `E8_cnn.md` | ResNet-18 (comparison only, GPU) | Table XIII |
| `E9_classifiers.md` | k-NN, naive Bayes, LDA, random forest | Table XIII |
| `per_class_key_methods.md` | Per-class precision, recall, F1 | Table X |
| `significance_tests.md` | Corrected resampled t-test and Wilcoxon | Table VI |
| `dataset_summary.json` | Slice and patient counts | Table I |
| `figures/` | Confusion matrices, α curve, all-methods chart, dataset overview | Figs. 6, 8–10 |

Every `.md` table has a `.csv` twin with the same numbers.

To reproduce these numbers, install the pinned versions in `requirements.txt` (in particular `scikit-learn==1.7.2`;
see the main README) and run `python main.py`. New results are written to `results/`, not to this folder.
