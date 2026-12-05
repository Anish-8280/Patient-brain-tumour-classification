# Patient-Independent Brain Tumour Classification from MRI Using Handcrafted Features

Pattern Recognition semester project — IIIT Sri City, Monsoon 2026
**Team:** Anish Mahapatra · Saumya Suman · Aditya Ranjan

Classifies brain MRI slices as **meningioma, glioma or pituitary tumour**, and evaluates every method on **patients the
model has never seen**. Image-level splits put slices of the same patient in both training and test sets, which
inflates accuracy. This project measures that effect and tests classical pattern-recognition methods under honest,
patient-wise evaluation.

---

## Key results

Patient-grouped stratified 5-fold CV × 3 repeats (15 runs), macro-F1 (%, mean ± SD):

| Method | Macro-F1 |
|---|---|
| Baseline, **image-level CV** (leaky, for comparison only) | 88.31 ± 1.77 |
| Baseline: Fisher top-400 features + RBF-SVM | **80.82 ± 4.26** |
| Raw pixels + PCA (no feature extraction) | 77.05 ± 2.72 |
| PDFS feature selection (proposed) | 80.08 ± 4.33 |
| Patient-balanced SVM weights (proposed) | 80.07 ± 4.31 |
| Baseline + patient-level margin-weighted fusion | **85.70 ± 5.56** |
| ResNet-18 fine-tuned (deep learning, comparison only, 5 runs) | 91.83 ± 3.13 |

Leave-one-patient-out (233 folds), macro-F1 (%, ± patient-bootstrap SD):

| Method | Slice level | Patient level |
|---|---|---|
| Baseline: Fisher (k tuned) + class weights | 80.99 ± 1.91 | 84.50 ± 2.38 |
| PDFS (α, k tuned) + patient weights (proposed) | 79.87 ± 1.70 | 84.24 ± 2.29 |

These are the numbers in the report. The complete outputs of that run (every table and figure) are in
[`reported_results/`](reported_results/), so they can be checked **without running the code**.

**Findings**
- Patient leakage inflates macro-F1 by **7.5 points** (88.31 → 80.82).
- Handcrafted features beat raw pixels by **3.8 points**; LBP is the strongest single family.
- **Combining an unseen patient's slices** raises macro-F1 to **85.7%**.
- The proposed **PDFS** and **patient-balanced weighting** did **not** improve on the Fisher baseline. This negative
  result is confirmed by leave-one-patient-out (LOPO) evaluation and analysed in the report.
- Meningioma is the hardest class: the main error is glioma predicted as meningioma (18.0% of glioma slices).

### Feedback study (E10): best combination and least computational cost

Every feature set was paired with every classifier (8 × 5 = 40 combinations) on the same 15 patient-grouped folds.
Full table: [`reported_results/E10_feature_model_combinations.md`](reported_results/E10_feature_model_combinations.md).

| Role | Feature set + classifier | Features | Slice macro-F1 | Patient macro-F1 | Cost to classify a slice | Training |
|---|---|---|---|---|---|---|
| Best | Texture without HOG + RBF-SVM | 120 | **81.26 ± 4.67** | 85.96 ± 6.24 | 14.3 ms | 0.15 s |
| **Selected (least cost)** | **LBP + RBF-SVM** | **54** | **80.25 ± 5.19** | **85.87 ± 5.57** | **9.4 ms** | **0.10 s** |
| Report baseline | All features, Fisher top-400 + RBF-SVM | 400 of 1,884 | 80.82 ± 4.26 | 85.70 ± 5.56 | 16.8 ms | 0.51 s |

- The combinations differ significantly overall (Friedman test, χ² = 543.3, p = 4.3 × 10⁻⁹⁰).
- **Best combination:** texture features without HOG with the RBF-SVM (81.26%). It is not significantly better than
  the report baseline (corrected resampled t-test, p = 0.71).
- **Least computational cost:** LBP with the RBF-SVM is the cheapest combination that is not significantly worse than
  the best (p = 0.42). It extracts 54 features instead of 1,884, classifies a new slice in 9.4 ms instead of
  16.8 ms and trains 5× faster than the baseline, with the same patient-level macro-F1 (85.9% vs 85.7%).
- The RBF-SVM is the best classifier for every one of the 8 feature sets; LDA comes close on the strong feature sets
  (LBP, texture, all features), and naive Bayes is the weakest throughout.
- Cost is measured single-threaded on an Intel Core i5-13450HX (feature extraction + prediction per slice).

---

## Method

```
MRI slice → crop brain, resize 128×128 → 1,884 handcrafted features
         → standardise + Fisher / PDFS ranking, top-k → RBF-SVM (class / patient weights)
         → per-slice prediction → margin-weighted fusion → per-patient diagnosis
```

| Feature family | Dim. |
|---|---|
| First-order intensity statistics | 14 |
| GLCM (Haralick), 3 distances × 4 angles | 36 |
| Multi-scale uniform LBP | 54 |
| HOG | 1,764 |
| Gabor filter bank | 16 |

**Patient-Discounted Fisher Score (PDFS).** Each feature's within-class variance is split into a between-patient part
*P* and a within-patient part *S*. Features are ranked by

PDFS(α) = B / (S + α·P), where B is the between-class variance.

α = 1 gives the ordinary Fisher score; α > 1 penalises features that mainly identify the patient.

---

## Experiments

| | Experiment |
|---|---|
| E1 | Leakage gap: image-level vs. patient-grouped CV |
| E2 | Raw pixels vs. each feature family vs. all features |
| E3 | PDFS α sweep; tuned PDFS vs. tuned Fisher |
| E4 | No / class-balanced / patient-balanced SVM weights |
| E5 | PDFS + patient weights; slice- vs. patient-level fusion |
| E6 | Patient-grouped vs. ordinary inner tuning |
| E7 | Leave-one-patient-out (233 folds) with patient bootstrap |
| E8 | ResNet-18 (deep learning, comparison only) |
| E9 | k-NN, naive Bayes, LDA, random forest on the same features |
| E10 | Feedback study: every feature set × classifier (8 × 5), statistical tests, computational cost; best and least-cost model |

**Evaluation**
- Patient-grouped **stratified** 5-fold CV, repeated 3 times; LOPO for the final comparison.
- **No leakage:** scaling, feature ranking and selection, PCA, sample weights and all hyperparameters (C, k, α) are
  fitted on training patients only, with nested patient-grouped tuning.
- Accuracy, macro-F1, balanced accuracy, per-class precision/recall/F1, confusion matrices, mean ± SD.
- Corrected resampled t-test (Nadeau & Bengio) and Wilcoxon signed-rank test.

---

## Dataset

[Figshare brain tumour dataset](https://figshare.com/articles/dataset/brain_tumor_dataset/1512427) (Cheng et al.):
3,064 T1-weighted contrast-enhanced slices from **233 patients**, with a patient ID on every slice.

| Class | Slices | Patients |
|---|---|---|
| Meningioma | 708 | 82 |
| Glioma | 1,426 | 89 |
| Pituitary | 930 | 62 |

The full dataset is included in this repository under `dataset/` (3,064 `.mat` slices plus `cvind.mat`), so
`main.py` runs offline with no download. If the `dataset/` folder is missing, the code downloads the data into it
automatically; if that download is blocked, get the zip from Figshare or the
[Kaggle mirror](https://www.kaggle.com/datasets/ashkhagan/figshare-brain-tumor-dataset) and put it in `dataset/`;
it is unzipped automatically.

---

## How to run

The dataset is already in the repository (`dataset/`), so nothing has to be downloaded. Use **Python 3.10–3.13**
(3.11 recommended).

First get the repository (about 900 MB, because the dataset is included):
```bash
git clone https://github.com/Anish-8280/Patient-brain-tumour-classification.git
cd Patient-brain-tumour-classification
```

Install the packages (pinned versions, once):
```bash
pip install -r requirements.txt
```

**Option 1 — notebook (standalone):** open
[`Brain_Tumour_Classification.ipynb`](Brain_Tumour_Classification.ipynb) in Jupyter, VS Code or Colab and choose
*Run All*. It needs no input: it uses the bundled dataset, prints every table and shows every figure inline. The
notebook in the repository is saved **with the outputs of a complete run**, so all results can be read without
running it. (Opened on its own, without the repository, it fetches the dataset automatically.)

**Option 2 — script:** the same code as a Python script:
```bash
python main.py
```

The notebook and `main.py` run everything with no intervention: it prints every table while it runs and writes all tables and
figures to `results/` (see *Outputs*). When it finishes, print the main results of your run with:
```bash
python show_results.py results
```

On Windows, if `python` is not 3.10–3.13, use `py -3.11` instead of `python` (for example
`py -3.11 -m pip install -r requirements.txt` and `py -3.11 main.py`).

**Option 3 — see the results without running anything:** print the main results of the reported run in the
terminal (takes a second, needs no packages):
```bash
python show_results.py
```
Add `--all` to print every table. All tables (`.md` / `.csv`) and figures of the reported run are also in
[`reported_results/`](reported_results/).

**Google Colab / Kaggle:**
```python
!git clone https://github.com/Anish-8280/Patient-brain-tumour-classification.git
%cd Patient-brain-tumour-classification
!pip install -q -r requirements.txt
!python main.py
```
Choose a GPU runtime for the ResNet-18 comparison (E8).

| Setting (top of `main.py`) | Effect |
|---|---|
| `QUICK = True` | Small subset, 1 repeat: a smoke test in a few minutes |
| `RUN_LOPO = False` | Skip leave-one-patient-out (saves about 45 min) |
| `RUN_CNN = False` | Skip the ResNet-18 comparison (it is skipped automatically if PyTorch is not installed) |

**Runtime:** about 1 h for the full study on a 16-thread laptop CPU (Intel Core i5-13450HX), up to about 5 h on
slower machines. If a run stops, run it
again: finished experiments are cached in `results/cache/`, so it resumes where it stopped.

**Reproducibility:** `requirements.txt` pins the package versions. Keep `scikit-learn` below 1.8: version 1.8 changed
how `StratifiedGroupKFold(shuffle=True)` assigns patients to folds, so newer versions use different folds and give
slightly different numbers. With the pinned versions, the extracted features and all 15 patient-grouped folds are
identical to the reported run: a fresh full run (5 Dec 2026) reproduced every E1–E7 and E9 table of the report
exactly. ResNet-18 (E8) runs on a
GPU and is not bit-for-bit reproducible.

---

## Outputs

`main.py` writes everything to `results/` and zips it as `results.zip`. The same files from the reported run are in
`reported_results/`.

| File | Contents |
|---|---|
| `summary_patient_grouped_cv.csv/.md` | All methods: accuracy, macro-F1, balanced accuracy |
| `E1_…` – `E10_…` | One table per experiment |
| `per_class_key_methods.csv/.md` | Per-class precision, recall, F1 |
| `E7_lopo*.csv/.md` | LOPO results and bootstrap test |
| `significance_tests.csv/.md` | Paired tests |
| `figures/` | Confusion matrices, α curve, comparison chart, dataset overview |
| `dataset_summary.json`, `settings.json` | Data counts and the exact settings used |

---

## Repository structure

```
├── Brain_Tumour_Classification.ipynb  # the study as a notebook, saved with the outputs of a full run
├── main.py             # the same code as a script: data → features → E1–E10 → results
├── tools/py_to_notebook.py  # rebuilds the notebook from main.py, so both always hold the same code
├── show_results.py     # prints the main results in the terminal without running the study
├── requirements.txt    # pinned package versions (reproduce the reported numbers)
├── reported_results/   # all tables and figures of the reported run (no need to run the code)
└── dataset/            # Figshare dataset, included (no download needed)
```

---

## Team contributions

| Member | Contribution |
|---|---|
| Anish Mahapatra | Data loading, patient-wise splits, evaluation framework; E1, E6, E7 |
| Saumya Suman | Feature extraction, PDFS, significance tests; E2, E3 |
| Aditya Ranjan | Patient weighting, patient fusion, classifiers, CNN; E4, E5, E8, E9 |

---

## References

- J. Cheng *et al.*, "Enhanced performance of brain tumor classification via tumor region augmentation and partition," *PLoS ONE*, 2015.
- R. O. Duda, P. E. Hart, D. G. Stork, *Pattern Classification*, 2nd ed., Wiley, 2001.
- C. Nadeau, Y. Bengio, "Inference for the generalization error," *Machine Learning*, 2003.
