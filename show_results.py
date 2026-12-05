"""Print the main results in the terminal, without running the study.

    python show_results.py                 # results of the reported run (reported_results/)
    python show_results.py results         # results of your own run of main.py (results/)
    python show_results.py --all           # every table, not only the main ones

Uses only the Python standard library, so it works before installing requirements.txt.
"""
import json
import os
import sys

for _s in (sys.stdout, sys.stderr):              # Windows consoles: print ±, Δ, α safely
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

HERE = os.path.dirname(os.path.abspath(__file__))

MAIN = [
    ("E1  Leakage gap: image-level vs. patient-grouped CV", "E1_leakage_gap.md"),
    ("All methods, patient-grouped CV (mean ± SD over runs)", "summary_patient_grouped_cv.md"),
    ("E5  Slice- vs. patient-level fusion", "E5_patient_fusion.md"),
    ("E7  Leave-one-patient-out (one fold per patient)", "E7_lopo.md"),
    ("E7  Patient bootstrap test (proposed - baseline)", "E7_lopo_bootstrap_test.md"),
    ("Per-class precision / recall / F1", "per_class_key_methods.md"),
    ("Paired significance tests on macro-F1", "significance_tests.md"),
    ("E10 Best and least-cost feature/classifier combination", "E10_selected_model.md"),
    ("E10 Friedman test over all combinations", "E10_friedman_test.md"),
]
EXTRA = [
    ("E2  Feature families", "E2_feature_families.md"),
    ("E3  PDFS alpha sweep and tuning", "E3_pdfs.md"),
    ("E3  Family mix of the top-400 features", "E3_selected_family_mix.md"),
    ("E4  SVM weighting", "E4_weighting.md"),
    ("E6  Grouped vs. ordinary inner tuning", "E6_inner_tuning.md"),
    ("E6  Hyper-parameters chosen", "E6_chosen_hyperparameters.md"),
    ("E7  LOPO per class", "E7_lopo_per_class.md"),
    ("E8  ResNet-18 (comparison only)", "E8_cnn.md"),
    ("E9  Other classifiers", "E9_classifiers.md"),
    ("E10 All feature-set x classifier combinations (cost and tests)", "E10_feature_model_combinations.md"),
    ("E10 Selected model per class", "E10_selected_model_per_class.md"),
]


def main():
    args = [a for a in sys.argv[1:] if a != "--all"]
    folder = args[0] if args else "reported_results"
    if not os.path.isabs(folder):
        folder = os.path.join(HERE, folder)
    if not os.path.isdir(folder):
        sys.exit(f"Results folder not found: {folder}\n"
                 "Run `python main.py` first, or use the reported results: `python show_results.py`")

    print(f"Results from: {folder}")
    summary = os.path.join(folder, "dataset_summary.json")
    if os.path.exists(summary):
        with open(summary, encoding="utf-8") as fh:
            d = json.load(fh)
        print(f"\nDataset: {d['slices']} slices, {d['patients']} patients | slices per class: "
              + ", ".join(f"{k} {v}" for k, v in d["slices_per_class"].items()))

    tables = MAIN + (EXTRA if "--all" in sys.argv else [])
    shown = 0
    for title, name in tables:
        path = os.path.join(folder, name)
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as fh:
            print(f"\n=== {title} ===\n{fh.read().rstrip()}")
        shown += 1

    figures = os.path.join(folder, "figures")
    if os.path.isdir(figures):
        print(f"\nFigures (confusion matrices, alpha curve, comparison chart): {figures}")
    if "--all" not in sys.argv:
        print("\nShowing the main tables only; add --all to print every table.")
    if shown == 0:
        sys.exit("No result tables found in that folder.")


if __name__ == "__main__":
    main()
