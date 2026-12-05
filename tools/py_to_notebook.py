"""Build the Jupyter notebook from main.py, so the two always contain the same code.

    python tools/py_to_notebook.py            # writes Brain_Tumour_Classification.ipynb

main.py is split into cells at its `# %%` markers; `# %% [markdown]` cells become text cells.
Uses only the Python standard library.
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "main.py")
DST = os.path.join(ROOT, sys.argv[1] if len(sys.argv) > 1 else "Brain_Tumour_Classification.ipynb")


def cells_from_py(text):
    cells, kind, buf = [], None, []

    def flush():
        while buf and not buf[-1].strip():
            buf.pop()
        while buf and not buf[0].strip():
            buf.pop(0)
        if kind and buf:
            if kind == "markdown":
                lines = [ln[2:] if ln.startswith("# ") else ln.lstrip("#") for ln in buf]
            else:
                lines = buf
            src = [ln + "\n" for ln in lines]
            src[-1] = src[-1].rstrip("\n")
            cell = {"cell_type": kind, "metadata": {}, "source": src}
            if kind == "code":
                cell.update(execution_count=None, outputs=[])
            cells.append(cell)

    for line in text.splitlines():
        if line.startswith("# %%"):
            flush()
            kind, buf = ("markdown" if "[markdown]" in line else "code"), []
        else:
            buf.append(line)
    flush()
    return cells


with open(SRC, encoding="utf-8") as fh:
    cells = cells_from_py(fh.read())
nb = {"cells": cells,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
for i, c in enumerate(nb["cells"]):
    c["id"] = f"cell-{i:03d}"
with open(DST, "w", encoding="utf-8") as fh:
    json.dump(nb, fh, indent=1, ensure_ascii=False)
    fh.write("\n")
print(f"{len(cells)} cells written to {DST}")
