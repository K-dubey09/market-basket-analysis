"""Verify the notebook's find_dataset() against simulated Kaggle mounts.

This test does NOT re-implement find_dataset (a stub would drift from the
notebook). Instead it extracts the real cell source from the notebook,
substitutes the literal search roots with a temp directory that mimics the
Kaggle mount layout, and executes it. So the exact code the user runs is
the exact code tested here.

Cases covered:
  A. Kaggle mount containing 'dataset (2).csv'  (the user's real scenario —
     space + parentheses, no fixed folder name assumed).
  B. Kaggle mount containing 'dataset.csv' under an arbitrary folder name.  C. Multiple mounted CSVs, only one matches the schema — that one wins,
     even if a non-matching CSV sorts first alphabetically.
  D. No Kaggle mount — local 'data/' clone is used.
  E. Nothing matches — FileNotFoundError with a helpful message.
"""
import glob
import os
import shutil
import sys
import tempfile
from pathlib import Path

# Silence deprecation warnings BEFORE importing third-party libs. Python 3.12+
# deprecates datetime.utcnow(); the Kaggle jupyter_client (session.py) still
# calls it, so the warning fires during notebook execution. Suppress first.
import os as _os
_os.environ.setdefault("PYTHONWARNINGS", "ignore")
import warnings as _w
_w.simplefilter("ignore")
_w.filterwarnings("ignore",
    message="datetime\\.datetime\\.utcnow\\(\\) is deprecated.*",
    category=DeprecationWarning)

import nbformat
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK = REPO_ROOT / "notebooks" / "analysis.ipynb"
REAL_CSV = REPO_ROOT / "data" / "dataset.csv"          # has the full schema
DICT_CSV = REPO_ROOT / "data" / "data_dictionary.csv"  # does NOT match schema


def extract_find_dataset_cell() -> str:
    """Return the source of the notebook cell that defines find_dataset()."""
    nb = nbformat.read(NOTEBOOK, as_version=4)
    for c in nb.cells:
        if c.cell_type == "code" and "def find_dataset" in c.source:
            return c.source
    raise RuntimeError("find_dataset cell not found in notebook")


def run_real_cell(mount_root, local_root=None):
    """Execute the real find_dataset cell with search roots redirected.

    Replaces '/kaggle/input' -> mount_root, and the local-clone fallbacks
    -> local_root variants, so the cell's own glob logic runs against temp
    dirs. Returns the resolved DATA_PATH (or raises FileNotFoundError).
    """
    src = extract_find_dataset_cell()
    src = src.replace('"/kaggle/input"', repr(mount_root))
    if local_root is None:
        # drop the local-clone fallbacks entirely so only the Kaggle root is scanned
        src = src.replace('"data", "../data", "../../data",', "")
    else:
        src = src.replace('"data", "../data", "../../data",', repr(local_root) + ",")
    ns = {"os": os, "glob": glob, "pd": pd}
    exec(src, ns)
    return ns["DATA_PATH"]


def write_schema_csv(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    shutil.copy(REAL_CSV, path)


def check(name, cond, detail=""):
    mark = "OK  " if cond else "FAIL"
    print(f"  [{mark}] {name}  {detail}")
    return cond


def main():
    tmp = tempfile.mkdtemp(prefix="kaggle_test_")
    all_ok = True

    # A. user's real scenario: a mount with 'dataset (2).csv'
    mountA = os.path.join(tmp, "A", "kaggle", "input")
    write_schema_csv(os.path.join(mountA, "anything", "dataset (2).csv"))
    got = run_real_cell(mountA)
    exp = os.path.join(mountA, "anything", "dataset (2).csv")
    all_ok &= check("A: 'dataset (2).csv' (space+parens) matched by schema",
                    got == exp, f"\n     got={got}")

    # B. plain 'dataset.csv' in a differently-named folder
    mountB = os.path.join(tmp, "B", "kaggle", "input")
    write_schema_csv(os.path.join(mountB, "some-other-slug", "dataset.csv"))
    got = run_real_cell(mountB)
    exp = os.path.join(mountB, "some-other-slug", "dataset.csv")
    all_ok &= check("B: arbitrary folder name matched by schema",
                    got == exp, f"\n     got={got}")

    # C. two mounted CSVs; the non-schema one sorts FIRST alphabetically.
    #    (data_dictionary.csv < dataset.csv) — schema filter must skip it.
    mountC = os.path.join(tmp, "C", "kaggle", "input", "ds")
    os.makedirs(mountC, exist_ok=True)
    shutil.copy(DICT_CSV, os.path.join(mountC, "data_dictionary.csv"))
    write_schema_csv(os.path.join(mountC, "dataset.csv"))
    got = run_real_cell(os.path.join(tmp, "C", "kaggle", "input"))
    exp = os.path.join(mountC, "dataset.csv")
    all_ok &= check("C: non-schema CSV (sorts first) skipped; schema CSV chosen",
                    got == exp, f"\n     got={got}")

    # D. no Kaggle mount — local 'data/' clone is used.
    # The cell globs 'data/**/*.csv' relative to cwd, so chdir into the repo.
    # The returned path is therefore the RELATIVE 'data/dataset.csv'.
    localD = os.path.join(tmp, "D", "repo")
    write_schema_csv(os.path.join(localD, "data", "dataset.csv"))
    cwd = os.getcwd()
    os.chdir(localD)
    try:
        got = run_real_cell("/nonexistent/kaggle/input", local_root="data")
    finally:
        os.chdir(cwd)
    all_ok &= check("D: local data/ fallback used when no Kaggle mount",
                    got == "data/dataset.csv", f"\n     got={got}")

    # E. nothing matches -> FileNotFoundError mentioning the schema/Kaggle
    empty = tempfile.mkdtemp()
    try:
        run_real_cell(empty)
        all_ok &= check("E: raises FileNotFoundError when nothing matches", False)
    except FileNotFoundError as e:
        all_ok &= check("E: raises FileNotFoundError when nothing matches",
                        "schema" in str(e).lower() or "kaggle" in str(e).lower(),
                        f"\n     msg={str(e)[:90]}")

    shutil.rmtree(tmp, ignore_errors=True)
    shutil.rmtree(empty, ignore_errors=True)
    print("\n" + ("ALL PASSED" if all_ok else "SOME FAILED"))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
