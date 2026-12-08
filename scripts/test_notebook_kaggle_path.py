"""Execute the REAL notebook's find_dataset() cell against a temp dir that
mimics /kaggle/input/market-basket-analysis/dataset (2).csv, by overriding
the literal '/kaggle/input' prefix at exec time.

This proves the notebook's actual code (not a stub) finds the user's exact
private-dataset file 'dataset (2).csv' through path #1.
"""
import os
import sys
import tempfile
import shutil
from pathlib import Path

# Build a temp tree shaped like Kaggle's mount, then make '/kaggle/input'
# resolve to it by creating a symlink we CAN write (in /tmp).
tmp_kaggle = tempfile.mkdtemp(prefix="fake_kaggle_")
mount = os.path.join(tmp_kaggle, "input", "market-basket-analysis")
os.makedirs(mount, exist_ok=True)
# copy the real 5000-row dataset under the tricky filename.
# Paths are relative to this script (repo-root-relative) so the test runs
# identically locally and in CI — no hardcoded /home/... paths.
REPO_ROOT = Path(__file__).resolve().parent.parent
src = REPO_ROOT / "data" / "dataset.csv"
dst = Path(mount) / "dataset (2).csv"
shutil.copy(src, dst)
print("Simulated Kaggle mount:", dst, f"({dst.stat().st_size} bytes)")
print("Filename has space+pares:", " " in dst.name and "(" in dst.name)

# Pull the real find_dataset() source out of the notebook and run it with
# '/kaggle/input' rewritten to our temp dir.
import json, nbformat
nb = nbformat.read(REPO_ROOT / "notebooks" / "analysis.ipynb", as_version=4)
# find the cell that defines find_dataset
target = None
for c in nb.cells:
    if c.cell_type == "code" and "def find_dataset" in c.source:
        target = c.source
        break
assert target is not None, "find_dataset cell not found"
print("\n--- real notebook cell (first lines) ---")
for line in target.splitlines()[:6]:
    print("  ", line)

# Patch the source: replace the literal '/kaggle/input' with our temp dir
patched = target.replace("/kaggle/input", os.path.join(tmp_kaggle, "input"))
print("\n--- patched prefix sample ---")
for line in patched.splitlines():
    if "input" in line and ("market-basket" in line or "glob.glob" in line):
        print("  ", line.strip())

# Execute in an isolated namespace; the cell uses os+glob (imported in an
# earlier notebook cell) and pd (from the setup cell), so provide them here.
import os as _os
import glob as _glob
import pandas as _pd
ns = {"__name__": "__main__", "os": _os, "glob": _glob, "pd": _pd}
exec(patched, ns)
DATA_PATH = ns["DATA_PATH"]
raw = ns["raw"]  # the cell assigns `raw` too
print("\n=== RESULT ===")
print("Resolved DATA_PATH:", DATA_PATH)
print("Rows loaded from Kaggle mount:", len(raw))
print("Baskets:", raw.transaction_id.nunique(), "| Products:", raw.product_name.nunique())
ok = (DATA_PATH == str(dst)
      and "dataset (2).csv" in DATA_PATH
      and len(raw) == 5000)
print("\nPASS:", ok, "— notebook loaded the user's exact private-dataset file",
      "('dataset (2).csv') from the simulated Kaggle mount and parsed 5000 rows.")

shutil.rmtree(tmp_kaggle, ignore_errors=True)
sys.exit(0 if ok else 1)
