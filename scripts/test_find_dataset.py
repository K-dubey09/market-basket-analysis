"""Unit-test find_dataset() logic without needing /kaggle/ (root-protected).

We can't create /kaggle/input/... on this sandbox (no root write), so we
replicate the function's exact logic and drive it against a temp directory
that mimics the Kaggle mount layout, including the 'dataset (2).csv'
filename (space + parentheses) the user's private dataset produces.
"""
import os
import glob
import tempfile
import shutil
from pathlib import Path


def find_dataset(root: str, csvs_in_kaggle_proj=None, generic_kaggle=None,
                 local_rels=()):
    """Faithful copy of the notebook's find_dataset() with injectable roots.

    Priority order (first match wins):
      1. The project's own Kaggle dataset 'market-basket-analysis'
         mounted at /kaggle/input/market-basket-analysis/ — any *.csv inside.
      2. Any /kaggle/input/<anything>/dataset.csv  (generic Kaggle upload).
      3. Any /kaggle/input/<anything>/*.csv        (any uploaded CSV).
      4. local_rels                                (local clone of repo).
    """
    proj_dir = os.path.join(root, "market-basket-analysis")
    if os.path.isdir(proj_dir):
        csvs = sorted(glob.glob(os.path.join(proj_dir, "*.csv")))
        if csvs:
            return csvs[0]
    kaggle_hits = sorted(glob.glob(os.path.join(root, "*/dataset.csv")))
    if kaggle_hits:
        return kaggle_hits[0]
    other_csv = sorted(glob.glob(os.path.join(root, "*/*.csv")))
    if other_csv:
        return other_csv[0]
    for rel in local_rels:
        if os.path.exists(rel):
            return rel
    raise FileNotFoundError(
        "dataset.csv not found.\\n"
        "On Kaggle: click 'Add Data' and add the dataset 'market-basket-analysis' "
        "(kushagradubey09/market-basket-analysis), then re-run.\\n"
        "Locally: run this notebook from the repo root or notebooks/ folder."
    )


def setup(mount_dir, files):
    """Create mount_dir with the given relative file paths."""
    if os.path.isdir(mount_dir):
        shutil.rmtree(mount_dir)
    for rel in files:
        full = os.path.join(mount_dir, rel)
        os.makedirs(os.path.dirname(full), exist_ok=True)
        Path(full).write_text("transaction_id\nTXN000001\n")


def check(name, cond, detail=""):
    mark = "OK " if cond else "FAIL"
    print(f"  [{mark}] {name}  {detail}")
    return cond


def main():
    tmp = tempfile.mkdtemp(prefix="kaggle_sim_")
    all_ok = True
    repo_csv = os.path.join(tmp, "data/dataset.csv")

    # --- Case A: the user's real scenario ---
    # private dataset 'market-basket-analysis' containing 'dataset (2).csv'
    # mounted at /kaggle/input/market-basket-analysis/dataset (2).csv
    setup(os.path.join(tmp, "input"), ["market-basket-analysis/dataset (2).csv"])
    got = find_dataset(os.path.join(tmp, "input"))
    expect = os.path.join(tmp, "input", "market-basket-analysis", "dataset (2).csv")
    all_ok &= check("A: private dataset 'dataset (2).csv' is picked (space+parens)",
                    got == expect, f"\n     got={got}\n     exp={expect}")

    # --- Case B: private dataset with plain 'dataset.csv' (re-upload cleaned) ---
    setup(os.path.join(tmp, "input"), ["market-basket-analysis/dataset.csv"])
    got = find_dataset(os.path.join(tmp, "input"))
    expect = os.path.join(tmp, "input", "market-basket-analysis", "dataset.csv")
    all_ok &= check("B: private dataset with 'dataset.csv' is picked",
                    got == expect, f"\n     got={got}")

    # --- Case C: priority — project dataset beats a generic /kaggle/input/x/dataset.csv ---
    setup(os.path.join(tmp, "input"),
          ["market-basket-analysis/dataset (2).csv", "other-thing/dataset.csv"])
    got = find_dataset(os.path.join(tmp, "input"))
    expect = os.path.join(tmp, "input", "market-basket-analysis", "dataset (2).csv")
    all_ok &= check("C: project dataset outranks a generic dataset.csv",
                    got == expect, f"\n     got={got}")

    # --- Case D: only a generic dataset.csv present ---
    setup(os.path.join(tmp, "input"), ["random-name/dataset.csv"])
    got = find_dataset(os.path.join(tmp, "input"))
    expect = os.path.join(tmp, "input", "random-name", "dataset.csv")
    all_ok &= check("D: generic dataset.csv fallback works",
                    got == expect, f"\n     got={got}")

    # --- Case E: only a stray *.csv present ---
    setup(os.path.join(tmp, "input"), ["random-name/whatever.csv"])
    got = find_dataset(os.path.join(tmp, "input"))
    expect = os.path.join(tmp, "input", "random-name", "whatever.csv")
    all_ok &= check("E: stray *.csv fallback works",
                    got == expect, f"\n     got={got}")

    # --- Case F: no Kaggle mount -> local fallback ---
    empty = tempfile.mkdtemp()
    setup(empty, [])  # empty kaggle dir
    os.makedirs(os.path.join(empty, "repo", "data"), exist_ok=True)
    Path(os.path.join(empty, "repo", "data", "dataset.csv")).write_text("x\n")
    local = (os.path.join(empty, "repo", "data", "dataset.csv"),)
    got = find_dataset(empty, local_rels=local)
    all_ok &= check("F: local fallback when no Kaggle mount",
                    got == os.path.join(empty, "repo", "data", "dataset.csv"), f"\n     got={got}")

    # --- Case G: nothing -> FileNotFoundError ---
    empty2 = tempfile.mkdtemp()
    try:
        find_dataset(empty2)
        all_ok &= check("G: raises FileNotFoundError when nothing found", False)
    except FileNotFoundError as e:
        all_ok &= check("G: raises FileNotFoundError when nothing found",
                        "market-basket-analysis" in str(e), f"\n     msg={str(e)[:80]}")

    shutil.rmtree(tmp, ignore_errors=True)
    print()
    print("ALL PASSED" if all_ok else "SOME FAILED")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
