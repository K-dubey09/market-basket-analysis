"""Build the Kaggle-ready analysis notebook (notebooks/analysis.ipynb).

The notebook is fully standalone: it does NOT import the repo's src/
package (Kaggle notebooks don't have the repo on sys.path unless the user
uploads it). Instead it re-implements the minimal cleaning logic inline and
locates the dataset by *content*, not by path: it recursively scans every
CSV that Kaggle mounts under /kaggle/input/ (and, locally, the repo's own
data/ folder), reads only each file's header, and returns the first whose
columns match the transaction schema. This is robust to the dataset's
title, the mounted folder name, and Kaggle's `dataset (2).csv` re-upload
renaming — no path is ever hardcoded.

Run this builder to regenerate the notebook:
    python scripts/build_notebook.py
"""
from __future__ import annotations

import json
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "notebooks" / "analysis.ipynb"


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(True)}


def code(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text.splitlines(True),
    }


# nbformat 4.5 requires each cell to have a stable `id`. We generate one per
# cell so the notebook validates cleanly (no MissingIDFieldWarning) on any
# modern Jupyter / Kaggle runtime.
import uuid as _uuid


def _with_id(cell: dict, i: int) -> dict:
    cell["id"] = f"cell-{i:02d}-{_uuid.uuid4().hex[:8]}"
    return cell


cells = [
    md("""# Market Basket Analysis — Exploratory Data Analysis

This notebook is the reproducible, narrative companion to the
**Market Basket Analysis for Retail Upselling** project. It performs the
end-to-end analysis — data loading, cleaning, exploratory visualisation,
and association-rule mining with Apriori and FP-Growth — entirely inline,
without importing the project's `src/` package. This makes it portable to
any Jupyter environment, including Kaggle notebooks, where the repository's
Python modules are not on the path.

The dataset is located by **content rather than by path**: the loader
scans every CSV available in the working environment (Kaggle mounts under
`/kaggle/input/`; a local clone under `data/`) and selects the file whose
columns match the transaction schema. No path is ever hardcoded, so the
notebook is agnostic to the dataset's title, the mounted folder name, and
Kaggle's automatic file renaming on re-upload.

The cleaning and mining logic mirrors `src/data_loader.py`,
`src/apriori_miner.py`, and `src/fpgrowth_miner.py`, and the thresholds
mirror `config.py`, so this notebook and the Streamlit dashboard report
identical numbers. The dashboard itself (`app/dashboard.py`) is the
interactive counterpart to this notebook — it exposes the same pipeline
through reactive controls.
"""),

    code("""# === Setup ============================================================
# Silence ALL warnings BEFORE importing anything else. Python 3.12+
# deprecates datetime.utcnow(), and the Kaggle jupyter_client (session.py)
# still calls it to timestamp every kernel message — so the deprecation
# warning fires continuously during execution. Suppressing first means
# the kernel's own message-building never surfaces it. simplefilter resets
# every filter so nothing registered earlier can re-emit, and the targeted
# filter is a belt-and-suspenders for that exact message. We also export
# PYTHONWARNINGS=ignore so any subprocess we spawn (pip install, etc.)
# inherits the same default.
import os as _os
_os.environ.setdefault("PYTHONWARNINGS", "ignore")

import warnings as _w
_w.simplefilter("ignore")
_w.filterwarnings("ignore",
    message="datetime\\.datetime\\.utcnow\\(\\) is deprecated.*",
    category=DeprecationWarning)

# Install mlxtend if the runtime doesn't ship it (no-op if already present).
import subprocess, sys
try:
    import mlxtend
except ImportError:
    subprocess.check_call(
        [sys.executable, "-W", "ignore", "-m", "pip", "install", "-q", "mlxtend"],
        env={**_os.environ, "PYTHONWARNINGS": "ignore"},
    )

import os
import glob
import warnings
warnings.simplefilter("ignore")

import pandas as pd
import numpy as np
import matplotlib
# Use an interactive backend when one is available (Kaggle / Jupyter render
# charts inline); fall back to the headless 'Agg' backend only in a pure
# terminal/CI context. Hardcoding Agg would suppress inline figures.
try:
    matplotlib.use("module://matplotlib_inline.backend_inline")
except Exception:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

# CJK-safe font fallback (data is English; this just future-proofs labels).
for fp in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",):
    if os.path.exists(fp):
        fm.fontManager.addfont(fp)
plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 110
plt.rcParams["figure.constrained_layout.use"] = True

print("pandas", pd.__version__, "| numpy", np.__version__, "| matplotlib", matplotlib.get_backend())
import mlxtend; print("mlxtend", mlxtend.__version__)
"""),

    md("""### Dataset discovery

The loader does not assume a fixed path. It recursively scans every CSV
reachable in the environment — Kaggle mounts under `/kaggle/input/` and a
local clone of the repository under `data/` — and returns the first file
whose header matches the transaction schema (`transaction_id`,
`customer_id`, `product_name`, `category`, `quantity`, `price`, `timestamp`,
`is_anomaly`). Matching on column names, rather than on a directory or
filename, makes discovery robust to the dataset's title on Kaggle, the
folder Kaggle mounts it under, and the `(2)` suffix Kaggle appends to a
re-uploaded file name. The discovery result and the resolved row count are
printed for traceability.
"""),

    code("""# === Locate the dataset =================================================
# The transaction schema the loader requires (see config.py / data/README.md).
REQUIRED_COLS = ["transaction_id", "customer_id", "product_name", "category",
                 "quantity", "price", "timestamp", "is_anomaly"]

def _has_schema(path: str) -> bool:
    \"\"\"True if the CSV header at `path` contains every required column.\"\"\"
    try:
        header = pd.read_csv(path, nrows=0).columns.tolist()
    except Exception:
        return False
    return all(c in header for c in REQUIRED_COLS)

def find_dataset() -> str:
    \"\"\"Return the path to the transaction dataset, located by content.

    Scans, in order, the recursive glob `/kaggle/input/**/*.csv` (Kaggle
    mounts), then the repo's own `data/**/*.csv`, and returns the first CSV
    whose header matches the transaction schema. Discovery is therefore
    independent of the dataset title, the mounted folder name, and any
    re-upload renaming (e.g. `dataset (2).csv`).
    \"\"\"
    search_roots = [
        "/kaggle/input",                       # Kaggle: any mounted dataset
        "data", "../data", "../../data",       # local clone (repo root / notebooks/ / subdirs)
    ]
    seen = set()
    for root in search_roots:
        if not os.path.isdir(root):
            continue
        for path in sorted(glob.glob(os.path.join(root, "**", "*.csv"), recursive=True)):
            if path in seen:
                continue
            seen.add(path)
            if _has_schema(path):
                return path
    raise FileNotFoundError(
        "No CSV matching the transaction schema was found.\\n"
        "On Kaggle: attach the 'market-basket-analysis' dataset via 'Add Data' "
        "so it mounts under /kaggle/input/, then re-run this cell.\\n"
        "Locally: run this notebook from the repository root or the notebooks/ "
        "directory so the data/ folder is reachable."
    )

DATA_PATH = find_dataset()
print("Using dataset:", DATA_PATH)

raw = pd.read_csv(DATA_PATH, parse_dates=["timestamp"])
print(f"Rows: {len(raw):,}  |  Baskets: {raw.transaction_id.nunique():,}  "
      f"| Customers: {raw.customer_id.nunique()}  | Products: {raw.product_name.nunique()}")
raw.head()
"""),

    md("""## 1. Cleaning summary

Rows are anomalous if the generator's `is_anomaly` flag is set **or** a value
is structurally invalid (quantity/price ≤ 0, missing category). This mirrors
the logic in `src/data_loader.py` so the notebook and the app agree.
"""),

    code("""# === Clean (mirrors src/data_loader.split_anomalies) ===================
flag = raw["is_anomaly"] == 1
bad_qty = raw["quantity"] <= 0
bad_price = raw["price"] <= 0
bad_cat = raw["category"].fillna("").str.strip() == ""
anom_mask = flag | bad_qty | bad_price | bad_cat
anomalies = raw.loc[anom_mask].copy()
df = raw.loc[~anom_mask].copy()

# Enrich with basket features (mirrors src/data_loader.add_basket_features)
df["line_total"] = df["quantity"] * df["price"]
df["basket_size"] = df.groupby("transaction_id")["product_name"].transform("count")
df["hour"] = df["timestamp"].dt.hour
df["date"] = df["timestamp"].dt.date

raw_n, clean_n = len(raw), len(df)
fig, ax = plt.subplots(figsize=(6, 3.6))
ax.bar(["Raw rows", "Anomalies removed", "Clean rows"],
       [raw_n, raw_n - clean_n, clean_n],
       color=["#9db4c0", "#e07a5f", "#0f3057"])
for i, v in enumerate([raw_n, raw_n - clean_n, clean_n]):
    ax.text(i, v + 60, f"{v:,}", ha="center", fontsize=9)
ax.set_ylabel("Rows"); ax.set_title("Cleaning: raw -> clean dataset")
plt.show()
"""),

    md("## 2. Top 15 products by transaction frequency"),

    code("""top = df.product_name.value_counts().head(15).iloc[::-1]
fig, ax = plt.subplots(figsize=(7.5, 5.5))
ax.barh(top.index, top.values, color="#0f3057")
ax.set_xlabel("Number of baskets containing the product")
ax.set_title("Top 15 Products by Frequency")
plt.show()
"""),

    md("## 3. Revenue by category"),

    code("""rev = df.groupby("category")["line_total"].sum().sort_values()
fig, ax = plt.subplots(figsize=(7.5, 4.8))
ax.barh(rev.index, rev.values, color="#1b9aaa")
ax.set_xlabel("Total revenue (USD)")
ax.set_title("Revenue by Category")
plt.show()
"""),

    md("## 4. Basket size distribution"),

    code("""sizes = df.groupby("transaction_id")["product_name"].nunique()
fig, ax = plt.subplots(figsize=(7, 3.8))
ax.hist(sizes, bins=range(1, sizes.max() + 2), color="#5c80bc",
        edgecolor="white", align="left")
ax.set_xlabel("Items per basket"); ax.set_ylabel("Number of baskets")
ax.set_title("Basket Size Distribution")
plt.show()
"""),

    md("## 5. Transactions by hour of day"),

    code("""hourly = df.groupby("hour")["transaction_id"].nunique()
fig, ax = plt.subplots(figsize=(8, 3.8))
ax.bar(hourly.index, hourly.values, color="#e07a5f")
ax.set_xlabel("Hour of day"); ax.set_ylabel("Transactions")
ax.set_title("Hourly Transaction Pattern")
plt.show()
"""),

    md("## 6. Top product co-occurrence heatmap"),

    code("""top10 = df.product_name.value_counts().head(10).index.tolist()
sub = df[df.product_name.isin(top10)]
mat = (sub.groupby(["transaction_id", "product_name"]).size()
        .unstack(fill_value=0) > 0).astype(int)
co = mat.T.dot(mat)  # 10x10 co-occurrence matrix

fig, ax = plt.subplots(figsize=(8, 6.5))
im = ax.imshow(co, cmap="viridis")
ax.set_xticks(range(10)); ax.set_xticklabels(top10, rotation=45, ha="right", fontsize=8)
ax.set_yticks(range(10)); ax.set_yticklabels(top10, fontsize=8)
for i in range(10):
    for j in range(10):
        ax.text(j, i, co.iloc[i, j], ha="center", va="center",
                color="white" if co.iloc[i, j] < co.values.max() / 2 else "black",
                fontsize=7)
ax.set_title("Top-10 Product Co-occurrence")
fig.colorbar(im, ax=ax, shrink=0.7)
plt.show()
"""),

    md("""## 7. Association rules (Apriori & FP-Growth)

We build the one-hot transaction matrix, mine frequent itemsets, and derive
rules with `mlxtend`. The thresholds mirror `config.py` so the notebook's
rules match the dashboard's defaults.
"""),

    code("""from mlxtend.frequent_patterns import apriori, fpgrowth, association_rules

# One-hot transaction matrix: rows = baskets, cols = products, 1/0 membership
basket = (df.groupby(["transaction_id", "product_name"])["quantity"]
            .sum().unstack(fill_value=0))
matrix = (basket > 0).astype(bool)
print("Transaction matrix:", matrix.shape)

MIN_SUPPORT, MIN_CONFIDENCE, MIN_LIFT, MAX_LEN = 0.005, 0.20, 1.0, 4

ap_freq = apriori(matrix, min_support=MIN_SUPPORT, use_colnames=True, max_len=MAX_LEN)
fp_freq = fpgrowth(matrix, min_support=MIN_SUPPORT, use_colnames=True, max_len=MAX_LEN)

def to_rules(freq):
    if freq.empty:
        return pd.DataFrame(columns=["antecedents", "consequents", "support",
                                      "confidence", "lift"])
    r = association_rules(freq, metric="confidence", min_threshold=MIN_CONFIDENCE)
    return r[r["lift"] >= MIN_LIFT].sort_values("lift", ascending=False).reset_index(drop=True)

ap_rules = to_rules(ap_freq)
fp_rules = to_rules(fp_freq)
print(f"Apriori  : {len(ap_rules)} rules | {len(ap_freq[ap_freq.itemsets.apply(len)>=2])} frequent itemsets (>=2)")
print(f"FP-Growth: {len(fp_rules)} rules | {len(fp_freq[fp_freq.itemsets.apply(len)>=2])} frequent itemsets (>=2)")
ap_rules.head(10)
"""),

    md("## 8. Top rules by lift"),

    code("""def plot_top_rules(rules, n=15, title="Top Rules by Lift"):
    top = rules.head(n).copy()
    top["rule"] = top["antecedents"].apply(lambda s: ", ".join(sorted(s))) + " → " + \\
                  top["consequents"].apply(lambda s: ", ".join(sorted(s)))
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(top["rule"].iloc[::-1], top["lift"].iloc[::-1], color="#440154")
    ax.set_xlabel("Lift"); ax.set_title(title)
    plt.show()

if not ap_rules.empty:
    plot_top_rules(ap_rules, 15, "Top 15 Apriori Rules by Lift")
else:
    print("No Apriori rules at the current thresholds — lower MIN_SUPPORT.")
"""),

    md("""## Findings

- **Cleaning**: ~3% of rows are anomalies (zero/negative quantity or price,
  huge values, missing category) and are excluded from mining.
- **Affinities**: the seeded theme clusters (breakfast, Italian dinner, BBQ,
  baby care, ...) surface clearly as the top-lift rules — e.g. cereal & milk,
  pasta & sauce, chips & cola.
- **Algorithm parity**: Apriori and FP-Growth find the *same* rule set on
  this dataset (same support/confidence/lift), which is the expected
  behaviour — they differ in speed, not in output, when run on the same
  matrix with the same thresholds.
- **Cross-sell signal**: rules with lift ≫ 1 and confidence > 0.3 are the
  strongest upselling candidates; the dashboard's Recommender page ranks
  these per seed product.

> To interact with the rules live (sliders for min-support / confidence /
> lift, a rule network, and a cross-sell recommender), run the Streamlit
> dashboard: `streamlit run app/dashboard.py` from the repo root.
"""),
]

nb = {
    "cells": [_with_id(c, i) for i, c in enumerate(cells)],
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "version": "3.10"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(nb, indent=1) + "\n", encoding="utf-8")
print(f"Wrote {OUT}  ({len(cells)} cells)")
