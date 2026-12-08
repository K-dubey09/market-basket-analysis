"""Build the Kaggle-ready analysis notebook (notebooks/analysis.ipynb).

The notebook is fully standalone: it does NOT import from the repo's src/
package (Kaggle notebooks don't have the repo on sys.path unless the user
uploads it). Instead it re-implements the minimal cleaning logic inline and
auto-detects the dataset in three locations, in this order:

  1. /kaggle/input/<dataset-name>/dataset.csv   (Kaggle: upload dataset.csv as a Dataset)
  2. /kaggle/input/<dataset-name>/*.csv          (any CSV the user uploaded)
  3. ../data/dataset.csv  or  data/dataset.csv   (local clone of the repo)

So the same notebook runs identically on Kaggle and locally. Every path is
relative or environment-detected — no hardcoded /home/... or /Users/... paths.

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

This notebook runs **standalone on Kaggle** (and locally too). It loads the
retail basket dataset, cleans it, runs Apriori + FP-Growth association-rule
mining, and visualises the results.

---

### How to run on Kaggle

1. **Add the dataset to your notebook.** In your Kaggle notebook, click
   **Add Data** and select the dataset
   **[market-basket-analysis](https://www.kaggle.com/datasets/kushagradubey09/market-basket-analysis)**
   (a private dataset owned by your Kaggle account). Kaggle mounts it at
   `/kaggle/input/market-basket-analysis/`. The file inside may be named
   `dataset (2).csv` (Kaggle adds the `(2)` on re-upload) — the notebook
   picks up **any** `*.csv` inside that folder automatically, so the
   filename doesn't matter.

2. **Upload this notebook.** *Create → New Notebook → File → Upload Notebook*
   and choose `notebooks/analysis.ipynb` from this repo.

3. **Turn on the internet** (Settings → Internet → On) *only if* you need to
   `pip install` missing packages. Kaggle already ships `pandas`, `numpy`,
   `matplotlib` and `mlxtend`, so you usually don't need to.

4. **Run All.** The first code cell auto-detects the dataset in
   `/kaggle/input/market-basket-analysis/`; you don't need to edit any path.

### What you need on Kaggle

| Where | What | Why |
|---|---|---|
| **Add Data** → search your datasets | the **`market-basket-analysis`** dataset (already in your Kaggle account) | The 5,000-row input data, mounted at `/kaggle/input/market-basket-analysis/` |
| **New Notebook** → File → Upload Notebook | `notebooks/analysis.ipynb` (from this repo) | This notebook |

That's it — you do **not** need to upload the Python source (`src/`, `app/`,
`config.py`) to Kaggle. This notebook is self-contained and re-implements
the minimal cleaning inline, so it matches the dashboard's numbers.
"""),

    code("""# === Setup ============================================================
# Install mlxtend if Kaggle doesn't ship it (no-op if already present).
import subprocess, sys
try:
    import mlxtend
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "mlxtend"])

import os
import glob
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib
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

print("pandas", pd.__version__, "| numpy", np.__version__)
import mlxtend; print("mlxtend", mlxtend.__version__)
"""),

    md("""### Locate the dataset (auto-detect — no path editing needed)

The notebook looks for the dataset in four places, in this order:

1. `/kaggle/input/market-basket-analysis/*.csv` — **the project's private
   Kaggle dataset** (add it via *Add Data*). Matches `dataset.csv` *and*
   `dataset (2).csv` (the filename Kaggle assigns on re-upload).
2. `/kaggle/input/<anything>/dataset.csv` — any other Kaggle dataset that
   ships a `dataset.csv`.
3. `/kaggle/input/<anything>/*.csv` — any CSV you uploaded to Kaggle.
4. `data/dataset.csv` or `../data/dataset.csv` — local clone of this repo.

If none is found, it raises a clear error telling you what to add.
"""),

    code("""# === Locate the dataset =================================================
def find_dataset() -> str:
    \"\"\"Return the path to the dataset CSV, auto-detected on Kaggle or local.

    Priority order (the first match wins):
      1. The project's own Kaggle dataset 'market-basket-analysis'
         (private), mounted at /kaggle/input/market-basket-analysis/.
         Handles the 'dataset (2).csv' filename Kaggle produces on re-upload.
      2. Any /kaggle/input/<anything>/dataset.csv  (generic Kaggle upload).
      3. Any /kaggle/input/<anything>/*.csv        (any uploaded CSV).
      4. data/dataset.csv / ../data/dataset.csv     (local clone of this repo).
    \"\"\"
    # 1. The project's private Kaggle dataset (slug: kushagradubey09/market-basket-analysis).
    #    Kaggle mounts it at /kaggle/input/market-basket-analysis/ — pick ANY csv
    #    inside it (works for 'dataset.csv' AND 'dataset (2).csv').
    proj_dir = "/kaggle/input/market-basket-analysis"
    if os.path.isdir(proj_dir):
        csvs = sorted(glob.glob(os.path.join(proj_dir, "*.csv")))
        if csvs:
            return csvs[0]
    # 2. Any other Kaggle dataset that ships a 'dataset.csv'
    kaggle_hits = sorted(glob.glob("/kaggle/input/*/dataset.csv"))
    if kaggle_hits:
        return kaggle_hits[0]
    # 3. Any other CSV the user uploaded to Kaggle
    other_csv = sorted(glob.glob("/kaggle/input/*/*.csv"))
    if other_csv:
        return other_csv[0]
    # 4. Local clone of the repo (run from notebooks/ or repo root)
    for rel in ("data/dataset.csv", "../data/dataset.csv", "./dataset.csv"):
        if os.path.exists(rel):
            return rel
    raise FileNotFoundError(
        "dataset.csv not found.\\n"
        "On Kaggle: click 'Add Data' and add the dataset 'market-basket-analysis' "
        "(kushagradubey09/market-basket-analysis), then re-run.\\n"
        "Locally: run this notebook from the repo root or notebooks/ folder."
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
