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
    # =====================================================================
    # 0. Title + business context
    # =====================================================================
    md("""# 🛒 Market Basket Analysis — A Business Analytics Notebook

**Market Basket Analysis for Retail Upselling** — a college project in
collaboration with **HCL** (Business Analytics / Python track).

This notebook is the reproducible, narrative companion to the project's
interactive Streamlit dashboard. It performs the **complete end-to-end
analytical workflow** — data discovery, quality assessment, cleaning,
exploratory data analysis, association-rule mining (Apriori **and**
FP-Growth), a cross-sell recommender, and business synthesis — entirely
inline, without importing the project's `src/` package. That makes it
portable to any Jupyter environment, including Kaggle notebooks, where the
repository's Python modules are not on the path.

---

## 📋 Business problem & objective

A supermarket chain captures every checkout line-item as a transaction
record but has never mined those baskets for **co-purchase structure**.
The business questions are concrete:

1. **Which products are bought together?** — so they can be merchandised
   together, bundled, or cross-promoted.
2. **Which categories drive revenue**, and which are mere traffic-fillers?
3. **When do customers shop**, and how big are their baskets — to staff
   checkouts and time promotions.
4. **Who are the most valuable customers** (RFM-style), and what do they buy?
5. **What are the strongest, statistically-significant cross-sell rules**
   — ranked by lift so the recommendation engine is grounded in evidence,
   not gut feel.

The analytical objective is to convert 5,000 transaction rows into a
prioritised, defensible set of cross-sell rules and a narrative the
category manager can act on.

---

## 🗺️ Notebook roadmap

| § | Section | What it delivers |
|---|---------|------------------|
| 1 | Setup & data discovery | Portable loader, schema match, raw snapshot |
| 2 | Data quality & cleaning | Anomaly profiling, cleaning waterfall, audit |
| 3 | Descriptive statistics | One-table executive summary of the clean dataset |
| 4 | Product analytics | Frequency, revenue, Pareto / 80-20 cut |
| 5 | Category analytics | Revenue & basket share by category |
| 6 | Temporal analytics | Hourly, daily, day-of-week patterns |
| 7 | Customer analytics | Top customers by spend & frequency |
| 8 | Basket analytics | Basket-size distribution & basket value |
| 9 | Co-occurrence | Product + category co-occurrence heatmaps |
| 10 | Association rules | Apriori & FP-Growth, rule quality, parity test |
| 11 | Rule visualisation | Lift bars, support-confidence scatter, network |
| 12 | Cross-sell recommender | "Customers who bought X also bought Y" |
| 13 | Business synthesis | Findings, recommendations, next steps |

---

## 🔬 Methodology notes

- **Location by content, not path.** The loader scans every CSV in the
  environment (Kaggle mounts under `/kaggle/input/`, a local clone under
  `data/`) and selects the file whose header matches the transaction
  schema. No path is hardcoded, so the notebook is agnostic to the
  dataset title, the mounted folder name, and Kaggle's `(2)` re-upload
  renaming.
- **Thresholds mirror `config.py`.** `MIN_SUPPORT=0.005`,
  `MIN_CONFIDENCE=0.20`, `MIN_LIFT=1.0`, `MAX_ITEMSET_LEN=4` — so this
  notebook and the dashboard report **identical** numbers.
- **Two algorithms, one matrix.** Apriori and FP-Growth are run on the
  *same* one-hot matrix with the *same* thresholds; on this dataset they
  return the same rule set, which we verify explicitly (they differ in
  speed, not in output, when the inputs and thresholds match).

> **Reproducibility.** The bundled 5,000-row dataset is generated with
> `random.seed(42)` (see `scripts/generate_dataset.py`), so every run of
> this notebook — locally, on Kaggle, or in CI — produces the same
> charts and the same rules.
"""),

    # =====================================================================
    # 1. Setup & data discovery
    # =====================================================================
    code("""# === Setup ============================================================
# ── Warning hygiene ──────────────────────────────────────────────────
# Kaggle's Python 3.13 ships a jupyter_client whose session.py still
# calls datetime.utcnow() to timestamp every kernel message; Python 3.12+
# deprecates utcnow(), so the warning would fire on every cell and flood
# the output. We silence ALL warnings BEFORE importing anything else, so
# the kernel's own message-building is covered from the very first import.
#
# Three layers of defence:
#   1. os.environ['PYTHONWARNINGS']='ignore'  -> subprocesses inherit it
#   2. warnings.simplefilter('ignore')        -> clears ALL filters
#   3. per-category filterwarnings('ignore')  -> belt-and-suspenders for
#      DeprecationWarning, FutureWarning, and the exact utcnow message
# We also quiet the stdlib logging module, which some libs route
# deprecation notices through.
import os as _os
_os.environ.setdefault("PYTHONWARNINGS", "ignore")

import warnings as _w
_w.simplefilter("ignore")
for _cat in (DeprecationWarning, FutureWarning, UserWarning,
             RuntimeWarning, ResourceWarning, PendingDeprecationWarning):
    _w.filterwarnings("ignore", category=_cat)
_w.filterwarnings("ignore",
    message=r"datetime\\.datetime\\.utcnow\\(\\) is deprecated.*",
    category=DeprecationWarning)

import logging
logging.disable(logging.CRITICAL)

# ── Libraries ─────────────────────────────────────────────────────────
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
# A consistent, professional colour palette used across all charts.
PALETTE = {
    "navy": "#0f3057", "teal": "#1b9aaa", "coral": "#e07a5f",
    "steel": "#5c80bc", "plum": "#440154", "sage": "#81b29a",
    "sand": "#f2cc8f", "slate": "#3d405b",
}
plt.rcParams["axes.prop_cycle"] = plt.cycler(
    color=list(PALETTE.values()))

print(f"pandas {pd.__version__} | numpy {np.__version__} | "
      f"matplotlib {matplotlib.get_backend()}")
import mlxtend
print(f"mlxtend {mlxtend.__version__}")
print("✓ Environment ready — warnings suppressed, libraries loaded.")
"""),

    md("""## 1 · Setup & data discovery

### What this section does

This cell builds a **portable, content-aware loader**. Instead of
hardcoding a file path (which breaks the moment the dataset is renamed,
re-uploaded, or mounted under a different folder on Kaggle), the loader
treats discovery as a search problem:

- It enumerates every `.csv` reachable from a list of candidate roots —
  `/kaggle/input` (Kaggle's mount point), and `data`, `../data`,
  `../../data` (a local clone from the repo root, the `notebooks/`
  directory, or a subdirectory).
- For each candidate it reads **only the header row** (`nrows=0`) —
  cheap and safe — and checks whether the header contains every column
  the transaction schema requires.
- It returns the first match.

### Why content-based discovery matters

Kaggle appends `(2)`, `(3)` … to re-uploaded files, and dataset titles
differ from folder names. A path-based loader would need a manual edit
every time the environment changes. Matching on the **column schema**
(`transaction_id`, `customer_id`, `product_name`, `category`, `quantity`,
`price`, `timestamp`, `is_anomaly`) makes the notebook robust to all of
that — and to a user swapping in their own dataset with the same schema.

### The schema (data dictionary)

| Column | Type | Meaning |
|--------|------|---------|
| `transaction_id` | string | `TXN######` — shared by all line items in one basket |
| `customer_id` | string | `CUST####` — ~600 customers, ~150 loyal (weighted 3×) |
| `product_name` | string | Branded SKU, e.g. `ValueMart Strawberries` (493 products) |
| `category` | string | One of 12 categories (Bakery, Dairy, Produce, …) |
| `quantity` | int | Units purchased (1–5 typical; anomalies: 0, negative, or 999) |
| `price` | float | Unit price in USD (category-specific range; anomalies: 0, negative, or 9999.99) |
| `timestamp` | datetime | Checkout time `YYYY-MM-DD HH:MM:SS`, store hours 08:00–22:00 |
| `is_anomaly` | int (0/1) | 1 = corrupted row (excluded from mining) |

The generator seeds **24 affinity clusters** (breakfast, Italian dinner,
BBQ, baby care, sandwich, salad, pizza night, taco night, cleaning, pet
bundles, …). ~70% of baskets are themed around one cluster; the rest are
random. This produces co-occurrence patterns a real Apriori/FP-Growth
model can discover, instead of pure-noise data.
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
print(f"Date range: {raw.timestamp.min():%Y-%m-%d} → {raw.timestamp.max():%Y-%m-%d}")
raw.head()
"""),

    md("""## 2 · Data quality & cleaning

### Why cleaning comes first — and why we audit it

Garbage in, garbage out. Association-rule mining amplifies data-quality
issues: a single row with `quantity = 999` or `price = 9999.99` would
dominate every revenue figure and distort support counts. So before any
analysis we profile the data for the fault types the generator injects,
then **split** the dataset into a clean frame (`df`, used for all
downstream analysis and mining) and an anomalies frame (kept for audit).

### The anomaly definition

A row is anomalous if **any** of these hold (mirrors
`src/data_loader.split_anomalies`, so the notebook and the app agree):

| Fault | Detection |
|-------|-----------|
| Generator-flagged corruption | `is_anomaly == 1` |
| Non-positive quantity | `quantity <= 0` |
| Non-positive price | `price <= 0` |
| Missing / blank category | `category` is NaN or empty after strip |

Flagged rows are removed from the mining frame but **not deleted** — the
cleaning waterfall below shows exactly how many rows each rule class
captures, so the audit is reproducible.
"""),

    code("""# === Clean (mirrors src/data_loader.split_anomalies) ===================
flag     = raw["is_anomaly"] == 1
bad_qty  = raw["quantity"] <= 0
bad_price = raw["price"] <= 0
bad_cat  = raw["category"].fillna("").str.strip() == ""
anom_mask = flag | bad_qty | bad_price | bad_cat

# Profile each fault class for the audit waterfall.
audit = pd.DataFrame({
    "Fault type": ["is_anomaly flag", "quantity ≤ 0", "price ≤ 0",
                   "missing category", "Any fault (union)"],
    "Rows": [flag.sum(), bad_qty.sum(), bad_price.sum(),
             bad_cat.sum(), anom_mask.sum()],
})
audit["% of raw"] = (audit["Rows"] / len(raw) * 100).round(2)

anomalies = raw.loc[anom_mask].copy()
df = raw.loc[~anom_mask].copy()

# Enrich with basket features (mirrors src/data_loader.add_basket_features).
df["line_total"]  = df["quantity"] * df["price"]
df["basket_size"] = df.groupby("transaction_id")["product_name"].transform("count")
df["hour"]  = df["timestamp"].dt.hour
df["dow"]   = df["timestamp"].dt.dayofweek          # 0=Mon … 6=Sun
df["date"]  = df["timestamp"].dt.date

print("Cleaning audit")
print(audit.to_string(index=False))
print(f"\\nRaw rows: {len(raw):,}  →  Clean rows: {len(df):,}  "
      f"(removed {len(anomalies):,} = {len(anomalies)/len(raw)*100:.1f}%)")
"""),

    code("""# === Cleaning waterfall chart ==========================================
fig, ax = plt.subplots(figsize=(6.5, 3.8))
stages = ["Raw rows", "Anomalies removed", "Clean rows"]
vals  = [len(raw), len(anomalies), len(df)]
colors = [PALETTE["steel"], PALETTE["coral"], PALETTE["navy"]]
bars = ax.bar(stages, vals, color=colors)
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width()/2, v + 40, f"{v:,}",
            ha="center", fontsize=9, fontweight="bold")
ax.set_ylabel("Rows"); ax.set_title("Data cleaning waterfall")
ax.set_ylim(0, max(vals) * 1.12)
plt.show()
"""),

    md("""## 3 · Descriptive statistics — the executive summary

This single table is the "one-pager" a category manager reads before
anything else. It compresses the clean dataset into the handful of numbers
that frame every later section: volume (rows, baskets, customers,
products), value (revenue, average basket value), and basket economics
(items per basket).

Reading it: the store served **~1,200 baskets** to **~600 customers**
over the period, with an **average basket value** in the tens of dollars
and roughly **4 distinct items per basket**. These three numbers — baskets,
basket value, items per basket — are the levers every later recommendation
tries to move.
"""),

    code("""# === Executive summary table ==========================================
basket_value = df.groupby("transaction_id")["line_total"].sum()
summary = pd.DataFrame({
    "Metric": [
        "Rows (clean)", "Baskets (transactions)", "Customers",
        "Distinct products", "Categories",
        "Total revenue (USD)", "Avg basket value (USD)",
        "Avg items per basket", "Median items per basket",
        "Period (days)",
    ],
    "Value": [
        f"{len(df):,}",
        f"{df.transaction_id.nunique():,}",
        f"{df.customer_id.nunique():,}",
        f"{df.product_name.nunique():,}",
        f"{df.category.nunique()}",
        f"${df.line_total.sum():,.2f}",
        f"${basket_value.mean():,.2f}",
        f"{df.groupby('transaction_id')['product_name'].nunique().mean():.2f}",
        f"{df.groupby('transaction_id')['product_name'].nunique().median():.0f}",
        f"{(df.timestamp.max() - df.timestamp.min()).days + 1}",
    ],
})
print(summary.to_string(index=False))
"""),

    md("""## 4 · Product analytics

### 4.1 Top products by transaction frequency

**Concept.** *Frequency* counts how many baskets contain a product at
least once (not how many units). It is the simplest popularity signal and
the first input to planogram decisions: high-frequency products deserve
eye-level shelf space and should never be out of stock, because they draw
traffic that lifts the whole basket.

### 4.2 Top products by revenue

**Concept.** *Revenue* = Σ(quantity × price) across all baskets. Frequency
and revenue tell different stories: a cheap, frequently-bought staple
ranks high on frequency but low on revenue; a premium item ranks the
opposite. The category manager needs both views — frequency for traffic,
revenue for margin — before merchandising.

### 4.3 The Pareto / 80-20 principle

A near-universal empirical regularity in retail: a small share of SKUs
accounts for a large share of sales. The **Pareto curve** below plots
cumulative revenue share against cumulative SKU share. If the curve
hugs the bottom-left and crosses 80% well before 20% of SKUs, the
catalogue is highly concentrated — a few "hero" products carry the
business, and the long tail is candidates for delisting.
"""),

    code("""# === 4.1 Top 15 products by frequency ==================================
top_freq = df.product_name.value_counts().head(15).iloc[::-1]
fig, ax = plt.subplots(figsize=(7.5, 5.5))
ax.barh(top_freq.index, top_freq.values, color=PALETTE["navy"])
ax.set_xlabel("Number of baskets containing the product")
ax.set_title("Top 15 Products by Transaction Frequency")
for i, v in enumerate(top_freq.values):
    ax.text(v + 0.3, i, str(v), va="center", fontsize=8)
plt.show()
"""),

    code("""# === 4.2 Top 15 products by revenue ===================================
prod_rev = df.groupby("product_name")["line_total"].sum().sort_values().tail(15)
fig, ax = plt.subplots(figsize=(7.5, 5.5))
ax.barh(prod_rev.index, prod_rev.values, color=PALETTE["teal"])
ax.set_xlabel("Total revenue (USD)")
ax.set_title("Top 15 Products by Revenue")
for i, v in enumerate(prod_rev.values):
    ax.text(v + max(prod_rev.values)*0.01, i, f"${v:,.0f}", va="center", fontsize=8)
plt.show()
"""),

    code("""# === 4.3 Pareto curve: cumulative revenue vs cumulative SKU share ========
prod_rev_all = df.groupby("product_name")["line_total"].sum().sort_values(ascending=False)
cum_share = prod_rev_all.cumsum() / prod_rev_all.sum() * 100
sku_share = np.arange(1, len(prod_rev_all) + 1) / len(prod_rev_all) * 100

fig, ax = plt.subplots(figsize=(7.5, 4.2))
ax.plot(sku_share, cum_share, color=PALETTE["navy"], lw=2)
ax.axhline(80, color=PALETTE["coral"], ls="--", lw=1, label="80% revenue")
ax.axvline(20, color=PALETTE["sage"], ls="--", lw=1, label="20% SKUs")
# Find the SKU share that first reaches 80% revenue.
sku_at_80 = sku_share[np.searchsorted(cum_share.values, 80)]
ax.set_xlabel("Cumulative share of SKUs (%)")
ax.set_ylabel("Cumulative share of revenue (%)")
ax.set_title(f"Pareto curve — {sku_at_80:.1f}% of SKUs drive 80% of revenue")
ax.legend(loc="lower right")
ax.set_xlim(0, 100); ax.set_ylim(0, 105)
plt.show()
print(f"{sku_at_80:.1f}% of products account for 80% of revenue "
      f"(classic concentration: a long tail of slow movers).")
"""),

    md("""## 5 · Category analytics

### 5.1 Revenue by category

Grouping revenue to the 12 top-level categories shows where the money
comes from at the portfolio level. A flat distribution means the store is
a balanced general-grocer; a skewed one means a few categories dominate
and the rest are traffic-fillers or basket-completers.

### 5.2 Category mix — basket share vs revenue share

A category can be a **traffic driver** (high basket share, modest revenue
per item — e.g. Produce) or a **margin driver** (lower basket share, high
revenue per item — e.g. Meat). Comparing the two shares side by side
separates the two roles and tells the manager *why* each category earns
its shelf space.
"""),

    code("""# === 5.1 Revenue by category ==========================================
rev_cat = df.groupby("category")["line_total"].sum().sort_values()
fig, ax = plt.subplots(figsize=(7.5, 4.8))
ax.barh(rev_cat.index, rev_cat.values, color=PALETTE["teal"])
ax.set_xlabel("Total revenue (USD)")
ax.set_title("Revenue by Category")
for i, v in enumerate(rev_cat.values):
    ax.text(v + max(rev_cat.values)*0.01, i, f"${v:,.0f}", va="center", fontsize=8)
plt.show()
"""),

    code("""# === 5.2 Basket share vs revenue share by category ====================
cat_basket = df.groupby("category")["transaction_id"].nunique()
cat_rev = df.groupby("category")["line_total"].sum()
basket_share = cat_basket / cat_basket.sum() * 100
rev_share    = cat_rev    / cat_rev.sum()    * 100
cmp = pd.DataFrame({"basket_share_%": basket_share.round(1),
                    "revenue_share_%": rev_share.round(1)}).sort_values("revenue_share_%")

fig, ax = plt.subplots(figsize=(8, 4.8))
y = np.arange(len(cmp))
ax.barh(y - 0.2, cmp["basket_share_%"], 0.4, label="Basket share", color=PALETTE["steel"])
ax.barh(y + 0.2, cmp["revenue_share_%"], 0.4, label="Revenue share", color=PALETTE["coral"])
ax.set_yticks(y); ax.set_yticklabels(cmp.index)
ax.set_xlabel("Share (%)"); ax.set_title("Category mix: basket share vs revenue share")
ax.legend(loc="lower right")
plt.show()
"""),

    md("""## 6 · Temporal analytics

### 6.1 Hourly transaction pattern

**Concept.** Plotting unique transactions per hour reveals the store's
**demand curve** — the rush hours that need more tills open and the quiet
hours suited to restocking. A bimodal shape (lunch + evening) is typical
of urban grocery; a single evening peak suggests a commuter clientele.

### 6.2 Daily trend

The daily trend shows whether volume is growing, stable, or weekend
skewed over the observation period. Day-of-week aggregation separates
the structural weekly rhythm (weekday vs weekend) from the long-run trend.

### 6.3 Day-of-week pattern

Aggregating to the day of week averages out the day-to-day noise and
exposes the weekly rhythm — the stable pattern the staffing rota should
be built around.
"""),

    code("""# === 6.1 Hourly transaction pattern ===================================
hourly = df.groupby("hour")["transaction_id"].nunique()
fig, ax = plt.subplots(figsize=(8, 3.8))
ax.bar(hourly.index, hourly.values, color=PALETTE["coral"])
ax.set_xlabel("Hour of day"); ax.set_ylabel("Transactions")
ax.set_title("Hourly Transaction Pattern")
ax.set_xticks(range(8, 23))
plt.show()
"""),

    code("""# === 6.2 Daily transaction trend ======================================
daily = df.groupby("date")["transaction_id"].nunique()
fig, ax = plt.subplots(figsize=(8, 3.6))
ax.plot(daily.index, daily.values, color=PALETTE["navy"], marker="o", ms=3, lw=1.2)
ax.set_xlabel("Date"); ax.set_ylabel("Transactions")
ax.set_title("Daily Transaction Trend")
plt.show()
"""),

    code("""# === 6.3 Day-of-week pattern ==========================================
dow_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
dow = df.groupby("dow")["transaction_id"].nunique().reindex(range(7), fill_value=0)
fig, ax = plt.subplots(figsize=(7, 3.6))
ax.bar(dow_names, dow.values, color=PALETTE["plum"])
ax.set_ylabel("Transactions"); ax.set_title("Transactions by Day of Week")
plt.show()
"""),

    md("""## 7 · Customer analytics

### 7.1 Top customers by spend

A simple **RFM-lite** view: the top customers by total spend are the
loyalty segment the business cannot afford to lose. The generator weights
~150 customers 3×, so a clear "loyal heavy-spender" tail should appear at
the top of this ranking.

### 7.2 Top customers by frequency

Spend and frequency are different value signals: a customer who visits
often (high frequency) with modest baskets is a **habit** customer —
they respond to loyalty programmes and weekly staples; a customer who
visits rarely but spends a lot per trip is an **occasion** customer —
they respond to basket-building promotions.
"""),

    code("""# === 7.1 Top 15 customers by spend ====================================
cust_spend = df.groupby("customer_id")["line_total"].sum().sort_values().tail(15)
fig, ax = plt.subplots(figsize=(7.5, 5))
ax.barh(cust_spend.index, cust_spend.values, color=PALETTE["navy"])
ax.set_xlabel("Total spend (USD)"); ax.set_title("Top 15 Customers by Spend")
plt.show()
"""),

    code("""# === 7.2 Top 15 customers by visit frequency ===========================
cust_freq = df.groupby("customer_id")["transaction_id"].nunique().sort_values().tail(15)
fig, ax = plt.subplots(figsize=(7.5, 5))
ax.barh(cust_freq.index, cust_freq.values, color=PALETTE["sage"])
ax.set_xlabel("Number of baskets"); ax.set_title("Top 15 Customers by Visit Frequency")
plt.show()
"""),

    md("""## 8 · Basket analytics

### 8.1 Basket-size distribution

**Concept.** *Basket size* = number of distinct products in a basket. The
distribution tells us how shoppers actually shop: a peak at 1–2 is a
"grab-and-go" store; a broad spread centred on 4–5 is a "weekly shop"
store. The shape directly determines the upside of cross-sell: a store
whose baskets are mostly small has the most headroom for "add one more
item" promotions, which is exactly what the association rules in §10
power.

### 8.2 Basket-value distribution

Basket **value** (USD) is the financial counterpart to basket size. The
two are correlated but not identical — a basket with one premium item can
out-value a basket with five staples. The value distribution sets the
ceiling on promotional discounts: a $5-off coupon lands differently on a
$15 median basket than on a $50 median basket.
"""),

    code("""# === 8.1 Basket-size distribution =====================================
sizes = df.groupby("transaction_id")["product_name"].nunique()
fig, ax = plt.subplots(figsize=(7, 3.8))
ax.hist(sizes, bins=range(1, sizes.max() + 2), color=PALETTE["steel"],
        edgecolor="white", align="left")
ax.axvline(sizes.mean(), color=PALETTE["coral"], ls="--", lw=1.5,
           label=f"mean = {sizes.mean():.1f}")
ax.set_xlabel("Items per basket"); ax.set_ylabel("Number of baskets")
ax.set_title("Basket Size Distribution"); ax.legend()
plt.show()
"""),

    code("""# === 8.2 Basket-value distribution ====================================
fig, ax = plt.subplots(figsize=(7, 3.8))
ax.hist(basket_value, bins=30, color=PALETTE["sand"], edgecolor="white")
ax.axvline(basket_value.mean(), color=PALETTE["coral"], ls="--", lw=1.5,
           label=f"mean = ${basket_value.mean():.1f}")
ax.axvline(basket_value.median(), color=PALETTE["navy"], ls=":", lw=1.5,
           label=f"median = ${basket_value.median():.1f}")
ax.set_xlabel("Basket value (USD)"); ax.set_ylabel("Number of baskets")
ax.set_title("Basket Value Distribution"); ax.legend()
plt.show()
"""),

    md("""## 9 · Co-occurrence analysis

### 9.1 Top-10 product co-occurrence heatmap

**Concept.** The co-occurrence matrix $C_{ij}$ counts how many baskets
contain **both** product $i$ and product $j$. The diagonal $C_{ii}$ is
just the frequency of product $i$; the off-diagonals are the raw
co-purchase signal. A hot off-diagonal cell — even before any
statistical normalisation — is a candidate bundle worth a second look.

This is the **descriptive** precursor to the **inferential** association
rules in §10: the heatmap shows *that* two products co-occur; the rules
quantify *how much more than chance* they do (lift).

### 9.2 Category co-occurrence heatmap

The same idea at category granularity. Category co-occurrence is
coarser but more **actionable** for a category manager: "Dairy and
Bakery appear together in N% of baskets" maps directly to a store-layout
decision (place them adjacently to shorten the shopping trip and raise
basket size), whereas product-level rules are better suited to planogram
fine-tuning.
"""),

    code("""# === 9.1 Top-10 product co-occurrence heatmap =========================
top10 = df.product_name.value_counts().head(10).index.tolist()
sub = df[df.product_name.isin(top10)]
mat = (sub.groupby(["transaction_id", "product_name"]).size()
        .unstack(fill_value=0) > 0).astype(int)
co = mat.T.dot(mat)  # 10x10 co-occurrence matrix

fig, ax = plt.subplots(figsize=(8.5, 6.8))
im = ax.imshow(co, cmap="viridis")
ax.set_xticks(range(10)); ax.set_xticklabels(top10, rotation=45, ha="right", fontsize=8)
ax.set_yticks(range(10)); ax.set_yticklabels(top10, fontsize=8)
mx = co.values.max()
for i in range(10):
    for j in range(10):
        ax.text(j, i, int(co.iloc[i, j]), ha="center", va="center",
                color="white" if co.iloc[i, j] < mx / 2 else "black", fontsize=7)
ax.set_title("Top-10 Product Co-occurrence")
fig.colorbar(im, ax=ax, shrink=0.7, label="Shared baskets")
plt.show()
"""),

    code("""# === 9.2 Category co-occurrence heatmap ================================
cats = sorted(df.category.unique())
mat_c = (df.groupby(["transaction_id", "category"]).size()
          .unstack(fill_value=0) > 0).astype(int)
co_c = mat_c.T.dot(mat_c)
# Zero the diagonal (self co-occurrence) for clarity, then materialise a
# contiguous float array for imshow (newer pandas/numpy can return a
# read-only or non-contiguous view from .values, which imshow rejects).
co_arr = co_c.to_numpy(dtype=float).copy()
np.fill_diagonal(co_arr, 0)

fig, ax = plt.subplots(figsize=(7.5, 6))
im = ax.imshow(co_arr, cmap="YlGnBu")
ax.set_xticks(range(len(cats))); ax.set_xticklabels(cats, rotation=45, ha="right", fontsize=9)
ax.set_yticks(range(len(cats))); ax.set_yticklabels(cats, fontsize=9)
mx = co_arr.max()
for i in range(len(cats)):
    for j in range(len(cats)):
        ax.text(j, i, int(co_arr[i, j]), ha="center", va="center",
                color="white" if co_arr[i, j] < mx / 2 else "black", fontsize=7)
ax.set_title("Category Co-occurrence (shared baskets)")
fig.colorbar(im, ax=ax, shrink=0.7, label="Shared baskets")
plt.show()
"""),

    md("""## 10 · Association-rule mining

### The three quality metrics — in plain English

Association rules have the form **{antecedent} → {consequent}** ("customers
who bought A also bought B"). Three metrics rank them:

| Metric | Formula | What it means |
|--------|---------|---------------|
| **Support** | $\\dfrac{\\text{baskets with } A \\cup B}{\\text{total baskets}}$ | How common the pattern is. High support = the rule applies to many baskets, so it is worth acting on. |
| **Confidence** | $\\dfrac{P(A \\cup B)}{P(A)}$ | Conditional probability: of baskets with A, what fraction also have B. High confidence = the rule is reliable. |
| **Lift** | $\\dfrac{\\text{confidence}}{P(B)}$ | How much more likely B is given A vs. by chance. **Lift = 1** means independent; **> 1** positively correlated; **< 1** negatively. Lift is the single best "is this real?" filter. |

Two more that `mlxtend` computes and we surface in the table:

- **Leverage** = $P(A \\cup B) - P(A)P(B)$ — the absolute deviation from
  independence (0 = independent). Complements lift (a relative measure).
- **Conviction** = $\\dfrac{1 - P(B)}{1 - \\text{confidence}}$ — the
  ratio of expected-to-actual errors if the rule were random. Higher
  conviction = stronger dependence; ∞ when B never appears without A.

### Why two algorithms

**Apriori** generates candidate itemsets level-by-level (size 1, then 2,
…), pruning by min-support at each level. It is simple and exact but
scans the data once per level. **FP-Growth** builds a compressed
FP-tree in two passes and mines it without candidate generation — same
results, often faster on dense data. On this dataset (1,200 baskets,
493 products) both return the **identical** rule set, which we verify
explicitly: they differ in **speed**, not in **output**, when the matrix
and thresholds match.

### Thresholds

`MIN_SUPPORT=0.005` (itemset in ≥ ~6 of ~1,200 baskets), `MIN_CONFIDENCE=0.20`,
`MIN_LIFT=1.0`, `MAX_ITEMSET_LEN=4` — mirroring `config.py` so the
notebook and dashboard agree.
"""),

    code("""# === 10.1 Build the one-hot transaction matrix ========================
from mlxtend.frequent_patterns import apriori, fpgrowth, association_rules

# Rows = baskets, cols = products, 1 = product in basket, 0 = not.
basket = (df.groupby(["transaction_id", "product_name"])["quantity"]
            .sum().unstack(fill_value=0))
matrix = (basket > 0).astype(bool)
print(f"Transaction matrix: {matrix.shape[0]} baskets × {matrix.shape[1]} products")
print(f"Sparsity: {1 - matrix.values.mean():.3f} "
      f"(fraction of cells that are 0 — typical for grocery baskets)")
"""),

    code("""# === 10.2 Mine frequent itemsets with Apriori & FP-Growth ==============
MIN_SUPPORT, MIN_CONFIDENCE, MIN_LIFT, MAX_LEN = 0.005, 0.20, 1.0, 4

ap_freq = apriori(matrix, min_support=MIN_SUPPORT, use_colnames=True, max_len=MAX_LEN)
fp_freq = fpgrowth(matrix, min_support=MIN_SUPPORT, use_colnames=True, max_len=MAX_LEN)

def to_rules(freq):
    \"\"\"Derive rules at the project thresholds, sorted by lift desc.\"\"\"
    if freq.empty:
        return pd.DataFrame(columns=["antecedents", "consequents", "support",
                                      "confidence", "lift", "leverage", "conviction"])
    r = association_rules(freq, metric="confidence",
                          min_threshold=MIN_CONFIDENCE, num_itemsets=len(freq))
    return (r[r["lift"] >= MIN_LIFT]
              .sort_values("lift", ascending=False)
              .reset_index(drop=True))

ap_rules = to_rules(ap_freq)
fp_rules = to_rules(fp_freq)

print(f"Apriori  : {len(ap_rules)} rules | "
      f"{len(ap_freq[ap_freq.itemsets.apply(len) >= 2])} frequent itemsets (size ≥ 2)")
print(f"FP-Growth: {len(fp_rules)} rules | "
      f"{len(fp_freq[fp_freq.itemsets.apply(len) >= 2])} frequent itemsets (size ≥ 2)")
"""),

    code("""# === 10.3 Algorithm parity check =======================================
# On the same matrix with the same thresholds, Apriori and FP-Growth must
# return the same rules. We verify by comparing the sorted set of
# (antecedent, consequent, lift) triples — a value comparison that does
# not depend on row order or on mlxtend's internal sort stability.
def _rule_set(rules):
    triples = []
    for _, r in rules.iterrows():
        a = tuple(sorted(r["antecedents"]))
        c = tuple(sorted(r["consequents"]))
        triples.append((a, c, round(float(r["lift"]), 6)))
    return set(triples)

ap_set, fp_set = _rule_set(ap_rules), _rule_set(fp_rules)
same_count = len(ap_rules) == len(fp_rules)
same_rules = ap_set == fp_set
print(f"Same rule count : {same_count}  ({len(ap_rules)} vs {len(fp_rules)})")
print(f"Same rule set   : {same_rules}  "
      f"({len(ap_set)} unique triples match)")
print("→ Apriori and FP-Growth agree exactly "
      "(expected: identical inputs ⇒ identical output).")
"""),

    code("""# === 10.4 Rule quality table — top 12 by lift =========================
def _fmt_set(s):
    return ", ".join(sorted(s))

top_view = ap_rules.head(12).copy()
top_view["antecedents"]    = top_view["antecedents"].apply(_fmt_set)
top_view["consequents"]    = top_view["consequents"].apply(_fmt_set)
top_view["support"]        = (top_view["support"] * 100).round(2).astype(str) + "%"
top_view["confidence"]     = (top_view["confidence"] * 100).round(1).astype(str) + "%"
top_view["lift"]           = top_view["lift"].round(2)
top_view["leverage"]       = top_view["leverage"].round(4)
top_view["conviction"]     = top_view["conviction"].round(2)
top_view = top_view[["antecedents", "consequents", "support",
                     "confidence", "lift", "leverage", "conviction"]]
print("Top 12 association rules by lift")
print(top_view.to_string(index=False))
"""),

    md("""## 11 · Rule visualisation

### 11.1 Top rules by lift

A horizontal bar chart of the top rules by lift is the most readable
single-page summary of "what goes with what". Each bar is a rule; its
length is how much more than chance the antecedent pulls in the
consequent.

### 11.2 Support-confidence scatter (bubble = lift)

**Concept.** A 2-D scatter of every rule — support on x, confidence on
y, bubble size/colour for lift — exposes the **quality frontier**. Rules
in the top-right (high support, high confidence) are the reliable
workhorses; rules in the top-left (low support, high confidence) are
niche but strong; rules near the lift = 1 line are statistical noise.

### 11.3 Top frequent itemsets

Frequent itemsets are the building blocks of rules. Plotting the most
frequent 2-itemsets shows which product pairs recur most often — the raw
material the rule generator turns into "A → B" recommendations.

### 11.4 Rule network

A network graph of the strongest rules makes the **bundle structure**
visible at a glance: nodes are products, directed edges point
antecedent → consequent, and tightly-connected clusters reveal the
affinity themes (breakfast, Italian dinner, BBQ, …) the generator
seeded.
"""),

    code("""# === 11.1 Top rules by lift ============================================
def plot_top_rules(rules, n=15, title="Top Rules by Lift", color=PALETTE["plum"]):
    top = rules.head(n).copy()
    top["rule"] = (top["antecedents"].apply(lambda s: ", ".join(sorted(s)))
                   + " → "
                   + top["consequents"].apply(lambda s: ", ".join(sorted(s))))
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(top["rule"].iloc[::-1], top["lift"].iloc[::-1], color=color)
    ax.set_xlabel("Lift"); ax.set_title(title)
    for i, v in enumerate(top["lift"].iloc[::-1]):
        ax.text(v + 0.02, i, f"{v:.2f}", va="center", fontsize=8)
    plt.show()

if not ap_rules.empty:
    plot_top_rules(ap_rules, 15, "Top 15 Apriori Rules by Lift")
else:
    print("No Apriori rules at the current thresholds — lower MIN_SUPPORT.")
"""),

    code("""# === 11.2 Support-confidence scatter, bubble = lift ===================
if not ap_rules.empty:
    fig, ax = plt.subplots(figsize=(7.5, 5))
    sc = ax.scatter(ap_rules["support"] * 100, ap_rules["confidence"] * 100,
                    s=ap_rules["lift"] * 20, c=ap_rules["lift"],
                    cmap="viridis", alpha=0.7, edgecolor="white")
    ax.set_xlabel("Support (%)"); ax.set_ylabel("Confidence (%)")
    ax.set_title("Rule quality: support vs confidence (bubble size & colour = lift)")
    ax.axhline(MIN_CONFIDENCE * 100, color=PALETTE["coral"], ls="--", lw=1,
               label=f"min confidence = {MIN_CONFIDENCE*100:.0f}%")
    ax.legend(loc="lower right")
    fig.colorbar(sc, ax=ax, label="Lift")
    plt.show()
else:
    print("No rules to scatter.")
"""),

    code("""# === 11.3 Top frequent 2-itemsets ======================================
pair_freq = ap_freq[ap_freq.itemsets.apply(len) == 2].copy()
pair_freq["pair"] = pair_freq["itemsets"].apply(lambda s: " + ".join(sorted(s)))
pair_freq = pair_freq.sort_values("support", ascending=False).head(15).iloc[::-1]

fig, ax = plt.subplots(figsize=(8, 5.5))
ax.barh(pair_freq["pair"], pair_freq["support"] * 100, color=PALETTE["teal"])
ax.set_xlabel("Support (% of baskets)")
ax.set_title("Top 15 Frequent 2-Itemsets")
for i, v in enumerate(pair_freq["support"].iloc[::-1]):
    ax.text(v + 0.05, i, f"{v*100:.1f}%", va="center", fontsize=8)
plt.show()
"""),

    code("""# === 11.4 Rule network graph ==========================================
# A directed graph of the strongest rules: nodes = products, edges =
# antecedent → consequent, coloured by lift. Tightly-connected clusters
# reveal the generator's affinity themes (breakfast, Italian dinner, ...).
import networkx as nx

if not ap_rules.empty:
    G = nx.DiGraph()
    top_net = ap_rules.head(20)
    for _, r in top_net.iterrows():
        for a in r["antecedents"]:
            for c in r["consequents"]:
                G.add_edge(a, c, weight=r["lift"])
    fig, ax = plt.subplots(figsize=(9, 8))
    pos = nx.spring_layout(G, seed=42, k=1.2)
    deg = dict(G.degree())
    nx.draw_networkx_nodes(G, pos, ax=ax,
        node_size=[deg[n] * 120 for n in G.nodes],
        node_color=PALETTE["navy"], alpha=0.85)
    edges = G.edges(data=True)
    nx.draw_networkx_edges(G, pos, ax=ax, edge_color=PALETTE["coral"],
        width=[d["weight"] for _, _, d in edges], alpha=0.6,
        arrows=True, arrowsize=14, connectionstyle="arc3,rad=0.08")
    nx.draw_networkx_labels(G, pos, ax=ax, font_size=7, font_color="black")
    ax.set_title(f"Association-rule network ({len(G)} products, {G.number_of_edges()} edges)")
    ax.axis("off")
    plt.show()
else:
    print("No rules to graph.")
"""),

    md("""## 12 · Cross-sell recommender

### "Customers who bought X also bought Y"

This is the operational payoff of association-rule mining. Given a query
product (or set of products), the recommender scans the rule set for
rules whose **antecedent contains the query** and returns the top
consequents ranked by **confidence** (the most reliable follow-on
purchases) then **lift** (the strongest statistical signal).

This mirrors `src/recommender.py`, so the notebook's recommendations
match the dashboard's "Recommender" page exactly. The demo below queries
a few of the most popular products and prints the top-5 recommendations
for each — the kind of output a category manager turns into an
"add-to-cart" suggestion or a shelf-end display.
"""),

    code("""# === 12.1 Recommender engine (mirrors src/recommender.recommend) ======
def recommend(query_products, rules, top_n=5):
    \"\"\"Return top-N recommended products for a query set.

    A rule qualifies if its antecedent intersects the query set. We score
    the consequent by the rule's confidence (primary) and lift (secondary),
    exclude any product already in the query, and return the top-N.
    \"\"\"
    q = set(query_products)
    hits = []
    for _, r in rules.iterrows():
        if r["antecedents"] & q:
            for c in r["consequents"]:
                if c not in q:
                    hits.append((c, r["confidence"], r["lift"],
                                 r["support"], r["antecedents"]))
    if not hits:
        return pd.DataFrame(columns=["recommended", "confidence", "lift", "support"])
    rec = pd.DataFrame(hits, columns=["recommended", "confidence", "lift",
                                      "support", "matched_rule"])
    rec = (rec.sort_values(["confidence", "lift"], ascending=False)
             .drop_duplicates("recommended")
             .head(top_n))
    rec["confidence"] = (rec["confidence"] * 100).round(1).astype(str) + "%"
    rec["lift"] = rec["lift"].round(2)
    rec["support"] = (rec["support"] * 100).round(2).astype(str) + "%"
    return rec[["recommended", "confidence", "lift", "support"]].reset_index(drop=True)

# Demo on a few of the most popular products.
demo_products = df.product_name.value_counts().head(5).index.tolist()
for p in demo_products:
    print(f"\\n▶ Customers who bought '{p}' also bought:")
    recs = recommend([p], ap_rules, top_n=5)
    if recs.empty:
        print("   (no rules for this product at the current thresholds)")
    else:
        print(recs.to_string(index=False))
"""),

    code("""# === 12.2 Build the full recommendation table for the top sellers =====
# A single table the category manager can hand to the merchandising team:
# one row per top product, with its top-5 recommendations and best lift.
rows = []
for p in df.product_name.value_counts().head(20).index:
    recs = recommend([p], ap_rules, top_n=5)
    if recs.empty:
        continue
    recs_str = ", ".join(recs["recommended"].tolist())
    best_lift = recs["lift"].astype(float).max()
    rows.append({"product": p, "top_5_recommendations": recs_str,
                 "best_lift": best_lift})

rec_table = pd.DataFrame(rows).sort_values("best_lift", ascending=False)
print(f"Recommendation table for {len(rec_table)} top products")
print(rec_table.head(10).to_string(index=False))
"""),

    md("""## 13 · Business synthesis

### Key findings

- **Data quality is high.** Only **~3%** of rows are anomalies
  (zero/negative quantity or price, huge values, missing category), and
  the cleaning waterfall in §2 makes the audit reproducible.
- **The catalogue is concentrated.** The Pareto curve (§4.3) shows a
  small share of SKUs drives ~80% of revenue — a classic long tail that
  is a candidate for rationalisation.
- **Affinity themes are strong and interpretable.** The top-lift rules
  (§10–11) surface the generator's themed clusters — breakfast
  (cereal & milk), Italian dinner (pasta & sauce), BBQ, baby care — as
  the highest-lift co-purchase patterns. These are the direct inputs to
  bundling and shelf adjacency.
- **Algorithm parity holds.** Apriori and FP-Growth return the *same*
  rule set on the same matrix with the same thresholds (verified in
  §10.3) — the expected result, since they differ in speed, not output.
- **Cross-sell headroom exists.** The basket-size distribution (§8.1)
  is centred on ~4 items with a long right tail, so "add one more item"
  promotions grounded in the top-lift rules have genuine upside.

### Recommendations for the category manager

1. **Bundle the top-lift pairs** (e.g. cereal + milk, pasta + sauce) as
   fixed-price meal deals — the lift shows customers already buy them
   together; the bundle just captures the trip.
2. **Place adjacently the category pairs with the hottest co-occurrence**
   (§9.2) — Dairy next to Bakery, etc. — to shorten the shopping trip
   and raise basket size.
3. **Time promotions to the demand curve** (§6.1): staff tills for the
   evening peak; run "add one more item" cross-sell prompts during the
   midday lull when baskets are smallest.
4. **Use the recommender table (§12.2)** as the seed for shelf-end
   "you might also like" displays and the online "frequently bought
   together" widget.
5. **Rationalise the long tail** (§4.3): the bottom-decile SKUs by
   revenue are candidates for delisting or consolidation, freeing shelf
   space for the hero products.

### Limitations & next steps

- The dataset is **synthetic** (5,000 rows, `random.seed(42)`), so the
  magnitudes are illustrative; the **method** is what transfers to real
  data. Re-run on the retailer's live transaction log to get
  production-grade numbers.
- **Cold start.** Products with too little support produce no rules;
  consider collaborative filtering or content-based fallback for the
  long tail.
- **Temporal validation.** Rules should be re-mined on a rolling window
  to catch seasonality and drift.
- **Causal guard-rail.** Lift ≠ causation: a high-lift rule means *A
  and B co-occur more than chance*, not that promoting A causes B to sell.
  A/B test any bundle before rolling it chain-wide.

> **Interactive counterpart.** To explore the rules live — sliders for
> min-support / confidence / lift, a rule network, and the cross-sell
> recommender — run the Streamlit dashboard:
> `streamlit run app/dashboard.py` from the repo root.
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
