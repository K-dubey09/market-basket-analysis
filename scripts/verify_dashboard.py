#!/usr/bin/env python3
"""Reactivity + smoke-test for the Streamlit dashboard (run by CI and locally).

Uses ``streamlit.AppTest`` to spin the app up headless and assert that the
dashboard is genuinely *reactive*: moving the mining-parameter sliders
re-mines the rules, the algorithm toggle re-runs, the top-N slider
re-renders the table, and every page mounts without an exception.

Run:
    python scripts/verify_dashboard.py

Exit code 0 = all checks pass; non-zero = a check failed.
No external services are needed — everything runs in-process.
"""
from __future__ import annotations

import re
import sys
import traceback
from pathlib import Path

# AppTest runs the script in-process, so the project root must be on sys.path.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from streamlit.testing.v1 import AppTest  # noqa: E402

DASHBOARD = ROOT / "app" / "dashboard.py"

FAILS: list[str] = []
PASSES: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    if cond:
        PASSES.append(f"{name}  {detail}")
    else:
        FAILS.append(f"{name}  {detail}")
        print(f"FAIL: {name} {detail}")


def find_slider(at, label_substr: str):
    for s in at.sidebar.slider:
        if label_substr.lower() in s.label.lower():
            return s
    for s in at.slider:
        if label_substr.lower() in s.label.lower():
            return s
    return None


def nav_radio(at):
    for r in at.sidebar.radio:
        if r.label == "Navigate":
            return r
    return None


def algo_radio(at):
    for r in at.sidebar.radio:
        if r.label == "Algorithm":
            return r
    return None


def rule_count(at):
    """Read the live rule count from the Rules-page caption."""
    for c in at.caption:
        if c.value.startswith("Algorithm:"):
            m = re.search(r"([\d,]+)\s*rules", c.value)
            if m:
                return int(m.group(1).replace(",", ""))
    return None


def main() -> int:
    print("Booting dashboard with AppTest...")
    at = AppTest.from_file(str(DASHBOARD), default_timeout=120).run(timeout=120)
    if at.exception:
        check("app boots without exception", False, str(at.exception))
        for e in at.exception:
            traceback.print_exception(type(e), e, e.__traceback__)
        return 1
    check("app boots without exception", True)

    nav_radio(at).set_value("🔗 Association Rules").run()
    if at.exception:
        check("Rules page renders", False, str(at.exception))
        return 1
    check("Rules page renders", True)

    base_rules = rule_count(at)
    check("rules count readable from caption", base_rules is not None,
          f"base_rules={base_rules}")

    # 1. Lower min support -> more rules (recompute)
    sup = find_slider(at, "Min support")
    check("Min support slider present", sup is not None)
    if sup:
        sup.set_value(0.001).run()
        lo_rules = rule_count(at)
        check("lower min_support recomputes rules", lo_rules is not None and lo_rules != base_rules,
              f"base={base_rules} -> supp=0.001 -> rules={lo_rules}")

    # 2. Raise min support -> fewer rules
    sup = find_slider(at, "Min support")
    if sup:
        sup.set_value(0.02).run()
        hi_rules = rule_count(at)
        check("higher min_support recomputes rules (fewer)", hi_rules is not None and hi_rules < lo_rules,
              f"hi_rules={hi_rules} < lo_rules={lo_rules}")

    # 3. Max itemset length changes rules (use permissive support first)
    sup = find_slider(at, "Min support")
    if sup:
        sup.set_value(0.002).run()
    maxlen = find_slider(at, "Max itemset length")
    check("Max itemset length slider present", maxlen is not None)
    if maxlen:
        maxlen.set_value(2).run()
        ml2_rules = rule_count(at)
        maxlen.set_value(5).run()
        ml5_rules = rule_count(at)
        check("max_len change recomputes rules",
              ml2_rules is not None and ml5_rules is not None and ml2_rules != ml5_rules,
              f"len=2->{ml2_rules} vs len=5->{ml5_rules}")

    # 4. Algorithm toggle re-runs mining
    algo = algo_radio(at)
    check("Algorithm radio present", algo is not None)
    if algo:
        algo.set_value("FP-Growth").run()
        check("algorithm toggle runs without error", not at.exception,
              str(at.exception) if at.exception else "")

    # 5. Top-N slider changes the rules table row count
    algo.set_value("Apriori").run()
    sup = find_slider(at, "Min support")
    if sup:
        sup.set_value(0.001).run()
    minconf = find_slider(at, "Min confidence")
    if minconf:
        minconf.set_value(0.05).run()
    topn = find_slider(at, "Top N rules to visualise")
    check("Rules page top-N slider present", topn is not None)
    if topn:
        topn.set_value(5).run()
        rows5 = at.dataframe[0].value.shape[0] if at.dataframe else 0
        topn.set_value(40).run()
        rows40 = at.dataframe[0].value.shape[0] if at.dataframe else 0
        check("top-N slider re-renders the rules table",
              rows5 == 5 and rows40 == 40,
              f"rows at N=5: {rows5}, N=40: {rows40}")

    # 6. Every page mounts without raising
    for page_name in ["📤 Upload Data", "📊 Overview", "🔍 EDA",
                      "🎯 Recommender", "🧹 Data Quality", "🔗 Association Rules"]:
        nav_radio(at).set_value(page_name).run(timeout=120)
        check(f"page renders: {page_name}", not at.exception,
              str(at.exception) if at.exception else "")

    # 7. Overview top-N slider present + no exception
    nav_radio(at).set_value("📊 Overview").run()
    ov_topn = None
    for s in at.slider:
        if "top n" in s.label.lower():
            ov_topn = s
            break
    if ov_topn:
        ov_topn.set_value(20).run()
        check("Overview top-N slider present & no exception on change",
              not at.exception, "")
    else:
        check("Overview top-N slider present", False)

    # 8. EDA page renders + top-N slider
    nav_radio(at).set_value("🔍 EDA").run()
    check("EDA page renders without exception", not at.exception, "")
    eda_topn = find_slider(at, "Top N")
    check("EDA top-N slider present", eda_topn is not None)
    if eda_topn:
        eda_topn.set_value(25).run()
        check("EDA top-N change re-renders without exception", not at.exception, "")

    # Summary
    print(f"\nPASSED: {len(PASSES)}")
    for p in PASSES:
        print(f"  ✓ {p}")
    print(f"FAILED: {len(FAILS)}")
    for f in FAILS:
        print(f"  ✗ {f}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    raise SystemExit(main())
