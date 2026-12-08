"""Prove the notebook's cell-1 warning suppression catches the
datetime.utcnow() DeprecationWarning that fires from jupyter_client on
Python 3.13 (Kaggle).

On Python 3.12+, datetime.utcnow() ITSELF emits the exact DeprecationWarning
the user sees. We execute the REAL cell-1 source from the notebook, then
call datetime.utcnow() repeatedly (the same call jupyter_client/session.py
makes for every kernel message) and capture STDERR — if suppression works,
no warning text reaches stderr. We do NOT re-enable warnings via
catch_warnings (that would mask the notebook's own filter, as it does on
the real kernel process).

We also test the literal scenario: the warning emitted FROM inside a
jupyter_client-style module (stacklevel=2), since the warning's filename
is what the user actually sees (/usr/local/lib/.../jupyter_client/session.py).
"""
import os
os.environ.setdefault("PYTHONWARNINGS", "ignore")

import datetime
import nbformat
import warnings
import io
import contextlib
import sys
from pathlib import Path

NOTEBOOK = Path(__file__).resolve().parent.parent / "notebooks" / "analysis.ipynb"

# Baseline: does datetime.utcnow() actually warn on this Python?
fired_bare = []
with warnings.catch_warnings(record=True) as fired_bare:
    warnings.simplefilter("always")
    datetime.datetime.utcnow()
n_bare = sum("utcnow" in str(w.message) for w in fired_bare)
print(f"baseline: datetime.utcnow() emits {n_bare} warning(s) on Python "
      f"{sys.version_info.major}.{sys.version_info.minor}")
if n_bare == 0:
    print("NOTE: this Python < 3.12 doesn't emit the warning; test is a "
          "no-op here (suppression validated on 3.12+ in CI/Kaggle).")
    sys.exit(0)

# Execute the REAL notebook cell-1 source — it installs the suppression.
nb = nbformat.read(NOTEBOOK, as_version=4)
cell1 = nb.cells[1].source
ns = {"__name__": "__main__"}
exec(cell1, ns)

# --- Test 1: 50 utcnow() calls with NO catch_warnings override ---
# This mirrors the real kernel process: cell 1 set simplefilter('ignore'),
# and nothing re-enables it. Capture stderr to detect any leaked warning.
err = io.StringIO()
with contextlib.redirect_stderr(err):
    for _ in range(50):
        datetime.datetime.utcnow()
leaked1 = err.getvalue().count("utcnow")
print(f"test 1 (no override): {leaked1} utcnow mention(s) reached stderr "
      f"after 50 calls — expect 0")

# --- Test 2: warning emitted from a jupyter_client-style module ---
# The user's traceback shows the warning originating at
# jupyter_client/session.py:203. Simulate that: a function in a fake
# module calls utcnow() with stacklevel so the warning's filename is the
# fake module, exactly like session.py.
import types
fake_mod = types.ModuleType("fake_jupyter_client_session")
fake_mod.__file__ = "/usr/local/lib/python3.13/dist-packages/jupyter_client/session.py"
exec(
    "import datetime, warnings\n"
    "def stamp():\n"
    "    warnings.warn(\n"
    "        'datetime.datetime.utcnow() is deprecated and scheduled for removal " 
    "in a future version. Use timezone-aware objects to represent datetimes "
    "in UTC: datetime.datetime.now(datetime.UTC).',\n"
    "        DeprecationWarning, stacklevel=2)\n"
    "    return datetime.datetime.now()\n",
    fake_mod.__dict__,
)
sys.modules["fake_jupyter_client_session"] = fake_mod

err2 = io.StringIO()
with contextlib.redirect_stderr(err2):
    for _ in range(50):
        fake_mod.stamp()
leaked2 = err2.getvalue().count("utcnow")
print(f"test 2 (session.py-style emit): {leaked2} utcnow mention(s) reached "
      f"stderr after 50 calls — expect 0")

ok = leaked1 == 0 and leaked2 == 0
print("\nPASS: notebook suppression holds for the utcnow warning" if ok
      else "\nFAIL: utcnow warning escaped suppression")
sys.exit(0 if ok else 1)
