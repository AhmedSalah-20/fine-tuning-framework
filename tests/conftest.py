# tests/conftest.py
#
# Real, reusable regression suite — closes the last Phase 6 gap (CLAUDE.md's
# own words: "every verification this whole project has been one-off
# scripts, not a reusable regression suite"). Not padding: every test here
# either (a) locks in a real bug fix made and manually verified this
# session, so it can't silently regress, or (b) covers a hard invariant
# this project's own documentation already calls load-bearing.
#
# Run with: pytest tests/ -v  (from the project root, main venv)

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Same real, documented Windows-native import-order guard backend/app.py
# already has (CLAUDE.md sec7.12 bug #7, sec7.21): `transformers` must be
# touched for real before `datasets` gets imported anywhere in this
# process, or a later transformers import (including a lazy one via
# unittest.mock.patch("transformers...")) crashes at the native level.
# conftest.py loads before every test file, so this is the one place that
# reliably controls the process-wide order for the whole suite.
from transformers import WhisperProcessor  # noqa: F401 — import-order guard, not used directly here
