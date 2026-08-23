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
