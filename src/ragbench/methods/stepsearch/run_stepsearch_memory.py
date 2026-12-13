"""Run StepSearch on a conversation-level memory benchmark."""

from __future__ import annotations

import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[4]
for _path in (ROOT, ROOT / "scripts", ROOT / "src"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from run_search_r1_memory import main

if __name__ == "__main__":
    raise SystemExit(main())
