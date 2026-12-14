"""Compatibility entry point for raptor's former script location."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from ragbench.methods.raptor.run_raptor import main

if __name__ == "__main__":
    raise SystemExit(main())
