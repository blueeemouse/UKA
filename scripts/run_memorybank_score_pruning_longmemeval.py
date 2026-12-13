"""Compatibility entry point for run_memorybank_score_pruning_longmemeval."""
import importlib
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT, ROOT / "src", ROOT / "scripts"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))
if __name__ == "__main__":
    runpy.run_module("ragbench.methods.memorybank.run_memorybank_score_pruning_longmemeval", run_name="__main__")
else:
    sys.modules[__name__] = importlib.import_module("ragbench.methods.memorybank.run_memorybank_score_pruning_longmemeval")
