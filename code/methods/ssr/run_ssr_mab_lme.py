"""Run score-distribution-aware MemoryBank pruning on LongMemEval."""

from __future__ import annotations

import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
for _path in (ROOT,):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from methods.memorybank import run_memorybank_mab_lme as baseline_runner

from methods.ssr.memorybank_score_pruning import (
    MemoryBankScorePruningConfig,
    MemoryBankScorePruningMemoryMethod,
)


if __name__ == "__main__":
    raise SystemExit(
        baseline_runner.main(
            method_class=MemoryBankScorePruningMemoryMethod,
            config_class=MemoryBankScorePruningConfig,
        )
    )
