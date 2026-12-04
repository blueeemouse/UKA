"""Run score-distribution-aware MemoryBank pruning on LongMemEval."""

from __future__ import annotations

import run_memorybank_longmemeval as baseline_runner

from ragbench.methods.memory.memorybank_score_pruning import (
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
