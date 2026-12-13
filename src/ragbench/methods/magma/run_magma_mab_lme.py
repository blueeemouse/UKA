"""Run MAGMA on MemoryAgentBench LongMemEval-S.

Example:
    .venv-amem/bin/python scripts/run_magma_mab_lme.py \
        --config configs/experiments/magma_mab_lme.yaml
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[4]
for _path in (ROOT, ROOT / "scripts", ROOT / "src"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))


from run_amem_longmemeval import main


if __name__ == "__main__":
    raise SystemExit(main())
