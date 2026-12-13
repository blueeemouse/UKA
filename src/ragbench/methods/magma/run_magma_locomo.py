"""Run MAGMA on LoCoMo using the shared conversation-memory runner.

Example:
    .venv/bin/python scripts/run_magma_locomo.py \
        --config configs/experiments/magma_locomo.yaml
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[4]
for _path in (ROOT, ROOT / "scripts", ROOT / "src"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))


from run_amem_locomo import main


if __name__ == "__main__":
    raise SystemExit(main())
