"""tcr_no_link_per_query conversation entry, reusing the amem runner."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[4]
for _path in (ROOT, ROOT / "src", ROOT / "scripts"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))
from ragbench.methods.amem.run_amem_longmemeval import main
if __name__ == "__main__":
    raise SystemExit(main())
