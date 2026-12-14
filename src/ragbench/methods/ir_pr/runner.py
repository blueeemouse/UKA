"""IR_PR entry using the shared InstructRAG suite."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[4]
for _path in (ROOT, ROOT / "src", ROOT / "scripts"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))


def build_method(**kwargs):
    from ragbench.methods.instructrag.instructrag_controlled import create_instructrag_method
    return create_instructrag_method("i05", **kwargs)


def main(argv=None):
    from ragbench.methods.instructrag.run_instructrag_instances import main as run_suite
    return run_suite(argv, selected_instance="i05", method_factory=build_method)


if __name__ == "__main__":
    raise SystemExit(main())
