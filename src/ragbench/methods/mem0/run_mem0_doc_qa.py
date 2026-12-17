"""Method entry point for the shared document-QA runner."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
# Avoid shadowing the third-party mem0 package with this directory's mem0.py.
_SCRIPT_DIR = str(Path(__file__).resolve().parent)
sys.path[:] = [path for path in sys.path if str(Path(path or ".").resolve()) != _SCRIPT_DIR]
for _path in (ROOT, ROOT / "src", ROOT / "scripts"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

def build_method(method_class, **kwargs):
    """Construct the configured method with the shared runner's dependencies."""
    return method_class(**kwargs)


def main():
    from scripts.runners.run_document_qa_memory import main as run_benchmark
    return run_benchmark(method_factory=build_method)


if __name__ == "__main__":
    raise SystemExit(main())
