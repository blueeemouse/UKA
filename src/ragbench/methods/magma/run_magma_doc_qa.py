"""Method entry point for the shared document-QA runner."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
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
