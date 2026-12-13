"""Compatibility entry point for the four advanced RAG methods."""
from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main(argv=None):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--method", choices=("drag", "graphrag", "raptor", "rat"), required=True)
    args, _ = parser.parse_known_args(argv)
    entry = importlib.import_module(f"scripts.methods.{args.method}.run")
    return entry.main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
