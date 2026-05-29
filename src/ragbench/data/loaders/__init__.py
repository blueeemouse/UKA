"""Per-benchmark loaders. Each produces a list of unified Sample objects."""

from .hotpotqa import load_hotpotqa
from .natural_questions import load_natural_questions

__all__ = ["load_hotpotqa", "load_natural_questions"]
