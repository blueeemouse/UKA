"""Per-benchmark loaders. Each produces a list of unified Sample objects."""

from .multihoprag import load_multihoprag, load_multihoprag_corpus
from .natural_questions import load_natural_questions

__all__ = ["load_multihoprag", "load_multihoprag_corpus", "load_natural_questions"]
