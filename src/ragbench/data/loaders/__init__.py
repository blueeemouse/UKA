"""Per-benchmark loaders. Each produces a list of unified Sample objects."""

from .multihoprag import load_multihoprag, load_multihoprag_corpus

__all__ = ["load_multihoprag", "load_multihoprag_corpus"]
