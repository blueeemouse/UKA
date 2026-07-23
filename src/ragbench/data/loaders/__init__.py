"""Per-benchmark loaders. Each produces a list of unified Sample objects."""

from .hotpotqa import load_hotpotqa
from .natural_questions import load_natural_questions
from .frames import load_frames
from .bamboogle import load_bamboogle
from .multihoprag import load_multihoprag, load_multihoprag_corpus
from .two_wiki_multihop import load_2wiki_multihop

__all__ = [
    "load_2wiki_multihop",
    "load_bamboogle",
    "load_frames",
    "load_hotpotqa",
    "load_multihoprag",
    "load_multihoprag_corpus",
    "load_natural_questions",
]
