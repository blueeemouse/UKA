"""Category 2B: Structure / knowledge-substrate enhanced RAG.

Includes: RAPTOR, GraphRAG (MS), LightRAG, PathRAG, KG-RAG (ToG).
"""

from .graphrag_ms import GraphRAGConfig, MicrosoftGraphRAG

__all__ = ["GraphRAGConfig", "MicrosoftGraphRAG"]
