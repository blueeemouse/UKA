"""Dense retriever using sentence-transformers + cosine similarity.

For the Naive RAG / HotpotQA-distractor case, each question has at most ~10
paragraphs, so we don't need FAISS — pure numpy is fast and avoids the
faiss-cpu install / runtime dependency for the first smoke test.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..core.types import Document


class DenseRetriever:
    """Light wrapper around a SentenceTransformer.

    Holds a corpus (list of Documents) plus their encoded matrix and exposes
    :meth:`search` for top-k cosine retrieval.
    """

    def __init__(
        self,
        model_name_or_path: str | Path,
        device: str | None = None,
        batch_size: int = 32,
        normalize: bool = True,
    ):
        # Local import so the package import stays cheap even when retrievers
        # aren't used (e.g. metric-only re-scoring).
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(str(model_name_or_path), device=device)
        self.batch_size = batch_size
        self.normalize = normalize
        self._corpus: list[Document] = []
        self._embeddings: np.ndarray | None = None

    def encode(self, texts: list[str]) -> np.ndarray:
        emb = self.model.encode(
            texts,
            batch_size=self.batch_size,
            convert_to_numpy=True,
            show_progress_bar=False,
            normalize_embeddings=self.normalize,
        )
        return emb.astype(np.float32)

    def index_documents(self, docs: list[Document]) -> None:
        """(Re)build an in-memory index over `docs`. Idempotent: replaces prior corpus."""
        self._corpus = list(docs)
        if not docs:
            self._embeddings = np.zeros((0, self.model.get_sentence_embedding_dimension()), dtype=np.float32)
            return
        self._embeddings = self.encode([d.text for d in docs])

    def search(self, query: str, top_k: int = 5) -> list[Document]:
        if not self._corpus or self._embeddings is None or len(self._corpus) == 0:
            return []
        q_emb = self.encode([query])[0]
        # Cosine similarity (normalize=True → dot product == cosine).
        if self.normalize:
            scores = self._embeddings @ q_emb
        else:
            corpus_norm = np.linalg.norm(self._embeddings, axis=1) + 1e-12
            q_norm = np.linalg.norm(q_emb) + 1e-12
            scores = (self._embeddings @ q_emb) / (corpus_norm * q_norm)

        k = min(top_k, len(self._corpus))
        # argpartition for the top-k then sort just those.
        top_idx = np.argpartition(-scores, kth=k - 1)[:k]
        top_idx = top_idx[np.argsort(-scores[top_idx])]

        results: list[Document] = []
        for i in top_idx:
            doc = self._corpus[int(i)]
            results.append(
                Document(
                    doc_id=doc.doc_id,
                    text=doc.text,
                    title=doc.title,
                    score=float(scores[int(i)]),
                    metadata=dict(doc.metadata),
                )
            )
        return results
