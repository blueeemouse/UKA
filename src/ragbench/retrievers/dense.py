"""Dense retriever using sentence-transformers + cosine similarity."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..core.types import Document


class DenseRetriever:
    """In-memory dense retriever over a list of ``Document`` objects."""

    def __init__(
        self,
        model_name_or_path: str | Path,
        device: str | None = None,
        batch_size: int = 32,
        normalize: bool = True,
    ):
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

    def _clean_embeddings(self, emb: np.ndarray) -> np.ndarray:
        clean = np.asarray(emb, dtype=np.float32)
        clean = np.nan_to_num(clean, nan=0.0, posinf=0.0, neginf=0.0)

        if not self.normalize:
            return clean

        norms = np.linalg.norm(clean.astype(np.float64), axis=1, keepdims=True)
        valid = np.isfinite(norms) & (norms > 0)
        normalized = np.zeros_like(clean, dtype=np.float32)
        np.divide(clean, norms, out=normalized, where=valid)
        return np.nan_to_num(normalized, nan=0.0, posinf=0.0, neginf=0.0)

    def index_documents(self, docs: list[Document]) -> None:
        """Replace the current in-memory corpus with ``docs``."""
        self._corpus = list(docs)
        if not docs:
            dim = self.model.get_sentence_embedding_dimension()
            self._embeddings = np.zeros((0, dim), dtype=np.float32)
            return
        self._embeddings = self._clean_embeddings(
            self.encode([str(doc.metadata.get("retrieval_text") or doc.text) for doc in docs])
        )

    def search(self, query: str, top_k: int = 5) -> list[Document]:
        if not self._corpus or self._embeddings is None or len(self._corpus) == 0:
            return []

        q_emb = self._clean_embeddings(self.encode([query]))[0]
        if self.normalize:
            scores = self._embeddings @ q_emb
        else:
            corpus_norm = np.linalg.norm(self._embeddings, axis=1) + 1e-12
            q_norm = np.linalg.norm(q_emb) + 1e-12
            scores = (self._embeddings @ q_emb) / (corpus_norm * q_norm)

        scores = np.nan_to_num(scores, nan=-1e9, posinf=-1e9, neginf=-1e9)
        if self.normalize:
            scores = np.clip(scores, -1.0, 1.0)

        k = min(top_k, len(self._corpus))
        top_idx = np.argpartition(-scores, kth=k - 1)[:k]
        top_idx = top_idx[np.argsort(-scores[top_idx])]

        results: list[Document] = []
        for idx in top_idx:
            doc = self._corpus[int(idx)]
            results.append(
                Document(
                    doc_id=doc.doc_id,
                    text=doc.text,
                    title=doc.title,
                    score=float(scores[int(idx)]),
                    metadata=dict(doc.metadata),
                )
            )
        return results
