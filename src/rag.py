from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from .generator import GenerationContext, Generator
from .storage import SQLiteStore, StoredChunk
from .utils import chunk_text, compact_snippet, cosine_similarity, sha256_text


@dataclass
class SearchResult:
    doc_name: str
    text: str
    score: float


class Embedder(Protocol):
    def encode(self, texts: list[str]) -> np.ndarray:
        ...


class SimpleHashEmbedder:
    """Small deterministic embedder for tests and offline fallback."""

    def __init__(self, dims: int = 128) -> None:
        self.dims = dims

    def encode(self, texts: list[str]) -> np.ndarray:
        vectors = []
        for text in texts:
            vec = np.zeros(self.dims, dtype=float)
            for token in text.lower().split():
                vec[hash(token) % self.dims] += 1.0
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec = vec / norm
            vectors.append(vec)
        return np.vstack(vectors)


try:
    from sentence_transformers import SentenceTransformer
except Exception:  # pragma: no cover
    SentenceTransformer = None  # type: ignore


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str) -> None:
        if SentenceTransformer is None:
            raise RuntimeError(
                "sentence-transformers is not available. Install dependencies or use SimpleHashEmbedder."
            )
        self.model = SentenceTransformer(model_name)

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self.model.encode(texts, normalize_embeddings=True))


class MiniRAG:
    cache_version = "v2"

    def __init__(
        self,
        kb_dir: Path,
        store: SQLiteStore,
        embedder: Embedder,
        generator: Generator,
        top_k: int = 3,
    ) -> None:
        self.kb_dir = kb_dir
        self.store = store
        self.embedder = embedder
        self.generator = generator
        self.top_k = top_k

    def _query_cache_key(self, query: str) -> str:
        generator_name = self.generator.__class__.__name__.lower()
        return f"{self.cache_version}:{generator_name}:{query.strip().lower()}"

    def index_documents(self, force: bool = False) -> int:
        docs = sorted(
            [path for path in self.kb_dir.rglob("*") if path.suffix.lower() in {".md", ".txt"}]
        )
        fingerprint = sha256_text(
            "||".join(f"{path.name}:{path.read_text(encoding='utf-8')}" for path in docs)
        )
        stored = self.store.get_meta("kb_fingerprint")

        if stored == fingerprint and self.store.get_embeddings() and not force:
            return len(self.store.get_embeddings())

        chunks: list[StoredChunk] = []
        text_chunks: list[str] = []
        metadata: list[tuple[str, str, int]] = []

        for path in docs:
            content = path.read_text(encoding="utf-8")
            for idx, chunk in enumerate(chunk_text(content)):
                doc_id = sha256_text(f"{path.name}:{idx}:{chunk}")
                chunks.append(
                    StoredChunk(
                        doc_id=doc_id,
                        doc_name=path.name,
                        chunk_index=idx,
                        chunk_text=chunk,
                        embedding=[],
                    )
                )
                text_chunks.append(chunk)
                metadata.append((doc_id, path.name, idx))

        if not text_chunks:
            self.store.clear_embeddings()
            self.store.set_meta("kb_fingerprint", fingerprint)
            return 0

        embeddings = self.embedder.encode(text_chunks)
        stored_chunks = [
            StoredChunk(
                doc_id=doc_id,
                doc_name=doc_name,
                chunk_index=chunk_index,
                chunk_text=text_chunk,
                embedding=embeddings[row_idx].tolist(),
            )
            for row_idx, ((doc_id, doc_name, chunk_index), text_chunk) in enumerate(zip(metadata, text_chunks))
        ]
        self.store.clear_embeddings()
        self.store.put_embeddings(stored_chunks)
        self.store.set_meta("kb_fingerprint", fingerprint)
        return len(stored_chunks)

    def search(self, query: str) -> list[SearchResult]:
        stored = self.store.get_embeddings()
        if not stored:
            return []
        query_vector = self.embedder.encode([query])[0]
        results: list[SearchResult] = []
        for chunk in stored:
            score = cosine_similarity(query_vector, np.asarray(chunk.embedding))
            results.append(SearchResult(doc_name=chunk.doc_name, text=chunk.chunk_text, score=score))
        results.sort(key=lambda item: item.score, reverse=True)
        return results[: self.top_k]

    def answer(self, user_id: int, query: str, history: list[dict[str, str]]) -> tuple[str, list[dict[str, str]]]:
        cache_key = self._query_cache_key(query)
        cached = self.store.get_query_cache(cache_key)
        if cached is not None:
            return cached

        results = self.search(query)
        sources = [
            {
                "doc_name": result.doc_name,
                "text": result.text,
                "snippet": compact_snippet(result.text),
                "score": round(result.score, 4),
            }
            for result in results
        ]
        answer = self.generator.generate(
            GenerationContext(question=query, history=history, retrieved_chunks=sources)
        )
        self.store.set_query_cache(cache_key, answer, sources)
        return answer, sources
