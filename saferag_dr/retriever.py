"""Step 2 & 3: Hybrid Information Retrieval (Semantic Vector Search + BM25 Keyword Search)."""

from copy import deepcopy
import re
from typing import Dict, List, Tuple
from rank_bm25 import BM25Okapi

from .knowledge_base import KnowledgeBase
from .models import DocumentChunk, RetrievedContext


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-zA-Z0-9]+", text.lower())


class HybridRetriever:
    """Combines semantic search (VectorDatabase) and BM25 keyword search via RRF + score fusion."""

    def __init__(
        self,
        knowledge_base: KnowledgeBase,
        rrf_k: int = 60,
        semantic_weight: float = 0.55,
        bm25_weight: float = 0.45,
    ) -> None:
        self.kb = knowledge_base
        self.rrf_k = rrf_k
        self.semantic_weight = semantic_weight
        self.bm25_weight = bm25_weight
        self._bm25: BM25Okapi | None = None
        self._chunk_by_id: Dict[str, DocumentChunk] = {}
        self.refresh_bm25()

    def refresh_bm25(self) -> None:
        """Rebuild BM25Okapi index from the KnowledgeBase chunks."""
        self._chunk_by_id = {c.chunk_id: c for c in self.kb.chunks}
        if not self.kb.chunks:
            self._bm25 = None
            return
        corpus_tokens = [
            _tokenize(f"{c.source_title} {c.section_title} {c.resource_type} {c.text}")
            for c in self.kb.chunks
        ]
        self._bm25 = BM25Okapi(corpus_tokens)

    def semantic_search(self, query: str, k: int = 8) -> List[Tuple[DocumentChunk, float]]:
        """Retrieve top-k chunks via VectorDatabase similarity search."""
        return self.kb.vector_db.similarity_search(query, k=k)

    def keyword_search_bm25(self, query: str, k: int = 8) -> List[Tuple[DocumentChunk, float]]:
        """Retrieve top-k chunks via BM25Okapi lexical matching."""
        if self._bm25 is None or not self.kb.chunks:
            return []
        q_tokens = _tokenize(query)
        if not q_tokens:
            return []
        scores = self._bm25.get_scores(q_tokens)
        ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        max_score = max((float(scores[i]) for i in ranked_indices), default=0.0)
        results: List[Tuple[DocumentChunk, float]] = []
        for idx in ranked_indices:
            raw = float(scores[idx])
            if raw <= 0.0:
                continue
            norm = raw / max_score if max_score > 0 else 0.0
            results.append((self.kb.chunks[idx], norm))
        return results

    def combine_and_rank(
        self,
        semantic_results: List[Tuple[DocumentChunk, float]],
        bm25_results: List[Tuple[DocumentChunk, float]],
        top_k: int = 4,
    ) -> RetrievedContext:
        """Fuse semantic and BM25 rankings using Reciprocal Rank Fusion + weighted normalized scores."""
        sem_map: Dict[str, Tuple[int, float]] = {
            chunk.chunk_id: (rank, score)
            for rank, (chunk, score) in enumerate(semantic_results, start=1)
        }
        bm25_map: Dict[str, Tuple[int, float]] = {
            chunk.chunk_id: (rank, score)
            for rank, (chunk, score) in enumerate(bm25_results, start=1)
        }

        candidate_ids = list(dict.fromkeys([*sem_map.keys(), *bm25_map.keys()]))
        fused_chunks: List[DocumentChunk] = []

        # Max theoretical RRF sum for normalization to [0, 1]
        max_rrf = (self.semantic_weight / (self.rrf_k + 1)) + (self.bm25_weight / (self.rrf_k + 1))

        for cid in candidate_ids:
            base_chunk = self._chunk_by_id.get(cid)
            if base_chunk is None:
                continue
            chunk = deepcopy(base_chunk)
            sem_rank, sem_score = sem_map.get(cid, (10_000, 0.0))
            bm25_rank, bm25_score = bm25_map.get(cid, (10_000, 0.0))

            rrf_sem = self.semantic_weight / (self.rrf_k + sem_rank) if cid in sem_map else 0.0
            rrf_bm25 = self.bm25_weight / (self.rrf_k + bm25_rank) if cid in bm25_map else 0.0
            rrf_norm = (rrf_sem + rrf_bm25) / max_rrf if max_rrf > 0 else 0.0

            weighted_sim = (self.semantic_weight * sem_score) + (self.bm25_weight * bm25_score)
            combined = (0.55 * rrf_norm) + (0.45 * weighted_sim)

            chunk.semantic_score = round(sem_score, 4)
            chunk.bm25_score = round(bm25_score, 4)
            chunk.relevance_score = round(min(1.0, combined), 4)
            fused_chunks.append(chunk)

        ctx = RetrievedContext(top_k_chunks=fused_chunks)
        ctx.rank_and_filter(min_score=0.05, top_k=top_k)
        return ctx

    def retrieve(
        self,
        query: str,
        expanded_query: str = "",
        k_semantic: int = 8,
        k_bm25: int = 8,
        k_final: int = 4,
    ) -> RetrievedContext:
        """Execute full hybrid search and return top-k RetrievedContext."""
        search_text = f"{query} {expanded_query}".strip()
        sem_results = self.semantic_search(search_text, k=k_semantic)
        bm25_results = self.keyword_search_bm25(search_text, k=k_bm25)
        return self.combine_and_rank(sem_results, bm25_results, top_k=k_final)
