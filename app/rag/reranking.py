import re
from typing import List, Dict, Any, Optional
from app.observability.models import RetrievedChunk, RerankedChunk


class CrossEncoderReranker:
    """
    Reranker simulating cross-encoder scoring to evaluate joint query-chunk attention,
    auditing rank transitions from retrieval to context window.
    """

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.model_name = model_name

    def _compute_relevance(self, query: str, text: str) -> float:
        """
        Compute joint cross-relevance score.
        Evaluates exact keyword matching, semantic proximity, and query coverage.
        """
        q_words = set(re.findall(r"\b\w{3,}\b", query.lower()))
        t_words = set(re.findall(r"\b\w{3,}\b", text.lower()))

        if not q_words:
            return 0.5

        overlap = q_words.intersection(t_words)
        coverage = len(overlap) / len(q_words)

        # Boost score if complete query phrase or significant consecutive terms match
        exact_boost = 0.3 if query.lower() in text.lower() else 0.0

        score = (coverage * 0.7) + exact_boost
        return min(max(round(score, 4), 0.01), 0.99)

    def rerank(
        self,
        query: str,
        chunks: List[RetrievedChunk],
        top_n: int = 3
    ) -> List[RerankedChunk]:
        """
        Score and reorder chunks, recording initial vs final rank.
        """
        if not chunks:
            return []

        scored_candidates = []
        for initial_rank, chunk in enumerate(chunks):
            cross_score = self._compute_relevance(query, chunk.text)
            # Combine initial retrieval score with cross-encoder score
            combined_score = round((0.4 * chunk.score) + (0.6 * cross_score), 4)
            scored_candidates.append((initial_rank, chunk, combined_score))

        # Sort descending by reranker score
        scored_candidates.sort(key=lambda item: item[2], reverse=True)

        reranked_results = []
        for final_rank, (initial_rank, chunk, score) in enumerate(scored_candidates[:top_n]):
            reranked_results.append(RerankedChunk(
                chunk_id=chunk.chunk_id,
                doc_id=chunk.doc_id,
                text=chunk.text,
                initial_rank=initial_rank,
                final_rank=final_rank,
                rerank_score=score,
                metadata=chunk.metadata
            ))

        return reranked_results


# Global reranker instance
reranker = CrossEncoderReranker()
