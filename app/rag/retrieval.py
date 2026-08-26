import math
import re
from typing import List, Dict, Any, Optional
from rank_bm25 import BM25Okapi
import numpy as np

from app.observability.models import RetrievedChunk


# Production knowledge corpus for RAG demonstration & testing
CORPUS_DOCUMENTS = [
    {
        "chunk_id": "chunk_rag_01",
        "doc_id": "doc_rag_arch",
        "title": "RAG Architecture Fundamentals",
        "text": "Retrieval-Augmented Generation (RAG) optimizes LLM output by referencing an authoritative external knowledge base outside its training data sources before generating a response. This mitigates hallucination and ensures domain timeliness."
    },
    {
        "chunk_id": "chunk_rag_02",
        "doc_id": "doc_rag_arch",
        "title": "Hybrid Search Strategies",
        "text": "Hybrid search combines dense vector embeddings with sparse lexical search (such as BM25). Reciprocal Rank Fusion (RRF) merges the ranked lists using a constant k (typically 60) to balance semantic similarity with exact keyword matching."
    },
    {
        "chunk_id": "chunk_rag_03",
        "doc_id": "doc_reranking",
        "title": "Cross-Encoder Reranking",
        "text": "Cross-encoder rerankers evaluate the full joint attention between the query and candidate passages simultaneously. While slower than bi-encoders, reranking top-k candidates dramatically improves precision and reduces noise passed to the LLM context window."
    },
    {
        "chunk_id": "chunk_rag_04",
        "doc_id": "doc_observability",
        "title": "RAG Tracing and Observability",
        "text": "Production RAG systems require request-level distributed tracing capturing retrieval queries, chunk IDs, similarity scores, reranker rank displacements, prompt versions, latency percentiles (P50/P95), and token-based cost attribution."
    },
    {
        "chunk_id": "chunk_rag_05",
        "doc_id": "doc_evaluation",
        "title": "Faithfulness and Citation Grounding",
        "text": "Faithfulness evaluation measures whether claims in the generated response are strictly entailed by the retrieved context. Citation coverage measures the percentage of factual sentences supported with explicit document citations like [Doc: chunk_id]."
    },
    {
        "chunk_id": "chunk_rag_06",
        "doc_id": "doc_python_history",
        "title": "Python Language History",
        "text": "Python was created by Guido van Rossum and was first released on February 20, 1991. It emphasizes code readability and notable use of significant whitespace."
    },
    {
        "chunk_id": "chunk_rag_07",
        "doc_id": "doc_kafka_streams",
        "title": "Kafka Streaming Fundamentals",
        "text": "Apache Kafka is a distributed event store and stream-processing platform. It uses append-only distributed commit logs partitioned across broker nodes for high-throughput fault-tolerant event processing."
    },
    {
        "chunk_id": "chunk_rag_08",
        "doc_id": "doc_database_indexing",
        "title": "B-Tree vs LSM-Tree Indexing",
        "text": "B-Trees are optimized for read-heavy workloads with in-place updates and O(log n) lookups. Log-Structured Merge (LSM) Trees optimize write-heavy ingestion by buffering in memory (MemTable) before sequentially flushing to immutable SSTables."
    }
]


class HybridRetriever:
    """
    Hybrid retriever combining Dense Vector Cosine Similarity and BM25 Sparse Search
    with Reciprocal Rank Fusion (RRF).
    """

    def __init__(self, documents: Optional[List[Dict[str, Any]]] = None):
        self.documents = documents or CORPUS_DOCUMENTS
        self._init_bm25()
        self._init_dense_vectors()

    def _tokenize(self, text: str) -> List[str]:
        return [w.lower() for w in re.findall(r"\b\w+\b", text)]

    def _init_bm25(self) -> None:
        self.corpus_tokens = [self._tokenize(doc["text"] + " " + doc["title"]) for doc in self.documents]
        self.bm25 = BM25Okapi(self.corpus_tokens)

    def _init_dense_vectors(self) -> None:
        # Build lightweight semantic TF-IDF / character n-gram vectors for fast, self-contained cosine matching
        all_words = sorted(list({w for tokens in self.corpus_tokens for w in tokens}))
        self.vocab = {w: i for i, w in enumerate(all_words)}
        self.dim = len(self.vocab)

        self.doc_vectors = np.zeros((len(self.documents), self.dim), dtype=float)
        for i, tokens in enumerate(self.corpus_tokens):
            for t in tokens:
                if t in self.vocab:
                    self.doc_vectors[i, self.vocab[t]] += 1.0
            norm = np.linalg.norm(self.doc_vectors[i])
            if norm > 0:
                self.doc_vectors[i] /= norm

    def _embed_query(self, query: str) -> np.ndarray:
        q_vec = np.zeros((self.dim,), dtype=float)
        tokens = self._tokenize(query)
        for t in tokens:
            if t in self.vocab:
                q_vec[self.vocab[t]] += 1.0
        norm = np.linalg.norm(q_vec)
        if norm > 0:
            q_vec /= norm
        return q_vec

    def retrieve(
        self,
        query: str,
        dense_top_k: int = 5,
        sparse_top_k: int = 5,
        rrf_k: int = 60,
        fusion_top_k: int = 5
    ) -> List[RetrievedChunk]:
        """
        Execute hybrid retrieval and return ranked list of RetrievedChunk objects.
        """
        q_tokens = self._tokenize(query)
        if not q_tokens:
            return []

        # 1. BM25 Sparse Search
        bm25_scores = self.bm25.get_scores(q_tokens)
        sparse_indices = np.argsort(bm25_scores)[::-1][:sparse_top_k]

        # 2. Dense Vector Cosine Similarity
        q_vec = self._embed_query(query)
        dense_scores = np.dot(self.doc_vectors, q_vec)
        dense_indices = np.argsort(dense_scores)[::-1][:dense_top_k]

        # 3. Reciprocal Rank Fusion (RRF)
        rrf_scores: Dict[int, float] = {}
        for rank, idx in enumerate(sparse_indices):
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + (1.0 / (rrf_k + rank + 1))

        for rank, idx in enumerate(dense_indices):
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + (1.0 / (rrf_k + rank + 1))

        # Sort combined documents by RRF score
        sorted_indices = sorted(rrf_scores.keys(), key=lambda i: rrf_scores[i], reverse=True)[:fusion_top_k]

        results = []
        for idx in sorted_indices:
            doc = self.documents[idx]
            d_score = float(dense_scores[idx])
            s_score = float(bm25_scores[idx])
            r_score = float(rrf_scores[idx])

            # Normalize combined score to [0, 1]
            final_score = round((0.5 * min(d_score, 1.0)) + (0.5 * min(s_score / 10.0, 1.0)), 4)

            results.append(RetrievedChunk(
                chunk_id=doc["chunk_id"],
                doc_id=doc["doc_id"],
                text=doc["text"],
                score=final_score,
                dense_score=round(d_score, 4),
                sparse_score=round(s_score, 4),
                rrf_score=round(r_score, 6),
                metadata={"title": doc.get("title", "")}
            ))

        return results


# Global retriever instance
retriever = HybridRetriever()
