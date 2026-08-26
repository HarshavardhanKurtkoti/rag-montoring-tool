import os
import time
from typing import Dict, Any, Optional, List, Tuple
import requests
import urllib.parse

from app.observability.models import (
    Trace,
    SpanType,
    SpanStatus,
    FailureCategory,
    RetrievedChunk,
    RerankedChunk,
    TokenUsage,
    StageLatency,
)
from app.observability.tracing import tracer, ActiveTraceContext
from app.observability.store import observability_store
from app.observability.evaluator import rag_evaluator
from app.observability.costs import cost_calculator


class MnemoraClient:
    """
    HTTP client for interacting with the Mnemora Production RAG API.
    Supports health checks, service topology probing, query execution,
    and multi-strategy retrieval inspection.
    """

    def __init__(self, base_url: Optional[str] = None, timeout: int = 30):
        # Normalize base URL (e.g. http://localhost:8080/api/v1 or https://mnemora-rag.vercel.app)
        self.base_url = (base_url or os.getenv("MNEMORA_API_URL") or "http://localhost:8080/api/v1").rstrip("/")
        self.timeout = timeout

    def _get_endpoint(self, path: str) -> str:
        clean_path = path.lstrip("/")
        # If base_url ends in /api/v1 and path starts with api/v1, avoid duplication
        if self.base_url.endswith("/api/v1") and clean_path.startswith("api/v1/"):
            clean_path = clean_path[len("api/v1/"):]
        elif not self.base_url.endswith("/api/v1") and not clean_path.startswith("api/v1/") and clean_path not in ["health"]:
            clean_path = f"api/v1/{clean_path}"
        return f"{self.base_url}/{clean_path}"

    def check_health(self) -> Dict[str, Any]:
        """Probe Mnemora's health, system diagnostics, service topology, and overview statistics."""
        results = {
            "status": "offline",
            "ping_ms": 0.0,
            "target_url": self.base_url,
            "server": {},
            "stats": {"documents_indexed": 0, "chunks_stored": 0, "tokens_total": 0},
            "services": [],
            "uptime": "N/A",
            "environment": "Unknown",
            "configuration": {}
        }
        start_time = time.perf_counter()
        
        try:
            # 1. Probe /system/diagnostics
            diag_url = self._get_endpoint("system/diagnostics")
            res = requests.get(diag_url, timeout=self.timeout)
            ping_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
            results["ping_ms"] = ping_ms
            
            if res.status_code == 200:
                data = res.json().get("data", res.json())
                results["status"] = data.get("status", "operational")
                results["uptime"] = data.get("uptime", "N/A")
                results["environment"] = data.get("environment", "Production")
                results["server"] = data.get("server", {})
                results["stats"] = data.get("stats", {})
                results["services"] = data.get("services", [])
                results["configuration"] = data.get("configuration", {})
                return results
        except Exception:
            pass

        # Fallback to /health/services or /health
        try:
            health_url = self._get_endpoint("health/services")
            res = requests.get(health_url, timeout=self.timeout)
            if res.status_code == 200:
                data = res.json().get("data", res.json())
                results["status"] = "operational"
                results["uptime"] = data.get("uptime", "N/A")
                results["environment"] = data.get("environment", "Production")
                results["services"] = data.get("services", [])
                return results
        except Exception:
            pass

        try:
            root_health_url = self.base_url.replace("/api/v1", "") + "/health"
            res = requests.get(root_health_url, timeout=self.timeout)
            if res.status_code == 200:
                results["status"] = "operational"
        except Exception as e:
            results["status"] = "offline"
            results["error"] = str(e)

        return results

    def query(self, query_text: str) -> Dict[str, Any]:
        """Execute a query against Mnemora's /query endpoint."""
        url = self._get_endpoint("query")
        payload = {"query": query_text}
        res = requests.post(url, json=payload, timeout=self.timeout)
        if not res.ok:
            raise RuntimeError(f"Mnemora query failed [{res.status_code}]: {res.text}")
        data = res.json()
        return data.get("data", data)

    def inspect_retrieval(self, query_text: str, top_k: int = 5) -> Dict[str, Any]:
        """Execute multi-strategy retrieval inspection against Mnemora's /retrieval/inspect endpoint."""
        url = self._get_endpoint("retrieval/inspect")
        payload = {"query": query_text, "top_k": top_k}
        res = requests.post(url, json=payload, timeout=self.timeout)
        if not res.ok:
            raise RuntimeError(f"Mnemora retrieval inspection failed [{res.status_code}]: {res.text}")
        data = res.json()
        return data.get("data", data)


class MnemoraRemotePipeline:
    """
    RAG Pipeline adapter that executes queries on the remote Mnemora RAG service,
    constructs high-resolution distributed traces and spans across Mnemora's 4 retrieval & generation stages,
    evaluates faithfulness and citation coverage, and records metrics.
    """

    def __init__(self, client: Optional[MnemoraClient] = None):
        self.client = client or MnemoraClient()

    def run(
        self,
        query: str,
        prompt_version: str = "mnemora_prod_v1",
        model: str = "groq-llama-3.3-70b",
        session_id: Optional[str] = None,
        temperature: float = 0.1,
        inspect_candidates: bool = True
    ) -> Dict[str, Any]:
        """
        Execute query on Mnemora with automated distributed tracing across all pipeline stages.
        """
        ctx: ActiveTraceContext = tracer.start_trace(
            query=query,
            prompt_version=prompt_version,
            model=model,
            session_id=session_id
        )

        try:
            # 1. Multi-Strategy Retrieval Inspection (Vector, BM25, RRF, Cross-Encoder candidates)
            retrieval_inspection = None
            if inspect_candidates:
                with tracer.span(
                    ctx=ctx,
                    name="mnemora_retrieval_inspection",
                    span_type=SpanType.RETRIEVAL,
                    inputs={"query": query, "strategy": "Hybrid RRF (Dense + BM25)"}
                ) as span:
                    try:
                        retrieval_inspection = self.client.inspect_retrieval(query, top_k=5)
                        timings = retrieval_inspection.get("timings", {})
                        strategies = retrieval_inspection.get("strategies", {})
                        
                        # Populate retrieval data
                        vector_candidates = strategies.get("vector", [])
                        bm25_candidates = strategies.get("bm25", [])
                        hybrid_candidates = strategies.get("hybrid", [])
                        
                        retrieved_chunks = []
                        for i, doc in enumerate(hybrid_candidates or vector_candidates):
                            retrieved_chunks.append(RetrievedChunk(
                                chunk_id=doc.get("chunk_id", f"chunk_{i}"),
                                doc_id=doc.get("document", "doc"),
                                text=doc.get("content", doc.get("snippet", "")),
                                score=float(doc.get("score", 0.0)),
                                rrf_score=float(doc.get("score", 0.0)),
                                metadata=doc.get("metadata", {})
                            ))
                        ctx.trace.retrieval_data = retrieved_chunks
                        
                        span.outputs = {
                            "vector_count": len(vector_candidates),
                            "bm25_count": len(bm25_candidates),
                            "hybrid_count": len(hybrid_candidates),
                            "vector_ms": timings.get("vector_ms", 0.0),
                            "bm25_ms": timings.get("bm25_ms", 0.0),
                            "rrf_ms": timings.get("rrf_ms", 0.0)
                        }
                    except Exception as e:
                        span.error_message = str(e)
                        span.status = SpanStatus.SUCCESS  # Soft degradation, continue to /query

            # 2. Stage: Cross-Encoder Joint-Attention Reranking
            with tracer.span(
                ctx=ctx,
                name="mnemora_cross_encoder_rerank",
                span_type=SpanType.RERANKING,
                inputs={"model": "cross-encoder/ms-marco-MiniLM-L-6-v2"}
            ) as span:
                reranked_chunks = []
                if retrieval_inspection and "strategies" in retrieval_inspection:
                    reranked_docs = retrieval_inspection["strategies"].get("reranked", [])
                    for i, doc in enumerate(reranked_docs):
                        reranked_chunks.append(RerankedChunk(
                            chunk_id=doc.get("chunk_id", f"chunk_{i}"),
                            doc_id=doc.get("document", "doc"),
                            text=doc.get("content", doc.get("snippet", "")),
                            initial_rank=i + 1,
                            final_rank=i + 1,
                            rerank_score=float(doc.get("score", 0.0)),
                            metadata=doc.get("metadata", {})
                        ))
                    ctx.trace.rerank_data = reranked_chunks
                    span.outputs = {
                        "reranked_count": len(reranked_chunks),
                        "reranker_ms": retrieval_inspection.get("timings", {}).get("reranker_ms", 0.0),
                        "top_score": reranked_chunks[0].rerank_score if reranked_chunks else 0.0
                    }
                else:
                    span.outputs = {"status": "retrieved via primary query"}

            # 3. Stage: Generation & Citation Validation via Mnemora /query endpoint
            with tracer.span(
                ctx=ctx,
                name="mnemora_llm_generation",
                span_type=SpanType.LLM_GENERATION,
                inputs={"query": query, "model": model}
            ) as span:
                response = self.client.query(query)
                answer = response.get("answer", "")
                citations_raw = response.get("citations", [])
                perf = response.get("performance", {})
                
                ctx.trace.generated_answer = answer
                
                # Format citations
                citations_list = []
                for c in citations_raw:
                    doc_label = c.get("document") or c.get("chunk_id") or "doc"
                    chunk_label = c.get("chunk_id", "")
                    citations_list.append(f"[{doc_label}:{chunk_label}]" if chunk_label else f"[{doc_label}]")
                
                ctx.trace.citations = citations_list
                
                # If we did not have chunks from inspect, backfill from citations
                if not ctx.trace.retrieval_data and citations_raw:
                    for i, c in enumerate(citations_raw):
                        ctx.trace.retrieval_data.append(RetrievedChunk(
                            chunk_id=c.get("chunk_id", f"chunk_{i}"),
                            doc_id=c.get("document", "doc"),
                            text=c.get("content", ""),
                            score=1.0
                        ))
                    ctx.trace.rerank_data = [
                        RerankedChunk(
                            chunk_id=c.get("chunk_id", f"chunk_{i}"),
                            doc_id=c.get("document", "doc"),
                            text=c.get("content", ""),
                            initial_rank=i + 1,
                            final_rank=i + 1,
                            rerank_score=1.0
                        ) for i, c in enumerate(citations_raw)
                    ]

                span.outputs = {
                    "answer_preview": answer[:150] + "..." if len(answer) > 150 else answer,
                    "citations_count": len(citations_list),
                    "generation_ms": perf.get("generation_ms", 0.0),
                    "confidence_score": perf.get("confidence_score", 0.0)
                }

        except Exception as ex:
            ctx.trace.status = SpanStatus.ERROR
            ctx.trace.error_message = str(ex)
            if ctx.trace.failure_category == FailureCategory.NONE:
                ctx.trace.failure_category = FailureCategory.APPLICATION_ERROR

        # Finalize and persist trace (evaluates faithfulness, citation coverage, calculates cost & latency)
        final_trace = ctx.finish()

        return {
            "trace_id": final_trace.trace_id,
            "query": final_trace.user_query,
            "answer": final_trace.generated_answer,
            "prompt_version": final_trace.prompt_version,
            "model": final_trace.model,
            "latency_ms": final_trace.duration_ms,
            "tokens": final_trace.tokens.model_dump(),
            "cost_usd": final_trace.cost_usd,
            "faithfulness_score": final_trace.faithfulness_score,
            "citation_coverage": final_trace.citation_coverage,
            "citations": final_trace.citations,
            "is_grounded": final_trace.is_grounded,
            "status": final_trace.status.value,
            "failure_category": final_trace.failure_category.value,
            "error_message": final_trace.error_message,
        }


# Global instances
mnemora_client = MnemoraClient()
mnemora_pipeline = MnemoraRemotePipeline(client=mnemora_client)
