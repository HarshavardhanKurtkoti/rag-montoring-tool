import os
import yaml
from typing import Dict, Any, Optional, Tuple

from app.observability.models import (
    Trace,
    SpanType,
    SpanStatus,
    FailureCategory,
)
from app.observability.tracing import tracer, ActiveTraceContext
from app.rag.retrieval import retriever, HybridRetriever
from app.rag.reranking import reranker, CrossEncoderReranker
from app.rag.prompting import prompt_manager, PromptManager
from app.rag.generation import llm_generator, LLMGenerator


class RAGPipeline:
    """
    Production-Grade RAG Pipeline with End-to-End Distributed Tracing and Stage Auditing.
    """

    def __init__(self, config_path: str = "app/config/settings.yaml"):
        self.config_path = config_path
        self.default_prompt_version = "answer_v2"
        self.default_model = "gpt-4o-mini"
        self.retrieval_dense_k = 5
        self.retrieval_sparse_k = 5
        self.fusion_top_k = 5
        self.rerank_top_n = 3
        self._load_config()

    def _load_config(self) -> None:
        if os.path.exists(self.config_path):
            try:
                with open(self.config_path, "r", encoding="utf-8") as f:
                    cfg = yaml.safe_load(f)
                    if cfg and "rag" in cfg:
                        rag_cfg = cfg["rag"]
                        self.default_prompt_version = rag_cfg.get("default_prompt_version", "answer_v2")
                        ret_cfg = rag_cfg.get("retrieval", {})
                        self.retrieval_dense_k = ret_cfg.get("dense_top_k", 5)
                        self.retrieval_sparse_k = ret_cfg.get("sparse_top_k", 5)
                        self.fusion_top_k = ret_cfg.get("fusion_top_k", 5)
                        rerank_cfg = rag_cfg.get("reranking", {})
                        self.rerank_top_n = rerank_cfg.get("top_n", 3)
                        gen_cfg = rag_cfg.get("generation", {})
                        self.default_model = gen_cfg.get("model", "gpt-4o-mini")
            except Exception:
                pass

    def run(
        self,
        query: str,
        prompt_version: Optional[str] = None,
        model: Optional[str] = None,
        session_id: Optional[str] = None,
        temperature: float = 0.1
    ) -> Dict[str, Any]:
        """
        Execute full RAG query with automated tracing across all pipeline stages.
        """
        active_prompt_ver = prompt_version or self.default_prompt_version
        active_model = model or self.default_model

        # 1. Initialize Active Trace Context
        ctx: ActiveTraceContext = tracer.start_trace(
            query=query,
            prompt_version=active_prompt_ver,
            model=active_model,
            session_id=session_id
        )

        try:
            # 2. Stage 1: Hybrid Retrieval
            with tracer.span(
                ctx=ctx,
                name="hybrid_retrieval",
                span_type=SpanType.RETRIEVAL,
                inputs={"query": query, "dense_k": self.retrieval_dense_k, "sparse_k": self.retrieval_sparse_k}
            ) as span:
                retrieved_chunks = retriever.retrieve(
                    query=query,
                    dense_top_k=self.retrieval_dense_k,
                    sparse_top_k=self.retrieval_sparse_k,
                    fusion_top_k=self.fusion_top_k
                )
                ctx.trace.retrieval_data = retrieved_chunks
                span.outputs = {
                    "retrieved_count": len(retrieved_chunks),
                    "chunk_ids": [c.chunk_id for c in retrieved_chunks],
                    "scores": [c.score for c in retrieved_chunks]
                }
                if not retrieved_chunks:
                    span.error_category = FailureCategory.RETRIEVAL_EMPTY

            # 3. Stage 2: Cross-Encoder Reranking
            with tracer.span(
                ctx=ctx,
                name="cross_encoder_rerank",
                span_type=SpanType.RERANKING,
                inputs={"candidates_count": len(retrieved_chunks), "top_n": self.rerank_top_n}
            ) as span:
                reranked_chunks = reranker.rerank(
                    query=query,
                    chunks=retrieved_chunks,
                    top_n=self.rerank_top_n
                )
                ctx.trace.rerank_data = reranked_chunks
                span.outputs = {
                    "reranked_count": len(reranked_chunks),
                    "reranked_chunk_ids": [c.chunk_id for c in reranked_chunks],
                    "rank_displacements": [
                        {"chunk_id": c.chunk_id, "from_rank": c.initial_rank, "to_rank": c.final_rank}
                        for c in reranked_chunks
                    ]
                }

            # 4. Stage 3: Prompt Construction & Versioning
            with tracer.span(
                ctx=ctx,
                name="prompt_construction",
                span_type=SpanType.PROMPT_CONSTRUCTION,
                inputs={"prompt_version": active_prompt_ver, "context_chunks": len(reranked_chunks)}
            ) as span:
                system_prompt, user_prompt, prompt_meta = prompt_manager.render_prompt(
                    query=query,
                    chunks=reranked_chunks,
                    version=active_prompt_ver
                )
                ctx.trace.system_prompt = system_prompt
                ctx.trace.prompt_text = user_prompt
                span.outputs = {
                    "prompt_version": active_prompt_ver,
                    "system_prompt_length": len(system_prompt),
                    "user_prompt_length": len(user_prompt),
                    "metadata": prompt_meta.get("metadata", {})
                }

            # 5. Stage 4: LLM Generation
            with tracer.span(
                ctx=ctx,
                name="llm_generation",
                span_type=SpanType.LLM_GENERATION,
                inputs={"model": active_model, "temperature": temperature}
            ) as span:
                answer, gen_latency = llm_generator.generate(
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    query=query,
                    chunks=reranked_chunks,
                    prompt_version=active_prompt_ver,
                    model=active_model,
                    temperature=temperature
                )
                ctx.trace.generated_answer = answer
                span.outputs = {
                    "generated_length": len(answer),
                    "answer_preview": answer[:120] + "..." if len(answer) > 120 else answer
                }

        except Exception as ex:
            ctx.trace.status = SpanStatus.ERROR
            ctx.trace.error_message = str(ex)
            if ctx.trace.failure_category == FailureCategory.NONE:
                ctx.trace.failure_category = FailureCategory.APPLICATION_ERROR

        # Finalize and persist trace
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


# Global pipeline instance
rag_pipeline = RAGPipeline()
