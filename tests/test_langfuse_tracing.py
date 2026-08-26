import pytest
import os
import uuid
from app.observability.models import (
    Trace,
    Span,
    SpanType,
    SpanStatus,
    FailureCategory,
    TokenUsage,
    StageLatency,
    RetrievedChunk,
    RerankedChunk,
)
from app.observability.tracing import Tracer, LangfuseTelemetryExporter, ActiveTraceContext


def test_langfuse_exporter_instantiation():
    exporter = LangfuseTelemetryExporter()
    assert exporter is not None


def test_active_trace_with_langfuse_export():
    tracer = Tracer()
    ctx = tracer.start_trace(
        query="What is Reciprocal Rank Fusion?",
        prompt_version="answer_v2",
        model="gpt-4o-mini",
        session_id="test_session_123"
    )

    with tracer.span(
        ctx=ctx,
        name="hybrid_retrieval",
        span_type=SpanType.RETRIEVAL,
        inputs={"query": "What is Reciprocal Rank Fusion?", "dense_k": 5, "sparse_k": 5}
    ) as span:
        chunks = [
            RetrievedChunk(chunk_id="chunk_101", doc_id="doc_fusion", text="RRF merges ranked results from vector and lexical algorithms.", score=0.92)
        ]
        ctx.trace.retrieval_data = chunks
        span.outputs = {"retrieved_count": len(chunks)}

    with tracer.span(
        ctx=ctx,
        name="cross_encoder_rerank",
        span_type=SpanType.RERANKING,
        inputs={"candidate_count": 1, "top_n": 1}
    ) as span:
        reranked = [
            RerankedChunk(chunk_id="chunk_101", doc_id="doc_fusion", text="RRF merges ranked results from vector and lexical algorithms.", initial_rank=1, final_rank=1, rerank_score=0.95)
        ]
        ctx.trace.rerank_data = reranked
        span.outputs = {"reranked_count": 1}

    with tracer.span(
        ctx=ctx,
        name="llm_generation",
        span_type=SpanType.LLM_GENERATION,
        inputs={"model": "gpt-4o-mini", "temperature": 0.1}
    ) as span:
        answer = "RRF merges ranked results from vector and lexical algorithms [Doc: chunk_101]."
        ctx.trace.generated_answer = answer
        span.outputs = {"generated_length": len(answer), "answer": answer}

    final_trace = ctx.finish()

    assert final_trace is not None
    assert final_trace.user_query == "What is Reciprocal Rank Fusion?"
    assert final_trace.generated_answer.startswith("RRF")
    assert final_trace.faithfulness_score > 0.0
    assert final_trace.is_grounded is True
