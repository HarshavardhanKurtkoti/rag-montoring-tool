import pytest
import os
import tempfile
from app.observability.models import (
    SpanType,
    SpanStatus,
    FailureCategory,
    RetrievedChunk,
    RerankedChunk,
)
from app.observability.store import ObservabilityStore
from app.observability.tracing import Tracer


def test_tracer_span_lifecycle():
    tracer = Tracer()
    ctx = tracer.start_trace(
        query="What is RAG?",
        prompt_version="answer_v2",
        model="gpt-4o-mini"
    )

    with tracer.span(ctx, "test_retrieval", SpanType.RETRIEVAL, inputs={"k": 5}) as span:
        assert span.name == "test_retrieval"
        assert span.span_type == SpanType.RETRIEVAL
        span.outputs = {"count": 2}

    assert len(ctx.trace.spans) == 1
    assert ctx.trace.spans[0].status == SpanStatus.SUCCESS
    assert ctx.trace.spans[0].duration_ms >= 0


def test_sqlite_store_persistence():
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        temp_db = f.name

    try:
        store = ObservabilityStore(db_path=temp_db)
        tracer = Tracer()
        ctx = tracer.start_trace(
            query="Test SQLite persistence",
            prompt_version="answer_v2",
            model="gpt-4o-mini"
        )
        ctx.trace.retrieval_data = [
            RetrievedChunk(chunk_id="c1", doc_id="d1", text="Sample text for testing persistence", score=0.95)
        ]
        ctx.trace.rerank_data = [
            RerankedChunk(chunk_id="c1", doc_id="d1", text="Sample text for testing persistence", initial_rank=0, final_rank=0, rerank_score=0.98)
        ]
        ctx.trace.generated_answer = "Sample text for testing persistence [Doc: c1]."
        trace = ctx.finish()

        # Retrieve trace from custom store
        store.save_trace(trace)
        retrieved = store.get_trace(trace.trace_id)

        assert retrieved is not None
        assert retrieved.trace_id == trace.trace_id
        assert retrieved.user_query == "Test SQLite persistence"
        assert len(retrieved.retrieval_data) == 1
        assert retrieved.retrieval_data[0].chunk_id == "c1"
        assert retrieved.faithfulness_score > 0
    finally:
        if os.path.exists(temp_db):
            os.remove(temp_db)
