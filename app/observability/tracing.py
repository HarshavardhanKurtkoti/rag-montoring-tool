import os
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Optional, Dict, Any, List, Generator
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
from app.observability.store import observability_store
from app.observability.evaluator import rag_evaluator
from app.observability.costs import cost_calculator


class ActiveTraceContext:
    """Encapsulates the in-flight trace and active spans for a single request."""

    def __init__(
        self,
        user_query: str,
        prompt_version: str = "answer_v2",
        model: str = "gpt-4o-mini",
        session_id: Optional[str] = None,
        trace_id: Optional[str] = None
    ):
        self.trace = Trace(
            trace_id=trace_id or str(uuid.uuid4()),
            session_id=session_id,
            user_query=user_query,
            prompt_version=prompt_version,
            model=model,
            timestamp=datetime.now(timezone.utc).isoformat(),
        )
        self.start_time = time.perf_counter()
        self.span_stack: List[Span] = []

    def start_span(
        self,
        name: str,
        span_type: SpanType,
        inputs: Optional[Dict[str, Any]] = None,
        attributes: Optional[Dict[str, Any]] = None
    ) -> Span:
        parent_id = self.span_stack[-1].span_id if self.span_stack else None
        span = Span(
            trace_id=self.trace.trace_id,
            parent_span_id=parent_id,
            name=name,
            span_type=span_type,
            start_time=datetime.now(timezone.utc).isoformat(),
            inputs=inputs or {},
            attributes=attributes or {},
        )
        span._perf_start = time.perf_counter()  # ephemeral for duration calc
        self.span_stack.append(span)
        return span

    def end_span(
        self,
        outputs: Optional[Dict[str, Any]] = None,
        status: SpanStatus = SpanStatus.SUCCESS,
        error_category: FailureCategory = FailureCategory.NONE,
        error_message: Optional[str] = None
    ) -> Span:
        if not self.span_stack:
            raise RuntimeError("No active span to end.")
        
        span = self.span_stack.pop()
        perf_end = time.perf_counter()
        duration_ms = (perf_end - getattr(span, "_perf_start", perf_end)) * 1000.0

        span.end_time = datetime.now(timezone.utc).isoformat()
        span.duration_ms = round(duration_ms, 2)
        span.status = status
        span.error_category = error_category
        span.error_message = error_message
        if outputs:
            span.outputs = outputs

        self.trace.spans.append(span)

        # Accumulate stage latency
        if span.span_type == SpanType.RETRIEVAL:
            self.trace.stage_latency.retrieval_ms = span.duration_ms
        elif span.span_type == SpanType.RERANKING:
            self.trace.stage_latency.reranking_ms = span.duration_ms
        elif span.span_type == SpanType.PROMPT_CONSTRUCTION:
            self.trace.stage_latency.prompt_ms = span.duration_ms
        elif span.span_type == SpanType.LLM_GENERATION:
            self.trace.stage_latency.llm_ms = span.duration_ms

        if status == SpanStatus.ERROR:
            self.trace.status = SpanStatus.ERROR
            if error_category != FailureCategory.NONE:
                self.trace.failure_category = error_category
            if error_message:
                self.trace.error_message = error_message

        return span

    def finish(self) -> Trace:
        perf_end = time.perf_counter()
        self.trace.duration_ms = round((perf_end - self.start_time) * 1000.0, 2)
        self.trace.stage_latency.total_ms = self.trace.duration_ms

        # Run automated evaluation & grounding verification
        eval_result = rag_evaluator.evaluate_trace(
            query=self.trace.user_query,
            answer=self.trace.generated_answer,
            retrieved_chunks=self.trace.retrieval_data,
            reranked_chunks=self.trace.rerank_data
        )

        self.trace.faithfulness_score = eval_result["faithfulness_score"]
        self.trace.citation_coverage = eval_result["citation_coverage"]
        self.trace.citations = eval_result["valid_citations"]
        self.trace.is_grounded = eval_result["is_grounded"]

        # Failure classification if ungrounded or citations missing under strict policy
        if self.trace.status == SpanStatus.SUCCESS:
            if not eval_result["is_grounded"] and not eval_result["is_refusal"]:
                if eval_result["faithfulness_score"] < 0.70:
                    self.trace.failure_category = FailureCategory.UNFAITHFUL_ANSWER
                elif eval_result["citation_coverage"] < 0.50:
                    self.trace.failure_category = FailureCategory.CITATION_MISSING

        # Calculate cost
        prompt_tokens, comp_tokens, total_tokens, cost_usd = cost_calculator.calculate_text_cost(
            model=self.trace.model,
            prompt_text=self.trace.prompt_text,
            completion_text=self.trace.generated_answer
        )
        self.trace.tokens = TokenUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=comp_tokens,
            total_tokens=total_tokens
        )
        self.trace.cost_usd = cost_usd

        # Save to store
        observability_store.save_trace(self.trace)

        # Push to Langfuse if configured
        self._push_langfuse_if_enabled()

        return self.trace

    def _push_langfuse_if_enabled(self) -> None:
        langfuse_pub = os.getenv("LANGFUSE_PUBLIC_KEY")
        langfuse_sec = os.getenv("LANGFUSE_SECRET_KEY")
        if langfuse_pub and langfuse_sec:
            try:
                from langfuse import Langfuse
                lf = Langfuse(public_key=langfuse_pub, secret_key=langfuse_sec)
                lf_trace = lf.trace(
                    id=self.trace.trace_id,
                    name="rag_request",
                    user_id=self.trace.session_id,
                    input=self.trace.user_query,
                    output=self.trace.generated_answer,
                    metadata={
                        "prompt_version": self.trace.prompt_version,
                        "faithfulness": self.trace.faithfulness_score,
                        "citation_coverage": self.trace.citation_coverage,
                        "failure_category": self.trace.failure_category.value
                    }
                )
                for s in self.trace.spans:
                    lf_trace.span(
                        id=s.span_id,
                        name=s.name,
                        start_time=s.start_time,
                        end_time=s.end_time,
                        input=s.inputs,
                        output=s.outputs,
                        level="ERROR" if s.status == SpanStatus.ERROR else "DEFAULT",
                        status_message=s.error_message
                    )
            except Exception:
                pass


class Tracer:
    """Unified tracer interface for starting RAG trace contexts."""

    @staticmethod
    def start_trace(
        query: str,
        prompt_version: str = "answer_v2",
        model: str = "gpt-4o-mini",
        session_id: Optional[str] = None
    ) -> ActiveTraceContext:
        return ActiveTraceContext(
            user_query=query,
            prompt_version=prompt_version,
            model=model,
            session_id=session_id
        )

    @staticmethod
    @contextmanager
    def span(
        ctx: ActiveTraceContext,
        name: str,
        span_type: SpanType,
        inputs: Optional[Dict[str, Any]] = None,
        attributes: Optional[Dict[str, Any]] = None
    ) -> Generator[Span, None, None]:
        span = ctx.start_span(name, span_type, inputs, attributes)
        try:
            yield span
            if span in ctx.span_stack:
                ctx.end_span(status=SpanStatus.SUCCESS)
        except Exception as ex:
            error_cat = FailureCategory.APPLICATION_ERROR
            if span_type == SpanType.RETRIEVAL:
                error_cat = FailureCategory.RETRIEVAL_EMPTY
            elif span_type == SpanType.RERANKING:
                error_cat = FailureCategory.RERANKER_ERROR
            elif span_type == SpanType.LLM_GENERATION:
                error_cat = FailureCategory.LLM_ERROR

            ctx.end_span(
                status=SpanStatus.ERROR,
                error_category=error_cat,
                error_message=str(ex)
            )
            raise


tracer = Tracer()
