import os
import time
import logging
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

logger = logging.getLogger("rag.observability.tracing")


class LangfuseTelemetryExporter:
    """
    Production Langfuse observability exporter following Langfuse best practices.
    Provides automated distributed trace mapping, observation hierarchy (retriever, tool, generation),
    evaluation scores (faithfulness, citation coverage, grounding), and safe asynchronous flushing.
    """

    def __init__(self):
        self._client = None
        self._initialized = False

    def get_client(self):
        """Lazy load and cache Langfuse client with environment credentials."""
        if self._initialized:
            return self._client

        public_key = os.getenv("LANGFUSE_PUBLIC_KEY")
        secret_key = os.getenv("LANGFUSE_SECRET_KEY")
        host = os.getenv("LANGFUSE_BASE_URL") or os.getenv("LANGFUSE_HOST") or "https://cloud.langfuse.com"

        if public_key and secret_key:
            try:
                from langfuse import Langfuse
                self._client = Langfuse(
                    public_key=public_key,
                    secret_key=secret_key,
                    host=host
                )
                self._initialized = True
            except Exception as ex:
                logger.warning("Failed to initialize Langfuse client: %s", ex)
                self._client = None
                self._initialized = True
        else:
            self._client = None
            self._initialized = True

        return self._client

    def is_enabled(self) -> bool:
        """Check if Langfuse credentials are configured."""
        return self.get_client() is not None

    def export_trace(self, trace: Trace) -> None:
        """
        Export a completed RAG Trace to Langfuse with rich hierarchical observations and evaluation scores.
        """
        client = self.get_client()
        if not client:
            return

        try:
            env = os.getenv("ENVIRONMENT", "development")
            tags = [env, trace.prompt_version, trace.model]
            if trace.session_id:
                tags.append("session")

            # 1. Start root trace / chain observation
            with client.start_as_current_observation(
                name="rag_request",
                as_type="chain",
                input={"query": trace.user_query},
                metadata={
                    "trace_id": trace.trace_id,
                    "prompt_version": trace.prompt_version,
                    "model": trace.model,
                    "environment": env,
                    "failure_category": trace.failure_category.value,
                    "is_grounded": trace.is_grounded,
                    "duration_ms": trace.duration_ms,
                    "session_id": trace.session_id,
                    "citations": trace.citations,
                    **(trace.metadata or {})
                }
            ) as root_obs:

                # 2. Iterate through spans to construct nested observations
                for span in trace.spans:
                    level = "ERROR" if span.status == SpanStatus.ERROR else "DEFAULT"
                    
                    if span.span_type == SpanType.RETRIEVAL:
                        # Model retrieval operation as dedicated retriever observation
                        with client.start_as_current_observation(
                            name=span.name or "retrieval",
                            as_type="retriever",
                            input=span.inputs,
                            level=level,
                            status_message=span.error_message,
                            metadata={"duration_ms": span.duration_ms}
                        ) as ret_obs:
                            ret_obs.update(output=span.outputs)

                    elif span.span_type == SpanType.LLM_GENERATION:
                        # Model LLM generation with usage details, model params, and prompt/completion
                        with client.start_as_current_observation(
                            name=span.name or "llm_generation",
                            as_type="generation",
                            model=trace.model,
                            input=span.inputs or trace.prompt_text or trace.user_query,
                            level=level,
                            status_message=span.error_message,
                            model_parameters={"temperature": 0.1},
                            usage_details={
                                "input": trace.tokens.prompt_tokens,
                                "output": trace.tokens.completion_tokens,
                                "total": trace.tokens.total_tokens
                            },
                            cost_details={"total": trace.cost_usd},
                            metadata={"duration_ms": span.duration_ms}
                        ) as gen_obs:
                            gen_obs.update(output=span.outputs or trace.generated_answer)

                    elif span.span_type == SpanType.RERANKING:
                        # Model cross-encoder reranking as tool observation
                        with client.start_as_current_observation(
                            name=span.name or "cross_encoder_rerank",
                            as_type="tool",
                            input=span.inputs,
                            level=level,
                            status_message=span.error_message,
                            metadata={"duration_ms": span.duration_ms}
                        ) as tool_obs:
                            tool_obs.update(output=span.outputs)

                    else:
                        # General span (e.g. prompt construction, preprocessing)
                        with client.start_as_current_observation(
                            name=span.name or "pipeline_span",
                            as_type="span",
                            input=span.inputs,
                            level=level,
                            status_message=span.error_message,
                            metadata={"duration_ms": span.duration_ms}
                        ) as gen_span:
                            gen_span.update(output=span.outputs)

                # Set final root output
                current_trace_id = getattr(root_obs, "trace_id", None)
                root_obs.update(
                    output=trace.generated_answer,
                    level="ERROR" if trace.status == SpanStatus.ERROR else "DEFAULT",
                    status_message=trace.error_message
                )

            # 3. Create evaluation scores in Langfuse linked to trace
            if current_trace_id:
                client.create_score(
                    name="faithfulness",
                    value=float(trace.faithfulness_score),
                    trace_id=current_trace_id,
                    comment="Context entailment score calculated via RAG evaluator"
                )
                client.create_score(
                    name="citation_coverage",
                    value=float(trace.citation_coverage),
                    trace_id=current_trace_id,
                    comment="Percentage of sentences backed by inline document citations"
                )
                client.create_score(
                    name="is_grounded",
                    value=1.0 if trace.is_grounded else 0.0,
                    trace_id=current_trace_id,
                    comment="Binary grounding classification"
                )
                if trace.cost_usd > 0:
                    client.create_score(
                        name="cost_usd",
                        value=float(trace.cost_usd),
                        trace_id=current_trace_id,
                        comment="Calculated inference cost in USD"
                    )

            # 4. Flush trace data to Langfuse
            client.flush()

        except Exception as ex:
            logger.debug("Silently caught Langfuse export exception: %s", ex)

    def flush(self) -> None:
        """Flush pending Langfuse events."""
        client = self.get_client()
        if client:
            try:
                client.flush()
            except Exception:
                pass

    def shutdown(self) -> None:
        """Safely shut down Langfuse background threads."""
        client = self.get_client()
        if client:
            try:
                client.shutdown()
            except Exception:
                pass


langfuse_exporter = LangfuseTelemetryExporter()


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

        # Save to local SQLite store
        observability_store.save_trace(self.trace)

        # Export to Langfuse if enabled
        langfuse_exporter.export_trace(self.trace)

        return self.trace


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
