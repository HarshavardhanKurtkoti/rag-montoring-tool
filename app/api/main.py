import os
import uuid
from datetime import datetime, timezone
from typing import Optional, List, Dict, Any
from fastapi import FastAPI, HTTPException, Query, Body, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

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
    SystemMetricsSummary,
    EvaluationResult,
)
from app.observability.store import observability_store
from app.observability.evaluator import rag_evaluator
from app.observability.costs import cost_calculator
from contextlib import asynccontextmanager
from app.observability.tracing import tracer, langfuse_exporter
from app.rag.pipeline import rag_pipeline
from app.rag.prompting import prompt_manager
from app.rag.mnemora_client import mnemora_client, mnemora_pipeline
from evaluation.evaluate import run_evaluation, load_thresholds


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield
    langfuse_exporter.flush()
    langfuse_exporter.shutdown()


app = FastAPI(
    title="Production RAG Monitoring & Observability Platform",
    version="1.1.0",
    description="Enterprise-grade observability, tracing, metrics, and CI regression gating for Mnemora RAG applications.",
    lifespan=lifespan
)

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Request schemas
class QueryRequest(BaseModel):
    query: str
    target: Optional[str] = "mnemora" # "mnemora" | "simulator"
    prompt_version: Optional[str] = "mnemora_prod_v1"
    model: Optional[str] = "groq-llama-3.3-70b"
    session_id: Optional[str] = None
    temperature: float = 0.1


class EvaluateRequest(BaseModel):
    target: Optional[str] = "simulator" # "simulator" | "mnemora"
    prompt_version: str = "answer_v2"
    model: str = "gpt-4o-mini"
    dataset_path: Optional[str] = "evaluation/dataset/golden_eval_dataset.json"


class TelemetryCitation(BaseModel):
    document: Optional[str] = None
    chunk_id: Optional[str] = None
    page: Optional[int] = None
    content: Optional[str] = None


class TelemetryRetrievalStats(BaseModel):
    vector_results: Optional[int] = 0
    bm25_results: Optional[int] = 0
    reranked_results: Optional[int] = 0


class TelemetryPerformance(BaseModel):
    retrieval_ms: Optional[float] = 0.0
    generation_ms: Optional[float] = 0.0
    total_ms: Optional[float] = 0.0
    confidence_score: Optional[float] = 0.0


class TelemetryIngestPayload(BaseModel):
    query: str
    answer: str
    citations: Optional[List[TelemetryCitation]] = Field(default_factory=list)
    retrieval: Optional[TelemetryRetrievalStats] = Field(default_factory=TelemetryRetrievalStats)
    performance: Optional[TelemetryPerformance] = Field(default_factory=TelemetryPerformance)
    session_id: Optional[str] = None
    model: Optional[str] = "groq-llama-3.3-70b"
    prompt_version: Optional[str] = "mnemora_prod_v1"
    environment: Optional[str] = "Production"
    metadata: Optional[Dict[str, Any]] = Field(default_factory=dict)


@app.get("/health")
def health_check():
    return {"status": "healthy", "service": "rag-observability", "version": "1.1.0"}


@app.get("/api/target-config")
def get_target_config():
    """Get active monitoring target configuration for Mnemora and simulator."""
    return {
        "target_name": "Mnemora Production RAG",
        "mnemora_api_url": mnemora_client.base_url,
        "mnemora_live_url": "https://mnemora-rag.vercel.app",
        "monitoring_status": "active"
    }


@app.get("/api/mnemora/health")
def get_mnemora_health():
    """Probe Mnemora's live health, service topology, uptime, and stats."""
    return mnemora_client.check_health()


@app.post("/api/query")
def execute_query(req: QueryRequest):
    """Execute a RAG query against either the live Mnemora backend or local simulator with automated tracing."""
    try:
        if req.target == "mnemora":
            result = mnemora_pipeline.run(
                query=req.query,
                prompt_version=req.prompt_version or "mnemora_prod_v1",
                model=req.model or "groq-llama-3.3-70b",
                session_id=req.session_id,
                temperature=req.temperature
            )
            return result
        else:
            result = rag_pipeline.run(
                query=req.query,
                prompt_version=req.prompt_version or "answer_v2",
                model=req.model or "gpt-4o-mini",
                session_id=req.session_id,
                temperature=req.temperature
            )
            return result
    except Exception as ex:
        raise HTTPException(status_code=500, detail=str(ex))


@app.post("/api/telemetry")
@app.post("/api/traces/ingest")
def ingest_telemetry(payload: TelemetryIngestPayload):
    """
    Ingest live telemetry from Mnemora RAG (e.g. queries from mnemora-rag.vercel.app).
    Constructs a trace, evaluates grounding & citations, accounts for tokens/cost, and indexes metrics.
    """
    try:
        trace_id = str(uuid.uuid4())
        perf = payload.performance or TelemetryPerformance()
        total_ms = perf.total_ms or 0.0
        retrieval_ms = perf.retrieval_ms or 0.0
        generation_ms = perf.generation_ms or 0.0
        
        # Format citations
        formatted_citations = []
        retrieved_chunks = []
        for i, c in enumerate(payload.citations or []):
            doc_label = c.document or c.chunk_id or f"doc_{i}"
            chunk_label = c.chunk_id or ""
            formatted_citations.append(f"[{doc_label}:{chunk_label}]" if chunk_label else f"[{doc_label}]")
            retrieved_chunks.append(RetrievedChunk(
                chunk_id=c.chunk_id or f"chunk_{i}",
                doc_id=c.document or "doc",
                text=c.content or "",
                score=1.0
            ))
            
        reranked_chunks = [
            RerankedChunk(
                chunk_id=c.chunk_id,
                doc_id=c.doc_id,
                text=c.text,
                initial_rank=i + 1,
                final_rank=i + 1,
                rerank_score=1.0
            ) for i, c in enumerate(retrieved_chunks)
        ]

        # Evaluate Grounding & Faithfulness
        eval_result = rag_evaluator.evaluate_trace(
            query=payload.query,
            answer=payload.answer,
            retrieved_chunks=retrieved_chunks,
            reranked_chunks=reranked_chunks
        )

        # Estimate Token Usage & Cost
        prompt_tokens, comp_tokens, total_tokens, cost_usd = cost_calculator.calculate_text_cost(
            model=payload.model or "groq-llama-3.3-70b",
            prompt_text=payload.query,
            completion_text=payload.answer
        )

        failure_category = FailureCategory.NONE
        if not eval_result["is_grounded"] and not eval_result["is_refusal"]:
            if eval_result["faithfulness_score"] < 0.70:
                failure_category = FailureCategory.UNFAITHFUL_ANSWER
            elif eval_result["citation_coverage"] < 0.50:
                failure_category = FailureCategory.CITATION_MISSING

        # Construct Span for Retrieval
        span_ret = Span(
            trace_id=trace_id,
            name="mnemora_hybrid_retrieval",
            span_type=SpanType.RETRIEVAL,
            start_time=datetime.now(timezone.utc).isoformat(),
            duration_ms=retrieval_ms,
            inputs={"query": payload.query},
            outputs={
                "retrieval_stats": payload.retrieval.model_dump() if payload.retrieval else {},
                "chunks_count": len(retrieved_chunks)
            }
        )

        # Construct Span for Generation
        span_gen = Span(
            trace_id=trace_id,
            name="mnemora_llm_generation",
            span_type=SpanType.LLM_GENERATION,
            start_time=datetime.now(timezone.utc).isoformat(),
            duration_ms=generation_ms,
            inputs={"model": payload.model},
            outputs={"answer_preview": payload.answer[:120]}
        )

        trace = Trace(
            trace_id=trace_id,
            session_id=payload.session_id,
            user_query=payload.query,
            timestamp=datetime.now(timezone.utc).isoformat(),
            duration_ms=total_ms,
            status=SpanStatus.SUCCESS,
            prompt_version=payload.prompt_version or "mnemora_prod_v1",
            model=payload.model or "groq-llama-3.3-70b",
            tokens=TokenUsage(prompt_tokens=prompt_tokens, completion_tokens=comp_tokens, total_tokens=total_tokens),
            cost_usd=cost_usd,
            stage_latency=StageLatency(
                total_ms=total_ms,
                retrieval_ms=retrieval_ms,
                reranking_ms=0.0,
                prompt_ms=0.0,
                llm_ms=generation_ms
            ),
            retrieval_data=retrieved_chunks,
            rerank_data=reranked_chunks,
            generated_answer=payload.answer,
            citations=formatted_citations,
            citation_coverage=eval_result["citation_coverage"],
            faithfulness_score=eval_result["faithfulness_score"],
            is_grounded=eval_result["is_grounded"],
            failure_category=failure_category,
            spans=[span_ret, span_gen],
            metadata=payload.metadata or {}
        )

        observability_store.save_trace(trace)
        langfuse_exporter.export_trace(trace)

        return {
            "status": "ingested",
            "trace_id": trace_id,
            "faithfulness_score": trace.faithfulness_score,
            "citation_coverage": trace.citation_coverage,
            "is_grounded": trace.is_grounded
        }
    except Exception as ex:
        raise HTTPException(status_code=500, detail=f"Failed to ingest telemetry: {str(ex)}")


@app.get("/api/traces")
def get_traces(
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    prompt_version: Optional[str] = None,
    status: Optional[str] = None,
    failure_category: Optional[str] = None,
    search: Optional[str] = None,
    start_time: Optional[str] = None,
    end_time: Optional[str] = None,
):
    """List traces with filtering, search, and pagination."""
    traces, total = observability_store.list_traces(
        limit=limit,
        offset=offset,
        prompt_version=prompt_version,
        status=status,
        failure_category=failure_category,
        search_query=search,
        start_time=start_time,
        end_time=end_time
    )
    return {
        "total": total,
        "limit": limit,
        "offset": offset,
        "traces": traces
    }


@app.get("/api/traces/{trace_id}")
def get_trace_detail(trace_id: str):
    """Get full details and execution waterfall for a specific trace ID."""
    trace = observability_store.get_trace(trace_id)
    if not trace:
        raise HTTPException(status_code=404, detail=f"Trace with ID '{trace_id}' not found.")
    return trace


@app.get("/api/metrics")
def get_system_metrics(
    prompt_version: Optional[str] = None,
    start_time: Optional[str] = None,
    end_time: Optional[str] = None
):
    """Get real-time operational and quality metrics summary (P50/P95, faithfulness, costs, errors)."""
    return observability_store.get_metrics_summary(
        prompt_version=prompt_version,
        start_time=start_time,
        end_time=end_time
    )


@app.get("/api/metrics/historical")
def get_historical_metrics(limit: int = Query(50, ge=1, le=200)):
    """Get chronological time-bucketed metrics for trend charts."""
    return observability_store.get_historical_metrics(limit=limit)


@app.post("/api/evaluate")
def trigger_evaluation(req: EvaluateRequest):
    """Run automated evaluation on the golden dataset and check regression thresholds."""
    result = run_evaluation(
        dataset_path=req.dataset_path or "evaluation/dataset/golden_eval_dataset.json",
        prompt_version=req.prompt_version,
        model=req.model,
        target=req.target or "simulator",
        save_to_store=True
    )
    return result


@app.get("/api/evaluations")
def list_evaluations(limit: int = Query(20, ge=1, le=100)):
    """List past CI/CD evaluation runs."""
    return observability_store.list_evaluation_runs(limit=limit)


@app.get("/api/degradation-analysis")
def get_degradation_analysis(
    baseline_version: str = "answer_v2",
    candidate_version: str = "answer_v3"
):
    """
    Root-cause analysis comparing baseline vs candidate version or degradation period.
    Solves the 'What happened when quality degraded last Tuesday?' scenario.
    """
    return observability_store.get_degradation_analysis(
        baseline_version=baseline_version,
        candidate_version=candidate_version
    )


@app.get("/api/prompts")
def list_prompts():
    """List all available prompt versions and templates."""
    versions = prompt_manager.list_available_versions()
    prompts_data = {v: prompt_manager.get_prompt_version(v) for v in versions}
    return {"available_versions": versions, "prompts": prompts_data}


# Static files and dashboard serving
dashboard_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "dashboard", "static")
if os.path.exists(dashboard_dir):
    app.mount("/static", StaticFiles(directory=dashboard_dir), name="static")

    @app.get("/favicon.ico")
    @app.get("/favicon.svg")
    def serve_favicon():
        favicon_path = os.path.join(dashboard_dir, "favicon.svg")
        if os.path.exists(favicon_path):
            return FileResponse(favicon_path, media_type="image/svg+xml")
        return JSONResponse({"status": "not found"}, status_code=404)

    @app.get("/dashboard")
    @app.get("/dashboard/")
    def serve_dashboard():
        return FileResponse(os.path.join(dashboard_dir, "index.html"))

    @app.get("/")
    def root_redirect():
        return FileResponse(os.path.join(dashboard_dir, "index.html"))
