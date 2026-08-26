from __future__ import annotations
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field
import uuid


class SpanType(str, Enum):
    REQUEST = "REQUEST"
    RETRIEVAL = "RETRIEVAL"
    RERANKING = "RERANKING"
    PROMPT_CONSTRUCTION = "PROMPT_CONSTRUCTION"
    LLM_GENERATION = "LLM_GENERATION"
    EVALUATION = "EVALUATION"


class SpanStatus(str, Enum):
    SUCCESS = "SUCCESS"
    ERROR = "ERROR"


class FailureCategory(str, Enum):
    NONE = "NONE"
    RETRIEVAL_EMPTY = "RETRIEVAL_EMPTY"
    RERANKER_ERROR = "RERANKER_ERROR"
    LLM_TIMEOUT = "LLM_TIMEOUT"
    LLM_ERROR = "LLM_ERROR"
    UNFAITHFUL_ANSWER = "UNFAITHFUL_ANSWER"
    CITATION_MISSING = "CITATION_MISSING"
    APPLICATION_ERROR = "APPLICATION_ERROR"


class RetrievedChunk(BaseModel):
    chunk_id: str
    doc_id: str
    text: str
    score: float = 0.0
    dense_score: float = 0.0
    sparse_score: float = 0.0
    rrf_score: float = 0.0
    metadata: Dict[str, Any] = Field(default_factory=dict)


class RerankedChunk(BaseModel):
    chunk_id: str
    doc_id: str
    text: str
    initial_rank: int
    final_rank: int
    rerank_score: float
    metadata: Dict[str, Any] = Field(default_factory=dict)


class Span(BaseModel):
    span_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    trace_id: str
    parent_span_id: Optional[str] = None
    name: str
    span_type: SpanType
    start_time: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    end_time: Optional[str] = None
    duration_ms: float = 0.0
    status: SpanStatus = SpanStatus.SUCCESS
    error_category: FailureCategory = FailureCategory.NONE
    error_message: Optional[str] = None
    inputs: Dict[str, Any] = Field(default_factory=dict)
    outputs: Dict[str, Any] = Field(default_factory=dict)
    attributes: Dict[str, Any] = Field(default_factory=dict)


class TokenUsage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class StageLatency(BaseModel):
    total_ms: float = 0.0
    retrieval_ms: float = 0.0
    reranking_ms: float = 0.0
    prompt_ms: float = 0.0
    llm_ms: float = 0.0


class Trace(BaseModel):
    trace_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    session_id: Optional[str] = None
    user_query: str
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    duration_ms: float = 0.0
    status: SpanStatus = SpanStatus.SUCCESS
    prompt_version: str = "answer_v2"
    model: str = "gpt-4o-mini"
    tokens: TokenUsage = Field(default_factory=TokenUsage)
    cost_usd: float = 0.0
    stage_latency: StageLatency = Field(default_factory=StageLatency)
    retrieval_data: List[RetrievedChunk] = Field(default_factory=list)
    rerank_data: List[RerankedChunk] = Field(default_factory=list)
    system_prompt: str = ""
    prompt_text: str = ""
    generated_answer: str = ""
    citations: List[str] = Field(default_factory=list)
    citation_coverage: float = 1.0
    faithfulness_score: float = 1.0
    is_grounded: bool = True
    failure_category: FailureCategory = FailureCategory.NONE
    error_message: Optional[str] = None
    spans: List[Span] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class SystemMetricsSummary(BaseModel):
    total_requests: int = 0
    successful_requests: int = 0
    failed_requests: int = 0
    failure_rate: float = 0.0
    p50_latency_ms: float = 0.0
    p90_latency_ms: float = 0.0
    p95_latency_ms: float = 0.0
    p99_latency_ms: float = 0.0
    avg_latency_ms: float = 0.0
    total_tokens: int = 0
    avg_tokens_per_request: float = 0.0
    total_cost_usd: float = 0.0
    avg_cost_per_request: float = 0.0
    cost_per_1k_requests: float = 0.0
    avg_faithfulness: float = 0.0
    avg_citation_coverage: float = 0.0
    failure_breakdown: Dict[str, int] = Field(default_factory=dict)
    prompt_version_breakdown: Dict[str, int] = Field(default_factory=dict)


class EvaluationSampleResult(BaseModel):
    query_id: str
    query: str
    prompt_version: str
    model: str
    generated_answer: str
    expected_answer: Optional[str] = None
    faithfulness_score: float
    citation_coverage: float
    latency_ms: float
    cost_usd: float
    is_faithful: bool
    is_cited: bool
    is_grounded: bool
    status: str = "PASS"
    error_message: Optional[str] = None


class EvaluationResult(BaseModel):
    run_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    prompt_version: str
    model: str
    total_samples: int
    passed_samples: int
    failed_samples: int
    faithfulness_avg: float
    citation_coverage_avg: float
    p50_latency_ms: float
    p95_latency_ms: float
    avg_cost_per_query: float
    failure_rate: float
    is_passed: bool
    thresholds: Dict[str, float] = Field(default_factory=dict)
    failure_reasons: List[str] = Field(default_factory=list)
    sample_results: List[EvaluationSampleResult] = Field(default_factory=list)
