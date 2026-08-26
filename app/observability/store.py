import os
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import List, Optional, Tuple, Dict, Any
import numpy as np

from app.observability.models import (
    Trace,
    Span,
    SpanStatus,
    FailureCategory,
    SystemMetricsSummary,
    EvaluationResult,
    EvaluationSampleResult,
)


class ObservabilityStore:
    """
    SQLite-backed storage engine for RAG Traces, Spans, Metrics, and Evaluation Runs.
    Designed for zero-dependency local operation and fast time-series aggregation.
    """

    def __init__(self, db_path: str = "data/observability.db"):
        self.db_path = db_path
        os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
        self._init_db()

    @contextmanager
    def _get_connection(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS traces (
                    trace_id TEXT PRIMARY KEY,
                    session_id TEXT,
                    user_query TEXT,
                    timestamp TEXT,
                    duration_ms REAL,
                    status TEXT,
                    prompt_version TEXT,
                    model TEXT,
                    prompt_tokens INTEGER,
                    completion_tokens INTEGER,
                    total_tokens INTEGER,
                    cost_usd REAL,
                    total_latency_ms REAL,
                    retrieval_latency_ms REAL,
                    reranking_latency_ms REAL,
                    prompt_latency_ms REAL,
                    llm_latency_ms REAL,
                    citation_coverage REAL,
                    faithfulness_score REAL,
                    is_grounded INTEGER,
                    failure_category TEXT,
                    error_message TEXT,
                    payload_json TEXT
                )
            """)

            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_traces_timestamp ON traces(timestamp);
            """)
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_traces_prompt_version ON traces(prompt_version);
            """)
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_traces_status ON traces(status);
            """)
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_traces_failure_category ON traces(failure_category);
            """)

            cursor.execute("""
                CREATE TABLE IF NOT EXISTS evaluation_runs (
                    run_id TEXT PRIMARY KEY,
                    timestamp TEXT,
                    prompt_version TEXT,
                    model TEXT,
                    total_samples INTEGER,
                    passed_samples INTEGER,
                    failed_samples INTEGER,
                    faithfulness_avg REAL,
                    citation_coverage_avg REAL,
                    p50_latency_ms REAL,
                    p95_latency_ms REAL,
                    avg_cost_per_query REAL,
                    failure_rate REAL,
                    is_passed INTEGER,
                    payload_json TEXT
                )
            """)

            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_eval_timestamp ON evaluation_runs(timestamp);
            """)
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_eval_prompt_version ON evaluation_runs(prompt_version);
            """)
            conn.commit()

    def save_trace(self, trace: Trace) -> None:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT OR REPLACE INTO traces (
                    trace_id, session_id, user_query, timestamp, duration_ms, status,
                    prompt_version, model, prompt_tokens, completion_tokens, total_tokens,
                    cost_usd, total_latency_ms, retrieval_latency_ms, reranking_latency_ms,
                    prompt_latency_ms, llm_latency_ms, citation_coverage, faithfulness_score,
                    is_grounded, failure_category, error_message, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                trace.trace_id,
                trace.session_id,
                trace.user_query,
                trace.timestamp,
                trace.duration_ms,
                trace.status.value,
                trace.prompt_version,
                trace.model,
                trace.tokens.prompt_tokens,
                trace.tokens.completion_tokens,
                trace.tokens.total_tokens,
                trace.cost_usd,
                trace.stage_latency.total_ms,
                trace.stage_latency.retrieval_ms,
                trace.stage_latency.reranking_ms,
                trace.stage_latency.prompt_ms,
                trace.stage_latency.llm_ms,
                trace.citation_coverage,
                trace.faithfulness_score,
                1 if trace.is_grounded else 0,
                trace.failure_category.value,
                trace.error_message,
                trace.model_dump_json()
            ))
            conn.commit()

    def get_trace(self, trace_id: str) -> Optional[Trace]:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT payload_json FROM traces WHERE trace_id = ?", (trace_id,))
            row = cursor.fetchone()
            if row and row["payload_json"]:
                return Trace.model_validate_json(row["payload_json"])
        return None

    def list_traces(
        self,
        limit: int = 50,
        offset: int = 0,
        prompt_version: Optional[str] = None,
        status: Optional[str] = None,
        failure_category: Optional[str] = None,
        search_query: Optional[str] = None,
        start_time: Optional[str] = None,
        end_time: Optional[str] = None
    ) -> Tuple[List[Trace], int]:
        query = "SELECT payload_json FROM traces WHERE 1=1"
        count_query = "SELECT COUNT(*) as cnt FROM traces WHERE 1=1"
        params: List[Any] = []

        if prompt_version:
            query += " AND prompt_version = ?"
            count_query += " AND prompt_version = ?"
            params.append(prompt_version)
        if status:
            query += " AND status = ?"
            count_query += " AND status = ?"
            params.append(status)
        if failure_category:
            query += " AND failure_category = ?"
            count_query += " AND failure_category = ?"
            params.append(failure_category)
        if search_query:
            query += " AND (user_query LIKE ? OR error_message LIKE ?)"
            count_query += " AND (user_query LIKE ? OR error_message LIKE ?)"
            params.extend([f"%{search_query}%", f"%{search_query}%"])
        if start_time:
            query += " AND timestamp >= ?"
            count_query += " AND timestamp >= ?"
            params.append(start_time)
        if end_time:
            query += " AND timestamp <= ?"
            count_query += " AND timestamp <= ?"
            params.append(end_time)

        query += " ORDER BY timestamp DESC LIMIT ? OFFSET ?"
        
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(count_query, params)
            total_count = cursor.fetchone()["cnt"]

            cursor.execute(query, params + [limit, offset])
            rows = cursor.fetchall()
            traces = [Trace.model_validate_json(row["payload_json"]) for row in rows]
            return traces, total_count

    def get_metrics_summary(
        self,
        start_time: Optional[str] = None,
        end_time: Optional[str] = None,
        prompt_version: Optional[str] = None
    ) -> SystemMetricsSummary:
        query = "SELECT * FROM traces WHERE 1=1"
        params: List[Any] = []

        if start_time:
            query += " AND timestamp >= ?"
            params.append(start_time)
        if end_time:
            query += " AND timestamp <= ?"
            params.append(end_time)
        if prompt_version:
            query += " AND prompt_version = ?"
            params.append(prompt_version)

        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(query, params)
            rows = cursor.fetchall()

        if not rows:
            return SystemMetricsSummary()

        latencies = [r["duration_ms"] for r in rows if r["duration_ms"] is not None]
        tokens = [r["total_tokens"] for r in rows if r["total_tokens"] is not None]
        costs = [r["cost_usd"] for r in rows if r["cost_usd"] is not None]
        faithfulness_scores = [r["faithfulness_score"] for r in rows if r["faithfulness_score"] is not None]
        citation_scores = [r["citation_coverage"] for r in rows if r["citation_coverage"] is not None]

        total_reqs = len(rows)
        failed_reqs = sum(1 for r in rows if r["status"] == SpanStatus.ERROR.value or r["failure_category"] != FailureCategory.NONE.value)
        successful_reqs = total_reqs - failed_reqs
        failure_rate = round(failed_reqs / total_reqs, 4) if total_reqs > 0 else 0.0

        p50 = float(np.percentile(latencies, 50)) if latencies else 0.0
        p90 = float(np.percentile(latencies, 90)) if latencies else 0.0
        p95 = float(np.percentile(latencies, 95)) if latencies else 0.0
        p99 = float(np.percentile(latencies, 99)) if latencies else 0.0
        avg_latency = float(np.mean(latencies)) if latencies else 0.0

        total_tok = sum(tokens)
        avg_tok = round(total_tok / total_reqs, 2) if total_reqs > 0 else 0.0

        total_cost = sum(costs)
        avg_cost = round(total_cost / total_reqs, 6) if total_reqs > 0 else 0.0
        cost_per_1k = round(avg_cost * 1000.0, 4)

        avg_faith = round(float(np.mean(faithfulness_scores)), 4) if faithfulness_scores else 0.0
        avg_cit = round(float(np.mean(citation_scores)), 4) if citation_scores else 0.0

        failure_breakdown: Dict[str, int] = {}
        for r in rows:
            cat = r["failure_category"]
            if cat and cat != FailureCategory.NONE.value:
                failure_breakdown[cat] = failure_breakdown.get(cat, 0) + 1

        prompt_version_breakdown: Dict[str, int] = {}
        for r in rows:
            pv = r["prompt_version"] or "unknown"
            prompt_version_breakdown[pv] = prompt_version_breakdown.get(pv, 0) + 1

        return SystemMetricsSummary(
            total_requests=total_reqs,
            successful_requests=successful_reqs,
            failed_requests=failed_reqs,
            failure_rate=failure_rate,
            p50_latency_ms=round(p50, 2),
            p90_latency_ms=round(p90, 2),
            p95_latency_ms=round(p95, 2),
            p99_latency_ms=round(p99, 2),
            avg_latency_ms=round(avg_latency, 2),
            total_tokens=total_tok,
            avg_tokens_per_request=avg_tok,
            total_cost_usd=round(total_cost, 6),
            avg_cost_per_request=avg_cost,
            cost_per_1k_requests=cost_per_1k,
            avg_faithfulness=avg_faith,
            avg_citation_coverage=avg_cit,
            failure_breakdown=failure_breakdown,
            prompt_version_breakdown=prompt_version_breakdown,
        )

    def get_historical_metrics(self, limit: int = 50) -> List[Dict[str, Any]]:
        """Group traces into chronological batches for time-series charts."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT 
                    substr(timestamp, 1, 13) as time_bucket,
                    COUNT(*) as total_requests,
                    SUM(CASE WHEN status = 'ERROR' OR failure_category != 'NONE' THEN 1 ELSE 0 END) as failures,
                    AVG(duration_ms) as avg_latency,
                    AVG(faithfulness_score) as avg_faithfulness,
                    AVG(citation_coverage) as avg_citation_coverage,
                    AVG(cost_usd) as avg_cost,
                    SUM(cost_usd) as total_cost,
                    AVG(total_tokens) as avg_tokens
                FROM traces
                GROUP BY time_bucket
                ORDER BY time_bucket ASC
                LIMIT ?
            """, (limit,))
            rows = cursor.fetchall()

        history = []
        for r in rows:
            tot = r["total_requests"]
            fails = r["failures"] or 0
            history.append({
                "time_bucket": r["time_bucket"] + ":00:00Z" if r["time_bucket"] else "N/A",
                "total_requests": tot,
                "failures": fails,
                "failure_rate": round(fails / tot, 4) if tot > 0 else 0.0,
                "avg_latency_ms": round(r["avg_latency"] or 0.0, 2),
                "avg_faithfulness": round(r["avg_faithfulness"] or 0.0, 4),
                "avg_citation_coverage": round(r["avg_citation_coverage"] or 0.0, 4),
                "avg_cost_usd": round(r["avg_cost"] or 0.0, 6),
                "total_cost_usd": round(r["total_cost"] or 0.0, 6),
                "avg_tokens": round(r["avg_tokens"] or 0.0, 1),
            })
        return history

    def save_evaluation_run(self, eval_result: EvaluationResult) -> None:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT OR REPLACE INTO evaluation_runs (
                    run_id, timestamp, prompt_version, model, total_samples, passed_samples,
                    failed_samples, faithfulness_avg, citation_coverage_avg, p50_latency_ms,
                    p95_latency_ms, avg_cost_per_query, failure_rate, is_passed, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                eval_result.run_id,
                eval_result.timestamp,
                eval_result.prompt_version,
                eval_result.model,
                eval_result.total_samples,
                eval_result.passed_samples,
                eval_result.failed_samples,
                eval_result.faithfulness_avg,
                eval_result.citation_coverage_avg,
                eval_result.p50_latency_ms,
                eval_result.p95_latency_ms,
                eval_result.avg_cost_per_query,
                eval_result.failure_rate,
                1 if eval_result.is_passed else 0,
                eval_result.model_dump_json()
            ))
            conn.commit()

    def list_evaluation_runs(self, limit: int = 20) -> List[EvaluationResult]:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT payload_json FROM evaluation_runs 
                ORDER BY timestamp DESC LIMIT ?
            """, (limit,))
            rows = cursor.fetchall()
            return [EvaluationResult.model_validate_json(r["payload_json"]) for r in rows]

    def get_degradation_analysis(
        self,
        baseline_version: str = "answer_v2",
        candidate_version: str = "answer_v3"
    ) -> Dict[str, Any]:
        """
        Compare two prompt versions / timeframes to identify root cause of quality drop.
        Solves: 'What happened when quality degraded?'
        """
        base_summary = self.get_metrics_summary(prompt_version=baseline_version)
        cand_summary = self.get_metrics_summary(prompt_version=candidate_version)

        faith_diff = round(cand_summary.avg_faithfulness - base_summary.avg_faithfulness, 4)
        cit_diff = round(cand_summary.avg_citation_coverage - base_summary.avg_citation_coverage, 4)
        p95_diff = round(cand_summary.p95_latency_ms - base_summary.p95_latency_ms, 2)
        cost_diff = round(cand_summary.avg_cost_per_request - base_summary.avg_cost_per_request, 6)

        reasons = []
        if faith_diff < -0.05:
            reasons.append(f"Faithfulness degraded by {abs(faith_diff)*100:.1f}% (from {base_summary.avg_faithfulness*100:.1f}% to {cand_summary.avg_faithfulness*100:.1f}%)")
        if cit_diff < -0.05:
            reasons.append(f"Citation coverage dropped by {abs(cit_diff)*100:.1f}% (from {base_summary.avg_citation_coverage*100:.1f}% to {cand_summary.avg_citation_coverage*100:.1f}%)")
        if p95_diff > 500:
            reasons.append(f"P95 latency increased by {p95_diff:.1f}ms")
        if cand_summary.failure_rate > base_summary.failure_rate + 0.02:
            reasons.append(f"Failure rate spiked from {base_summary.failure_rate*100:.1f}% to {cand_summary.failure_rate*100:.1f}%")

        return {
            "baseline": {
                "prompt_version": baseline_version,
                "summary": base_summary.model_dump()
            },
            "candidate": {
                "prompt_version": candidate_version,
                "summary": cand_summary.model_dump()
            },
            "deltas": {
                "faithfulness_diff": faith_diff,
                "citation_coverage_diff": cit_diff,
                "p95_latency_ms_diff": p95_diff,
                "cost_diff_usd": cost_diff,
                "failure_rate_diff": round(cand_summary.failure_rate - base_summary.failure_rate, 4),
            },
            "is_regression": len(reasons) > 0,
            "root_cause_findings": reasons or ["No significant regression detected between versions."],
        }


# Global store instance
observability_store = ObservabilityStore()
