import pytest
from unittest.mock import patch, MagicMock
from fastapi.testclient import TestClient

from app.api.main import app
from app.rag.mnemora_client import MnemoraClient, MnemoraRemotePipeline
from app.observability.store import observability_store
from app.observability.models import SpanType, SpanStatus

client = TestClient(app)


def test_target_config_endpoint():
    res = client.get("/api/target-config")
    assert res.status_code == 200
    data = res.json()
    assert "target_name" in data
    assert "mnemora_api_url" in data
    assert data["target_name"] == "Mnemora Production RAG"


def test_mnemora_client_endpoint_resolution():
    c1 = MnemoraClient(base_url="http://localhost:8080/api/v1")
    assert c1._get_endpoint("query") == "http://localhost:8080/api/v1/query"
    assert c1._get_endpoint("health/services") == "http://localhost:8080/api/v1/health/services"

    c2 = MnemoraClient(base_url="http://localhost:8080")
    assert c2._get_endpoint("query") == "http://localhost:8080/api/v1/query"


@patch("requests.get")
def test_mnemora_client_health_probing(mock_get):
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "status": "success",
        "data": {
            "status": "operational",
            "uptime": "5h 12m",
            "environment": "Production",
            "server": {"name": "Mnemora RAG Engine", "database_type": "PostgreSQL"},
            "stats": {"documents_indexed": 15, "chunks_stored": 520, "tokens_total": 45000},
            "services": [
                {"id": 1, "service_name": "Qdrant Vector DB", "status": "healthy"},
                {"id": 2, "service_name": "BM25 Index", "status": "healthy"}
            ]
        }
    }
    mock_get.return_value = mock_resp

    mnemora_c = MnemoraClient(base_url="http://localhost:8080/api/v1")
    health = mnemora_c.check_health()

    assert health["status"] == "operational"
    assert health["environment"] == "Production"
    assert health["stats"]["documents_indexed"] == 15
    assert len(health["services"]) == 2


@patch.object(MnemoraClient, "inspect_retrieval")
@patch.object(MnemoraClient, "query")
def test_mnemora_remote_pipeline_tracing(mock_query, mock_inspect):
    mock_inspect.return_value = {
        "timings": {"vector_ms": 25.0, "bm25_ms": 8.0, "rrf_ms": 2.0, "reranker_ms": 45.0, "total_ms": 80.0},
        "strategies": {
            "vector": [{"chunk_id": "c1", "document": "doc1.md", "score": 95.0, "content": "Python was created by Guido van Rossum."}],
            "bm25": [{"chunk_id": "c1", "document": "doc1.md", "score": 90.0, "content": "Python was created by Guido van Rossum."}],
            "hybrid": [{"chunk_id": "c1", "document": "doc1.md", "score": 0.03, "content": "Python was created by Guido van Rossum."}],
            "reranked": [{"chunk_id": "c1", "document": "doc1.md", "score": 0.98, "content": "Python was created by Guido van Rossum."}]
        }
    }

    mock_query.return_value = {
        "answer": "Python was created by Guido van Rossum in 1991 [doc1.md:c1].",
        "citations": [{"document": "doc1.md", "chunk_id": "c1", "content": "Python was created by Guido van Rossum."}],
        "retrieval": {"vector_results": 5, "bm25_results": 5, "reranked_results": 3},
        "performance": {"retrieval_ms": 80.0, "generation_ms": 250.0, "total_ms": 330.0, "confidence_score": 98.0}
    }

    pipe = MnemoraRemotePipeline()
    result = pipe.run(
        query="Who created Python?",
        prompt_version="mnemora_prod_v1",
        model="groq-llama-3.3-70b"
    )

    assert result["status"] == "SUCCESS"
    assert "Python was created by Guido van Rossum" in result["answer"]
    assert result["faithfulness_score"] >= 0.8
    assert result["citation_coverage"] >= 0.7
    assert len(result["citations"]) >= 1

    # Verify trace persisted in store
    saved_trace = observability_store.get_trace(result["trace_id"])
    assert saved_trace is not None
    assert saved_trace.model == "groq-llama-3.3-70b"
    assert any(s.span_type == SpanType.RETRIEVAL for s in saved_trace.spans)
    assert any(s.span_type == SpanType.LLM_GENERATION for s in saved_trace.spans)


def test_telemetry_ingestion_api():
    payload = {
        "query": "What is Mnemora?",
        "answer": "Mnemora is a production-grade enterprise RAG system [mnemora_overview.md:chunk_0].",
        "citations": [
            {
                "document": "mnemora_overview.md",
                "chunk_id": "chunk_0",
                "content": "Mnemora is a production-grade enterprise RAG system."
            }
        ],
        "retrieval": {
            "vector_results": 5,
            "bm25_results": 5,
            "reranked_results": 3
        },
        "performance": {
            "retrieval_ms": 45.2,
            "generation_ms": 310.5,
            "total_ms": 355.7,
            "confidence_score": 95.0
        },
        "model": "groq-llama-3.3-70b",
        "prompt_version": "mnemora_prod_v1"
    }

    res = client.post("/api/telemetry", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "ingested"
    assert "trace_id" in data
    assert data["is_grounded"] is True
    assert data["faithfulness_score"] >= 0.8

    # Verify stored in SQLite
    trace = observability_store.get_trace(data["trace_id"])
    assert trace is not None
    assert trace.user_query == "What is Mnemora?"
    assert trace.tokens.total_tokens > 0
