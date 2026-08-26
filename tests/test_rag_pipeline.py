import pytest
from app.rag.pipeline import RAGPipeline


def test_rag_pipeline_execution_v2():
    pipeline = RAGPipeline()
    result = pipeline.run(
        query="When was Python first released and who created it?",
        prompt_version="answer_v2",
        model="gpt-4o-mini"
    )

    assert result["status"] == "SUCCESS"
    assert result["prompt_version"] == "answer_v2"
    assert result["faithfulness_score"] >= 0.85
    assert result["citation_coverage"] >= 0.80
    assert len(result["citations"]) > 0
    assert result["cost_usd"] > 0
    assert result["latency_ms"] > 0


def test_rag_pipeline_execution_degraded_v3():
    pipeline = RAGPipeline()
    result = pipeline.run(
        query="When was Python first released?",
        prompt_version="answer_v3",
        model="gpt-4o-mini"
    )

    # v3 produces hallucinations without citations
    assert result["prompt_version"] == "answer_v3"
    assert result["citation_coverage"] == 0.0
    assert result["faithfulness_score"] < 0.50
