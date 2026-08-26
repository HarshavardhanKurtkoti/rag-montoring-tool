import pytest
from app.observability.evaluator import RAGEvaluator


def test_claim_and_citation_extraction():
    evaluator = RAGEvaluator()
    text = "Python was released in 1991 [Doc: chunk_1]. It supports object-oriented programming [Doc: chunk_2]."
    
    claims = evaluator.extract_claims(text)
    assert len(claims) == 2
    assert "Python was released in 1991" in claims[0]

    citations = evaluator.extract_citations(text)
    assert "chunk_1" in citations
    assert "chunk_2" in citations


def test_faithfulness_evaluation_faithful_and_unfaithful():
    evaluator = RAGEvaluator()
    contexts = [
        "Python was created by Guido van Rossum and was first released on February 20, 1991."
    ]

    # Faithful answer
    score_f, audits_f = evaluator.evaluate_faithfulness(
        "Python was created by Guido van Rossum and released in 1991.",
        contexts
    )
    assert score_f >= 0.80

    # Unfaithful / hallucinated answer
    score_u, audits_u = evaluator.evaluate_faithfulness(
        "Python was created by Microsoft in 1982 in Redmond.",
        contexts
    )
    assert score_u < 0.50


def test_refusal_is_grounded():
    evaluator = RAGEvaluator()
    contexts = ["B-Trees are optimized for read-heavy operations."]
    
    refusal_answer = "Insufficient context to answer the question."
    score, audits = evaluator.evaluate_faithfulness(refusal_answer, contexts)
    assert score == 1.0
    assert evaluator.is_refusal(refusal_answer) is True
