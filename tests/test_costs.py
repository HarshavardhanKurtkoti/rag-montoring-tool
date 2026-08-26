import pytest
from app.observability.costs import CostCalculator


def test_token_counter():
    calc = CostCalculator()
    text = "Retrieval-Augmented Generation provides external context to LLMs."
    tokens = calc.count_tokens(text, model="gpt-4o-mini")
    assert tokens > 5


def test_cost_calculation():
    calc = CostCalculator()
    # 1000 prompt tokens + 1000 completion tokens for gpt-4o-mini
    # input: 0.00015, output: 0.00060 -> total: 0.00075
    cost = calc.calculate_cost("gpt-4o-mini", 1000, 1000)
    assert round(cost, 5) == 0.00075


def test_calculate_text_cost():
    calc = CostCalculator()
    p_tok, c_tok, tot_tok, cost = calc.calculate_text_cost(
        model="gpt-4o-mini",
        prompt_text="What is Python?",
        completion_text="Python is a popular programming language."
    )
    assert p_tok > 0
    assert c_tok > 0
    assert tot_tok == p_tok + c_tok
    assert cost > 0
