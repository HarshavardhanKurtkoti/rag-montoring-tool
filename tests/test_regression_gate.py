import pytest
from evaluation.evaluate import run_evaluation


def test_regression_gate_passes_for_answer_v2():
    eval_result = run_evaluation(
        dataset_path="evaluation/dataset/golden_eval_dataset.json",
        prompt_version="answer_v2",
        thresholds_path="evaluation/thresholds.yaml",
        save_to_store=False
    )

    assert eval_result.is_passed is True
    assert eval_result.faithfulness_avg >= 0.90
    assert eval_result.citation_coverage_avg >= 0.85
    assert len(eval_result.failure_reasons) == 0


def test_regression_gate_fails_for_answer_v3():
    eval_result = run_evaluation(
        dataset_path="evaluation/dataset/golden_eval_dataset.json",
        prompt_version="answer_v3",
        thresholds_path="evaluation/thresholds.yaml",
        save_to_store=False
    )

    assert eval_result.is_passed is False
    assert len(eval_result.failure_reasons) > 0
    assert any("Faithfulness" in r for r in eval_result.failure_reasons)
