import pytest
from app.observability.metrics import MetricsEngine


def test_percentile_calculation():
    engine = MetricsEngine()
    latencies = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0]
    percentiles = engine.calculate_percentiles(latencies)

    assert percentiles["count"] == 10
    assert percentiles["p50"] == 55.0
    assert percentiles["p90"] == 91.0
    assert percentiles["p95"] == 95.5
    assert percentiles["avg"] == 55.0


def test_citation_coverage_and_failure_rates():
    engine = MetricsEngine()
    cov = engine.calculate_citation_coverage(93, 100)
    assert cov == 93.0

    fail_rate = engine.calculate_failure_rate(3, 100)
    assert fail_rate == 3.0


def test_evaluate_regression_pass_and_fail():
    engine = MetricsEngine()
    thresholds = {
        "min_faithfulness": 0.90,
        "min_citation_coverage": 0.85,
        "max_p95_latency_ms": 3000.0,
        "max_failure_rate": 0.05,
        "max_avg_cost_per_query": 0.005,
    }

    # Passing case
    pass_res = engine.evaluate_regression(
        faithfulness=0.95,
        citation_coverage=0.92,
        p95_latency_ms=1200.0,
        failure_rate=0.01,
        avg_cost_per_query=0.0002,
        thresholds=thresholds
    )
    assert pass_res["is_passed"] is True
    assert len(pass_res["failure_reasons"]) == 0

    # Failing case (Faithfulness dropped)
    fail_res = engine.evaluate_regression(
        faithfulness=0.82,
        citation_coverage=0.92,
        p95_latency_ms=1200.0,
        failure_rate=0.01,
        avg_cost_per_query=0.0002,
        thresholds=thresholds
    )
    assert fail_res["is_passed"] is False
    assert any("Faithfulness" in r for r in fail_res["failure_reasons"])
