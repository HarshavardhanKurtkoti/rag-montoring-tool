from typing import List, Dict, Any, Optional
import numpy as np


class MetricsEngine:
    """Core computational logic for RAG performance and quality metrics."""

    @staticmethod
    def calculate_percentiles(latencies_ms: List[float]) -> Dict[str, float]:
        if not latencies_ms:
            return {
                "p50": 0.0,
                "p90": 0.0,
                "p95": 0.0,
                "p99": 0.0,
                "avg": 0.0,
                "min": 0.0,
                "max": 0.0,
                "count": 0
            }

        arr = np.array(latencies_ms, dtype=float)
        return {
            "p50": round(float(np.percentile(arr, 50)), 2),
            "p90": round(float(np.percentile(arr, 90)), 2),
            "p95": round(float(np.percentile(arr, 95)), 2),
            "p99": round(float(np.percentile(arr, 99)), 2),
            "avg": round(float(np.mean(arr)), 2),
            "min": round(float(np.min(arr)), 2),
            "max": round(float(np.max(arr)), 2),
            "count": len(arr)
        }

    @staticmethod
    def calculate_citation_coverage(supported_answers: int, total_answers: int) -> float:
        if total_answers <= 0:
            return 0.0
        return round((supported_answers / total_answers) * 100.0, 2)

    @staticmethod
    def calculate_failure_rate(failed_requests: int, total_requests: int) -> float:
        if total_requests <= 0:
            return 0.0
        return round((failed_requests / total_requests) * 100.0, 2)

    @staticmethod
    def evaluate_regression(
        faithfulness: float,
        citation_coverage: float,
        p95_latency_ms: float,
        failure_rate: float,
        avg_cost_per_query: float,
        thresholds: Dict[str, float]
    ) -> Dict[str, Any]:
        """
        Check if current run satisfies the CI/CD quality thresholds.
        """
        min_faith = thresholds.get("min_faithfulness", 0.90)
        min_cit = thresholds.get("min_citation_coverage", 0.85)
        max_p95 = thresholds.get("max_p95_latency_ms", 3500.0)
        max_fail = thresholds.get("max_failure_rate", 0.05)
        max_cost = thresholds.get("max_avg_cost_per_query", 0.005)

        failures = []
        checks = {}

        # Faithfulness check
        faith_pass = faithfulness >= min_faith
        checks["faithfulness"] = {
            "expected": f">= {min_faith:.2f}",
            "actual": f"{faithfulness:.4f}",
            "status": "PASS" if faith_pass else "FAIL"
        }
        if not faith_pass:
            failures.append(f"Faithfulness regression: {faithfulness:.4f} < threshold {min_faith:.2f}")

        # Citation Coverage check
        cit_pass = citation_coverage >= min_cit
        checks["citation_coverage"] = {
            "expected": f">= {min_cit:.2f}",
            "actual": f"{citation_coverage:.4f}",
            "status": "PASS" if cit_pass else "FAIL"
        }
        if not cit_pass:
            failures.append(f"Citation coverage regression: {citation_coverage:.4f} < threshold {min_cit:.2f}")

        # P95 Latency check
        p95_pass = p95_latency_ms <= max_p95
        checks["p95_latency_ms"] = {
            "expected": f"<= {max_p95:.1f}ms",
            "actual": f"{p95_latency_ms:.1f}ms",
            "status": "PASS" if p95_pass else "FAIL"
        }
        if not p95_pass:
            failures.append(f"P95 latency regression: {p95_latency_ms:.1f}ms > threshold {max_p95:.1f}ms")

        # Failure Rate check
        fail_pass = failure_rate <= max_fail
        checks["failure_rate"] = {
            "expected": f"<= {max_fail*100:.1f}%",
            "actual": f"{failure_rate*100:.2f}%",
            "status": "PASS" if fail_pass else "FAIL"
        }
        if not fail_pass:
            failures.append(f"Failure rate exceeded: {failure_rate*100:.2f}% > threshold {max_fail*100:.1f}%")

        # Cost check
        cost_pass = avg_cost_per_query <= max_cost
        checks["cost_per_query"] = {
            "expected": f"<= ${max_cost:.6f}",
            "actual": f"${avg_cost_per_query:.6f}",
            "status": "PASS" if cost_pass else "FAIL"
        }
        if not cost_pass:
            failures.append(f"Average cost exceeded: ${avg_cost_per_query:.6f} > threshold ${max_cost:.6f}")

        is_passed = len(failures) == 0

        return {
            "is_passed": is_passed,
            "checks": checks,
            "failure_reasons": failures
        }


metrics_engine = MetricsEngine()
