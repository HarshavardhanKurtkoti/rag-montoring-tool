import sys
import os
import argparse
from typing import Dict, Any

# Ensure project root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from evaluation.evaluate import run_evaluation, load_thresholds


def format_gate_report(result: Any, thresholds: Dict[str, float], target: str = "simulator") -> str:
    """Format CI/CD console report showing pass/fail status for every quality metric."""
    lines = []
    lines.append("=" * 70)
    lines.append("           PRODUCTION RAG CI/CD QUALITY REGRESSION GATE           ")
    lines.append("=" * 70)
    lines.append(f"Target System  : {target.upper()}")
    lines.append(f"Prompt Version : {result.prompt_version}")
    lines.append(f"Model          : {result.model}")
    lines.append(f"Total Samples  : {result.total_samples}")
    lines.append(f"Passed Samples : {result.passed_samples} / {result.total_samples}")
    lines.append("-" * 70)
    lines.append(f"{'METRIC':<25} | {'EXPECTED':<12} | {'ACTUAL':<12} | {'STATUS':<8}")
    lines.append("-" * 70)

    # Faithfulness
    min_faith = thresholds.get("min_faithfulness", 0.90)
    faith_status = "PASS" if result.faithfulness_avg >= min_faith else "FAIL"
    lines.append(f"{'Faithfulness':<25} | {'>= ' + str(min_faith):<12} | {result.faithfulness_avg:.4f}       | {faith_status:<8}")

    # Citation Coverage
    min_cit = thresholds.get("min_citation_coverage", 0.85)
    cit_status = "PASS" if result.citation_coverage_avg >= min_cit else "FAIL"
    lines.append(f"{'Citation Coverage':<25} | {'>= ' + str(min_cit):<12} | {result.citation_coverage_avg:.4f}       | {cit_status:<8}")

    # P95 Latency
    max_p95 = thresholds.get("max_p95_latency_ms", 3500.0)
    p95_status = "PASS" if result.p95_latency_ms <= max_p95 else "FAIL"
    lines.append(f"{'P95 Latency (ms)':<25} | {'<= ' + str(max_p95):<12} | {result.p95_latency_ms:<12.1f} | {p95_status:<8}")

    # P50 Latency (info)
    lines.append(f"{'P50 Latency (ms)':<25} | {'info':<12} | {result.p50_latency_ms:<12.1f} | {'INFO':<8}")

    # Failure Rate
    max_fail = thresholds.get("max_failure_rate", 0.05)
    fail_status = "PASS" if result.failure_rate <= max_fail else "FAIL"
    lines.append(f"{'Failure Rate':<25} | {'<= ' + f'{max_fail*100:.1f}%':<12} | {f'{result.failure_rate*100:.2f}%':<12} | {fail_status:<8}")

    # Avg Cost
    max_cost = thresholds.get("max_avg_cost_per_query", 0.005)
    cost_status = "PASS" if result.avg_cost_per_query <= max_cost else "FAIL"
    lines.append(f"{'Avg Cost / Query':<25} | {'<= $' + str(max_cost):<12} | {'$' + f'{result.avg_cost_per_query:.6f}':<12} | {cost_status:<8}")

    lines.append("=" * 70)

    if result.is_passed:
        lines.append(">> OVERALL STATUS: [PASS] - All quality thresholds satisfied. Merge allowed.")
    else:
        lines.append(">> OVERALL STATUS: [FAIL] - QUALITY REGRESSION DETECTED!")
        lines.append(">> Root causes:")
        for r in result.failure_reasons:
            lines.append(f"   * {r}")
        lines.append(">> MERGE BLOCKED: Please revert or fix the prompt/pipeline changes.")
    lines.append("=" * 70)

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Run Production RAG CI Regression Gate")
    parser.add_argument("--target", default="simulator", choices=["simulator", "mnemora"], help="Evaluation target system")
    parser.add_argument("--mnemora-url", default=None, help="Base URL of Mnemora backend API (e.g. http://localhost:8080/api/v1)")
    parser.add_argument("--prompt-version", default="answer_v2", help="Prompt version to evaluate (e.g. answer_v1, answer_v2, answer_v3, mnemora_prod_v1)")
    parser.add_argument("--model", default="gpt-4o-mini", help="LLM model identifier")
    parser.add_argument("--dataset", default="evaluation/dataset/golden_eval_dataset.json", help="Path to golden evaluation dataset")
    parser.add_argument("--thresholds", default="evaluation/thresholds.yaml", help="Path to thresholds YAML file")

    args = parser.parse_args()

    thresholds = load_thresholds(args.thresholds)
    result = run_evaluation(
        dataset_path=args.dataset,
        prompt_version=args.prompt_version,
        model=args.model,
        target=args.target,
        mnemora_url=args.mnemora_url,
        thresholds_path=args.thresholds,
        save_to_store=True
    )

    report = format_gate_report(result, thresholds, target=args.target)
    print(report)

    if not result.is_passed:
        sys.exit(1)
    else:
        sys.exit(0)


if __name__ == "__main__":
    main()
