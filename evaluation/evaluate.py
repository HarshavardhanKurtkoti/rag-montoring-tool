import os
import json
import yaml
from typing import Dict, Any, List, Optional
import numpy as np

from app.observability.models import (
    EvaluationResult,
    EvaluationSampleResult,
)
from app.observability.store import observability_store
from app.observability.metrics import metrics_engine
from app.rag.pipeline import rag_pipeline
from app.rag.mnemora_client import MnemoraClient, MnemoraRemotePipeline


def load_dataset(dataset_path: str = "evaluation/dataset/golden_eval_dataset.json") -> List[Dict[str, Any]]:
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Evaluation dataset not found at: {dataset_path}")
    with open(dataset_path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_thresholds(thresholds_path: str = "evaluation/thresholds.yaml") -> Dict[str, float]:
    if not os.path.exists(thresholds_path):
        return {
            "min_faithfulness": 0.90,
            "min_citation_coverage": 0.85,
            "max_p95_latency_ms": 3500.0,
            "max_failure_rate": 0.05,
            "max_avg_cost_per_query": 0.005
        }
    with open(thresholds_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
        return data.get("evaluation", data)


def run_evaluation(
    dataset_path: str = "evaluation/dataset/golden_eval_dataset.json",
    prompt_version: str = "answer_v2",
    model: str = "gpt-4o-mini",
    target: str = "simulator",
    mnemora_url: Optional[str] = None,
    thresholds_path: str = "evaluation/thresholds.yaml",
    save_to_store: bool = True
) -> EvaluationResult:
    """
    Executes automated RAG evaluation over the golden evaluation dataset
    against either the local pipeline or the live remote Mnemora RAG system.
    """
    samples = load_dataset(dataset_path)
    thresholds = load_thresholds(thresholds_path)

    sample_results: List[EvaluationSampleResult] = []
    latencies: List[float] = []
    costs: List[float] = []
    faith_scores: List[float] = []
    citation_scores: List[float] = []
    failed_count = 0

    # Initialize target pipeline
    mnemora_pipe = None
    if target == "mnemora":
        mnemora_client = MnemoraClient(base_url=mnemora_url)
        mnemora_pipe = MnemoraRemotePipeline(client=mnemora_client)

    for item in samples:
        query_id = item.get("id", "sample")
        query = item.get("query", "")

        try:
            if target == "mnemora" and mnemora_pipe:
                res = mnemora_pipe.run(
                    query=query,
                    prompt_version=prompt_version,
                    model=model,
                    session_id=f"eval_mnemora_{prompt_version}"
                )
            else:
                res = rag_pipeline.run(
                    query=query,
                    prompt_version=prompt_version,
                    model=model,
                    session_id=f"eval_session_{prompt_version}"
                )

            faith = res["faithfulness_score"]
            cit_cov = res["citation_coverage"]
            lat = res["latency_ms"]
            cost = res["cost_usd"]
            status = res["status"]
            is_faithful = faith >= 0.80
            is_cited = cit_cov >= 0.70

            is_sample_passed = (status == "SUCCESS") and is_faithful and (is_cited or res.get("is_grounded", False))
            if not is_sample_passed:
                failed_count += 1

            faith_scores.append(faith)
            citation_scores.append(cit_cov)
            latencies.append(lat)
            costs.append(cost)

            sample_results.append(EvaluationSampleResult(
                query_id=query_id,
                query=query,
                prompt_version=prompt_version,
                model=model,
                generated_answer=res["answer"],
                faithfulness_score=faith,
                citation_coverage=cit_cov,
                latency_ms=lat,
                cost_usd=cost,
                is_faithful=is_faithful,
                is_cited=is_cited,
                is_grounded=res["is_grounded"],
                status="PASS" if is_sample_passed else "FAIL",
                error_message=res.get("error_message")
            ))
        except Exception as ex:
            failed_count += 1
            sample_results.append(EvaluationSampleResult(
                query_id=query_id,
                query=query,
                prompt_version=prompt_version,
                model=model,
                generated_answer="",
                faithfulness_score=0.0,
                citation_coverage=0.0,
                latency_ms=0.0,
                cost_usd=0.0,
                is_faithful=False,
                is_cited=False,
                is_grounded=False,
                status="ERROR",
                error_message=str(ex)
            ))

    total_samples = len(samples)
    passed_samples = total_samples - failed_count
    faith_avg = round(float(np.mean(faith_scores)), 4) if faith_scores else 0.0
    cit_avg = round(float(np.mean(citation_scores)), 4) if citation_scores else 0.0
    p50_lat = round(float(np.percentile(latencies, 50)), 2) if latencies else 0.0
    p95_lat = round(float(np.percentile(latencies, 95)), 2) if latencies else 0.0
    avg_cost = round(float(np.mean(costs)), 6) if costs else 0.0
    failure_rate = round(failed_count / total_samples, 4) if total_samples > 0 else 0.0

    regression_check = metrics_engine.evaluate_regression(
        faithfulness=faith_avg,
        citation_coverage=cit_avg,
        p95_latency_ms=p95_lat,
        failure_rate=failure_rate,
        avg_cost_per_query=avg_cost,
        thresholds=thresholds
    )

    eval_result = EvaluationResult(
        prompt_version=prompt_version,
        model=model,
        total_samples=total_samples,
        passed_samples=passed_samples,
        failed_samples=failed_count,
        faithfulness_avg=faith_avg,
        citation_coverage_avg=cit_avg,
        p50_latency_ms=p50_lat,
        p95_latency_ms=p95_lat,
        avg_cost_per_query=avg_cost,
        failure_rate=failure_rate,
        is_passed=regression_check["is_passed"],
        thresholds=thresholds,
        failure_reasons=regression_check["failure_reasons"],
        sample_results=sample_results
    )

    if save_to_store:
        observability_store.save_evaluation_run(eval_result)

    return eval_result


if __name__ == "__main__":
    result = run_evaluation()
    print(json.dumps(result.model_dump(), indent=2))
