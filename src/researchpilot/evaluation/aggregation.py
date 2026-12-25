from statistics import fmean

from researchpilot.evaluation.metrics import (
    mrr_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)


def calculate_metrics(
    retrieved_ids: list[str],
    relevant_ids: set[str],
    k_values: list[int],
    include_ndcg: bool = False,
) -> dict[str, float]:
    metrics = {}

    for k in k_values:
        metrics[f"recall@{k}"] = recall_at_k(
            retrieved_ids,
            relevant_ids,
            k,
        )

        metrics[f"precision@{k}"] = precision_at_k(
            retrieved_ids,
            relevant_ids,
            k,
        )

        metrics[f"mrr@{k}"] = mrr_at_k(
            retrieved_ids,
            relevant_ids,
            k,
        )

        if include_ndcg:
            metrics[f"ndcg@{k}"] = ndcg_at_k(
                retrieved_ids,
                relevant_ids,
                k,
            )

    return metrics


def calculate_averages(
    per_query_results: list[dict],
) -> dict[str, float]:
    if not per_query_results:
        raise ValueError("No query results available for evaluation")

    metric_names = set(per_query_results[0]["metrics"])

    for result in per_query_results[1:]:
        if set(result["metrics"]) != metric_names:
            raise ValueError("Inconsistent metric names across query results")

    return {
        metric: fmean(
            result["metrics"][metric]
            for result in per_query_results
        )
        for metric in metric_names
    }