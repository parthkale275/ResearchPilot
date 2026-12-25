
import pytest

from researchpilot.evaluation.aggregation import (
    calculate_averages,
    calculate_metrics,
)


def test_calculate_metrics():
    retrieved_ids = ["c1", "c2", "c3", "c4"]
    relevant_ids = {"c2", "c4"}

    metrics = calculate_metrics(
        retrieved_ids,
        relevant_ids,
        [1, 2, 3, 4],
        include_ndcg=True,
    )

    assert metrics == {
        "recall@1": 0.0,
        "precision@1": 0.0,
        "mrr@1": 0.0,
        "recall@2": 0.5,
        "precision@2": 0.5,
        "mrr@2": 0.5,
        "recall@3": 0.5,
        "precision@3": pytest.approx(1 / 3),
        "mrr@3": 0.5,
        "recall@4": 1.0,
        "precision@4": 0.5,
        "mrr@4": 0.5,
        "ndcg@1": 0.0,
        "ndcg@2": pytest.approx(0.3868528072),
        "ndcg@3": pytest.approx(0.3868528072),
        "ndcg@4": pytest.approx(0.6509209298),
    }


def test_calculate_averages():
    per_query_results = [
        {"metrics": {"recall@5": 0.5, "mrr@5": 1.0}},
        {"metrics": {"recall@5": 1.0, "mrr@5": 0.5}},
    ]

    averages = calculate_averages(per_query_results)

    assert averages == {
        "recall@5": 0.75,
        "mrr@5": 0.75,
    }


def test_calculate_averages_empty_results():
    with pytest.raises(ValueError, match="No query results"):
        calculate_averages([])
