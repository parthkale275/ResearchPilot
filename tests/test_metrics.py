
import pytest

from researchpilot.evaluation.metrics import (
    candidate_recall,
    mrr_at_k,
    precision_at_k,
    recall_at_k,
)

# -------------------------
# Recall@K
# -------------------------

def test_recall_at_k_all_relevant_retrieved():
    retrieved = ["c1", "c2", "c3", "c4"]
    relevant = {"c1", "c3"}

    assert recall_at_k(retrieved, relevant, 3) == 1.0


def test_recall_at_k_some_relevant_retrieved():
    retrieved = ["c1", "c2", "c3", "c4"]
    relevant = {"c3", "c4"}

    assert recall_at_k(retrieved, relevant, 2) == 0.0


def test_recall_at_k_partial_relevant_retrieved():
    retrieved = ["c1", "c2", "c3"]
    relevant = {"c2", "c3", "c4"}

    assert recall_at_k(retrieved, relevant, 2) == pytest.approx(1 / 3)


def test_recall_at_k_no_relevant_retrieved():
    retrieved = ["c1", "c2", "c3"]
    relevant = {"c4", "c5"}

    assert recall_at_k(retrieved, relevant, 3) == 0.0


# -------------------------
# Precision@K
# -------------------------

def test_precision_at_k_all_relevant():
    retrieved = ["c1", "c2", "c3"]
    relevant = {"c1", "c2", "c3"}

    assert precision_at_k(retrieved, relevant, 3) == 1.0


def test_precision_at_k_partial_relevant():
    retrieved = ["c1", "c2", "c3", "c4"]
    relevant = {"c1", "c3"}

    assert precision_at_k(retrieved, relevant, 3) == pytest.approx(2 / 3)


def test_precision_at_k_no_relevant():
    retrieved = ["c1", "c2", "c3"]
    relevant = {"c4", "c5"}

    assert precision_at_k(retrieved, relevant, 3) == 0.0


def test_precision_at_k_fewer_results_than_k():
    retrieved = ["c1", "c2"]
    relevant = {"c1", "c2"}

    assert precision_at_k(retrieved, relevant, 5) == pytest.approx(2 / 5)


# -------------------------
# MRR@K
# -------------------------

def test_mrr_at_k_first_result_relevant():
    retrieved = ["c1", "c2", "c3"]
    relevant = {"c1", "c3"}

    assert mrr_at_k(retrieved, relevant, 3) == 1.0


def test_mrr_at_k_second_result_relevant():
    retrieved = ["c1", "c2", "c3"]
    relevant = {"c2", "c3"}

    assert mrr_at_k(retrieved, relevant, 3) == 0.5


def test_mrr_at_k_third_result_relevant():
    retrieved = ["c1", "c2", "c3"]
    relevant = {"c3"}

    assert mrr_at_k(retrieved, relevant, 3) == pytest.approx(1 / 3)


def test_mrr_at_k_no_relevant_result():
    retrieved = ["c1", "c2", "c3"]
    relevant = {"c4"}

    assert mrr_at_k(retrieved, relevant, 3) == 0.0


# -------------------------
# Input validation
# -------------------------

@pytest.mark.parametrize(
    "metric",
    [recall_at_k, precision_at_k, mrr_at_k],
)
def test_metrics_reject_non_positive_k(metric):
    with pytest.raises(ValueError):
        metric(["c1", "c2"], {"c1"}, 0)


@pytest.mark.parametrize(
    "metric",
    [recall_at_k, precision_at_k, mrr_at_k],
)
def test_metrics_reject_empty_relevant_ids(metric):
    with pytest.raises(ValueError):
        metric(["c1", "c2"], set(), 2)

# -------------------------
# Candidate Recall
# -------------------------


def test_candidate_recall_all_relevant_found():
    candidates = ["c1", "c2", "c3"]
    relevant = {"c1", "c3"}

    assert candidate_recall(candidates, relevant) == 1.0


def test_candidate_recall_partial():
    candidates = ["c1", "c2"]
    relevant = {"c2", "c3", "c4"}

    assert candidate_recall(candidates, relevant) == pytest.approx(1 / 3)


def test_candidate_recall_none_found():
    candidates = ["c1", "c2"]
    relevant = {"c3", "c4"}

    assert candidate_recall(candidates, relevant) == 0.0


def test_candidate_recall_rejects_empty_relevant_ids():
    with pytest.raises(ValueError, match="relevant_ids"):
        candidate_recall(["c1"], set())