from math import log2


def recall_at_k(
    retrieved_ids: list[str],
    relevant_ids: set[str],
    k: int,
) -> float:
    if k <= 0:
        raise ValueError("k must be positive")

    if not relevant_ids:
        raise ValueError("relevant_ids cannot be empty")

    retrieved_top_k = retrieved_ids[:k]

    relevant_retrieved = set(retrieved_top_k) & relevant_ids

    return len(relevant_retrieved) / len(relevant_ids)


def precision_at_k(
    retrieved_ids: list[str],
    relevant_ids: set[str],
    k: int,
) -> float:
    if k <= 0:
        raise ValueError("k must be positive")

    if not relevant_ids:
        raise ValueError("relevant_ids cannot be empty")

    retrieved_top_k = retrieved_ids[:k]

    relevant_retrieved = set(retrieved_top_k) & relevant_ids

    return len(relevant_retrieved) / k


def mrr_at_k(
    retrieved_ids: list[str],
    relevant_ids: set[str],
    k: int,
) -> float:
    if k <= 0:
        raise ValueError("k must be positive")

    if not relevant_ids:
        raise ValueError("relevant_ids cannot be empty")

    retrieved_top_k = retrieved_ids[:k]

    for rank, chunk_id in enumerate(retrieved_top_k, start=1):
        if chunk_id in relevant_ids:
            return 1.0 / rank

    return 0.0


def ndcg_at_k(
    retrieved_ids: list[str],
    relevant_ids: set[str],
    k: int,
) -> float:
    if k <= 0:
        raise ValueError("k must be positive")

    if not relevant_ids:
        raise ValueError("relevant_ids cannot be empty")

    dcg = sum(
        1.0 / log2(rank + 1)
        for rank, chunk_id in enumerate(retrieved_ids[:k], start=1)
        if chunk_id in relevant_ids
    )

    ideal_relevant = min(len(relevant_ids), k)

    idcg = sum(
        1.0 / log2(rank + 1)
        for rank in range(1, ideal_relevant + 1)
    )

    return dcg / idcg if idcg else 0.0


def candidate_recall(
    candidate_ids: list[str],
    relevant_ids: set[str],
) -> float:
    if not relevant_ids:
        raise ValueError("relevant_ids cannot be empty")

    return len(set(candidate_ids) & relevant_ids) / len(relevant_ids)