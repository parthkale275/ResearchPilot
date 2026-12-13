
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
