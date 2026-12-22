
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EVALUATION_DIR = PROJECT_ROOT / "data/evaluation/custom"

DENSE_PATH = EVALUATION_DIR / "dense_token_cleaned_results.json"
SPARSE_PATH = EVALUATION_DIR / "sparse_token_cleaned_results.json"
QRELS_PATH = EVALUATION_DIR / "qrels_token_cleaned.json"

OUTPUT_PATH = EVALUATION_DIR / "retriever_comparison_token_cleaned.json"

K = 5


def load_data():
    with DENSE_PATH.open(encoding="utf-8") as file:
        dense_results = json.load(file)

    with SPARSE_PATH.open(encoding="utf-8") as file:
        sparse_results = json.load(file)

    with QRELS_PATH.open(encoding="utf-8") as file:
        qrels = json.load(file)

    return dense_results, sparse_results, qrels


def compare_query(
    dense_result,
    sparse_result,
    relevant_ids,
    k,
):
    dense_top_k = set(dense_result["retrieved_chunks"][:k])

    sparse_top_k = set(sparse_result["retrieved_chunks"][:k])

    both = dense_top_k & sparse_top_k

    dense_only = dense_top_k - sparse_top_k

    sparse_only = sparse_top_k - dense_top_k

    union = dense_top_k | sparse_top_k

    missed_by_both = relevant_ids - union

    relevant_in_both = both & relevant_ids

    relevant_dense_only = dense_only & relevant_ids

    relevant_sparse_only = sparse_only & relevant_ids

    relevant_in_union = union & relevant_ids

    recall = (
        len(relevant_in_union) / len(relevant_ids)
        if relevant_ids
        else 0.0
    )

    return {
        "both": sorted(relevant_in_both),
        "dense_only": sorted(relevant_dense_only),
        "sparse_only": sorted(relevant_sparse_only),
        "missed_by_both": sorted(missed_by_both),
        "union_recall": recall,
    }


def compare_retrievers(
    dense_results,
    sparse_results,
    qrels,
):
    dense_by_id = {
        result["query_id"]: result
        for result in dense_results["per_query_results"]
    }

    sparse_by_id = {
        result["query_id"]: result
        for result in sparse_results["per_query_results"]
    }

    if set(dense_by_id) != set(sparse_by_id):
        raise ValueError("Dense and sparse query IDs do not match")

    if set(dense_by_id) != set(qrels):
        raise ValueError("Evaluation query IDs and qrels do not match")

    comparisons = []

    for query_id, relevant_list in qrels.items():
        relevant_ids = set(relevant_list)

        result = compare_query(
            dense_by_id[query_id],
            sparse_by_id[query_id],
            relevant_ids,
            K,
        )

        comparisons.append({
            "query_id": query_id,
            **result,
        })

    return comparisons


def calculate_summary(comparisons):
    total_queries = len(comparisons)

    if total_queries == 0:
        raise ValueError("No queries to compare")

    total_relevant = sum(
        len(result["both"])
        + len(result["dense_only"])
        + len(result["sparse_only"])
        + len(result["missed_by_both"])
        for result in comparisons
    )

    average_union_recall = sum(
        result["union_recall"]
        for result in comparisons
    ) / total_queries

    return {
        "total_queries": total_queries,
        "average_union_recall": average_union_recall,
        "total_relevant_chunks": total_relevant,
        "relevant_found_by_both": sum(
            len(result["both"])
            for result in comparisons
        ),
        "relevant_found_only_by_dense": sum(
            len(result["dense_only"])
            for result in comparisons
        ),
        "relevant_found_only_by_sparse": sum(
            len(result["sparse_only"])
            for result in comparisons
        ),
        "relevant_missed_by_both": sum(
            len(result["missed_by_both"])
            for result in comparisons
        ),
    }


def save_results(comparisons, summary):
    results = {
        "k": K,
        "retrievers": ["dense", "bm25"],
        "per_query_comparisons": comparisons,
        "summary": summary,
    }

    with OUTPUT_PATH.open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    print(f"\nResults saved to: {OUTPUT_PATH}")


def print_summary(summary):
    print("\n===== Retriever Comparison =====")

    print(f"Queries: {summary['total_queries']}")
    print(f"Top K: {K}")

    print(
        f"\nAverage union Recall@{K}: "
        f"{summary['average_union_recall']:.4f}"
    )

    print("\n===== Relevant Chunk Distribution =====")

    print(
        "Found by both: ",
        summary["relevant_found_by_both"],
    )

    print(
        "Found only by Dense: ",
        summary["relevant_found_only_by_dense"],
    )

    print(
        "Found only by BM25: ",
        summary["relevant_found_only_by_sparse"],
    )

    print(
        "Missed by both: ",
        summary["relevant_missed_by_both"],
    )


def main():
    dense_results, sparse_results, qrels = load_data()

    comparisons = compare_retrievers(
        dense_results,
        sparse_results,
        qrels,
    )

    summary = calculate_summary(comparisons)

    print_summary(summary)

    save_results(comparisons, summary)


if __name__ == "__main__":
    main()
