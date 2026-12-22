
import json
from collections import Counter
from pathlib import Path

from researchpilot.datasets.qasper import load_qasper_dataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_DIR = PROJECT_ROOT / "data/evaluation/qasper/train_100"

RESULT_FILES = {
    "dense": DATASET_DIR / "dense_results.json",
    "bm25": DATASET_DIR / "sparse_results.json",
    "hybrid": DATASET_DIR / "hybrid_results.json",
}

OUTPUT_PATH = DATASET_DIR / "error_analysis.json"

TOP_N = 10
TEXT_LIMIT = 500


def load_results() -> dict:
    results = {}

    for method, path in RESULT_FILES.items():
        if not path.exists():
            raise FileNotFoundError(
                f"Results file not found: {path}"
            )

        with path.open("r", encoding="utf-8") as file:
            results[method] = json.load(file)

    return results


def validate_results(results: dict) -> None:
    query_sets = {}

    for method, result in results.items():
        query_ids = {
            item["query_id"]
            for item in result["per_query"]
        }

        if len(query_ids) != len(result["per_query"]):
            raise ValueError(
                f"Duplicate query IDs in {method} results"
            )

        query_sets[method] = query_ids

    reference_ids = query_sets["dense"]

    for method, query_ids in query_sets.items():
        if query_ids != reference_ids:
            raise ValueError(
                f"Query IDs differ between dense and {method}"
            )


def build_result_maps(results: dict) -> dict:
    return {
        method: {
            item["query_id"]: item
            for item in result["per_query"]
        }
        for method, result in results.items()
    }


def get_relevant_ranks(
    retrieved_ids: list[str],
    relevant_ids: list[str],
) -> dict[str, int | None]:
    ranks = {}

    for relevant_id in relevant_ids:
        try:
            ranks[relevant_id] = retrieved_ids.index(relevant_id) + 1
        except ValueError:
            ranks[relevant_id] = None

    return ranks


def build_query_analysis(
    query_id: str,
    result_maps: dict,
    chunks_by_id: dict,
) -> dict:
    dense = result_maps["dense"][query_id]
    bm25 = result_maps["bm25"][query_id]
    hybrid = result_maps["hybrid"][query_id]

    relevant_ids = hybrid["relevant_chunks"]

    if (
        dense["relevant_chunks"] != relevant_ids
        or bm25["relevant_chunks"] != relevant_ids
    ):
        raise ValueError(
            f"Relevant chunks differ for query {query_id}"
        )

    dense_recall = dense["metrics"]["recall@5"]
    bm25_recall = bm25["metrics"]["recall@5"]
    hybrid_recall = hybrid["metrics"]["recall@5"]

    dense_ranks = get_relevant_ranks(
        dense["retrieved_chunks"],
        relevant_ids,
    )

    bm25_ranks = get_relevant_ranks(
        bm25["retrieved_chunks"],
        relevant_ids,
    )

    hybrid_ranks = get_relevant_ranks(
        hybrid["retrieved_chunks"],
        relevant_ids,
    )

    relevant_details = []

    for chunk_id in relevant_ids:
        chunk = chunks_by_id[chunk_id]

        relevant_details.append(
            {
                "chunk_id": chunk_id,
                "text": chunk.text[:TEXT_LIMIT],
                "dense_rank": dense_ranks[chunk_id],
                "bm25_rank": bm25_ranks[chunk_id],
                "hybrid_rank": hybrid_ranks[chunk_id],
            }
        )

    hybrid_retrieved_details = []

    for rank, chunk_id in enumerate(
        hybrid["retrieved_chunks"][:5],
        start=1,
    ):
        chunk = chunks_by_id[chunk_id]

        hybrid_retrieved_details.append(
            {
                "rank": rank,
                "chunk_id": chunk_id,
                "is_relevant": chunk_id in relevant_ids,
                "text": chunk.text[:TEXT_LIMIT],
            }
        )

    return {
        "query_id": query_id,
        "paper_id": hybrid["paper_id"],
        "question": hybrid["question"],
        "relevant_chunk_count": len(relevant_ids),
        "recall_at_5": {
            "dense": dense_recall,
            "bm25": bm25_recall,
            "hybrid": hybrid_recall,
        },
        "mrr_at_5": {
            "dense": dense["metrics"]["mrr@5"],
            "bm25": bm25["metrics"]["mrr@5"],
            "hybrid": hybrid["metrics"]["mrr@5"],
        },
        "hybrid_recall_delta_vs_dense": (
            hybrid_recall - dense_recall
        ),
        "hybrid_recall_delta_vs_bm25": (
            hybrid_recall - bm25_recall
        ),
        "relevant_chunks": relevant_details,
        "hybrid_top_5": hybrid_retrieved_details,
    }


def calculate_win_counts(
    analyses: list[dict],
) -> dict:
    methods = ["dense", "bm25", "hybrid"]

    counts = Counter()

    for analysis in analyses:
        scores = analysis["recall_at_5"]
        best_score = max(scores.values())

        winners = [
            method
            for method in methods
            if scores[method] == best_score
        ]

        if len(winners) == 1:
            counts[winners[0]] += 1
        else:
            counts["tie"] += 1

    return {
        "dense": counts["dense"],
        "bm25": counts["bm25"],
        "hybrid": counts["hybrid"],
        "ties": counts["tie"],
    }


def main() -> None:
    print("===== Loading QASPER dataset =====")

    dataset = load_qasper_dataset(DATASET_DIR)

    chunks_by_id = {
        chunk.chunk_id: chunk
        for chunk in dataset.chunks
    }

    print(f"Loaded {len(chunks_by_id)} chunks")

    print("\n===== Loading retrieval results =====")

    results = load_results()
    validate_results(results)

    result_maps = build_result_maps(results)

    query_ids = list(result_maps["hybrid"])

    analyses = [
        build_query_analysis(
            query_id,
            result_maps,
            chunks_by_id,
        )
        for query_id in query_ids
    ]

    # Compare winners
    win_counts = calculate_win_counts(analyses)

    # Identify hybrid improvements and regressions
    hybrid_best = [
        item
        for item in analyses
        if (
            item["hybrid_recall_delta_vs_dense"] > 0
            and item["hybrid_recall_delta_vs_bm25"] > 0
        )
    ]

    hybrid_worse = [
        item
        for item in analyses
        if (
            item["hybrid_recall_delta_vs_dense"] < 0
            or item["hybrid_recall_delta_vs_bm25"] < 0
        )
    ]

    hybrid_misses = [
        item
        for item in analyses
        if item["recall_at_5"]["hybrid"] < 1.0
    ]

    hybrid_complete = [
        item
        for item in analyses
        if item["recall_at_5"]["hybrid"] == 1.0
    ]

    hybrid_best.sort(
        key=lambda item: (
            item["hybrid_recall_delta_vs_dense"]
            + item["hybrid_recall_delta_vs_bm25"]
        ),
        reverse=True,
    )

    hybrid_misses.sort(
        key=lambda item: (
            item["recall_at_5"]["hybrid"],
            item["mrr_at_5"]["hybrid"],
        ),
    )

    # Summary
    summary = {
        "total_queries": len(analyses),
        "recall_at_5_wins": win_counts,
        "hybrid_better_than_both": len(hybrid_best),
        "hybrid_worse_than_at_least_one": len(hybrid_worse),
        "hybrid_recall_at_5_complete": len(hybrid_complete),
        "hybrid_recall_at_5_incomplete": len(hybrid_misses),
    }

    output = {
        "dataset": "qasper",
        "dataset_split": DATASET_DIR.name,
        "paper_filtering": "oracle",
        "summary": summary,
        "hybrid_best_queries": hybrid_best[:TOP_N],
        "hybrid_failure_queries": hybrid_misses[:TOP_N],
        "all_queries": analyses,
    }

    with OUTPUT_PATH.open("w", encoding="utf-8") as file:
        json.dump(output, file, indent=2)

    # Print results
    print("\n===== Recall@5 Win Counts =====")

    for method, count in win_counts.items():
        print(f"{method}: {count}")

    print("\n===== Hybrid Comparison =====")
    print(f"Better than both: {len(hybrid_best)}")
    print(f"Worse than at least one: {len(hybrid_worse)}")
    print(f"Complete Recall@5: {len(hybrid_complete)}")
    print(f"Incomplete Recall@5: {len(hybrid_misses)}")

    print("\n===== Worst Hybrid Queries =====")

    for index, item in enumerate(hybrid_misses[:TOP_N], start=1):
        print(f"\n{index}. {item['question']}")
        print(f"Query ID: {item['query_id']}")
        print(f"Relevant chunks: {item['relevant_chunk_count']}")

        print("Recall@5:")
        for method, score in item["recall_at_5"].items():
            print(f"  {method}: {score:.4f}")

        print("Relevant chunk ranks:")

        for chunk in item["relevant_chunks"]:
            print(
                f"  {chunk['chunk_id']}: "
                f"Dense={chunk['dense_rank']}, "
                f"BM25={chunk['bm25_rank']}, "
                f"Hybrid={chunk['hybrid_rank']}"
            )

    print(f"\nFull analysis saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
