
import json
from collections import Counter
from pathlib import Path

from researchpilot.evaluation.metrics import candidate_recall

BASE_DIR = Path("data/evaluation/qasper/train_100")

CANDIDATES_PATH = BASE_DIR / "global_candidates.json"
FULL_RESULTS_PATH = BASE_DIR / "global_retrieval_results.json"
OUTPUT_PATH = BASE_DIR / "reranking_failure_analysis.json"


def load_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def get_relevant_ids(result: dict) -> set[str]:
    return set(result["relevant_chunks"])


def get_retrieved_ids(result: dict) -> set[str]:
    return set(result["retrieved_chunks"])


def calculate_recall(relevant: set[str], retrieved: list[str]) -> float:
    if not relevant:
        return 0.0

    return candidate_recall(retrieved, relevant)


def calculate_mrr(relevant: set[str], retrieved: list[str]) -> float:
    for rank, chunk_id in enumerate(retrieved, start=1):
        if chunk_id in relevant:
            return 1.0 / rank

    return 0.0


def calculate_ndcg(relevant: set[str], retrieved: list[str]) -> float:
    dcg = sum(
        1.0 / __import__("math").log2(rank + 1)
        for rank, chunk_id in enumerate(retrieved, start=1)
        if chunk_id in relevant
    )

    ideal_count = min(len(relevant), len(retrieved))

    if ideal_count == 0:
        return 0.0

    idcg = sum(
        1.0 / __import__("math").log2(rank + 1)
        for rank in range(1, ideal_count + 1)
    )

    return dcg / idcg


def index_results(results: list[dict]) -> dict[str, dict]:
    return {result["query_id"]: result for result in results}


def analyze_method(
    method: str,
    candidate_records: list[dict],
    baseline_results: list[dict],
    reranked_results: list[dict],
) -> dict:
    candidate_map = {
        record["query_id"]: record[method]
        for record in candidate_records
    }

    baseline_map = index_results(baseline_results)
    reranked_map = index_results(reranked_results)

    categories = Counter()
    per_query = []

    for query_id, baseline in baseline_map.items():
        reranked = reranked_map[query_id]
        candidates = candidate_map[query_id]

        relevant = get_relevant_ids(baseline)
        candidate_ids = [item["chunk_id"] for item in candidates]
        baseline_ids = baseline["retrieved_chunks"]
        reranked_ids = reranked["retrieved_chunks"]

        candidate_relevant = relevant & set(candidate_ids)
        baseline_relevant = relevant & set(baseline_ids)
        reranked_relevant = relevant & set(reranked_ids)

        candidate_recall = calculate_recall(relevant, candidate_ids)
        baseline_recall = calculate_recall(relevant, baseline_ids)
        reranked_recall = calculate_recall(relevant, reranked_ids)

        if not candidate_relevant:
            category = "candidate_miss"
        elif not baseline_relevant and reranked_relevant:
            category = "reranker_recovery"
        elif baseline_relevant and not reranked_relevant:
            category = "reranker_regression"
        elif baseline_relevant and reranked_relevant:
            category = "reranker_preservation"
        else:
            category = "reranker_failed_to_retrieve"

        categories[category] += 1

        per_query.append(
            {
                "query_id": query_id,
                "paper_id": baseline["paper_id"],
                "question": baseline["question"],
                "category": category,
                "candidate_recall_at_20": candidate_recall,
                "baseline_recall_at_10": baseline_recall,
                "reranked_recall_at_10": reranked_recall,
                "recall_change": reranked_recall - baseline_recall,
                "mrr_change": (
                    calculate_mrr(relevant, reranked_ids)
                    - calculate_mrr(relevant, baseline_ids)
                ),
                "ndcg_change": (
                    calculate_ndcg(relevant, reranked_ids)
                    - calculate_ndcg(relevant, baseline_ids)
                ),
                "candidate_relevant_chunks": sorted(candidate_relevant),
                "baseline_relevant_chunks": sorted(baseline_relevant),
                "reranked_relevant_chunks": sorted(reranked_relevant),
                "lost_relevant_chunks": sorted(
                    baseline_relevant - reranked_relevant
                ),
                "recovered_relevant_chunks": sorted(
                    reranked_relevant - baseline_relevant
                ),
            }
        )

    count = len(per_query)

    def average(field: str) -> float:
        return (
            sum(item[field] for item in per_query) / count
            if count
            else 0.0
        )

    return {
        "categories": dict(categories),
        "category_percentages": {
            category: value / count * 100
            for category, value in categories.items()
        },
        "average_candidate_recall_at_20": average(
            "candidate_recall_at_20"
        ),
        "average_baseline_recall_at_10": average(
            "baseline_recall_at_10"
        ),
        "average_reranked_recall_at_10": average(
            "reranked_recall_at_10"
        ),
        "average_recall_change": average("recall_change"),
        "average_mrr_change": average("mrr_change"),
        "average_ndcg_change": average("ndcg_change"),
        "per_query": per_query,
    }


def main() -> None:
    candidates_data = load_json(CANDIDATES_PATH)
    full_data = load_json(FULL_RESULTS_PATH)

    candidate_records = candidates_data["per_query_candidates"]
    per_method = full_data["per_method"]

    analyses = {}

    for method in ("dense", "hybrid"):
        analyses[method] = analyze_method(
            method=method,
            candidate_records=candidate_records,
            baseline_results=per_method[method],
            reranked_results=per_method[f"{method}_reranked"],
        )

    output = {
        "dataset": full_data["dataset"],
        "total_queries": full_data["total_queries"],
        "analysis": analyses,
    }

    OUTPUT_PATH.write_text(
        json.dumps(output, indent=2),
        encoding="utf-8",
    )

    for method, analysis in analyses.items():
        print(f"\n===== {method.upper()} RERANKING ANALYSIS =====")

        print("\nCategories:")
        for category, count in analysis["categories"].items():
            percentage = analysis["category_percentages"][category]
            print(f"{category}: {count} ({percentage:.2f}%)")

        print("\nAverage metrics:")
        print(
            "Candidate Recall@20:",
            f"{analysis['average_candidate_recall_at_20']:.4f}",
        )
        print(
            "Baseline Recall@10:",
            f"{analysis['average_baseline_recall_at_10']:.4f}",
        )
        print(
            "Reranked Recall@10:",
            f"{analysis['average_reranked_recall_at_10']:.4f}",
        )
        print(
            "Recall change:",
            f"{analysis['average_recall_change']:+.4f}",
        )
        print(
            "MRR change:",
            f"{analysis['average_mrr_change']:+.4f}",
        )
        print(
            "nDCG change:",
            f"{analysis['average_ndcg_change']:+.4f}",
        )

        regressions = sorted(
            analysis["per_query"],
            key=lambda item: item["recall_change"],
        )

        print("\nWorst 5 queries:")
        for item in regressions[:5]:
            print(
                f"{item['query_id']} | "
                f"Recall change: {item['recall_change']:+.4f} | "
                f"MRR change: {item['mrr_change']:+.4f}"
            )
            print("Question:", item["question"])

    print(f"\nResults saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
