
import json
from collections import defaultdict
from pathlib import Path

from researchpilot.evaluation.metrics import candidate_recall

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = PROJECT_ROOT / "data/evaluation/qasper/train_100"

RESULTS_PATH = DATASET_DIR / "global_retrieval_results.json"
CHUNKS_PATH = DATASET_DIR / "chunks.jsonl"
OUTPUT_PATH = DATASET_DIR / "global_error_analysis.json"

METHODS = [
    "dense",
    "bm25",
    "hybrid",
    "dense_reranked",
    "hybrid_reranked",
]


def load_chunk_metadata(path: Path) -> dict[str, dict]:
    metadata = {}

    with path.open(encoding="utf-8") as file:
        for line in file:
            chunk = json.loads(line)
            chunk_id = chunk["chunk_id"]

            if chunk_id in metadata:
                raise ValueError(f"Duplicate chunk ID: {chunk_id}")

            metadata[chunk_id] = {
                "paper_id": chunk["metadata"]["paper_id"],
            }

    return metadata


def load_results(path: Path) -> dict:
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def get_retrieved_ids(result: dict) -> list[str]:
    return result["retrieved_chunks"]


def get_relevant_ids(result: dict) -> set[str]:
    return set(result["relevant_chunks"])


def calculate_recall(
    retrieved_ids: list[str],
    relevant_ids: set[str],
) -> float:
    if not relevant_ids:
        return 0.0

    return candidate_recall(retrieved_ids, relevant_ids)


def calculate_paper_hit(
    retrieved_ids: list[str],
    gold_paper_id: str,
    chunk_metadata: dict[str, dict],
) -> bool:
    for chunk_id in retrieved_ids:
        if chunk_id not in chunk_metadata:
            raise ValueError(
                f"Retrieved chunk missing from catalogue: {chunk_id}"
            )

        if chunk_metadata[chunk_id]["paper_id"] == gold_paper_id:
            return True

    return False


def classify_query(
    result: dict,
    chunk_metadata: dict[str, dict],
) -> str:
    retrieved_ids = get_retrieved_ids(result)
    relevant_ids = get_relevant_ids(result)
    gold_paper_id = result["paper_id"]

    relevant_found = bool(set(retrieved_ids) & relevant_ids)

    correct_paper_found = calculate_paper_hit(
        retrieved_ids,
        gold_paper_id,
        chunk_metadata,
    )

    if not correct_paper_found:
        return "paper_discovery_failure"

    if not relevant_found:
        return "evidence_retrieval_failure"

    return "evidence_found"


def get_question_type(question: str) -> str:
    normalized = question.strip().lower()

    if normalized.startswith(("what", "which", "who", "when", "where")):
        return "factual"

    if normalized.startswith(("how", "why")):
        return "explanatory"

    if normalized.startswith(("compare", "contrast")):
        return "comparison"

    if normalized.startswith(("is", "are", "was", "were", "does", "do")):
        return "yes_no"

    return "other"


def build_method_summary(
    results: list[dict],
    chunk_metadata: dict[str, dict],
) -> dict:
    if not results:
        return {}

    metric_names = results[0]["metrics"].keys()

    averages = {
        metric: sum(
            result["metrics"][metric]
            for result in results
        ) / len(results)
        for metric in metric_names
    }

    paper_hits = sum(
        calculate_paper_hit(
            get_retrieved_ids(result),
            result["paper_id"],
            chunk_metadata,
        )
        for result in results
    )

    return {
        "query_count": len(results),
        "average_metrics": averages,
        "paper_hit_at_10": paper_hits / len(results),
    }



def main() -> None:
    print("===== Loading existing results =====")

    data = load_results(RESULTS_PATH)
    chunk_metadata = load_chunk_metadata(CHUNKS_PATH)

    per_method = data["per_method"]

    required_methods = {
        "dense",
        "hybrid",
        "hybrid_reranked",
    }

    missing_methods = required_methods - per_method.keys()

    if missing_methods:
        raise ValueError(
            f"Missing methods in results: {sorted(missing_methods)}"
        )

    method_maps = {
        method: {
            result["query_id"]: result
            for result in per_method[method]
        }
        for method in METHODS
        if method in per_method
    }

    query_ids = set(method_maps["hybrid"])

    for method, results in method_maps.items():
        if set(results) != query_ids:
            raise ValueError(
                f"Query IDs do not match for method: {method}"
            )

    print(f"Loaded {len(query_ids)} queries")
    print(f"Loaded metadata for {len(chunk_metadata)} chunks")

    print("\n===== Method summaries =====")

    method_summaries = {}

    for method, results in method_maps.items():
        summary = build_method_summary(
            list(results.values()),
            chunk_metadata,
        )

        method_summaries[method] = summary

        print(f"\n--- {method.upper()} ---")
        print(
            f"Paper Hit@10: "
            f"{summary['paper_hit_at_10']:.4f}"
        )

        for metric, value in summary["average_metrics"].items():
            print(f"{metric}: {value:.4f}")

    print("\n===== Hybrid top-10 failure analysis =====")

    failure_counts = {
        "paper_discovery_failure": 0,
        "evidence_retrieval_failure": 0,
        "evidence_found": 0,
    }

    failure_examples = defaultdict(list)

    for query_id, result in method_maps["hybrid"].items():
        category = classify_query(result, chunk_metadata)

        failure_counts[category] += 1

        failure_examples[category].append({
            "query_id": query_id,
            "paper_id": result["paper_id"],
            "question": result["question"],
            "retrieved_chunks": get_retrieved_ids(result),
            "relevant_chunks": result["relevant_chunks"],
        })

    total_queries = len(query_ids)

    for category, count in failure_counts.items():
        print(
            f"{category}: {count}/{total_queries} "
            f"({count / total_queries:.2%})"
        )

    print("\n===== Dense vs Hybrid complementarity =====")

    dense_only = 0
    hybrid_only = 0
    both = 0
    neither = 0

    for query_id in query_ids:
        relevant_ids = get_relevant_ids(
            method_maps["hybrid"][query_id]
        )

        dense_ids = set(
            get_retrieved_ids(method_maps["dense"][query_id])
        )

        hybrid_ids = set(
            get_retrieved_ids(method_maps["hybrid"][query_id])
        )

        dense_found = bool(dense_ids & relevant_ids)
        hybrid_found = bool(hybrid_ids & relevant_ids)

        if dense_found and hybrid_found:
            both += 1
        elif dense_found:
            dense_only += 1
        elif hybrid_found:
            hybrid_only += 1
        else:
            neither += 1

    complementarity = {
        "both_found_relevant_evidence": both,
        "dense_only_found_relevant_evidence": dense_only,
        "hybrid_only_found_relevant_evidence": hybrid_only,
        "neither_found_relevant_evidence": neither,
    }

    for category, count in complementarity.items():
        print(f"{category}: {count}")

    print("\n===== Cross-Encoder impact =====")

    impact_counts = {
        "improved": 0,
        "unchanged": 0,
        "worsened": 0,
    }

    reranking_examples = []

    for query_id in query_ids:
        baseline = method_maps["hybrid"][query_id]
        reranked = method_maps["hybrid_reranked"][query_id]

        baseline_recall = baseline["metrics"]["recall@10"]
        reranked_recall = reranked["metrics"]["recall@10"]

        baseline_mrr = baseline["metrics"]["mrr@10"]
        reranked_mrr = reranked["metrics"]["mrr@10"]

        if reranked_recall > baseline_recall:
            impact = "improved"
        elif reranked_recall < baseline_recall:
            impact = "worsened"
        else:
            impact = "unchanged"

        impact_counts[impact] += 1

        reranking_examples.append({
            "query_id": query_id,
            "paper_id": baseline["paper_id"],
            "question": baseline["question"],
            "baseline_recall@10": baseline_recall,
            "reranked_recall@10": reranked_recall,
            "baseline_mrr@10": baseline_mrr,
            "reranked_mrr@10": reranked_mrr,
            "baseline_ndcg@10": baseline["metrics"]["ndcg@10"],
            "reranked_ndcg@10": reranked["metrics"]["ndcg@10"],
            "recall_change": reranked_recall - baseline_recall,
            "mrr_change": reranked_mrr - baseline_mrr,
            "ndcg_change": (
                reranked["metrics"]["ndcg@10"]
                - baseline["metrics"]["ndcg@10"]
            ),
        })

    for category, count in impact_counts.items():
        print(f"{category}: {count}/{total_queries}")

    reranking_examples.sort(
        key=lambda item: item["recall_change"]
    )

    print("\n===== Worst 10 reranking regressions =====")

    for result in reranking_examples[:10]:
        print(
            f"\n{result['query_id']} | "
            f"Recall change: {result['recall_change']:+.4f} | "
            f"MRR change: {result['mrr_change']:+.4f}"
        )
        print(f"Question: {result['question']}")

    print("\n===== Per-paper performance =====")

    paper_results = defaultdict(list)

    for _query_id, result in method_maps["hybrid_reranked"].items():
        paper_results[result["paper_id"]].append(result)

    per_paper = {}

    for paper_id, results in paper_results.items():
        count = len(results)

        per_paper[paper_id] = {
            "query_count": count,
            "average_recall@10": sum(
                result["metrics"]["recall@10"]
                for result in results
            ) / count,
            "average_mrr@10": sum(
                result["metrics"]["mrr@10"]
                for result in results
            ) / count,
            "average_ndcg@10": sum(
                result["metrics"]["ndcg@10"]
                for result in results
            ) / count,
        }

    hardest_papers = sorted(
        per_paper.items(),
        key=lambda item: (
            item[1]["average_recall@10"],
            -item[1]["query_count"],
        ),
    )

    print("\n10 hardest papers by reranked Recall@10:")

    for paper_id, metrics in hardest_papers[:10]:
        print(
            f"{paper_id}: "
            f"Recall@10={metrics['average_recall@10']:.4f}, "
            f"queries={metrics['query_count']}"
        )

    print("\n===== Question type analysis =====")

    question_type_results = defaultdict(list)

    for _query_id, result in method_maps["hybrid_reranked"].items():
        question_type = get_question_type(result["question"])
        question_type_results[question_type].append(result)

    question_type_summary = {}

    for question_type, results in question_type_results.items():
        count = len(results)

        question_type_summary[question_type] = {
            "query_count": count,
            "average_recall@10": sum(
                result["metrics"]["recall@10"]
                for result in results
            ) / count,
            "average_mrr@10": sum(
                result["metrics"]["mrr@10"]
                for result in results
            ) / count,
            "average_ndcg@10": sum(
                result["metrics"]["ndcg@10"]
                for result in results
            ) / count,
        }

        print(
            f"{question_type}: "
            f"queries={count}, "
            f"Recall@10="
            f"{question_type_summary[question_type]['average_recall@10']:.4f}, "
            f"MRR@10="
            f"{question_type_summary[question_type]['average_mrr@10']:.4f}"
        )

    output = {
        "dataset": data["dataset"],
        "paper_filtering": data["paper_filtering"],
        "total_queries": total_queries,
        "diagnostic_cutoff": 10,
        "method_summaries": method_summaries,
        "hybrid_top10_failure_counts": failure_counts,
        "hybrid_top10_failure_examples": dict(failure_examples),
        "dense_hybrid_complementarity": complementarity,
        "reranking_impact_counts": impact_counts,
        "reranking_query_comparison": reranking_examples,
        "per_paper_performance": per_paper,
        "hardest_papers": [
            {
                "paper_id": paper_id,
                **metrics,
            }
            for paper_id, metrics in hardest_papers
        ],
        "question_type_summary": question_type_summary,
    }

    with OUTPUT_PATH.open("w", encoding="utf-8") as file:
        json.dump(output, file, indent=2)

    print(f"\nDetailed analysis saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
