
import json
from pathlib import Path

from researchpilot.chunking import chunk_document
from researchpilot.embeddings import SentenceTransformerEmbedder
from researchpilot.evaluation.metrics import (
    recall_at_k,
    precision_at_k,
    mrr_at_k,
)
from researchpilot.ingestion.pdf import PDFParser
from researchpilot.retrieval.dense import DenseRetriever
from researchpilot.retrieval.sparse import BM25Retriever
from researchpilot.retrieval.hybrid import HybridRetriever


PROJECT_ROOT = Path(__file__).resolve().parents[1]

PDF_PATH = PROJECT_ROOT / "data/documents/Attention Is All You Need.pdf"
EVALUATION_DIR = PROJECT_ROOT / "data/evaluation/custom"

QUERIES_PATH = EVALUATION_DIR / "queries.json"
QRELS_PATH = EVALUATION_DIR / "qrels.json"

OUTPUT_PATH = EVALUATION_DIR / "hybrid_results.json"

K_VALUES = [1, 3, 5, 10]
CANDIDATE_K = 10
RRF_K = 60


def load_evaluation_data():
    with QUERIES_PATH.open(encoding="utf-8") as file:
        queries = json.load(file)

    with QRELS_PATH.open(encoding="utf-8") as file:
        qrels = json.load(file)

    return queries, qrels


def build_retriever():
    parser = PDFParser()
    document = parser.parse(PDF_PATH)

    chunks = chunk_document(document)

    embedder = SentenceTransformerEmbedder()
    embeddings = embedder.embed_chunks(chunks)

    dense_retriever = DenseRetriever(chunks, embeddings)
    sparse_retriever = BM25Retriever(chunks)

    retriever = HybridRetriever(
        dense_retriever=dense_retriever,
        sparse_retriever=sparse_retriever,
        rrf_k=RRF_K,
    )

    return embedder, retriever


def evaluate_queries(queries, qrels, embedder, retriever):
    per_query_results = []

    for query_data in queries:
        query_id = query_data["query_id"]
        question = query_data["question"]

        relevant_ids = set(qrels[query_id])

        query_embedding = embedder.embed_query(question)

        retrieved = retriever.search(
            query=question,
            query_embedding=query_embedding,
            top_k=max(K_VALUES),
            candidate_k=CANDIDATE_K,
        )

        # Extract chunk IDs while preserving retrieval order.
        retrieved_ids = [
            chunk.chunk_id
            for chunk, score in retrieved
        ]

        metrics = {}

        for k in K_VALUES:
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

        per_query_results.append({
            "query_id": query_id,
            "question": question,
            "relevant_chunks": len(relevant_ids),
            "retrieved_chunks": retrieved_ids,
            "metrics": metrics,
        })

    return per_query_results


def calculate_averages(per_query_results):
    averages = {}

    metric_names = [
        f"{metric}@{k}"
        for metric in ["recall", "precision", "mrr"]
        for k in K_VALUES
    ]

    total_queries = len(per_query_results)

    for metric_name in metric_names:
        total = sum(
            result["metrics"][metric_name]
            for result in per_query_results
        )

        averages[metric_name] = total / total_queries

    return averages


def save_results(per_query_results, averages):
    results = {
        "retrieval_method": "hybrid",
        "rrf_k": RRF_K,
        "candidate_k": CANDIDATE_K,
        "total_queries": len(per_query_results),
        "per_query_results": per_query_results,
        "averages": averages,
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_PATH.open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=4, ensure_ascii=False)

    print(f"\nResults saved to: {OUTPUT_PATH}")


def print_results(averages):
    print("\n===== Hybrid Retrieval Evaluation =====")
    print(f"{'Metric':<15}", end="")

    for k in K_VALUES:
        print(f"@{k:<10}", end="")

    print()

    for metric in ["recall", "precision", "mrr"]:
        print(f"{metric.capitalize():<15}", end="")

        for k in K_VALUES:
            value = averages[f"{metric}@{k}"]
            print(f"{value:<11.4f}", end="")

        print()


def main():
    queries, qrels = load_evaluation_data()

    embedder, retriever = build_retriever()

    print(f"Evaluating {len(queries)} queries...")

    per_query_results = evaluate_queries(
        queries,
        qrels,
        embedder,
        retriever,
    )

    averages = calculate_averages(per_query_results)

    print_results(averages)

    save_results(per_query_results, averages)

    print("\n===== Weakest Queries (Recall@5) =====")

    weakest_queries = sorted(
        per_query_results,
        key=lambda result: result["metrics"]["recall@5"],
    )

    for result in weakest_queries[:5]:
        print(f"\nQuery ID: {result['query_id']}")
        print(f"Question: {result['question']}")
        print(f"Recall@5: {result['metrics']['recall@5']:.4f}")
        print(f"MRR@5: {result['metrics']['mrr@5']:.4f}")


if __name__ == "__main__":
    main()
