
import argparse
import json
import time
from pathlib import Path

import numpy as np

from researchpilot.datasets.qasper import load_qasper_dataset
from researchpilot.embeddings import SentenceTransformerEmbedder
from researchpilot.evaluation.metrics import (
    mrr_at_k,
    precision_at_k,
    recall_at_k,
)
from researchpilot.retrieval.dense import DenseRetriever
from researchpilot.retrieval.hybrid import HybridRetriever
from researchpilot.retrieval.sparse import BM25Retriever

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET_DIR = PROJECT_ROOT / "data/evaluation/qasper/train_100"

K_VALUES = [1, 3, 5, 10]
RRF_K = 60
CANDIDATE_K = 20


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate hybrid RRF retrieval on QASPER "
            "with oracle paper filtering."
        )
    )
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def get_chunk_id(result) -> str:
    if hasattr(result, "chunk_id"):
        return result.chunk_id

    if isinstance(result, dict):
        if "chunk_id" in result:
            return result["chunk_id"]
        if "chunk" in result:
            return get_chunk_id(result["chunk"])

    if isinstance(result, tuple):
        for item in result:
            try:
                return get_chunk_id(item)
            except (AttributeError, KeyError, TypeError):
                continue

    if hasattr(result, "chunk"):
        return get_chunk_id(result.chunk)

    raise TypeError(f"Cannot extract chunk ID from result: {type(result)}")


def calculate_metrics(
    retrieved_ids: list[str],
    relevant_ids: list[str],
) -> dict[str, float]:
    metrics = {}

    for k in K_VALUES:
        metrics[f"recall@{k}"] = recall_at_k(retrieved_ids, relevant_ids, k)
        metrics[f"precision@{k}"] = precision_at_k(retrieved_ids, relevant_ids, k)
        metrics[f"mrr@{k}"] = mrr_at_k(retrieved_ids, relevant_ids, k)

    return metrics


def calculate_averages(per_query_results: list[dict]) -> dict[str, float]:
    if not per_query_results:
        raise ValueError("No query results available")

    metric_names = per_query_results[0]["metrics"].keys()

    return {
        metric: float(
            np.mean([result["metrics"][metric] for result in per_query_results])
        )
        for metric in metric_names
    }


def main() -> None:
    args = parse_args()
    dataset_dir = args.dataset_dir.resolve()
    output_path = (
        args.output.resolve()
        if args.output
        else dataset_dir / "hybrid_results.json"
    )

    print("===== Loading QASPER dataset =====")
    dataset = load_qasper_dataset(dataset_dir)

    chunks = dataset.chunks
    queries = dataset.queries
    qrels = dataset.qrels
    chunks_by_paper = dataset.chunks_by_paper

    print(f"Total chunks: {len(chunks)}")
    print(f"Total queries: {len(queries)}")
    print(f"Total papers: {len(chunks_by_paper)}")

    print("\n===== Generating chunk embeddings =====")
    embedder = SentenceTransformerEmbedder()

    embedding_start = time.perf_counter()
    embeddings = embedder.embed_chunks(chunks)
    embedding_time = time.perf_counter() - embedding_start

    embeddings = np.asarray(embeddings, dtype=np.float32)

    if embeddings.ndim != 2:
        raise ValueError(f"Expected 2D embeddings, got shape {embeddings.shape}")

    if embeddings.shape[0] != len(chunks):
        raise ValueError("Number of embeddings does not match number of chunks")

    print(f"Embedding shape: {embeddings.shape}")
    print(f"Embedding time: {embedding_time:.2f}s")

    chunk_indices = {
        chunk.chunk_id: index
        for index, chunk in enumerate(chunks)
    }

    print("\n===== Building paper-level hybrid retrievers =====")
    retrievers_by_paper = {}

    for paper_id, paper_chunks in chunks_by_paper.items():
        indices = [chunk_indices[chunk.chunk_id] for chunk in paper_chunks]
        paper_embeddings = embeddings[indices]

        dense_retriever = DenseRetriever(paper_chunks, paper_embeddings)
        sparse_retriever = BM25Retriever(paper_chunks)

        retrievers_by_paper[paper_id] = HybridRetriever(
            dense_retriever=dense_retriever,
            sparse_retriever=sparse_retriever,
            rrf_k=RRF_K,
        )

    print(f"Built {len(retrievers_by_paper)} hybrid retrievers")

    print("\n===== Evaluating hybrid retrieval =====")
    per_query_results = []
    retrieval_times = []
    query_embedding_times = []
    total_query_times = []

    for query_index, query in enumerate(queries, start=1):
        query_id = query["query_id"]
        question = query["question"]
        paper_id = query["paper_id"]

        if paper_id not in retrievers_by_paper:
            raise ValueError(f"No retriever found for paper {paper_id}")

        if query_id not in qrels:
            raise ValueError(f"No qrels found for query {query_id}")

        retriever = retrievers_by_paper[paper_id]
        relevant_ids = set(qrels[query_id])

        query_start = time.perf_counter()
        query_embedding = embedder.embed_query(question)
        query_embedding_time = time.perf_counter() - query_start

        retrieval_start = time.perf_counter()
        results = retriever.search(
            query=question,
            query_embedding=query_embedding,
            top_k=max(K_VALUES),
            candidate_k=CANDIDATE_K,
        )
        retrieval_time = time.perf_counter() - retrieval_start

        total_query_time = query_embedding_time + retrieval_time

        query_embedding_times.append(query_embedding_time)
        retrieval_times.append(retrieval_time)
        total_query_times.append(total_query_time)

        retrieved_ids = [get_chunk_id(result) for result in results]
        metrics = calculate_metrics(retrieved_ids, relevant_ids)

        per_query_results.append(
            {
                "query_id": query_id,
                "paper_id": paper_id,
                "question": question,
                "relevant_chunks": sorted(relevant_ids),
                "retrieved_chunks": retrieved_ids,
                "metrics": metrics,
                "query_embedding_time_ms": query_embedding_time * 1000,
                "retrieval_time_ms": retrieval_time * 1000,
                "total_query_time_ms": total_query_time * 1000,
            }
        )

        if query_index % 25 == 0 or query_index == len(queries):
            print(f"Evaluated {query_index}/{len(queries)} queries")

    averages = calculate_averages(per_query_results)

    average_query_embedding_time_ms = float(
        np.mean(query_embedding_times) * 1000
    )
    average_retrieval_time_ms = float(np.mean(retrieval_times) * 1000)
    average_total_query_time_ms = float(np.mean(total_query_times) * 1000)

    output = {
        "retrieval_method": "hybrid_rrf",
        "dataset": "qasper",
        "dataset_split": dataset_dir.name,
        "paper_filtering": "oracle",
        "total_papers": len(chunks_by_paper),
        "total_chunks": len(chunks),
        "total_queries": len(queries),
        "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
        "embedding_dimension": int(embeddings.shape[1]),
        "embedding_time_seconds": embedding_time,
        "rrf_k": RRF_K,
        "candidate_k": CANDIDATE_K,
        "average_query_embedding_time_ms": average_query_embedding_time_ms,
        "average_retrieval_time_ms": average_retrieval_time_ms,
        "average_total_query_time_ms": average_total_query_time_ms,
        "k_values": K_VALUES,
        "averages": averages,
        "per_query": per_query_results,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(output, file, indent=2)

    print("\n===== Hybrid Retrieval Results =====")
    print(f"Dataset: QASPER ({dataset_dir.name})")
    print("Paper filtering: Oracle")
    print(f"Papers: {len(chunks_by_paper)}")
    print(f"Chunks: {len(chunks)}")
    print(f"Queries: {len(queries)}")
    print(f"RRF k: {RRF_K}")
    print(f"Candidate k: {CANDIDATE_K}")

    print("\n===== Macro-Averaged Metrics =====")
    for k in K_VALUES:
        print(f"Recall@{k}:    {averages[f'recall@{k}']:.4f}")
        print(f"Precision@{k}: {averages[f'precision@{k}']:.4f}")
        print(f"MRR@{k}:       {averages[f'mrr@{k}']:.4f}")
        print()

    print(f"Average query embedding latency: {average_query_embedding_time_ms:.2f} ms")
    print(f"Average retrieval latency: {average_retrieval_time_ms:.2f} ms")
    print(f"Average end-to-end query latency: {average_total_query_time_ms:.2f} ms")
    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
