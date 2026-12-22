
import argparse
import json
import time
from pathlib import Path

import numpy as np

from researchpilot.datasets.qasper import load_qasper_dataset
from researchpilot.embeddings import SentenceTransformerEmbedder
from researchpilot.evaluation.metrics import recall_at_k
from researchpilot.retrieval.dense import DenseRetriever
from researchpilot.retrieval.sparse import BM25Retriever

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_DATASET_DIR = PROJECT_ROOT / "data/evaluation/qasper/train_100"

K_VALUES = [5, 10, 20, 50]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze dense, sparse, and union candidate recall."
    )

    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=DEFAULT_DATASET_DIR,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=None,
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    dataset_dir = args.dataset_dir.resolve()

    output_path = (
        args.output.resolve()
        if args.output
        else dataset_dir / "candidate_recall.json"
    )

    print("===== Loading QASPER dataset =====")

    dataset = load_qasper_dataset(dataset_dir)

    chunks = dataset.chunks
    queries = dataset.queries
    qrels = dataset.qrels
    chunks_by_paper = dataset.chunks_by_paper

    print(f"Chunks: {len(chunks)}")
    print(f"Queries: {len(queries)}")
    print(f"Papers: {len(chunks_by_paper)}")

    # Generate chunk embeddings once.
    print("\n===== Generating embeddings =====")

    embedder = SentenceTransformerEmbedder()

    start = time.perf_counter()
    embeddings = embedder.embed_chunks(chunks)
    embedding_time = time.perf_counter() - start

    embeddings = np.asarray(embeddings, dtype=np.float32)

    if embeddings.ndim != 2:
        raise ValueError("Expected a 2D embedding matrix")

    if embeddings.shape[0] != len(chunks):
        raise ValueError("Embedding count does not match chunk count")

    print(f"Embedding shape: {embeddings.shape}")
    print(f"Embedding time: {embedding_time:.2f}s")

    # Map each chunk ID to its embedding index.
    chunk_indices = {
        chunk.chunk_id: index
        for index, chunk in enumerate(chunks)
    }

    # Build retrievers for each paper.
    print("\n===== Building retrievers =====")

    retrievers_by_paper = {}

    for paper_id, paper_chunks in chunks_by_paper.items():
        indices = [
            chunk_indices[chunk.chunk_id]
            for chunk in paper_chunks
        ]

        paper_embeddings = embeddings[indices]

        retrievers_by_paper[paper_id] = {
            "dense": DenseRetriever(
                paper_chunks,
                paper_embeddings,
            ),
            "sparse": BM25Retriever(paper_chunks),
        }

    print(f"Built retrievers for {len(retrievers_by_paper)} papers")

    # Store per-query results.
    per_query_results = []

    # Aggregate counts for each K.
    totals = {
        k: {
            "dense_found": 0,
            "sparse_found": 0,
            "both_found": 0,
            "only_dense": 0,
            "only_sparse": 0,
            "missed_by_both": 0,
            "total_relevant": 0,
        }
        for k in K_VALUES
    }

    # Evaluate candidate recall.
    print("\n===== Analyzing candidate recall =====")

    for query_index, query in enumerate(queries, start=1):
        query_id = query["query_id"]
        question = query["question"]
        paper_id = query["paper_id"]

        if paper_id not in retrievers_by_paper:
            raise ValueError(f"Missing retriever for paper {paper_id}")

        relevant_ids = set(qrels[query_id])

        query_embedding = embedder.embed_query(question)

        retrievers = retrievers_by_paper[paper_id]

        dense_results = retrievers["dense"].search(
            query_embedding,
            top_k=max(K_VALUES),
        )

        sparse_results = retrievers["sparse"].search(
            question,
            top_k=max(K_VALUES),
        )

        dense_ids = [
            chunk.chunk_id
            for chunk, _ in dense_results
        ]

        sparse_ids = [
            chunk.chunk_id
            for chunk, _ in sparse_results
        ]

        query_metrics = {}

        for k in K_VALUES:
            dense_top_k = set(dense_ids[:k])
            sparse_top_k = set(sparse_ids[:k])

            union_top_k = dense_top_k | sparse_top_k

            dense_found = dense_top_k & relevant_ids
            sparse_found = sparse_top_k & relevant_ids
            union_found = union_top_k & relevant_ids

            both_found = dense_found & sparse_found
            only_dense = dense_found - sparse_found
            only_sparse = sparse_found - dense_found
            missed = relevant_ids - union_found

            totals[k]["dense_found"] += len(dense_found)
            totals[k]["sparse_found"] += len(sparse_found)
            totals[k]["both_found"] += len(both_found)
            totals[k]["only_dense"] += len(only_dense)
            totals[k]["only_sparse"] += len(only_sparse)
            totals[k]["missed_by_both"] += len(missed)
            totals[k]["total_relevant"] += len(relevant_ids)

            query_metrics[str(k)] = {
                "dense_recall": recall_at_k(
                    dense_ids,
                    relevant_ids,
                    k,
                ),
                "sparse_recall": recall_at_k(
                    sparse_ids,
                    relevant_ids,
                    k,
                ),
                "union_recall": len(union_found) / len(relevant_ids),
                "dense_found": sorted(dense_found),
                "sparse_found": sorted(sparse_found),
                "both_found": sorted(both_found),
                "only_dense": sorted(only_dense),
                "only_sparse": sorted(only_sparse),
                "missed_by_both": sorted(missed),
            }

        per_query_results.append(
            {
                "query_id": query_id,
                "paper_id": paper_id,
                "question": question,
                "relevant_count": len(relevant_ids),
                "metrics": query_metrics,
            }
        )

        if query_index % 25 == 0 or query_index == len(queries):
            print(f"Processed {query_index}/{len(queries)} queries")

    # Calculate macro-averaged recall.
    macro_recall = {}

    for k in K_VALUES:
        macro_recall[str(k)] = {
            "dense": float(
                np.mean([
                    result["metrics"][str(k)]["dense_recall"]
                    for result in per_query_results
                ])
            ),
            "sparse": float(
                np.mean([
                    result["metrics"][str(k)]["sparse_recall"]
                    for result in per_query_results
                ])
            ),
            "union": float(
                np.mean([
                    result["metrics"][str(k)]["union_recall"]
                    for result in per_query_results
                ])
            ),
        }

    # Save results.
    output = {
        "dataset": "qasper",
        "dataset_split": dataset_dir.name,
        "paper_filtering": "oracle",
        "total_papers": len(chunks_by_paper),
        "total_chunks": len(chunks),
        "total_queries": len(queries),
        "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
        "embedding_dimension": int(embeddings.shape[1]),
        "embedding_time_seconds": embedding_time,
        "k_values": K_VALUES,
        "macro_recall": macro_recall,
        "candidate_counts": {
            str(k): {
                **counts,
                "total_relevant": counts["total_relevant"],
            }
            for k, counts in totals.items()
        },
        "per_query": per_query_results,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(output, file, indent=2)

    # Print summary.
    print("\n===== Macro Candidate Recall =====")

    print(
        f"{'K':<8}"
        f"{'Dense':<12}"
        f"{'BM25':<12}"
        f"{'Union':<12}"
    )

    for k in K_VALUES:
        metrics = macro_recall[str(k)]

        print(
            f"{k:<8}"
            f"{metrics['dense']:<12.4f}"
            f"{metrics['sparse']:<12.4f}"
            f"{metrics['union']:<12.4f}"
        )

    print("\n===== Relevant Chunk Distribution =====")

    for k in K_VALUES:
        counts = totals[k]

        print(f"\nK = {k}")
        print(f"Found by both:       {counts['both_found']}")
        print(f"Only Dense:          {counts['only_dense']}")
        print(f"Only BM25:           {counts['only_sparse']}")
        print(f"Missed by both:      {counts['missed_by_both']}")
        print(f"Total relevant:      {counts['total_relevant']}")

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
