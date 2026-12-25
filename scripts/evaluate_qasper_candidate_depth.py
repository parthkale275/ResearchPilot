
import argparse
import json
import time
from pathlib import Path

import numpy as np

from researchpilot.datasets.qasper import load_qasper_dataset
from researchpilot.embeddings import SentenceTransformerEmbedder
from researchpilot.evaluation.aggregation import calculate_averages, calculate_metrics
from researchpilot.evaluation.metrics import (
    candidate_recall,
)
from researchpilot.evaluation.ranking import get_chunk_ids
from researchpilot.retrieval.dense import DenseRetriever
from researchpilot.retrieval.hybrid import HybridRetriever
from researchpilot.retrieval.reranking import CrossEncoderReranker
from researchpilot.retrieval.sparse import BM25Retriever

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET_DIR = PROJECT_ROOT / "data/evaluation/qasper/train_100"

K_VALUES = [1, 3, 5, 10]
CANDIDATE_DEPTHS = [20, 50, 100]

RRF_K = 60
HYBRID_CANDIDATE_K = 100

RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate QASPER reranking at different candidate depths."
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

    args = parser.parse_args()

    return args


def get_prefix_ranking(
    reranked_results,
    candidate_ids: set[str],
    top_k: int,
):
    """
    Keep the Cross-Encoder ranking restricted to the original
    retrieval candidate pool.
    """
    filtered_results = [
        result
        for result in reranked_results
        if result[0].chunk_id in candidate_ids
    ]

    return filtered_results[:top_k]


def build_reranking_diagnostics(
    candidates,
    reranked_results,
    relevant_ids: set[str],
    depths: list[int],
) -> list[dict]:
    candidate_ranks = {
        chunk.chunk_id: rank
        for rank, (chunk, _) in enumerate(candidates, start=1)
    }

    reranked_ranks = {
        chunk.chunk_id: {
            "rank": rank,
            "score": float(score),
        }
        for rank, (chunk, score) in enumerate(
            reranked_results,
            start=1,
        )
    }

    # Keep the top 15 reranked candidates and every relevant
    # candidate, including relevant candidates ranked lower.
    selected_ids = {
        chunk.chunk_id
        for chunk, _ in reranked_results[:15]
    }

    selected_ids.update(
        chunk_id
        for chunk_id in relevant_ids
        if chunk_id in candidate_ranks
    )

    diagnostics = []

    for chunk_id in selected_ids:
        reranked_info = reranked_ranks.get(chunk_id)

        candidate_rank = candidate_ranks[chunk_id]

        diagnostics.append(
            {
                "chunk_id": chunk_id,
                "is_relevant": chunk_id in relevant_ids,
                "retrieval_rank": candidate_rank,
                "reranked_rank": (
                    reranked_info["rank"]
                    if reranked_info
                    else None
                ),
                "cross_encoder_score": (
                    reranked_info["score"]
                    if reranked_info
                    else None
                ),
                "present_at_depth": {
                    str(depth): candidate_rank <= depth
                    for depth in depths
                },
            }
        )

    diagnostics.sort(
        key=lambda item: (
            item["reranked_rank"] is None,
            item["reranked_rank"] or float("inf"),
        )
    )

    return diagnostics


def main() -> None:
    args = parse_args()

    dataset_dir = args.dataset_dir.resolve()

    output_path = (
        args.output.resolve()
        if args.output
        else dataset_dir / "candidate_depth_results.json"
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
        raise ValueError(
            f"Expected 2D embeddings, got shape {embeddings.shape}"
        )

    if embeddings.shape[0] != len(chunks):
        raise ValueError(
            "Number of embeddings does not match number of chunks"
        )

    print(f"Embedding shape: {embeddings.shape}")
    print(f"Embedding time: {embedding_time:.2f}s")

    chunk_indices = {
        chunk.chunk_id: index
        for index, chunk in enumerate(chunks)
    }

    print("\n===== Building paper-level retrievers =====")

    retrievers_by_paper = {}
    query_diagnostics = []

    for paper_id, paper_chunks in chunks_by_paper.items():
        indices = [
            chunk_indices[chunk.chunk_id]
            for chunk in paper_chunks
        ]

        paper_embeddings = embeddings[indices]

        dense_retriever = DenseRetriever(
            paper_chunks,
            paper_embeddings,
        )

        sparse_retriever = BM25Retriever(paper_chunks)

        hybrid_retriever = HybridRetriever(
            dense_retriever=dense_retriever,
            sparse_retriever=sparse_retriever,
            rrf_k=RRF_K,
        )

        retrievers_by_paper[paper_id] = {
            "dense": dense_retriever,
            "sparse": sparse_retriever,
            "hybrid": hybrid_retriever,
        }

    print(f"Built {len(retrievers_by_paper)} paper-level retriever groups")

    print("\n===== Loading Cross-Encoder =====")

    reranker_load_start = time.perf_counter()

    reranker = CrossEncoderReranker(
        model_name=RERANKER_MODEL,
        batch_size=32,
        max_length=512,
    )

    reranker_load_time = time.perf_counter() - reranker_load_start

    print(f"Reranker loading time: {reranker_load_time:.2f}s")

    print("\n===== Initializing candidate-depth experiments =====")

    experiment_results = {
        str(depth): {
            "candidate_recall": {
                "dense": [],
                "hybrid": [],
            },
            "reranked": {
                "dense": [],
                "hybrid": [],
            },
        }
        for depth in CANDIDATE_DEPTHS
    }

    query_embedding_times = []
    retrieval_times = {
        "dense": [],
        "hybrid": [],
    }

    reranking_times = {
        "dense_top_100": [],
        "hybrid_top_100": [],
    }

    print("\n===== Running experiments =====")

    for query_index, query in enumerate(queries, start=1):
        query_id = query["query_id"]
        question = query["question"]
        paper_id = query["paper_id"]

        if paper_id not in retrievers_by_paper:
            raise ValueError(
                f"No retriever found for paper {paper_id}"
            )

        if query_id not in qrels:
            raise ValueError(
                f"No qrels found for query {query_id}"
            )

        retrievers = retrievers_by_paper[paper_id]
        relevant_ids = set(qrels[query_id])

        # Embed the query once.
        embedding_start = time.perf_counter()

        query_embedding = embedder.embed_query(question)

        embedding_duration = time.perf_counter() - embedding_start
        query_embedding_times.append(embedding_duration)

        # Retrieve the maximum candidate depth from Dense.
        dense_start = time.perf_counter()

        dense_candidates = retrievers["dense"].search(
            query_embedding,
            top_k=max(CANDIDATE_DEPTHS),
        )

        dense_duration = time.perf_counter() - dense_start
        retrieval_times["dense"].append(dense_duration)

        # Retrieve the maximum candidate depth from Hybrid.
        hybrid_start = time.perf_counter()

        hybrid_candidates = retrievers["hybrid"].search(
            query=question,
            query_embedding=query_embedding,
            top_k=max(CANDIDATE_DEPTHS),
            candidate_k=HYBRID_CANDIDATE_K,
        )

        hybrid_duration = time.perf_counter() - hybrid_start
        retrieval_times["hybrid"].append(hybrid_duration)

        # Score each maximum candidate pool once.
        dense_rerank_start = time.perf_counter()

        dense_reranked = reranker.rerank(
            query=question,
            candidates=dense_candidates,
            top_k=len(dense_candidates),
        )

        dense_rerank_duration = (
            time.perf_counter() - dense_rerank_start
        )

        reranking_times["dense_top_100"].append(
            dense_rerank_duration
        )

        hybrid_rerank_start = time.perf_counter()

        hybrid_reranked = reranker.rerank(
            query=question,
            candidates=hybrid_candidates,
            top_k=len(hybrid_candidates),
        )

        hybrid_rerank_duration = (
            time.perf_counter() - hybrid_rerank_start
        )

        query_diagnostics.append(
            {
                "query_id": query_id,
                "paper_id": paper_id,
                "question": question,
                "relevant_chunks": sorted(relevant_ids),
                "dense": build_reranking_diagnostics(
                    dense_candidates,
                    dense_reranked,
                    relevant_ids,
                    CANDIDATE_DEPTHS,
                ),
                "hybrid": build_reranking_diagnostics(
                    hybrid_candidates,
                    hybrid_reranked,
                    relevant_ids,
                    CANDIDATE_DEPTHS,
                ),
            }
        )

        reranking_times["hybrid_top_100"].append(
            hybrid_rerank_duration
        )

        # Evaluate each candidate depth independently.
        for depth in CANDIDATE_DEPTHS:
            depth_key = str(depth)

            dense_pool = dense_candidates[:depth]
            hybrid_pool = hybrid_candidates[:depth]

            dense_candidate_ids = set(get_chunk_ids(dense_pool))
            hybrid_candidate_ids = set(get_chunk_ids(hybrid_pool))

            # Candidate recall before reranking.
            experiment_results[depth_key]["candidate_recall"][
                "dense"
            ].append(
                candidate_recall(
                    list(dense_candidate_ids),
                    relevant_ids,
                )
            )

            experiment_results[depth_key]["candidate_recall"][
                "hybrid"
            ].append(
                candidate_recall(
                    list(hybrid_candidate_ids),
                    relevant_ids,
                )
            )

            # Restrict the full Cross-Encoder ranking to this depth.
            dense_depth_results = get_prefix_ranking(
                dense_reranked,
                dense_candidate_ids,
                max(K_VALUES),
            )

            hybrid_depth_results = get_prefix_ranking(
                hybrid_reranked,
                hybrid_candidate_ids,
                max(K_VALUES),
            )

            dense_retrieved_ids = get_chunk_ids(dense_depth_results)
            hybrid_retrieved_ids = get_chunk_ids(hybrid_depth_results)

            experiment_results[depth_key]["reranked"]["dense"].append(
                {
                    "query_id": query_id,
                    "paper_id": paper_id,
                    "question": question,
                    "relevant_chunks": sorted(relevant_ids),
                    "retrieved_chunks": dense_retrieved_ids,
                    "metrics": calculate_metrics(
                        dense_retrieved_ids,
                        relevant_ids,
                    ),
                }
            )

            experiment_results[depth_key]["reranked"]["hybrid"].append(
                {
                    "query_id": query_id,
                    "paper_id": paper_id,
                    "question": question,
                    "relevant_chunks": sorted(relevant_ids),
                    "retrieved_chunks": hybrid_retrieved_ids,
                    "metrics": calculate_metrics(
                        hybrid_retrieved_ids,
                        relevant_ids,
                    ),
                }
            )

        if query_index % 25 == 0 or query_index == len(queries):
            print(
                f"Evaluated {query_index}/{len(queries)} queries"
            )

    print("\n===== Aggregating results =====")

    output_experiments = {}

    for depth in CANDIDATE_DEPTHS:
        depth_key = str(depth)
        results = experiment_results[depth_key]

        output_experiments[depth_key] = {
            "candidate_recall": {
                method: float(np.mean(values))
                for method, values in results[
                    "candidate_recall"
                ].items()
            },
            "reranked_metrics": {
                method: calculate_averages(method_results)
                for method, method_results in results[
                    "reranked"
                ].items()
            },
            "per_method": results["reranked"],
        }

    average_embedding_time_ms = float(
        np.mean(query_embedding_times) * 1000
    )

    average_retrieval_time_ms = {
        method: float(np.mean(times) * 1000)
        for method, times in retrieval_times.items()
    }

    average_reranking_time_ms = {
        method: float(np.mean(times) * 1000)
        for method, times in reranking_times.items()
    }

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
        "reranker_model": RERANKER_MODEL,
        "reranker_load_time_seconds": reranker_load_time,
        "rrf_k": RRF_K,
        "hybrid_candidate_k": HYBRID_CANDIDATE_K,
        "candidate_depths": CANDIDATE_DEPTHS,
        "k_values": K_VALUES,
        "average_query_embedding_time_ms": average_embedding_time_ms,
        "average_retrieval_time_ms": average_retrieval_time_ms,
        "average_reranking_time_ms": average_reranking_time_ms,
        "experiments": output_experiments,
        "query_diagnostics": query_diagnostics,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(output, file, indent=2)

    print("\n===== Candidate-depth comparison =====")

    for depth in CANDIDATE_DEPTHS:
        result = output_experiments[str(depth)]

        print(f"\n--- Candidate depth: {depth} ---")

        print(
            "Candidate Recall | "
            f"Dense: {result['candidate_recall']['dense']:.4f} | "
            f"Hybrid: {result['candidate_recall']['hybrid']:.4f}"
        )

        for method in ["dense", "hybrid"]:
            metrics = result["reranked_metrics"][method]

            print(f"\n{method.upper()} + Cross-Encoder")

            print(
                f"Recall@10: {metrics['recall@10']:.4f} | "
                f"MRR@10: {metrics['mrr@10']:.4f} | "
                f"nDCG@10: {metrics['ndcg@10']:.4f}"
            )

    print("\n===== Latency =====")

    print(
        "Average query embedding: "
        f"{average_embedding_time_ms:.2f} ms"
    )

    for method, latency in average_retrieval_time_ms.items():
        print(
            f"Average {method} retrieval (top 100): "
            f"{latency:.2f} ms"
        )

    for method, latency in average_reranking_time_ms.items():
        print(
            f"Average {method} Cross-Encoder scoring (top 100): "
            f"{latency:.2f} ms"
        )

    print(f"\nResults saved to: {output_path}")



if __name__ == "__main__":
    main()
