
import argparse
import json
import time
from pathlib import Path

import numpy as np

from researchpilot.datasets.qasper import load_qasper_dataset
from researchpilot.embeddings import SentenceTransformerEmbedder
from researchpilot.evaluation.aggregation import (
    calculate_averages,
    calculate_metrics,
)
from researchpilot.evaluation.metrics import candidate_recall
from researchpilot.evaluation.ranking import get_chunk_ids
from researchpilot.retrieval.dense import DenseRetriever
from researchpilot.retrieval.hybrid import HybridRetriever
from researchpilot.retrieval.reranking import CrossEncoderReranker
from researchpilot.retrieval.sparse import BM25Retriever

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET_DIR = PROJECT_ROOT / "data/evaluation/qasper/train_100"

K_VALUES = [1, 3, 5, 10]
CANDIDATE_TOP_K = 20
RRF_K = 60
DEFAULT_CANDIDATE_K = 50

RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate Dense and Hybrid retrieval with Cross-Encoder reranking."
    )
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--candidate-k",
        type=int,
        default=DEFAULT_CANDIDATE_K,
        help="Candidates retrieved from each retriever before RRF.",
    )

    args = parser.parse_args()

    if args.candidate_k < CANDIDATE_TOP_K:
        parser.error(
            f"--candidate-k must be at least {CANDIDATE_TOP_K}"
        )

    return args


def main() -> None:
    args = parse_args()

    dataset_dir = args.dataset_dir.resolve()

    output_path = (
        args.output.resolve()
        if args.output
        else dataset_dir / "reranking_results.json"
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

    print("\n===== Evaluating retrieval and reranking =====")

    methods = [
        "dense",
        "bm25",
        "hybrid",
        "dense_reranked",
        "hybrid_reranked",
    ]

    per_method_results = {
        method: []
        for method in methods
    }

    query_embedding_times = []
    retrieval_times = {
        "dense": [],
        "bm25": [],
        "hybrid": [],
    }
    reranking_times = {
        "dense_reranked": [],
        "hybrid_reranked": [],
    }

    total_query_times = {
        method: []
        for method in methods
    }

    candidate_recalls = {
        "dense": [],
        "hybrid": [],
    }

    for query_index, query in enumerate(queries, start=1):
        query_id = query["query_id"]
        question = query["question"]
        paper_id = query["paper_id"]

        if paper_id not in retrievers_by_paper:
            raise ValueError(f"No retriever found for paper {paper_id}")

        if query_id not in qrels:
            raise ValueError(f"No qrels found for query {query_id}")

        retrievers = retrievers_by_paper[paper_id]
        relevant_ids = set(qrels[query_id])

        # Embed the query once and share the embedding across methods.
        embedding_start = time.perf_counter()
        query_embedding = embedder.embed_query(question)
        embedding_duration = time.perf_counter() - embedding_start

        query_embedding_times.append(embedding_duration)

        # Dense retrieval: top 20 candidates.
        dense_start = time.perf_counter()

        dense_candidates = retrievers["dense"].search(
            query_embedding,
            top_k=CANDIDATE_TOP_K,
        )

        dense_duration = time.perf_counter() - dense_start
        retrieval_times["dense"].append(dense_duration)

        # BM25 retrieval: top 10 baseline.
        bm25_start = time.perf_counter()

        bm25_results = retrievers["sparse"].search(
            question,
            top_k=max(K_VALUES),
        )

        bm25_duration = time.perf_counter() - bm25_start
        retrieval_times["bm25"].append(bm25_duration)

        # Hybrid retrieval: top 20 candidates from the RRF ranking.
        hybrid_start = time.perf_counter()

        hybrid_candidates = retrievers["hybrid"].search(
            query=question,
            query_embedding=query_embedding,
            top_k=CANDIDATE_TOP_K,
            candidate_k=args.candidate_k,
        )

        hybrid_duration = time.perf_counter() - hybrid_start
        retrieval_times["hybrid"].append(hybrid_duration)

        dense_candidate_ids = get_chunk_ids(dense_candidates)
        hybrid_candidate_ids = get_chunk_ids(hybrid_candidates)

        candidate_recalls["dense"].append(
            candidate_recall(
                dense_candidate_ids,
                relevant_ids,
            )
        )

        candidate_recalls["hybrid"].append(
            candidate_recall(
                hybrid_candidate_ids,
                relevant_ids,
            )
        )

        # Baseline final rankings.
        baseline_results = {
            "dense": dense_candidates[:max(K_VALUES)],
            "bm25": bm25_results,
            "hybrid": hybrid_candidates[:max(K_VALUES)],
        }

        # Cross-Encoder reranking.
        dense_rerank_start = time.perf_counter()

        dense_reranked = reranker.rerank(
            query=question,
            candidates=dense_candidates,
            top_k=max(K_VALUES),
        )

        dense_rerank_duration = (
            time.perf_counter() - dense_rerank_start
        )

        reranking_times["dense_reranked"].append(
            dense_rerank_duration
        )

        hybrid_rerank_start = time.perf_counter()

        hybrid_reranked = reranker.rerank(
            query=question,
            candidates=hybrid_candidates,
            top_k=max(K_VALUES),
        )

        hybrid_rerank_duration = (
            time.perf_counter() - hybrid_rerank_start
        )

        reranking_times["hybrid_reranked"].append(
            hybrid_rerank_duration
        )

        all_results = {
            **baseline_results,
            "dense_reranked": dense_reranked,
            "hybrid_reranked": hybrid_reranked,
        }

        for method, results in all_results.items():
            retrieved_ids = get_chunk_ids(results)

            metrics = calculate_metrics(
                retrieved_ids,
                relevant_ids,
                K_VALUES,
                include_ndcg=True,
            )

            if method == "dense_reranked":
                retrieval_duration = dense_duration
                rerank_duration = dense_rerank_duration
            elif method == "hybrid_reranked":
                retrieval_duration = hybrid_duration
                rerank_duration = hybrid_rerank_duration
            elif method == "dense":
                retrieval_duration = dense_duration
                rerank_duration = 0.0
            elif method == "hybrid":
                retrieval_duration = hybrid_duration
                rerank_duration = 0.0
            else:
                retrieval_duration = bm25_duration
                rerank_duration = 0.0

            total_duration = (
                embedding_duration
                + retrieval_duration
                + rerank_duration
            )

            total_query_times[method].append(total_duration)

            per_method_results[method].append(
                {
                    "query_id": query_id,
                    "paper_id": paper_id,
                    "question": question,
                    "relevant_chunks": sorted(relevant_ids),
                    "retrieved_chunks": retrieved_ids,
                    "metrics": metrics,
                    "query_embedding_time_ms": (
                        embedding_duration * 1000
                    ),
                    "retrieval_time_ms": (
                        retrieval_duration * 1000
                    ),
                    "reranking_time_ms": (
                        rerank_duration * 1000
                    ),
                    "total_query_time_ms": (
                        total_duration * 1000
                    ),
                }
            )

        if query_index % 25 == 0 or query_index == len(queries):
            print(f"Evaluated {query_index}/{len(queries)} queries")

    print("\n===== Aggregating results =====")

    averages = {
        method: calculate_averages(results)
        for method, results in per_method_results.items()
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

    average_total_query_time_ms = {
        method: float(np.mean(times) * 1000)
        for method, times in total_query_times.items()
    }

    average_candidate_recall = {
        method: float(np.mean(values))
        for method, values in candidate_recalls.items()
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
        "candidate_top_k": CANDIDATE_TOP_K,
        "hybrid_candidate_k": args.candidate_k,
        "k_values": K_VALUES,
        "average_query_embedding_time_ms": average_embedding_time_ms,
        "average_retrieval_time_ms": average_retrieval_time_ms,
        "average_reranking_time_ms": average_reranking_time_ms,
        "average_total_query_time_ms": average_total_query_time_ms,
        "candidate_recall_at_20": average_candidate_recall,
        "averages": averages,
        "per_method": per_method_results,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(output, file, indent=2)

    print("\n===== Candidate Recall@20 =====")

    for method, value in average_candidate_recall.items():
        print(f"{method}: {value:.4f}")

    print("\n===== Retrieval Results =====")

    for method in methods:
        print(f"\n--- {method.upper()} ---")

        for k in K_VALUES:
            metric = averages[method]

            print(
                f"Recall@{k}: {metric[f'recall@{k}']:.4f} | "
                f"Precision@{k}: {metric[f'precision@{k}']:.4f} | "
                f"MRR@{k}: {metric[f'mrr@{k}']:.4f} | "
                f"nDCG@{k}: {metric[f'ndcg@{k}']:.4f}"
            )

        print(
            "Average retrieval latency: "
            f"{average_retrieval_time_ms.get(method, 0.0):.2f} ms"
        )

        print(
            "Average reranking latency: "
            f"{average_reranking_time_ms.get(method, 0.0):.2f} ms"
        )

        print(
            "Average total query latency: "
            f"{average_total_query_time_ms[method]:.2f} ms"
        )

    print(
        "\nAverage query embedding latency: "
        f"{average_embedding_time_ms:.2f} ms"
    )

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
