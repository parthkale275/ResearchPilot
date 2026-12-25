import argparse
import gc
import json
import statistics
import time
from pathlib import Path

import numpy as np

from researchpilot.datasets.qasper import load_qasper_dataset
from researchpilot.embeddings import SentenceTransformerEmbedder
from researchpilot.evaluation.aggregation import calculate_metrics
from researchpilot.evaluation.metrics import candidate_recall
from researchpilot.retrieval.dense import DenseRetriever
from researchpilot.retrieval.hybrid import HybridRetriever
from researchpilot.retrieval.reranking import CrossEncoderReranker
from researchpilot.retrieval.sparse import BM25Retriever

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET_DIR = PROJECT_ROOT / "data/evaluation/qasper/train_100"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

RERANKER_MODELS = {
    "ms_marco": "cross-encoder/ms-marco-MiniLM-L-6-v2",
    "bge_v2_m3": "BAAI/bge-reranker-v2-m3",
}

CANDIDATE_DEPTH = 20
HYBRID_CANDIDATE_K = 100
RRF_K = 60
EVALUATION_K = 10
MAX_LENGTH = 512


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare QASPER reranker models on identical Hybrid candidates."
    )

    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=DEFAULT_DATASET_DIR,
    )

    parser.add_argument(
        "--candidate-cache",
        type=Path,
        default=None,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=None,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
    )

    parser.add_argument(
        "--refresh-candidates",
        action="store_true",
        help="Regenerate Hybrid candidates instead of using the cache.",
    )

    args = parser.parse_args()

    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")

    return args


def generate_candidate_cache(
    dataset,
    dataset_dir: Path,
    cache_path: Path,
) -> dict:
    chunks = dataset.chunks
    queries = dataset.queries
    qrels = dataset.qrels
    chunks_by_paper = dataset.chunks_by_paper

    print("\n===== Generating Hybrid candidate pools =====")
    print("Loading embedding model...")

    embedder = SentenceTransformerEmbedder()

    embedding_start = time.perf_counter()
    embeddings = embedder.embed_chunks(chunks)
    embedding_time = time.perf_counter() - embedding_start

    embeddings = np.asarray(embeddings, dtype=np.float32)

    print(f"Embedding shape: {embeddings.shape}")
    print(f"Embedding time: {embedding_time:.2f}s")

    chunk_indices = {
        chunk.chunk_id: index
        for index, chunk in enumerate(chunks)
    }

    retrievers_by_paper = {}

    print("Building paper-level Hybrid retrievers...")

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

        retrievers_by_paper[paper_id] = hybrid_retriever

    print(f"Built {len(retrievers_by_paper)} retrievers")

    query_records = []
    query_embedding_times = []
    retrieval_times = []

    for query_index, query in enumerate(queries, start=1):
        query_id = query["query_id"]
        question = query["question"]
        paper_id = query["paper_id"]

        if paper_id not in retrievers_by_paper:
            raise ValueError(f"No retriever found for {paper_id}")

        if query_id not in qrels:
            raise ValueError(f"No qrels found for {query_id}")

        relevant_ids = set(qrels[query_id])

        if not relevant_ids:
            raise ValueError(f"No relevant chunks for {query_id}")

        embedding_start = time.perf_counter()
        query_embedding = embedder.embed_query(question)
        query_embedding_times.append(
            time.perf_counter() - embedding_start
        )

        retrieval_start = time.perf_counter()

        candidates = retrievers_by_paper[paper_id].search(
            query=question,
            query_embedding=query_embedding,
            top_k=CANDIDATE_DEPTH,
            candidate_k=HYBRID_CANDIDATE_K,
        )

        retrieval_times.append(
            time.perf_counter() - retrieval_start
        )

        query_records.append(
            {
                "query_id": query_id,
                "paper_id": paper_id,
                "question": question,
                "relevant_ids": sorted(relevant_ids),
                "candidates": [
                    {
                        "chunk_id": chunk.chunk_id,
                        "score": float(score),
                    }
                    for chunk, score in candidates
                ],
            }
        )

        if query_index % 25 == 0 or query_index == len(queries):
            print(f"Generated candidates: {query_index}/{len(queries)}")

    cache = {
        "dataset": "qasper",
        "dataset_split": dataset_dir.name,
        "total_chunks": len(chunks),
        "total_queries": len(queries),
        "candidate_depth": CANDIDATE_DEPTH,
        "hybrid_candidate_k": HYBRID_CANDIDATE_K,
        "rrf_k": RRF_K,
        "embedding_model": EMBEDDING_MODEL,
        "embedding_time_seconds": embedding_time,
        "average_query_embedding_time_ms": (
            float(np.mean(query_embedding_times)) * 1000
        ),
        "average_retrieval_time_ms": (
            float(np.mean(retrieval_times)) * 1000
        ),
        "queries": query_records,
    }

    cache_path.parent.mkdir(parents=True, exist_ok=True)

    with cache_path.open("w", encoding="utf-8") as file:
        json.dump(cache, file, indent=2)

    print(f"\nCandidate cache saved to: {cache_path}")

    # Release embedding and retrieval objects before loading rerankers.
    del embedder
    del embeddings
    del retrievers_by_paper
    gc.collect()

    return cache


def validate_candidate_cache(
    cache: dict,
    dataset,
    dataset_dir: Path,
    chunks_by_id: dict,
) -> None:
    expected_query_ids = {
        query["query_id"]
        for query in dataset.queries
    }

    cached_query_ids = {
        query["query_id"]
        for query in cache["queries"]
    }

    if cache["dataset_split"] != dataset_dir.name:
        raise ValueError("Candidate cache belongs to a different dataset split")

    if cache["total_chunks"] != len(dataset.chunks):
        raise ValueError("Candidate cache has a different chunk count")

    if cached_query_ids != expected_query_ids:
        raise ValueError("Candidate cache query IDs do not match the dataset")

    if cache["candidate_depth"] != CANDIDATE_DEPTH:
        raise ValueError("Candidate cache has an unexpected candidate depth")

    if cache["hybrid_candidate_k"] != HYBRID_CANDIDATE_K:
        raise ValueError("Candidate cache has an unexpected Hybrid candidate_k")

    current_queries = {
        query["query_id"]: query
        for query in dataset.queries
    }

    for record in cache["queries"]:
        query_id = record["query_id"]
        current_query = current_queries[query_id]

        if record["question"] != current_query["question"]:
            raise ValueError(f"Cached question mismatch: {query_id}")

        if record["paper_id"] != current_query["paper_id"]:
            raise ValueError(f"Cached paper mismatch: {query_id}")

        expected_relevant = sorted(dataset.qrels[query_id])

        if record["relevant_ids"] != expected_relevant:
            raise ValueError(f"Cached qrels mismatch: {query_id}")

        expected_candidate_count = min(
            CANDIDATE_DEPTH,
            len(dataset.chunks_by_paper[record["paper_id"]]),
        )

        candidate_ids = [
            item["chunk_id"]
            for item in record["candidates"]
        ]

        if len(candidate_ids) != expected_candidate_count:
            raise ValueError(
                f"Unexpected candidate count for {query_id}: "
                f"expected {expected_candidate_count}, "
                f"got {len(candidate_ids)}"
            )

        if len(set(candidate_ids)) != len(candidate_ids):
            raise ValueError(f"Duplicate candidates found: {query_id}")

        paper_chunk_ids = {
            chunk.chunk_id
            for chunk in dataset.chunks_by_paper[record["paper_id"]]
        }

        if not set(candidate_ids).issubset(paper_chunk_ids):
            raise ValueError(
                f"Candidate from another paper found: {query_id}"
            )

        for candidate in record["candidates"]:
            if candidate["chunk_id"] not in chunks_by_id:
                raise ValueError(
                    f"Unknown candidate chunk: {candidate['chunk_id']}"
                )



def save_checkpoint(output: dict, output_path: Path) -> None:
    """Atomically save evaluation progress."""
    temporary_path = output_path.with_suffix(".tmp")

    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(output, file, indent=2)

    temporary_path.replace(output_path)


def evaluate_model(
    model_key: str,
    model_name: str,
    query_records: list[dict],
    chunks_by_id: dict,
    batch_size: int,
    output: dict,
    output_path: Path,
) -> dict:
    print(f"\n===== Loading {model_key}: {model_name} =====")

    load_start = time.perf_counter()

    reranker = CrossEncoderReranker(
        model_name=model_name,
        batch_size=batch_size,
        max_length=MAX_LENGTH,
    )

    load_time = time.perf_counter() - load_start
    print(f"Model loading time: {load_time:.2f}s")

    previous_result = output["models"].get(model_key, {})
    per_query_results = previous_result.get("per_query", [])

    completed_query_ids = {
        result["query_id"]
        for result in per_query_results
    }

    initial_completed_count = len(completed_query_ids)

    latencies = [
        result["latency_ms"]
        for result in per_query_results
        if "latency_ms" in result
    ]

    print(
        f"Resuming {model_key}: "
        f"{len(completed_query_ids)}/{len(query_records)} queries completed"
    )

    if not completed_query_ids:
        first_record = query_records[0]
        first_candidates = [
            (
                chunks_by_id[item["chunk_id"]],
                item["score"],
            )
            for item in first_record["candidates"]
        ]

        # Warm-up; exclude this from measured query latency.
        reranker.rerank(
            first_record["question"],
            first_candidates,
            top_k=EVALUATION_K,
        )

    output["models"][model_key] = {
        "model_name": model_name,
        "model_load_time_seconds": load_time,
        "status": "in_progress",
        "completed_queries": len(completed_query_ids),
        "per_query": per_query_results,
    }

    save_checkpoint(output, output_path)

    evaluation_start = time.perf_counter()

    for record in query_records:
        query_id = record["query_id"]

        if query_id in completed_query_ids:
            continue

        candidates = [
            (
                chunks_by_id[item["chunk_id"]],
                item["score"],
            )
            for item in record["candidates"]
        ]

        relevant_ids = set(record["relevant_ids"])

        start = time.perf_counter()

        reranked = reranker.rerank(
            query=record["question"],
            candidates=candidates,
            top_k=EVALUATION_K,
        )

        latency_ms = (time.perf_counter() - start) * 1000
        latencies.append(latency_ms)

        retrieved_ids = [
            chunk.chunk_id
            for chunk, _ in reranked
        ]

        candidate_ids = {
            item["chunk_id"]
            for item in record["candidates"]
        }

        candidate_recall_score = candidate_recall(
            list(candidate_ids),
            relevant_ids,
        )

        per_query_results.append(
            {
                "query_id": query_id,
                "paper_id": record["paper_id"],
                "question": record["question"],
                "candidate_recall": candidate_recall_score,
                "retrieved_ids": retrieved_ids,
                "metrics": calculate_metrics(
                    retrieved_ids,
                    relevant_ids,
                    [EVALUATION_K],
                    include_ndcg=True,
                ),
                "latency_ms": latency_ms,
            }
        )

        completed_query_ids.add(query_id)

        output["models"][model_key] = {
            "model_name": model_name,
            "model_load_time_seconds": load_time,
            "status": "in_progress",
            "completed_queries": len(completed_query_ids),
            "per_query": per_query_results,
        }

        # Save after EVERY completed query.
        save_checkpoint(output, output_path)

        if (
            len(completed_query_ids) % 5 == 0
            or len(completed_query_ids) == len(query_records)
        ):
            elapsed = time.perf_counter() - evaluation_start
            remaining = len(query_records) - len(completed_query_ids)

            newly_completed = (
                len(completed_query_ids) - initial_completed_count
            )
            average_seconds = elapsed / max(newly_completed, 1)

            eta_minutes = remaining * average_seconds / 60

            print(
                f"{model_key}: "
                f"{len(completed_query_ids)}/{len(query_records)} queries | "
                f"ETA: {eta_minutes:.1f} min"
            )

    metric_names = per_query_results[0]["metrics"].keys()

    averages = {
        metric: float(
            np.mean([
                result["metrics"][metric]
                for result in per_query_results
            ])
        )
        for metric in metric_names
    }

    result = {
        "model_name": model_name,
        "model_load_time_seconds": load_time,
        "average_reranking_latency_ms": float(np.mean(latencies)),
        "median_reranking_latency_ms": float(
            statistics.median(latencies)
        ),
        "average_candidate_recall": float(
            np.mean([
                item["candidate_recall"]
                for item in per_query_results
            ])
        ),
        "metrics": averages,
        "status": "completed",
        "completed_queries": len(per_query_results),
        "per_query": per_query_results,
    }

    output["models"][model_key] = result
    save_checkpoint(output, output_path)

    del reranker
    gc.collect()

    return result



def main() -> None:
    args = parse_args()

    dataset_dir = args.dataset_dir.resolve()

    cache_path = (
        args.candidate_cache.resolve()
        if args.candidate_cache
        else dataset_dir / "hybrid_top20_candidates.json"
    )

    output_path = (
        args.output.resolve()
        if args.output
        else dataset_dir / "reranker_comparison.json"
    )

    print("===== Loading QASPER dataset =====")

    dataset = load_qasper_dataset(dataset_dir)

    chunks_by_id = {
        chunk.chunk_id: chunk
        for chunk in dataset.chunks
    }

    print(f"Chunks: {len(dataset.chunks)}")
    print(f"Queries: {len(dataset.queries)}")
    print(f"Papers: {len(dataset.chunks_by_paper)}")

    if cache_path.exists() and not args.refresh_candidates:
        print(f"\n===== Loading candidate cache: {cache_path} =====")

        with cache_path.open(encoding="utf-8") as file:
            candidate_cache = json.load(file)

        validate_candidate_cache(
            candidate_cache,
            dataset,
            dataset_dir,
            chunks_by_id,
        )

        print("Candidate cache validated.")

    else:
        candidate_cache = generate_candidate_cache(
            dataset,
            dataset_dir,
            cache_path,
        )

    query_records = candidate_cache["queries"]

    output = {
        "dataset": "qasper",
        "dataset_split": dataset_dir.name,
        "paper_filtering": "oracle",
        "total_queries": len(query_records),
        "total_chunks": len(dataset.chunks),
        "candidate_source": "hybrid_rrf",
        "candidate_depth": CANDIDATE_DEPTH,
        "hybrid_candidate_k": HYBRID_CANDIDATE_K,
        "rrf_k": RRF_K,
        "evaluation_k": EVALUATION_K,
        "embedding_model": EMBEDDING_MODEL,
        "candidate_cache": str(cache_path),
        "candidate_generation": {
            "embedding_time_seconds": candidate_cache.get(
                "embedding_time_seconds"
            ),
            "average_query_embedding_time_ms": candidate_cache.get(
                "average_query_embedding_time_ms"
            ),
            "average_retrieval_time_ms": candidate_cache.get(
                "average_retrieval_time_ms"
            ),
        },
        "models": {},
    }

    if output_path.exists():
        with output_path.open(encoding="utf-8") as file:
            previous_output = json.load(file)

        identity_fields = (
            "dataset",
            "dataset_split",
            "total_queries",
            "candidate_source",
            "candidate_depth",
            "hybrid_candidate_k",
            "rrf_k",
            "candidate_cache",
        )

        if any(
            previous_output.get(field) != output.get(field)
            for field in identity_fields
        ):
            raise ValueError(
                "Existing results belong to a different experiment. "
                "Use a different --output path."
            )

        output["models"] = previous_output.get("models", {})

        print(
            "Resuming existing evaluation. "
            f"Completed models: {list(output['models'])}"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)


    for model_key, model_name in RERANKER_MODELS.items():
        existing = output["models"].get(model_key, {})

        is_completed = (
            existing.get("status") == "completed"
            or (
                len(existing.get("per_query", [])) == len(query_records)
                and "metrics" in existing
            )
        )

        if is_completed:
            print(f"\nSkipping completed model: {model_key}")
            continue

        result = evaluate_model(
            model_key=model_key,
            model_name=model_name,
            query_records=query_records,
            chunks_by_id=chunks_by_id,
            batch_size=args.batch_size,
            output=output,
            output_path=output_path,
        )

        output["models"][model_key] = result
        save_checkpoint(output, output_path)

        print(f"\n===== {model_key} results =====")

        for metric, value in result["metrics"].items():
            print(f"{metric}: {value:.4f}")

        print(
            "Average reranking latency: "
            f"{result['average_reranking_latency_ms']:.2f} ms"
        )

        print(
            "Median reranking latency: "
            f"{result['median_reranking_latency_ms']:.2f} ms"
        )


    baseline = output["models"]["ms_marco"]["metrics"]
    bge = output["models"]["bge_v2_m3"]["metrics"]

    output["bge_minus_ms_marco"] = {
        metric: bge[metric] - baseline[metric]
        for metric in baseline
    }

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(output, file, indent=2)

    print("\n===== Final comparison =====")

    for metric in baseline:
        print(
            f"{metric}: "
            f"MS MARCO={baseline[metric]:.4f} | "
            f"BGE={bge[metric]:.4f} | "
            f"Delta={bge[metric] - baseline[metric]:+.4f}"
        )

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
