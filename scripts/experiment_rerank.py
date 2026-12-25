
"""Evaluate the production title-and-section-aware reranker."""

import argparse
import json
import time
from pathlib import Path
from statistics import fmean

from researchpilot.datasets.qasper import load_qasper_dataset
from researchpilot.embeddings import SentenceTransformerEmbedder
from researchpilot.evaluation.aggregation import calculate_averages, calculate_metrics
from researchpilot.evaluation.ranking import get_chunk_ids
from researchpilot.retrieval.dense import DenseRetriever
from researchpilot.retrieval.hybrid import HybridRetriever
from researchpilot.retrieval.reranking import CrossEncoderReranker
from researchpilot.retrieval.sparse import BM25Retriever

DEPTH = 20
CANDIDATE_K = 100
RRF_K = 60


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    args = parser.parse_args()

    dataset = load_qasper_dataset(args.dataset_dir)
    embedder = SentenceTransformerEmbedder()
    reranker = CrossEncoderReranker()

    retrievers = {}

    for paper_id, chunks in dataset.chunks_by_paper.items():
        retrievers[paper_id] = HybridRetriever(
            DenseRetriever(chunks, embedder.embed_chunks(chunks)),
            BM25Retriever(chunks),
            rrf_k=RRF_K,
        )

    baseline_rows = []
    reranked_rows = []
    rankings = []
    latencies = []

    for number, query in enumerate(dataset.queries, start=1):
        question = query["question"]
        relevant = set(dataset.qrels[query["query_id"]])

        candidates = retrievers[query["paper_id"]].search(
            query=question,
            query_embedding=embedder.embed_query(question),
            top_k=DEPTH,
            candidate_k=CANDIDATE_K,
        )

        hybrid_ids = get_chunk_ids(candidates)

        start = time.perf_counter()
        reranked = reranker.rerank(question, candidates, top_k=DEPTH)
        latencies.append((time.perf_counter() - start) * 1000)

        reranked_ids = get_chunk_ids(reranked)

        baseline_metrics = calculate_metrics(
            hybrid_ids, relevant, [5, 10], include_ndcg=True
        )
        reranked_metrics = calculate_metrics(
            reranked_ids, relevant, [5, 10], include_ndcg=True
        )

        baseline_rows.append({"metrics": baseline_metrics})
        reranked_rows.append({"metrics": reranked_metrics})

        rankings.append(
            {
                **query,
                "relevant": sorted(relevant),
                "hybrid": hybrid_ids,
                "title_section": reranked_ids,
            }
        )

        if number % 25 == 0 or number == len(dataset.queries):
            print(f"{number}/{len(dataset.queries)} queries")

    results = {
        "hybrid": calculate_averages(baseline_rows),
        "title_section": calculate_averages(reranked_rows),
    }

    print(f"\n{'method':<18}{'R@5':>8}{'R@10':>8}{'MRR@10':>8}{'nDCG@10':>9}")

    for name, metrics in results.items():
        print(
            f"{name:<18}{metrics['recall@5']:>8.4f}"
            f"{metrics['recall@10']:>8.4f}"
            f"{metrics['mrr@10']:>8.4f}"
            f"{metrics['ndcg@10']:>9.4f}"
        )

    output = {
        "results": results,
        "mean_rerank_ms": fmean(latencies),
        "rankings": rankings,
    }

    path = args.dataset_dir / "rerank_experiment.json"
    path.write_text(json.dumps(output, indent=2), encoding="utf-8")

    print(f"\nMean reranking latency: {output['mean_rerank_ms']:.2f} ms")
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
