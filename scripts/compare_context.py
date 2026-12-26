"""Evidence reaching the model, with and without reranking. No LLM calls."""

import json
from pathlib import Path
from statistics import fmean

from researchpilot.embeddings import SentenceTransformerEmbedder
from researchpilot.pipeline import load_chunks
from researchpilot.retrieval.dense import DenseRetriever
from researchpilot.retrieval.hybrid import HybridRetriever
from researchpilot.retrieval.reranking import CrossEncoderReranker
from researchpilot.retrieval.sparse import BM25Retriever

ROOT = Path(__file__).resolve().parents[1]
CUTOFFS = [5, 10]


def coverage(question: dict, ranked_ids: list[str], k: int) -> tuple[set, set]:
    """Evidence IDs found in the top k, and facts whose evidence is all found."""
    top = set(ranked_ids[:k])
    evidence = {
        item["evidence_id"]
        for item in question["evidence"]
        if top & set(item["chunk_ids"])
    }
    facts = {
        fact["fact_id"]
        for fact in question["expected_facts"]
        if set(fact["evidence_ids"]) <= evidence
    }
    return evidence, facts


def reciprocal_rank(question: dict, ranked_ids: list[str]) -> float:
    relevant = {cid for item in question["evidence"] for cid in item["chunk_ids"]}

    for rank, chunk_id in enumerate(ranked_ids[:10], start=1):
        if chunk_id in relevant:
            return 1 / rank

    return 0.0


def main() -> None:
    chunks = load_chunks(ROOT / "data/evaluation/custom/chunks_token_cleaned.jsonl")
    path = ROOT / "data/evaluation/generation/questions.json"
    questions = [
        question
        for question in json.loads(path.read_text("utf-8"))["questions"]
        if question["answerable"]
    ]

    embedder = SentenceTransformerEmbedder()
    retriever = HybridRetriever(
        DenseRetriever(chunks, embedder.embed_chunks(chunks)),
        BM25Retriever(chunks),
    )
    reranker = CrossEncoderReranker()

    rankings = {"hybrid": [], "reranked": []}

    for question in questions:
        text = question["question"]
        candidates = retriever.search(
            text, embedder.embed_query(text), top_k=20, candidate_k=100
        )
        results = {
            "hybrid": candidates,
            "reranked": reranker.rerank(text, candidates, top_k=20),
        }

        for name, ranked in results.items():
            rankings[name].append([chunk.chunk_id for chunk, _ in ranked])

    total_evidence = sum(len(q["evidence"]) for q in questions)
    total_facts = sum(len(q["expected_facts"]) for q in questions)

    print(f"{'setup':<10}{'k':>3}{'evidence':>10}{'facts':>8}{'questions':>11}")

    for name, ranked in rankings.items():
        for k in CUTOFFS:
            evidence = facts = complete = 0

            for question, ids in zip(questions, ranked, strict=True):
                found_evidence, found_facts = coverage(question, ids, k)
                evidence += len(found_evidence)
                facts += len(found_facts)
                complete += len(found_facts) == len(question["expected_facts"])

            print(
                f"{name:<10}{k:>3}{f'{evidence}/{total_evidence}':>10}"
                f"{f'{facts}/{total_facts}':>8}{f'{complete}/{len(questions)}':>11}"
            )

    for name, ranked in rankings.items():
        mrr = fmean(map(reciprocal_rank, questions, ranked))
        print(f"{name} MRR@10: {mrr:.4f}")

    print("\nStill missing facts in the reranked top 5:")

    for question, ids in zip(questions, rankings["reranked"], strict=True):
        _, found_facts = coverage(question, ids, 5)
        missing = [
            fact["fact_id"]
            for fact in question["expected_facts"]
            if fact["fact_id"] not in found_facts
        ]

        if missing:
            print(f"  {question['query_id']}: {', '.join(missing)}")


if __name__ == "__main__":
    main()