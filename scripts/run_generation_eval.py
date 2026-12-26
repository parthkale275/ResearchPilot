"""Run the generation evaluation and save everything needed to score it."""

import argparse
import csv
import json
import time
from dataclasses import asdict
from pathlib import Path

from researchpilot.embeddings import SentenceTransformerEmbedder
from researchpilot.generation.context import ContextAssembler
from researchpilot.generation.generator import AnswerGenerator
from researchpilot.generation.pipeline import AnswerPipeline
from researchpilot.generation.verification import CitationVerifier
from researchpilot.pipeline import load_chunks
from researchpilot.retrieval.dense import DenseRetriever
from researchpilot.retrieval.hybrid import HybridRetriever
from researchpilot.retrieval.reranking import CrossEncoderReranker
from researchpilot.retrieval.sparse import BM25Retriever

ROOT = Path(__file__).resolve().parents[1]
CHUNKS_PATH = ROOT / "data/evaluation/custom/chunks_token_cleaned.jsonl"
QUESTIONS_PATH = ROOT / "data/evaluation/generation/questions.json"
TOP_K = 10
CANDIDATE_K = 100
RERANK_DEPTH = 20


class RecordingGenerator:
    """Remembers the context and raw answer of the latest question."""

    def __init__(self, generator):
        self.generator = generator
        self.context = []
        self.answer = None

    def generate(self, question, context):
        self.context = context
        self.answer = self.generator.generate(question, context)
        return self.answer


def build_record(question, result, recorder) -> dict:
    context_ids = [item.chunk_id for item in recorder.context]
    evidence_in_context = {
        item["evidence_id"]
        for item in question["evidence"]
        if set(item["chunk_ids"]) & set(context_ids)
    }
    annotated_pages = {item["page_number"] for item in question["evidence"]}
    claims = []

    for claim, raw in zip(result.claims, recorder.answer.claims, strict=True):
        citations = []

        for citation in claim.citations.citations:
            citations.append(
                {
                    **asdict(citation),
                    "quotes": raw.quotes.get(citation.evidence_id, []),
                    "on_annotated_page": bool(
                        set(citation.page_numbers) & annotated_pages
                    ),
                }
            )

        claims.append(
            {
                "text": claim.text,
                "status": claim.verification.status.value,
                "rationale": claim.verification.rationale,
                "citations": citations,
            }
        )

    return {
        "query_id": question["query_id"],
        "category": question["category"],
        "question": question["question"],
        "answerable": question["answerable"],
        "abstained": result.abstained,
        "abstention_reason": result.abstention_reason,
        "claims": claims,
        "context_chunk_ids": context_ids,
        "facts_in_context": [
            fact["fact_id"]
            for fact in question["expected_facts"]
            if set(fact["evidence_ids"]) <= evidence_in_context
        ],
        "timings": result.timings,
    }


def save(path: Path, output: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(output, indent=2), encoding="utf-8")
    temporary.replace(path)


def ratio(values: list[bool]) -> str:
    return f"{sum(values)}/{len(values)}"


def summarise(records: list[dict]) -> None:
    answerable = [r for r in records if r["answerable"]]
    unanswerable = [r for r in records if not r["answerable"]]
    claims = [claim for r in records for claim in r["claims"]]
    citations = [c for claim in claims for c in claim["citations"]]
    answerable_citations = [
        c for r in answerable for claim in r["claims"] for c in claim["citations"]
    ]

    print(f"\nQuestions completed: {len(records)}")
    print(f"Unanswerable, abstained: {ratio([r['abstained'] for r in unanswerable])}")
    print(f"Answerable, abstained: {ratio([r['abstained'] for r in answerable])}")
    supported = [claim["status"] == "SUPPORTED" for claim in claims]
    print(f"Claims judged supported: {ratio(supported)}")
    print(f"Quotes located: {ratio([c['page_exact'] for c in citations])}")
    print(
        "Citations on an annotated page: "
        f"{ratio([c['on_annotated_page'] for c in answerable_citations])}"
    )


def write_scoring_sheet(path: Path, questions: list[dict], records: dict) -> None:
    if path.exists():
        print(f"Kept your existing scoring sheet: {path}")
        return

    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            ["query_id", "fact_id", "expected_fact", "in_context", "answer", "score"]
        )

        for question in questions:
            record = records.get(question["query_id"])

            if record is None:
                continue

            answer = " ".join(claim["text"] for claim in record["claims"])

            for fact in question["expected_facts"]:
                writer.writerow(
                    [
                        question["query_id"],
                        fact["fact_id"],
                        fact["text"],
                        fact["fact_id"] in record["facts_in_context"],
                        answer or "(abstained)",
                        "",
                    ]
                )

    print(f"Scoring sheet: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", default="baseline")
    parser.add_argument("--limit", type=int, help="Only the first N questions")
    parser.add_argument("--delay", type=float, default=10.0, help="Seconds between")
    args = parser.parse_args()

    output_dir = ROOT / "data/evaluation/generation/runs" / args.run_name
    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / "results.json"

    questions = json.loads(QUESTIONS_PATH.read_text("utf-8"))["questions"]
    questions = questions[: args.limit]

    generator = AnswerGenerator()
    config = {
        "model": generator.model_name,
        "top_k": TOP_K,
        "candidate_k": CANDIDATE_K,
        "rerank_depth": RERANK_DEPTH,
    }
    output = {"config": config, "results": {}}

    if results_path.exists():
        output = json.loads(results_path.read_text("utf-8"))

        if output["config"] != config:
            raise ValueError("Settings changed. Use a new --run-name.")

    chunks = load_chunks(CHUNKS_PATH)
    embedder = SentenceTransformerEmbedder()
    recorder = RecordingGenerator(generator)
    pipeline = AnswerPipeline(
        retriever=HybridRetriever(
            DenseRetriever(chunks, embedder.embed_chunks(chunks)),
            BM25Retriever(chunks),
        ),
        query_encoder=embedder.embed_query,
        generator=recorder,
        verifier=CitationVerifier(generator),
        context_assembler=ContextAssembler(max_chunks=TOP_K),
        top_k=TOP_K,
        candidate_k=CANDIDATE_K,
        reranker=CrossEncoderReranker(),
        rerank_depth=RERANK_DEPTH,
    )

    for question in questions:
        query_id = question["query_id"]

        if query_id in output["results"]:
            continue

        try:
            result = pipeline.answer(question["question"])
            output["results"][query_id] = build_record(question, result, recorder)
        except Exception as error:  # keep going; rerun to retry failures
            print(f"{query_id}: FAILED: {error}")
        else:
            save(results_path, output)
            print(f"{query_id}: done")

        time.sleep(args.delay)

    records = output["results"]
    summarise(list(records.values()))
    missing = [q["query_id"] for q in questions if q["query_id"] not in records]

    if missing:
        print(f"\nNot completed: {', '.join(missing)}. Run the same command again.")
    elif args.limit is None:
        write_scoring_sheet(output_dir / "facts.csv", questions, records)

    print(f"Results: {results_path}")


if __name__ == "__main__":
    main()