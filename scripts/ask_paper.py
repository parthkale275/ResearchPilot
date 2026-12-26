
import argparse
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

PROJECT_ROOT = Path(__file__).resolve().parents[1]

CHUNKS_PATH = (
    PROJECT_ROOT
    / "data/evaluation/custom/chunks_token_cleaned.jsonl"
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--skip-verification",
        action="store_true",
        help="Skip LLM-based citation verification",
    )
    parser.add_argument(
        "--no-rerank",
        action="store_true",
        help="Send the Hybrid top 5 straight to the model",
    )
    parser.add_argument("question", nargs="*")

    args = parser.parse_args()
    question = " ".join(args.question).strip()

    if not question:
        question = input("Ask a question about the paper: ").strip()

    if not question:
        raise ValueError("Question cannot be empty")

    print("\n===== Loading paper chunks =====")

    chunks = load_chunks(CHUNKS_PATH)
    print(f"Loaded {len(chunks)} chunks")

    print("\n===== Loading embedding model =====")

    embedder = SentenceTransformerEmbedder()

    print(
        f"Embedding dimension: {embedder.embedding_dimension}"
    )

    print("\n===== Building retrieval system =====")

    embeddings = embedder.embed_chunks(chunks)

    dense_retriever = DenseRetriever(
        chunks=chunks,
        embeddings=embeddings,
    )

    sparse_retriever = BM25Retriever(chunks)

    hybrid_retriever = HybridRetriever(
        dense_retriever=dense_retriever,
        sparse_retriever=sparse_retriever,
    )

    print("Hybrid retriever ready")

    print("\n===== Initializing generation =====")

    generator = AnswerGenerator()
    verifier = CitationVerifier(generator)

    answer_pipeline = AnswerPipeline(
        retriever=hybrid_retriever,
        query_encoder=embedder.embed_query,
        generator=generator,
        verifier=verifier,
        context_assembler=ContextAssembler(max_chunks=10),
        top_k=10,
        candidate_k=100,
        verify_citations=not args.skip_verification,
        reranker=None if args.no_rerank else CrossEncoderReranker(),
        rerank_depth=20,
    )

    print("\n===== Generating answer =====")

    result = answer_pipeline.answer(question)

    print("\n" + "=" * 60)
    print("RESEARCHPILOT ANSWER")
    print("=" * 60)

    if result.abstained:
        print("\nABSTAINED")
        print(result.abstention_reason)
        return

    for index, claim in enumerate(result.claims, start=1):

        print(f"\nClaim {index}:")
        print(claim.text)

        if claim.verification is not None:
            print(f"Status: {claim.verification.status.value}")
            print(f"Reason: {claim.verification.rationale}")
        else:
            print("Status: NOT VERIFIED")

        print("\nCitations:")

        for citation in claim.citations.citations:
            pages = ", ".join(
                str(page) for page in citation.page_numbers
            )

            if not citation.page_exact:
                pages += " (approximate: quote not located)"

            print(
                f"  - Document: {citation.document_id}"
                f" | Pages: {pages}"
                f" | Evidence: {citation.evidence_id}"
            )

    if args.skip_verification:
        print("\nCitation verification was skipped.")
        print("Generated claims are NOT VERIFIED.")
    else:
        print("\n" + "=" * 60)
        print("VERIFICATION SUMMARY")
        print("=" * 60)

        print(f"Total claims: {len(result.claims)}")
        print(f"Supported: {len(result.supported_claims)}")
        print(f"Partially supported: {len(result.partially_supported_claims)}")
        print(f"Unsupported: {len(result.unsupported_claims)}")

    print("\n" + "=" * 60)
    print("PERFORMANCE BREAKDOWN")
    print("=" * 60)

    for stage, duration in result.timings.items():
        print(f"{stage.replace('_', ' ').title():25s}: {duration:.3f}s")

if __name__ == "__main__":
    main()
