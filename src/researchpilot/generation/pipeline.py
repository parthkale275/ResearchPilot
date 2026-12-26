
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from researchpilot.generation.citations import (
    ResolvedClaim,
    resolve_citations,
)
from researchpilot.generation.context import ContextAssembler
from researchpilot.generation.generator import (
    AnswerGenerator,
    GeneratedAnswer,
)
from researchpilot.generation.verification import (
    CitationStatus,
    CitationVerifier,
    ClaimVerification,
)


@dataclass
class VerifiedClaim:
    text: str
    citations: ResolvedClaim
    verification: ClaimVerification | None


@dataclass
class AnswerResult:
    claims: list[VerifiedClaim]
    abstained: bool
    abstention_reason: str
    timings: dict[str, float] = field(default_factory=dict)

    @property
    def supported_claims(self) -> list[VerifiedClaim]:
        return [
            claim for claim in self.claims
            if claim.verification is not None
            and claim.verification.status == CitationStatus.SUPPORTED
        ]

    @property
    def partially_supported_claims(self) -> list[VerifiedClaim]:
        return [
            claim for claim in self.claims
            if claim.verification is not None
            and claim.verification.status
            == CitationStatus.PARTIALLY_SUPPORTED
        ]

    @property
    def unsupported_claims(self) -> list[VerifiedClaim]:
        return [
            claim for claim in self.claims
            if claim.verification is not None
            and claim.verification.status == CitationStatus.UNSUPPORTED
        ]


class AnswerPipeline:
    def __init__(
        self,
        retriever: Any,
        query_encoder: Callable[[str], Any],
        generator: AnswerGenerator,
        verifier: CitationVerifier,
        context_assembler: ContextAssembler | None = None,
        top_k: int = 5,
        candidate_k: int = 50,
        verify_citations: bool = True,
        reranker: Any | None = None,
        rerank_depth: int = 20,
    ) -> None:
        if top_k <= 0:
            raise ValueError("top_k must be positive")

        if candidate_k < top_k:
            raise ValueError("candidate_k must be >= top_k")

        if reranker is not None and not top_k <= rerank_depth <= candidate_k:
            raise ValueError("rerank_depth must be between top_k and candidate_k")

        self.retriever = retriever
        self.query_encoder = query_encoder
        self.generator = generator
        self.verifier = verifier
        self.context_assembler = (
            context_assembler or ContextAssembler(max_chunks=top_k)
        )
        self.top_k = top_k
        self.candidate_k = candidate_k
        self.verify_citations = verify_citations
        self.reranker = reranker
        self.rerank_depth = rerank_depth

    def answer(self, question: str) -> AnswerResult:
        total_start = time.perf_counter()
        timings = {}

        if not question.strip():
            raise ValueError("Question cannot be empty")

        # Query encoding
        start = time.perf_counter()
        query_embedding = self.query_encoder(question)
        timings["query_encoding"] = time.perf_counter() - start

        # Retrieval
        start = time.perf_counter()
        retrieved = self.retriever.search(
            question,
            query_embedding,
            top_k=self.rerank_depth if self.reranker else self.top_k,
            candidate_k=self.candidate_k,
        )
        timings["retrieval"] = time.perf_counter() - start

        if self.reranker:
            start = time.perf_counter()
            retrieved = self.reranker.rerank(question, retrieved, top_k=self.top_k)
            timings["reranking"] = time.perf_counter() - start

        # Context assembly
        start = time.perf_counter()
        context = self.context_assembler.assemble(retrieved)
        timings["context_assembly"] = time.perf_counter() - start

        if not context:
            timings["total"] = time.perf_counter() - total_start
            return AnswerResult(
                claims=[],
                abstained=True,
                abstention_reason="No supporting evidence was retrieved.",
                timings=timings,
            )

        # Answer generation
        start = time.perf_counter()
        generated: GeneratedAnswer = self.generator.generate(
            question,
            context,
        )
        timings["generation"] = time.perf_counter() - start

        if generated.abstained:
            timings["total"] = time.perf_counter() - total_start
            return AnswerResult(
                claims=[],
                abstained=True,
                abstention_reason=generated.abstention_reason,
                timings=timings,
            )

        # Citation resolution
        start = time.perf_counter()
        resolved = resolve_citations(generated, context)
        timings["citation_resolution"] = time.perf_counter() - start

        if self.verify_citations:
            start = time.perf_counter()
            verifications = self.verifier.verify(generated, context)
            timings["verification"] = time.perf_counter() - start

            if len(resolved) != len(verifications):
                raise ValueError(
                    "Citation resolution and verification results do not match"
                )

            claims = [
                VerifiedClaim(
                    text=resolved_claim.text,
                    citations=resolved_claim,
                    verification=verification,
                )
                for resolved_claim, verification in zip(
                    resolved,
                    verifications,
                    strict=True,
                )
            ]
        else:
            claims = [
                VerifiedClaim(
                    text=resolved_claim.text,
                    citations=resolved_claim,
                    verification=None,
                )
                for resolved_claim in resolved
            ]

        timings["total"] = time.perf_counter() - total_start

        return AnswerResult(
            claims=claims,
            abstained=False,
            abstention_reason="",
            timings=timings,
        )