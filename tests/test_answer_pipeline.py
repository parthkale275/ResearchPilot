import pytest

from researchpilot.generation.context import ContextItem
from researchpilot.generation.generator import (
    AnswerClaim,
    GeneratedAnswer,
)
from researchpilot.generation.pipeline import AnswerPipeline
from researchpilot.generation.verification import (
    CitationStatus,
    ClaimVerification,
)
from researchpilot.models import Chunk


class FakeRetriever:
    def __init__(self, results):
        self.results = results
        self.last_query = None
        self.last_embedding = None

    def search(
        self,
        query,
        query_embedding,
        top_k=5,
        candidate_k=10,
    ):
        self.last_query = query
        self.last_embedding = query_embedding
        return self.results


class FakeGenerator:
    def __init__(self, answer):
        self.answer_result = answer

    def generate(self, question, context):
        return self.answer_result


class FakeVerifier:
    def __init__(self, results):
        self.results = results

    def verify(self, answer, context):
        return self.results


def make_context():
    return ContextItem(
        chunk_id="chunk-1",
        document_id="paper-1",
        text="The Transformer uses self-attention mechanisms.",
        page_numbers=[1],
        metadata={},
    )


def test_complete_answer_pipeline():
    chunk = make_context()

    generated = GeneratedAnswer(
        claims=[
            AnswerClaim(
                text="The Transformer uses self-attention.",
                evidence_ids=["chunk-1"],
            )
        ],
        abstained=False,
        abstention_reason="",
    )

    verification = [
        ClaimVerification(
            claim_index=0,
            claim_text="The Transformer uses self-attention.",
            evidence_ids=["chunk-1"],
            status=CitationStatus.SUPPORTED,
            rationale="Directly supported by the passage.",
        )
    ]

    retriever = FakeRetriever([(chunk, 0.9)])
    generator = FakeGenerator(generated)
    verifier = FakeVerifier(verification)

    pipeline = AnswerPipeline(
        retriever=retriever,
        query_encoder=lambda query: [0.1, 0.2, 0.3],
        generator=generator,
        verifier=verifier,
    )

    result = pipeline.answer("What mechanism does the Transformer use?")

    assert not result.abstained
    assert len(result.claims) == 1
    assert len(result.supported_claims) == 1
    assert result.unsupported_claims == []

    claim = result.claims[0]

    assert claim.text == generated.claims[0].text
    assert claim.citations.citations[0].page_numbers == [1]
    assert claim.verification.status == CitationStatus.SUPPORTED


def test_pipeline_abstains_when_no_evidence_is_retrieved():
    pipeline = AnswerPipeline(
        retriever=FakeRetriever([]),
        query_encoder=lambda query: [0.1, 0.2],
        generator=FakeGenerator(None),
        verifier=FakeVerifier([]),
    )

    result = pipeline.answer("What does the paper say?")

    assert result.abstained
    assert result.claims == []
    assert "No supporting evidence" in result.abstention_reason


def test_pipeline_preserves_partially_supported_claims():
    chunk = make_context()

    generated = GeneratedAnswer(
        claims=[
            AnswerClaim(
                text="The Transformer uses self-attention.",
                evidence_ids=["chunk-1"],
            )
        ],
        abstained=False,
        abstention_reason="",
    )

    verification = [
        ClaimVerification(
            claim_index=0,
            claim_text=generated.claims[0].text,
            evidence_ids=["chunk-1"],
            status=CitationStatus.PARTIALLY_SUPPORTED,
            rationale="Only part of the claim is established.",
        )
    ]

    pipeline = AnswerPipeline(
        retriever=FakeRetriever([(chunk, 0.9)]),
        query_encoder=lambda query: [0.1, 0.2],
        generator=FakeGenerator(generated),
        verifier=FakeVerifier(verification),
    )

    result = pipeline.answer("Explain the mechanism.")

    assert len(result.partially_supported_claims) == 1
    assert result.supported_claims == []


def test_pipeline_preserves_unsupported_claims():
    chunk = make_context()

    generated = GeneratedAnswer(
        claims=[
            AnswerClaim(
                text="The Transformer uses convolution.",
                evidence_ids=["chunk-1"],
            )
        ],
        abstained=False,
        abstention_reason="",
    )

    verification = [
        ClaimVerification(
            claim_index=0,
            claim_text=generated.claims[0].text,
            evidence_ids=["chunk-1"],
            status=CitationStatus.UNSUPPORTED,
            rationale="The passage does not establish this.",
        )
    ]

    pipeline = AnswerPipeline(
        retriever=FakeRetriever([(chunk, 0.9)]),
        query_encoder=lambda query: [0.1, 0.2],
        generator=FakeGenerator(generated),
        verifier=FakeVerifier(verification),
    )

    result = pipeline.answer("What mechanism is used?")

    assert len(result.unsupported_claims) == 1
    assert result.supported_claims == []


def test_pipeline_returns_generator_abstention():
    chunk = make_context()

    generated = GeneratedAnswer(
        claims=[],
        abstained=True,
        abstention_reason="The retrieved evidence is insufficient.",
    )

    pipeline = AnswerPipeline(
        retriever=FakeRetriever([(chunk, 0.9)]),
        query_encoder=lambda query: [0.1, 0.2],
        generator=FakeGenerator(generated),
        verifier=FakeVerifier([]),
    )

    result = pipeline.answer("What is the paper's conclusion?")

    assert result.abstained
    assert result.claims == []
    assert "insufficient" in result.abstention_reason


def test_pipeline_rejects_empty_question():
    pipeline = AnswerPipeline(
        retriever=FakeRetriever([]),
        query_encoder=lambda query: [0.1],
        generator=FakeGenerator(None),
        verifier=FakeVerifier([]),
    )

    import pytest

    with pytest.raises(ValueError, match="Question cannot be empty"):
        pipeline.answer("   ")


def test_pipeline_validates_retrieval_parameters():
    import pytest

    with pytest.raises(ValueError, match="candidate_k"):
        AnswerPipeline(
            retriever=FakeRetriever([]),
            query_encoder=lambda query: [0.1],
            generator=FakeGenerator(None),
            verifier=FakeVerifier([]),
            top_k=10,
            candidate_k=5,
        )


class RecordingRetriever:
    def search(self, query, query_embedding, top_k=5, candidate_k=10):
        self.top_k = top_k
        chunks = [
            Chunk(f"c{i}", "paper", f"text {i}", page_numbers=[1]) for i in range(8)
        ]
        return [(chunk, 1.0) for chunk in chunks[:top_k]]


class ReversingReranker:
    def rerank(self, query, candidates, top_k=5):
        self.received = len(candidates)
        return candidates[::-1][:top_k]


class CapturingGenerator:
    def generate(self, question, context):
        self.context_ids = [item.chunk_id for item in context]
        return GeneratedAnswer([], True, "stop here")


def run_pipeline(reranker):
    retriever = RecordingRetriever()
    generator = CapturingGenerator()
    AnswerPipeline(
        retriever=retriever,
        query_encoder=lambda question: [1.0],
        generator=generator,
        verifier=None,
        top_k=2,
        candidate_k=10,
        reranker=reranker,
        rerank_depth=6,
    ).answer("question")

    return retriever, generator


def test_reranker_sees_all_candidates_and_sets_context_order():
    reranker = ReversingReranker()
    retriever, generator = run_pipeline(reranker)

    assert retriever.top_k == 6
    assert reranker.received == 6
    assert generator.context_ids == ["c5", "c4"]


def test_without_reranker_context_is_retrieval_top_k():
    retriever, generator = run_pipeline(None)

    assert retriever.top_k == 2
    assert generator.context_ids == ["c0", "c1"]


def test_rerank_depth_cannot_exceed_candidate_k():
    with pytest.raises(ValueError, match="rerank_depth"):
        AnswerPipeline(
            retriever=None,
            query_encoder=None,
            generator=None,
            verifier=None,
            candidate_k=10,
            reranker=ReversingReranker(),
        )
