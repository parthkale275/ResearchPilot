
import pytest

from researchpilot.generation.citations import resolve_citations
from researchpilot.generation.context import ContextItem
from researchpilot.generation.generator import (
    AnswerClaim,
    GeneratedAnswer,
)


def make_context():
    return [
        ContextItem(
            chunk_id="chunk-1",
            document_id="paper-1",
            text="Evidence one.",
            page_numbers=[3, 4, 3],
            metadata={},
        ),
        ContextItem(
            chunk_id="chunk-2",
            document_id="paper-1",
            text="Evidence two.",
            page_numbers=[7],
            metadata={},
        ),
    ]


def test_resolves_evidence_ids_to_pages():
    answer = GeneratedAnswer(
        claims=[
            AnswerClaim(
                text="The model uses attention.",
                evidence_ids=["chunk-1"],
            )
        ],
        abstained=False,
        abstention_reason="",
    )

    result = resolve_citations(answer, make_context())

    assert result[0].text == "The model uses attention."
    assert result[0].citations[0].evidence_id == "chunk-1"
    assert result[0].citations[0].document_id == "paper-1"
    assert result[0].citations[0].page_numbers == [3, 4]


def test_resolves_multiple_evidence_sources():
    answer = GeneratedAnswer(
        claims=[
            AnswerClaim(
                text="Combined finding.",
                evidence_ids=["chunk-1", "chunk-2"],
            )
        ],
        abstained=False,
        abstention_reason="",
    )

    result = resolve_citations(answer, make_context())

    assert len(result[0].citations) == 2
    assert result[0].citations[1].page_numbers == [7]


def test_rejects_unknown_evidence_id():
    answer = GeneratedAnswer(
        claims=[
            AnswerClaim(
                text="Unsupported.",
                evidence_ids=["unknown"],
            )
        ],
        abstained=False,
        abstention_reason="",
    )

    with pytest.raises(ValueError, match="Unknown evidence ID"):
        resolve_citations(answer, make_context())


def test_abstained_answer_has_no_claims():
    answer = GeneratedAnswer(
        claims=[],
        abstained=True,
        abstention_reason="Insufficient evidence.",
    )

    assert resolve_citations(answer, make_context()) == []
