
import json
from types import SimpleNamespace

import pytest

from researchpilot.generation.context import ContextItem
from researchpilot.generation.generator import (
    AnswerClaim,
    GeneratedAnswer,
)
from researchpilot.generation.verification import (
    CitationStatus,
    CitationVerifier,
)


class FakeModels:
    def __init__(self, response):
        self.response = response
        self.last_request = None

    def generate_content(self, **kwargs):
        self.last_request = kwargs
        return SimpleNamespace(
            text=json.dumps(self.response)
        )


class FakeClient:
    def __init__(self, response):
        self.models = FakeModels(response)


class FakeGenerator:
    def __init__(self, response):
        self.client = FakeClient(response)
        self.model_name = "fake-model"


@pytest.fixture
def context():
    return [
        ContextItem(
            chunk_id="chunk-1",
            document_id="paper-1",
            text="The Transformer uses self-attention mechanisms.",
            page_numbers=[1],
            metadata={},
        ),
        ContextItem(
            chunk_id="chunk-2",
            document_id="paper-1",
            text="Multi-head attention allows the model to attend "
                 "to information from different representation "
                 "subspaces.",
            page_numbers=[2],
            metadata={},
        ),
    ]


@pytest.fixture
def answer():
    return GeneratedAnswer(
        claims=[
            AnswerClaim(
                text="The Transformer uses self-attention.",
                evidence_ids=["chunk-1"],
            ),
            AnswerClaim(
                text="Multi-head attention uses different "
                     "representation subspaces.",
                evidence_ids=["chunk-2"],
            ),
        ],
        abstained=False,
        abstention_reason="",
    )


def test_verify_supported_claims(context, answer):
    response = {
        "verifications": [
            {
                "claim_index": 0,
                "status": "SUPPORTED",
                "rationale": "Directly stated in the evidence.",
            },
            {
                "claim_index": 1,
                "status": "SUPPORTED",
                "rationale": "Directly supported by the passage.",
            },
        ]
    }

    verifier = CitationVerifier(FakeGenerator(response))
    results = verifier.verify(answer, context)

    assert len(results) == 2
    assert results[0].status == CitationStatus.SUPPORTED
    assert results[1].status == CitationStatus.SUPPORTED
    assert results[0].evidence_ids == ["chunk-1"]


def test_verify_partially_supported_claim(context, answer):
    response = {
        "verifications": [
            {
                "claim_index": 0,
                "status": "PARTIALLY_SUPPORTED",
                "rationale": "Only part of the claim is established.",
            },
            {
                "claim_index": 1,
                "status": "UNSUPPORTED",
                "rationale": "The evidence does not establish this.",
            },
        ]
    }

    verifier = CitationVerifier(FakeGenerator(response))
    results = verifier.verify(answer, context)

    assert results[0].status == CitationStatus.PARTIALLY_SUPPORTED
    assert results[1].status == CitationStatus.UNSUPPORTED


def test_abstained_answer_skips_verification(context):
    answer = GeneratedAnswer(
        claims=[],
        abstained=True,
        abstention_reason="Insufficient evidence.",
    )

    verifier = CitationVerifier(FakeGenerator({}))

    assert verifier.verify(answer, context) == []


def test_rejects_unknown_evidence_id(context):
    answer = GeneratedAnswer(
        claims=[
            AnswerClaim(
                text="Some claim.",
                evidence_ids=["unknown"],
            )
        ],
        abstained=False,
        abstention_reason="",
    )

    verifier = CitationVerifier(FakeGenerator({}))

    with pytest.raises(ValueError, match="Unknown evidence ID"):
        verifier.verify(answer, context)


def test_rejects_missing_verification(context, answer):
    response = {
        "verifications": [
            {
                "claim_index": 0,
                "status": "SUPPORTED",
                "rationale": "Supported.",
            }
        ]
    }

    verifier = CitationVerifier(FakeGenerator(response))

    with pytest.raises(ValueError, match="every claim"):
        verifier.verify(answer, context)


def test_rejects_duplicate_claim_index(context, answer):
    response = {
        "verifications": [
            {
                "claim_index": 0,
                "status": "SUPPORTED",
                "rationale": "Supported.",
            },
            {
                "claim_index": 0,
                "status": "UNSUPPORTED",
                "rationale": "Unsupported.",
            },
        ]
    }

    verifier = CitationVerifier(FakeGenerator(response))

    with pytest.raises(ValueError, match="Duplicate claim index"):
        verifier.verify(answer, context)


def test_rejects_invalid_status(context, answer):
    response = {
        "verifications": [
            {
                "claim_index": 0,
                "status": "MAYBE",
                "rationale": "Uncertain.",
            },
            {
                "claim_index": 1,
                "status": "SUPPORTED",
                "rationale": "Supported.",
            },
        ]
    }

    verifier = CitationVerifier(FakeGenerator(response))

    with pytest.raises(ValueError, match="Invalid citation"):
        verifier.verify(answer, context)


def test_rejects_empty_rationale(context, answer):
    response = {
        "verifications": [
            {
                "claim_index": 0,
                "status": "SUPPORTED",
                "rationale": " ",
            },
            {
                "claim_index": 1,
                "status": "SUPPORTED",
                "rationale": "Supported.",
            },
        ]
    }

    verifier = CitationVerifier(FakeGenerator(response))

    with pytest.raises(ValueError, match="rationale"):
        verifier.verify(answer, context)


def test_verifier_receives_only_cited_evidence(context, answer):
    response = {
        "verifications": [
            {
                "claim_index": 0,
                "status": "SUPPORTED",
                "rationale": "Supported.",
            },
            {
                "claim_index": 1,
                "status": "SUPPORTED",
                "rationale": "Supported.",
            },
        ]
    }

    verifier = CitationVerifier(FakeGenerator(response))
    verifier.verify(answer, context)

    prompt = verifier.client.models.last_request["contents"]

    assert "chunk-1" in prompt
    assert "chunk-2" in prompt
    assert "self-attention mechanisms" in prompt
