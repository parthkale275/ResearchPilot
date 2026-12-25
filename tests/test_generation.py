
import json
from types import SimpleNamespace

import pytest

from researchpilot.generation.context import ContextItem
from researchpilot.generation.generator import AnswerGenerator


class FakeModels:
    def __init__(self, response):
        self.response = response
        self.last_request = None

    def generate_content(self, **kwargs):
        self.last_request = kwargs
        return SimpleNamespace(text=json.dumps(self.response))


class FakeClient:
    def __init__(self, response):
        self.models = FakeModels(response)


def make_context():
    return [
        ContextItem(
            chunk_id="chunk-1",
            document_id="paper-1",
            text="The Transformer uses self-attention.",
            page_numbers=[3],
            metadata={"section_name": "Introduction"},
        )
    ]


def make_response():
    return {
        "claims": [
            {
                "text": "The Transformer uses self-attention.",
                "evidence_ids": ["chunk-1"],
            }
        ],
        "abstained": False,
        "abstention_reason": "",
    }


def test_generator_returns_grounded_answer():
    client = FakeClient(make_response())
    generator = AnswerGenerator(client=client)

    result = generator.generate(
        "What does the Transformer use?",
        make_context(),
    )

    assert result.abstained is False
    assert result.answer == "The Transformer uses self-attention."
    assert result.claims[0].evidence_ids == ["chunk-1"]


def test_generator_rejects_unknown_evidence_id():
    response = make_response()
    response["claims"][0]["evidence_ids"] = ["unknown-chunk"]

    generator = AnswerGenerator(client=FakeClient(response))

    with pytest.raises(ValueError, match="unknown evidence ID"):
        generator.generate("Question?", make_context())


def test_generator_handles_empty_context():
    client = FakeClient(make_response())
    generator = AnswerGenerator(client=client)

    result = generator.generate("Question?", [])

    assert result.abstained is True
    assert result.claims == []
    assert client.models.last_request is None


def test_generator_rejects_empty_question():
    generator = AnswerGenerator(client=FakeClient(make_response()))

    with pytest.raises(ValueError, match="Question cannot be empty"):
        generator.generate("  ", make_context())


def test_generator_rejects_abstention_with_claims():
    response = make_response()
    response["abstained"] = True

    generator = AnswerGenerator(client=FakeClient(response))

    with pytest.raises(ValueError, match="cannot contain claims"):
        generator.generate("Question?", make_context())
