
from pathlib import Path

import pytest

from researchpilot.chunking import chunk_document
from researchpilot.models import Document, ParsedPage


def make_document(page_texts: list[str]) -> Document:
    """Create a small synthetic document for chunking tests."""
    return Document(
        document_id="test-document",
        source=Path("test.pdf"),
        pages=[
            ParsedPage(
                page_number=page_number,
                text=text,
            )
            for page_number, text in enumerate(page_texts, start=1)
        ],
    )


def test_chunk_spanning_two_pages():
    document = make_document([
        "one two three",
        "four five six",
    ])

    chunks = chunk_document(document, chunk_size=4, overlap=0)

    assert len(chunks) == 2
    assert chunks[0].text == "one two three four"
    assert chunks[0].page_numbers == [1, 2]
    assert chunks[1].text == "five six"
    assert chunks[1].page_numbers == [2]


def test_chunk_spanning_three_pages():
    document = make_document([
        "one two three",
        "four five six",
        "seven eight nine",
    ])

    chunks = chunk_document(document, chunk_size=8, overlap=0)

    assert chunks[0].text == "one two three four five six seven eight"
    assert chunks[0].page_numbers == [1, 2, 3]


def test_overlap_across_page_boundary():
    document = make_document([
        "one two three four",
        "five six seven eight",
    ])

    chunks = chunk_document(document, chunk_size=5, overlap=2)

    assert len(chunks) == 2

    assert chunks[0].text == "one two three four five"
    assert chunks[1].text == "four five six seven eight"

    assert chunks[0].page_numbers == [1, 2]
    assert chunks[1].page_numbers == [1, 2]


def test_empty_page_between_nonempty_pages():
    document = make_document([
        "one two",
        "",
        "three four",
    ])

    chunks = chunk_document(document, chunk_size=4, overlap=0)

    assert len(chunks) == 1
    assert chunks[0].text == "one two three four"
    assert chunks[0].page_numbers == [1, 3]


def test_document_with_only_empty_pages():
    document = make_document(["", "   ", ""])

    chunks = chunk_document(document)

    assert chunks == []


def test_chunk_word_count():
    document = make_document([
        "one two three four five six seven",
    ])

    chunks = chunk_document(document, chunk_size=3, overlap=0)

    assert len(chunks) == 3
    assert [chunk.metadata["chunk_size"] for chunk in chunks] == [3, 3, 1]


def test_chunk_ids_are_unique():
    document = make_document([
        "one two three four five six",
    ])

    chunks = chunk_document(document, chunk_size=3, overlap=1)

    chunk_ids = [chunk.chunk_id for chunk in chunks]

    assert len(chunk_ids) == len(set(chunk_ids))


@pytest.mark.parametrize("chunk_size", [0, -1])
def test_invalid_chunk_size(chunk_size):
    document = make_document(["one two three"])

    with pytest.raises(ValueError, match="chunk_size must be positive"):
        chunk_document(document, chunk_size=chunk_size)


def test_negative_overlap():
    document = make_document(["one two three"])

    with pytest.raises(ValueError, match="overlap cannot be negative"):
        chunk_document(document, chunk_size=3, overlap=-1)


def test_overlap_must_be_smaller_than_chunk_size():
    document = make_document(["one two three"])

    with pytest.raises(ValueError, match="overlap must be smaller"):
        chunk_document(document, chunk_size=3, overlap=3)


def test_token_limit_splits_chunks():
    document = make_document([
        "one two three four five six seven eight"
    ])

    def count_tokens(text: str) -> int:
        return len(text.split())

    chunks = chunk_document(
        document,
        chunk_size=8,
        overlap=1,
        count_tokens=count_tokens,
        max_tokens=3,
    )

    assert [chunk.text for chunk in chunks] == [
        "one two three",
        "three four five",
        "five six seven",
        "seven eight",
    ]

    assert all(count_tokens(chunk.text) <= 3 for chunk in chunks)


def test_token_counter_and_max_tokens_must_be_passed_together():
    document = make_document(["one two three"])

    with pytest.raises(ValueError, match="Pass both"):
        chunk_document(
            document,
            count_tokens=lambda text: len(text.split()),
        )


def test_max_tokens_must_be_positive():
    document = make_document(["one two three"])

    with pytest.raises(ValueError, match="max_tokens must be positive"):
        chunk_document(
            document,
            count_tokens=lambda text: len(text.split()),
            max_tokens=0,
        )