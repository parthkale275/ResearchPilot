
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
