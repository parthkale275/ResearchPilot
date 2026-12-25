from researchpilot.evaluation.ranking import get_chunk_ids
from researchpilot.models import Chunk


def test_get_chunk_ids_preserves_order():
    results = [
        (
            Chunk(
                chunk_id="c3",
                document_id="doc1",
                text="Third",
            ),
            0.9,
        ),
        (
            Chunk(
                chunk_id="c1",
                document_id="doc1",
                text="First",
            ),
            0.8,
        ),
        (
            Chunk(
                chunk_id="c2",
                document_id="doc1",
                text="Second",
            ),
            0.7,
        ),
    ]

    assert get_chunk_ids(results) == ["c3", "c1", "c2"]


def test_get_chunk_ids_empty_results():
    assert get_chunk_ids([]) == []