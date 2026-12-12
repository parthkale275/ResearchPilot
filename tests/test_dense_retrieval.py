
import numpy as np
import pytest

from researchpilot.models import Chunk
from researchpilot.retrieval.dense import DenseRetriever


def make_chunks(count: int) -> list[Chunk]:
    return [
        Chunk(
            chunk_id=f"chunk-{i}",
            document_id="test-document",
            text=f"Text for chunk {i}",
        )
        for i in range(count)
    ]


def test_retrieves_most_similar_chunk_first():
    chunks = make_chunks(3)

    embeddings = np.array([
        [1.0, 0.0],
        [0.0, 1.0],
        [0.8, 0.6],
    ])

    retriever = DenseRetriever(chunks, embeddings)

    results = retriever.search(
        np.array([1.0, 0.0]),
        top_k=3,
    )

    assert results[0][0].chunk_id == "chunk-0"
    assert results[1][0].chunk_id == "chunk-2"
    assert results[2][0].chunk_id == "chunk-1"


def test_similarity_scores_are_correct():
    chunks = make_chunks(2)

    embeddings = np.array([
        [1.0, 0.0],
        [0.0, 1.0],
    ])

    retriever = DenseRetriever(chunks, embeddings)

    results = retriever.search(np.array([1.0, 0.0]), top_k=2)

    assert results[0][1] == pytest.approx(1.0)
    assert results[1][1] == pytest.approx(0.0)


def test_embeddings_are_normalized():
    chunks = make_chunks(2)

    embeddings = np.array([
        [3.0, 4.0],
        [0.0, 5.0],
    ])

    retriever = DenseRetriever(chunks, embeddings)

    norms = np.linalg.norm(retriever.embeddings, axis=1)

    assert np.allclose(norms, 1.0)


def test_query_is_normalized():
    chunks = make_chunks(2)

    embeddings = np.array([
        [1.0, 0.0],
        [0.0, 1.0],
    ])

    retriever = DenseRetriever(chunks, embeddings)

    results = retriever.search(np.array([5.0, 0.0]), top_k=1)

    assert results[0][1] == pytest.approx(1.0)


def test_top_k_limits_results():
    chunks = make_chunks(3)
    embeddings = np.eye(3, dtype=np.float32)

    retriever = DenseRetriever(chunks, embeddings)

    results = retriever.search(np.array([1.0, 0.0, 0.0]), top_k=2)

    assert len(results) == 2


def test_top_k_larger_than_chunks_returns_all():
    chunks = make_chunks(2)
    embeddings = np.eye(2, dtype=np.float32)

    retriever = DenseRetriever(chunks, embeddings)

    results = retriever.search(np.array([1.0, 0.0]), top_k=10)

    assert len(results) == 2


def test_invalid_top_k():
    retriever = DenseRetriever(
        make_chunks(1),
        np.array([[1.0, 0.0]]),
    )

    with pytest.raises(ValueError, match="top_k must be positive"):
        retriever.search(np.array([1.0, 0.0]), top_k=0)


def test_mismatched_embedding_count():
    with pytest.raises(ValueError, match="Number of chunks"):
        DenseRetriever(
            make_chunks(2),
            np.array([[1.0, 0.0]]),
        )


def test_embeddings_must_be_two_dimensional():
    with pytest.raises(ValueError, match="2D matrix"):
        DenseRetriever(
            make_chunks(1),
            np.array([1.0, 0.0]),
        )


def test_zero_document_embedding():
    with pytest.raises(ValueError, match="zero vectors"):
        DenseRetriever(
            make_chunks(1),
            np.array([[0.0, 0.0]]),
        )


def test_query_dimension_mismatch():
    retriever = DenseRetriever(
        make_chunks(1),
        np.array([[1.0, 0.0]]),
    )

    with pytest.raises(ValueError, match="dimensions must match"):
        retriever.search(np.array([1.0, 0.0, 0.0]))


def test_zero_query_embedding():
    retriever = DenseRetriever(
        make_chunks(1),
        np.array([[1.0, 0.0]]),
    )

    with pytest.raises(ValueError, match="zero vector"):
        retriever.search(np.array([0.0, 0.0]))
