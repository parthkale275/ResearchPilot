
import numpy as np
import pytest

from researchpilot.models import Chunk
from researchpilot.retrieval.reranking import CrossEncoderReranker


class FakeCrossEncoder:
    def __init__(self, scores):
        self.scores = np.array(scores, dtype=np.float32)
        self.received_pairs = None

    def predict(
        self,
        pairs,
        batch_size,
        show_progress_bar,
    ):
        self.received_pairs = pairs
        assert batch_size == 32
        assert show_progress_bar is False
        return self.scores


@pytest.fixture
def candidates():
    return [
        (
            Chunk(
                chunk_id="chunk_c",
                document_id="doc_1",
                text="Third candidate",
            ),
            0.8,
        ),
        (
            Chunk(
                chunk_id="chunk_a",
                document_id="doc_1",
                text="First candidate",
            ),
            0.9,
        ),
        (
            Chunk(
                chunk_id="chunk_b",
                document_id="doc_1",
                text="Second candidate",
            ),
            0.7,
        ),
    ]


@pytest.fixture
def reranker():
    instance = CrossEncoderReranker.__new__(CrossEncoderReranker)
    instance.model = FakeCrossEncoder([0.2, 0.9, 0.5])
    instance.batch_size = 32
    return instance


def test_rerank_sorts_by_cross_encoder_score(
    reranker,
    candidates,
):
    results = reranker.rerank(
        query="What is attention?",
        candidates=candidates,
        top_k=3,
    )

    assert [chunk.chunk_id for chunk, _ in results] == [
        "chunk_a",
        "chunk_b",
        "chunk_c",
    ]

    assert [score for _, score in results] == pytest.approx(
        [0.9, 0.5, 0.2]
    )


def test_rerank_preserves_chunk_score_alignment(
    reranker,
    candidates,
):
    results = reranker.rerank(
        query="What is attention?",
        candidates=candidates,
        top_k=3,
    )

    scores = {
        chunk.chunk_id: score
        for chunk, score in results
    }

    assert scores == pytest.approx({
        "chunk_c": 0.2,
        "chunk_a": 0.9,
        "chunk_b": 0.5,
    })


def test_rerank_limits_results(reranker, candidates):
    results = reranker.rerank(
        query="attention",
        candidates=candidates,
        top_k=2,
    )

    assert len(results) == 2
    assert [chunk.chunk_id for chunk, _ in results] == [
        "chunk_a",
        "chunk_b",
    ]


def test_rerank_returns_empty_for_no_candidates(reranker):
    results = reranker.rerank(
        query="attention",
        candidates=[],
    )

    assert results == []


@pytest.mark.parametrize("top_k", [0, -1])
def test_rerank_rejects_invalid_top_k(reranker, candidates, top_k):
    with pytest.raises(ValueError, match="top_k"):
        reranker.rerank(
            query="attention",
            candidates=candidates,
            top_k=top_k,
        )


def test_rerank_rejects_empty_query(reranker, candidates):
    with pytest.raises(ValueError, match="query"):
        reranker.rerank(
            query="   ",
            candidates=candidates,
        )


def test_rerank_uses_chunk_id_for_ties(candidates):
    reranker = CrossEncoderReranker.__new__(CrossEncoderReranker)
    reranker.model = FakeCrossEncoder([0.5, 0.5, 0.5])
    reranker.batch_size = 32

    results = reranker.rerank(
        query="attention",
        candidates=candidates,
        top_k=3,
    )

    assert [chunk.chunk_id for chunk, _ in results] == [
        "chunk_a",
        "chunk_b",
        "chunk_c",
    ]


def test_rerank_rejects_score_count_mismatch(candidates):
    reranker = CrossEncoderReranker.__new__(CrossEncoderReranker)
    reranker.model = FakeCrossEncoder([0.5])
    reranker.batch_size = 32

    with pytest.raises(ValueError, match="Score count"):
        reranker.rerank(
            query="attention",
            candidates=candidates,
        )
