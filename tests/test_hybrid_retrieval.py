import numpy as np
import pytest

from researchpilot.models import Chunk
from researchpilot.retrieval.hybrid import HybridRetriever


def make_chunk(chunk_id: str) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        document_id="test-document",
        text=f"Text for {chunk_id}",
    )


class FakeDenseRetriever:

    def __init__(self, results):
        self.results = results
        self.received_top_k = None
        self.received_query_embedding = None

    def search(self, query_embedding, top_k=5):
        self.received_query_embedding = query_embedding
        self.received_top_k = top_k
        return self.results[:top_k]


class FakeSparseRetriever:

    def __init__(self, results):
        self.results = results
        self.received_top_k = None
        self.received_query = None

    def search(self, query, top_k=5):
        self.received_query = query
        self.received_top_k = top_k
        return self.results[:top_k]


@pytest.fixture
def chunks():
    return {
        "a": make_chunk("a"),
        "b": make_chunk("b"),
        "c": make_chunk("c"),
        "d": make_chunk("d"),
    }


def test_rrf_combines_rankings(chunks):
    dense = FakeDenseRetriever([
        (chunks["a"], 0.9),
        (chunks["b"], 0.8),
        (chunks["c"], 0.7),
    ])

    sparse = FakeSparseRetriever([
        (chunks["b"], 10.0),
        (chunks["c"], 8.0),
        (chunks["d"], 5.0),
    ])

    retriever = HybridRetriever(dense, sparse, rrf_k=60)

    results = retriever.search(
        query="test query",
        query_embedding=np.array([1.0, 0.0]),
        top_k=3,
        candidate_k=3,
    )

    result_ids = [chunk.chunk_id for chunk, _ in results]

    # b appears near the top in both rankings.
    assert result_ids[0] == "b"

    # c also appears in both rankings.
    assert result_ids[1] == "c"


def test_rrf_score_is_calculated_correctly(chunks):
    dense = FakeDenseRetriever([
        (chunks["a"], 0.9),
        (chunks["b"], 0.8),
    ])

    sparse = FakeSparseRetriever([
        (chunks["b"], 10.0),
        (chunks["a"], 8.0),
    ])

    retriever = HybridRetriever(dense, sparse, rrf_k=60)

    results = retriever.search(
        query="test",
        query_embedding=np.array([1.0, 0.0]),
        top_k=2,
        candidate_k=2,
    )

    scores = {
        chunk.chunk_id: score
        for chunk, score in results
    }

    expected_a = (1 / 61) + (1 / 62)
    expected_b = (1 / 62) + (1 / 61)

    assert scores["a"] == pytest.approx(expected_a)
    assert scores["b"] == pytest.approx(expected_b)


def test_chunk_found_by_both_gets_two_contributions(chunks):
    dense = FakeDenseRetriever([
        (chunks["a"], 0.9),
    ])

    sparse = FakeSparseRetriever([
        (chunks["a"], 10.0),
    ])

    retriever = HybridRetriever(dense, sparse)

    results = retriever.search(
        query="test",
        query_embedding=np.array([1.0, 0.0]),
        top_k=1,
        candidate_k=1,
    )

    assert len(results) == 1

    chunk, score = results[0]

    assert chunk.chunk_id == "a"
    assert score == pytest.approx(2 / 61)


def test_chunk_found_by_only_one_retriever_is_kept(chunks):
    dense = FakeDenseRetriever([
        (chunks["a"], 0.9),
    ])

    sparse = FakeSparseRetriever([
        (chunks["b"], 10.0),
    ])

    retriever = HybridRetriever(dense, sparse)

    results = retriever.search(
        query="test",
        query_embedding=np.array([1.0, 0.0]),
        top_k=2,
        candidate_k=2,
    )

    result_ids = {chunk.chunk_id for chunk, _ in results}

    assert result_ids == {"a", "b"}


def test_duplicate_chunks_are_not_returned_twice(chunks):
    dense = FakeDenseRetriever([
        (chunks["a"], 0.9),
        (chunks["b"], 0.8),
    ])

    sparse = FakeSparseRetriever([
        (chunks["a"], 10.0),
        (chunks["b"], 8.0),
    ])

    retriever = HybridRetriever(dense, sparse)

    results = retriever.search(
        query="test",
        query_embedding=np.array([1.0, 0.0]),
        top_k=4,
        candidate_k=4,
    )

    result_ids = [chunk.chunk_id for chunk, _ in results]

    assert len(result_ids) == len(set(result_ids))


def test_top_k_limits_final_results(chunks):
    dense = FakeDenseRetriever([
        (chunks["a"], 0.9),
        (chunks["b"], 0.8),
        (chunks["c"], 0.7),
    ])

    sparse = FakeSparseRetriever([
        (chunks["b"], 10.0),
        (chunks["c"], 8.0),
        (chunks["d"], 5.0),
    ])

    retriever = HybridRetriever(dense, sparse)

    results = retriever.search(
        query="test",
        query_embedding=np.array([1.0, 0.0]),
        top_k=2,
        candidate_k=3,
    )

    assert len(results) == 2


def test_candidate_k_is_passed_to_both_retrievers(chunks):
    dense = FakeDenseRetriever([(chunks["a"], 0.9)])
    sparse = FakeSparseRetriever([(chunks["a"], 10.0)])

    retriever = HybridRetriever(dense, sparse)

    retriever.search(
        query="test",
        query_embedding=np.array([1.0, 0.0]),
        top_k=2,
        candidate_k=4,
    )

    assert dense.received_top_k == 4
    assert sparse.received_top_k == 4


def test_query_is_passed_to_sparse_retriever(chunks):
    dense = FakeDenseRetriever([(chunks["a"], 0.9)])
    sparse = FakeSparseRetriever([(chunks["a"], 10.0)])

    retriever = HybridRetriever(dense, sparse)

    retriever.search(
        query="attention mechanism",
        query_embedding=np.array([1.0, 0.0]),
        top_k=1,
        candidate_k=1,
    )

    assert sparse.received_query == "attention mechanism"


def test_query_embedding_is_passed_to_dense_retriever(chunks):
    dense = FakeDenseRetriever([(chunks["a"], 0.9)])
    sparse = FakeSparseRetriever([(chunks["a"], 10.0)])

    retriever = HybridRetriever(dense, sparse)

    query_embedding = np.array([0.5, 0.5])

    retriever.search(
        query="test",
        query_embedding=query_embedding,
        top_k=1,
        candidate_k=1,
    )

    np.testing.assert_array_equal(
        dense.received_query_embedding,
        query_embedding,
    )


@pytest.mark.parametrize("rrf_k", [0, -1])
def test_invalid_rrf_k(rrf_k):
    dense = FakeDenseRetriever([])
    sparse = FakeSparseRetriever([])

    with pytest.raises(ValueError):
        HybridRetriever(dense, sparse, rrf_k=rrf_k)


@pytest.mark.parametrize("top_k", [0, -1])
def test_invalid_top_k(top_k):
    retriever = HybridRetriever(
        FakeDenseRetriever([]),
        FakeSparseRetriever([]),
    )

    with pytest.raises(ValueError):
        retriever.search(
            query="test",
            query_embedding=np.array([1.0, 0.0]),
            top_k=top_k,
        )


@pytest.mark.parametrize("candidate_k", [0, -1])
def test_invalid_candidate_k(candidate_k):
    retriever = HybridRetriever(
        FakeDenseRetriever([]),
        FakeSparseRetriever([]),
    )

    with pytest.raises(ValueError):
        retriever.search(
            query="test",
            query_embedding=np.array([1.0, 0.0]),
            candidate_k=candidate_k,
        )


def test_candidate_k_cannot_be_less_than_top_k():
    retriever = HybridRetriever(
        FakeDenseRetriever([]),
        FakeSparseRetriever([]),
    )

    with pytest.raises(ValueError):
        retriever.search(
            query="test",
            query_embedding=np.array([1.0, 0.0]),
            top_k=5,
            candidate_k=3,
        )


def test_empty_query_is_rejected():
    retriever = HybridRetriever(
        FakeDenseRetriever([]),
        FakeSparseRetriever([]),
    )

    with pytest.raises(ValueError):
        retriever.search(
            query="   ",
            query_embedding=np.array([1.0, 0.0]),
        )