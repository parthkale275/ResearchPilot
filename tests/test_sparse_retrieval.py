
import pytest

from researchpilot.models import Chunk
from researchpilot.retrieval.sparse import BM25Retriever


def make_chunks(texts: list[str]) -> list[Chunk]:
    return [
        Chunk(
            chunk_id=f"chunk-{i}",
            document_id="test-document",
            text=text,
        )
        for i, text in enumerate(texts)
    ]


# -------------------------
# Retrieval
# -------------------------

def test_retrieves_matching_chunk():
    chunks = make_chunks([
        "The cat is sleeping",
        "The dog is playing",
        "The cat is running",
    ])

    retriever = BM25Retriever(chunks)

    results = retriever.search("cat")

    retrieved_ids = [chunk.chunk_id for chunk, score in results]

    assert "chunk-0" in retrieved_ids
    assert "chunk-2" in retrieved_ids
    assert "chunk-1" not in retrieved_ids


def test_retrieves_more_relevant_chunk_first():
    chunks = make_chunks([
        "The transformer uses attention mechanisms",
        "Attention attention attention mechanisms",
        "The model uses recurrent neural networks",
    ])

    retriever = BM25Retriever(chunks)

    results = retriever.search("attention mechanisms")

    assert results[0][0].chunk_id == "chunk-1"


def test_returns_results_in_descending_score_order():
    chunks = make_chunks([
        "attention",
        "attention attention",
        "attention attention attention",
    ])

    retriever = BM25Retriever(chunks)

    results = retriever.search("attention")

    scores = [score for chunk, score in results]

    assert scores == sorted(scores, reverse=True)


def test_no_matching_terms_returns_empty_list():
    chunks = make_chunks([
        "The cat is sleeping",
        "The dog is playing",
    ])

    retriever = BM25Retriever(chunks)

    results = retriever.search("transformer")

    assert results == []


def test_top_k_limits_results():
    chunks = make_chunks([
        "attention mechanisms",
        "attention layers",
        "attention models",
    ])

    retriever = BM25Retriever(chunks)

    results = retriever.search("attention", top_k=2)

    assert len(results) == 2


# -------------------------
# Tokenization
# -------------------------

def test_tokenization_converts_text_to_lowercase():
    tokens = BM25Retriever._tokenize("Transformer ATTENTION Model")

    assert tokens == ["transformer", "attention", "model"]


def test_tokenization_removes_punctuation():
    tokens = BM25Retriever._tokenize("attention, mechanisms! (model).")

    assert tokens == ["attention", "mechanisms", "model"]


# -------------------------
# Index construction
# -------------------------

def test_document_frequency_counts_documents():
    chunks = make_chunks([
        "attention model",
        "attention mechanism",
        "transformer model",
    ])

    retriever = BM25Retriever(chunks)

    assert retriever.document_frequency["attention"] == 2
    assert retriever.document_frequency["model"] == 2
    assert retriever.document_frequency["transformer"] == 1


def test_inverted_index_stores_term_frequencies():
    chunks = make_chunks([
        "attention attention model",
        "attention transformer",
    ])

    retriever = BM25Retriever(chunks)

    assert retriever.inverted_index["attention"] == {
        0: 2,
        1: 1,
    }

    assert retriever.inverted_index["model"] == {
        0: 1,
    }


# -------------------------
# Validation
# -------------------------

def test_invalid_k1():
    chunks = make_chunks(["attention"])

    with pytest.raises(ValueError, match="k1 must be positive"):
        BM25Retriever(chunks, k1=0)


@pytest.mark.parametrize("b", [-0.1, 1.1])
def test_invalid_b(b):
    chunks = make_chunks(["attention"])

    with pytest.raises(ValueError, match="b must be between 0 and 1"):
        BM25Retriever(chunks, b=b)


def test_invalid_top_k():
    chunks = make_chunks(["attention"])

    retriever = BM25Retriever(chunks)

    with pytest.raises(ValueError, match="top_k must be positive"):
        retriever.search("attention", top_k=0)


def test_empty_query():
    chunks = make_chunks(["attention"])

    retriever = BM25Retriever(chunks)

    with pytest.raises(ValueError, match="Query cannot be empty"):
        retriever.search("   ")


def test_empty_document_collection():
    retriever = BM25Retriever([])

    results = retriever.search("attention")

    assert results == []


def test_query_with_only_punctuation():
    chunks = make_chunks(["attention mechanisms"])

    retriever = BM25Retriever(chunks)

    results = retriever.search("!!!")

    assert results == []
