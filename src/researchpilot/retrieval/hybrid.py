from collections import defaultdict

from researchpilot.models import Chunk
from researchpilot.retrieval.dense import DenseRetriever
from researchpilot.retrieval.sparse import BM25Retriever


class HybridRetriever:
    """
    Combines dense and sparse retrieval rankings using
    Reciprocal Rank Fusion (RRF).
    """

    def __init__(
        self,
        dense_retriever: DenseRetriever,
        sparse_retriever: BM25Retriever,
        rrf_k: int = 60,
    ):
        if rrf_k <= 0:
            raise ValueError("rrf_k must be positive")

        self.dense_retriever = dense_retriever
        self.sparse_retriever = sparse_retriever
        self.rrf_k = rrf_k

    def search(
        self,
        query: str,
        query_embedding,
        top_k: int = 5,
        candidate_k: int = 10,
    ) -> list[tuple[Chunk, float]]:
        """
        Retrieve candidates from dense and sparse retrievers,
        fuse their rankings using RRF, and return the top results.

        Args:
            query: Original text query for BM25.
            query_embedding: Embedding of the query for dense retrieval.
            top_k: Number of final results to return.
            candidate_k: Number of candidates requested from each retriever.
        """

        if not query.strip():
            raise ValueError("Query cannot be empty")

        if top_k <= 0:
            raise ValueError("top_k must be positive")

        if candidate_k <= 0:
            raise ValueError("candidate_k must be positive")

        if candidate_k < top_k:
            raise ValueError("candidate_k must be greater than or equal to top_k")

        # Retrieve ranked candidates from both systems.
        dense_results = self.dense_retriever.search(
            query_embedding,
            top_k=candidate_k,
        )

        sparse_results = self.sparse_retriever.search(
            query,
            top_k=candidate_k,
        )

        # Store the fused score and corresponding Chunk for each chunk ID.
        rrf_scores = defaultdict(float)
        chunks_by_id = {}

        # Add contributions from dense retrieval.
        for rank, (chunk, _) in enumerate(dense_results, start=1):
            chunk_id = chunk.chunk_id

            rrf_scores[chunk_id] += 1.0 / (self.rrf_k + rank)
            chunks_by_id[chunk_id] = chunk

        # Add contributions from sparse retrieval.
        for rank, (chunk, _) in enumerate(sparse_results, start=1):
            chunk_id = chunk.chunk_id

            rrf_scores[chunk_id] += 1.0 / (self.rrf_k + rank)
            chunks_by_id[chunk_id] = chunk

        # Sort by descending RRF score.
        # Chunk ID provides deterministic ordering when scores are tied.
        ranked_chunk_ids = sorted(
            rrf_scores,
            key=lambda chunk_id: (-rrf_scores[chunk_id], chunk_id),
        )

        return [
            (chunks_by_id[chunk_id], float(rrf_scores[chunk_id]))
            for chunk_id in ranked_chunk_ids[:top_k]
        ]