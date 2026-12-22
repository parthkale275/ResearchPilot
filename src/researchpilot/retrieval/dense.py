
import numpy as np

from researchpilot.models import Chunk


class DenseRetriever:

    def __init__(
        self,
        chunks: list[Chunk],
        embeddings: np.ndarray,
    ):
        embeddings = np.asarray(embeddings, dtype=np.float32)

        if not np.all(np.isfinite(embeddings)):
            raise ValueError("Embeddings must contain only finite values")

        if embeddings.ndim != 2:
            raise ValueError("Embeddings must be a 2D matrix")

        if len(chunks) != embeddings.shape[0]:
            raise ValueError(
                "Number of chunks must match number of embeddings"
            )

        if embeddings.shape[1] == 0:
            raise ValueError("Embedding dimension cannot be zero")

        norms = np.linalg.norm(embeddings, axis=1)

        if np.any(norms == 0):
            raise ValueError("Embeddings cannot contain zero vectors")

        self.chunks = chunks
        self.embeddings = embeddings / norms[:, np.newaxis]

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
    ) -> list[tuple[Chunk, float]]:

        if top_k <= 0:
            raise ValueError("top_k must be positive")

        if not self.chunks:
            return []

        top_k = min(top_k, len(self.chunks))

        query_embedding = np.asarray(
            query_embedding,
            dtype=np.float32,
        )

        if not np.all(np.isfinite(query_embedding)):
            raise ValueError("Query embedding must contain only finite values")

        if query_embedding.ndim != 1:
            raise ValueError("Query embedding must be a 1D vector")

        if query_embedding.shape[0] != self.embeddings.shape[1]:
            raise ValueError("Query and document dimensions must match")

        query_norm = np.linalg.norm(query_embedding)

        if query_norm == 0:
            raise ValueError("Query embedding cannot be a zero vector")

        query_embedding = query_embedding / query_norm

        scores = self.embeddings @ query_embedding

        chunk_ids = np.asarray(
            [chunk.chunk_id for chunk in self.chunks]
        )

        ranked_indices = np.lexsort(
            (chunk_ids, -scores)
        )[:top_k]

        return [
            (self.chunks[index], float(scores[index]))
            for index in ranked_indices
        ]
