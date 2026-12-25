
from sentence_transformers import CrossEncoder

from researchpilot.models import Chunk


class CrossEncoderReranker:
    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        batch_size: int = 32,
        max_length: int = 512,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")

        if max_length <= 0:
            raise ValueError("max_length must be positive")

        self.model = CrossEncoder(
            model_name,
            max_length=max_length,
        )
        self.batch_size = batch_size

    @staticmethod
    def _format_passage(chunk: Chunk) -> str:
        parts = [
            chunk.metadata.get("paper_title"),
            chunk.metadata.get("section_name"),
            chunk.text,
        ]
        return "\n".join(part for part in parts if part)

    def rerank(
        self,
        query: str,
        candidates: list[tuple[Chunk, float]],
        top_k: int = 5,
    ) -> list[tuple[Chunk, float]]:
        if not query.strip():
            raise ValueError("query cannot be empty")

        if top_k <= 0:
            raise ValueError("top_k must be positive")

        if not candidates:
            return []

        pairs = [
            (query, self._format_passage(chunk))
            for chunk, _ in candidates
        ]

        scores = self.model.predict(
            pairs,
            batch_size=self.batch_size,
            show_progress_bar=False,
        )

        if len(scores) != len(candidates):
            raise ValueError("Score count does not match candidate count")

        results = [
            (chunk, float(score))
            for (chunk, _), score in zip(candidates, scores, strict=True)
        ]

        results.sort(
            key=lambda item: (-item[1], item[0].chunk_id)
        )

        return results[:top_k]
