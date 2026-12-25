
from dataclasses import dataclass

from researchpilot.models import Chunk


@dataclass
class ContextItem:
    chunk_id: str
    document_id: str
    text: str
    page_numbers: list[int]
    metadata: dict


class ContextAssembler:
    def __init__(self, max_chunks: int = 5):
        if max_chunks <= 0:
            raise ValueError("max_chunks must be positive")

        self.max_chunks = max_chunks

    def assemble(
        self,
        results: list[tuple[Chunk, float]],
    ) -> list[ContextItem]:
        context = []
        seen_ids = set()

        for chunk, _ in results:
            if chunk.chunk_id in seen_ids:
                continue

            if not chunk.text.strip():
                continue

            if not chunk.page_numbers:
                continue

            context.append(
                ContextItem(
                    chunk_id=chunk.chunk_id,
                    document_id=chunk.document_id,
                    text=chunk.text,
                    page_numbers=chunk.page_numbers.copy(),
                    metadata=chunk.metadata.copy(),
                )
            )

            seen_ids.add(chunk.chunk_id)

            if len(context) >= self.max_chunks:
                break

        return context