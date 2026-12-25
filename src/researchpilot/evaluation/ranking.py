from collections.abc import Sequence

from researchpilot.models import Chunk


def get_chunk_ids(
    results: Sequence[tuple[Chunk, float]],
) -> list[str]:
    return [
        chunk.chunk_id
        for chunk, _ in results
    ]