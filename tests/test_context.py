
from researchpilot.generation.context import ContextAssembler
from researchpilot.models import Chunk


def make_chunk(chunk_id: str) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        document_id="paper-1",
        text=f"Evidence {chunk_id}",
        page_numbers=[2, 3],
        metadata={"section_name": "Introduction"},
    )


def test_context_assembler_preserves_provenance():
    chunk = make_chunk("chunk-1")

    context = ContextAssembler().assemble([(chunk, 0.9)])

    assert len(context) == 1
    assert context[0].chunk_id == "chunk-1"
    assert context[0].document_id == "paper-1"
    assert context[0].page_numbers == [2, 3]
    assert context[0].metadata["section_name"] == "Introduction"


def test_context_assembler_removes_duplicates():
    chunk = make_chunk("chunk-1")

    context = ContextAssembler().assemble(
        [(chunk, 0.9), (chunk, 0.8)]
    )

    assert len(context) == 1


def test_context_assembler_respects_max_chunks():
    results = [
        (make_chunk(f"chunk-{i}"), 1.0 - i * 0.1)
        for i in range(10)
    ]

    context = ContextAssembler(max_chunks=3).assemble(results)

    assert len(context) == 3


def test_context_assembler_skips_invalid_evidence():
    chunk = make_chunk("chunk-1")
    chunk.page_numbers = []

    context = ContextAssembler().assemble([(chunk, 0.9)])

    assert context == []