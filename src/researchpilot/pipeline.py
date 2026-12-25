import json
from pathlib import Path

from researchpilot.chunking import chunk_document
from researchpilot.embeddings import SentenceTransformerEmbedder
from researchpilot.ingestion.pdf import PDFParser
from researchpilot.models import Chunk


def build_chunks(
    pdf_path: Path,
    embedder: SentenceTransformerEmbedder,
) -> list[Chunk]:
    document = PDFParser().parse(pdf_path)

    return chunk_document(
        document,
        chunk_size=500,
        overlap=50,
        count_tokens=embedder.count_tokens,
        max_tokens=embedder.max_tokens,
    )




def load_chunks(catalogue_path: Path) -> list[Chunk]:
    chunks = []

    with catalogue_path.open(encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue

            data = json.loads(line)

            chunks.append(
                Chunk(
                    chunk_id=data["chunk_id"],
                    document_id=data["document_id"],
                    text=data["text"],
                    metadata=data.get("metadata", {}),
                    page_numbers=data["page_numbers"],
                )
            )

    if not chunks:
        raise ValueError("Chunk catalogue is empty")

    chunk_ids = [chunk.chunk_id for chunk in chunks]

    if len(chunk_ids) != len(set(chunk_ids)):
        raise ValueError("Duplicate chunk IDs found in catalogue")

    return chunks
