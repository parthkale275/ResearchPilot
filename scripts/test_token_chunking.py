from pathlib import Path

from researchpilot.chunking import chunk_document
from researchpilot.embeddings import SentenceTransformerEmbedder
from researchpilot.ingestion.pdf import PDFParser

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PDF_PATH = PROJECT_ROOT / "data/documents/Attention Is All You Need.pdf"


def main() -> None:
    embedder = SentenceTransformerEmbedder()
    document = PDFParser().parse(PDF_PATH)

    chunks = chunk_document(
        document,
        chunk_size=500,
        overlap=50,
        count_tokens=embedder.count_tokens,
        max_tokens=embedder.max_tokens,
    )

    token_counts = [
        embedder.count_tokens(chunk.text)
        for chunk in chunks
    ]

    print(f"PDF: {PDF_PATH.name}")
    print(f"Model token limit: {embedder.max_tokens}")
    print(f"Number of chunks: {len(chunks)}")
    print(f"Maximum chunk tokens: {max(token_counts, default=0)}")
    print(f"Minimum chunk tokens: {min(token_counts, default=0)}")
    print(f"Average chunk tokens: {sum(token_counts) / len(token_counts):.2f}")

    assert all(count <= embedder.max_tokens for count in token_counts)


if __name__ == "__main__":
    main()