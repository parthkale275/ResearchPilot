
from pathlib import Path

from researchpilot.chunking import chunk_document
from researchpilot.embeddings import SentenceTransformerEmbedder
from researchpilot.ingestion.pdf import PDFParser


PDF_PATH = Path("data/documents/Attention Is All You Need.pdf")


def main():
    parser = PDFParser()
    document = parser.parse(PDF_PATH)

    chunks = chunk_document(document)

    embedder = SentenceTransformerEmbedder()

    embeddings = embedder.embed_chunks(chunks)

    print(f"Total chunks: {len(chunks)}")
    print(f"Embedding matrix shape: {embeddings.shape}")
    print(f"Embedding dimension: {embedder.embedding_dimension}")
    print(f"Data type: {embeddings.dtype}")

    print("\nFirst chunk embedding:")
    print(embeddings[0])

    print("\nEmbedding norm:")
    print(float((embeddings[0] ** 2).sum() ** 0.5))


if __name__ == "__main__":
    main()
