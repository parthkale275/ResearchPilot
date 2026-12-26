
import json
from pathlib import Path

from researchpilot.embeddings import SentenceTransformerEmbedder
from researchpilot.pipeline import build_chunks

PROJECT_ROOT = Path(__file__).resolve().parents[1]

PDF_PATH = PROJECT_ROOT / "data/documents/Attention Is All You Need.pdf"

# Temporary output: do not overwrite the old catalogue yet.
OUTPUT_PATH = (
    PROJECT_ROOT
    / "data/evaluation/custom/chunks_token_cleaned.jsonl"
)


def main():
    embedder = SentenceTransformerEmbedder()
    chunks = build_chunks(PDF_PATH, embedder)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_PATH.open("w", encoding="utf-8") as file:
        for chunk in chunks:
            record = {
                "chunk_id": chunk.chunk_id,
                "document_id": chunk.document_id,
                "text": chunk.text,
                "page_numbers": chunk.page_numbers,
                "metadata": chunk.metadata,
            }

            file.write(json.dumps(record, ensure_ascii=False) + "\n")

    token_counts = [
        embedder.count_tokens(chunk.text)
        for chunk in chunks
    ]

    print(f"PDF: {PDF_PATH.name}")
    print(f"Total chunks: {len(chunks)}")
    print(f"Maximum tokens: {max(token_counts)}")
    print(f"Minimum tokens: {min(token_counts)}")
    print(f"Average tokens: {sum(token_counts) / len(token_counts):.2f}")
    print(f"Saved catalogue: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
