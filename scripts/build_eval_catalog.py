
import json
from pathlib import Path

from researchpilot.chunking import chunk_document
from researchpilot.ingestion.pdf import PDFParser


PDF_PATH = Path("data/documents/Attention Is All You Need.pdf")
OUTPUT_PATH = Path("data/evaluation/custom/chunks.jsonl")


def main():
    parser = PDFParser()
    document = parser.parse(PDF_PATH)

    chunks = chunk_document(document)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_PATH.open("w", encoding="utf-8") as file:
        for chunk in chunks:
            record = {
                "chunk_id": chunk.chunk_id,
                "document_id": chunk.document_id,
                "text": chunk.text,
                "page_numbers": chunk.page_numbers,
            }

            file.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"Document: {document.source.name}")
    print(f"Total chunks: {len(chunks)}")
    print(f"Saved catalogue: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
