
from pathlib import Path

from researchpilot.chunking import chunk_document
from researchpilot.ingestion.pdf import PDFParser


pdf_path = Path("data/documents/Attention Is All You Need.pdf")

document = PDFParser().parse(pdf_path)

chunks = chunk_document(
    document,
    chunk_size=500,
    overlap=50,
)

print("Document:", document.metadata["filename"])
print("Total pages:", len(document.pages))
print("Total chunks:", len(chunks))

for chunk in chunks[:5]:
    print("\n------------------------------")
    print("Chunk ID:", chunk.chunk_id[:12])
    print("Pages:", chunk.page_numbers)
    print("Words:", chunk.metadata["chunk_size"])
    print("Text:", chunk.text[:300])
