
from pathlib import Path

from researchpilot.ingestion.pdf import PDFParser


pdf_path = Path("data/documents/Attention Is All You Need.pdf")

parser = PDFParser()
document = parser.parse(pdf_path)

print("Document ID:", document.document_id)
print("Source:", document.source)
print("Total pages:", len(document.pages))

for page in document.pages[:3]:
    print(f"\n===== PAGE {page.page_number} =====")
    print(page.text[:1000])
    print("Number of blocks:", len(page.metadata["blocks"]))
