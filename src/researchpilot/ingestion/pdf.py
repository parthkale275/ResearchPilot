
import hashlib
from pathlib import Path

import pymupdf

from researchpilot.ingestion.base import DocumentParser
from researchpilot.ingestion.cleaning import (
    build_vocabulary,
    repair_hyphenation,
)
from researchpilot.models import Document, ParsedPage


class PDFParser(DocumentParser):

    def parse(self, file_path: Path) -> Document:
        file_path = Path(file_path)

        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        if not file_path.is_file():
            raise ValueError(f"Not a file: {file_path}")

        if file_path.suffix.lower() != ".pdf":
            raise ValueError(f"Unsupported file format: {file_path.suffix}")

        try:
            pages = []

            with pymupdf.open(file_path) as pdf:
                for page_index, page in enumerate(pdf):
                    page_dict = page.get_text("dict")

                    blocks = []
                    extracted_text = []

                    for block in page_dict["blocks"]:
                        if block["type"] != 0:
                            continue

                        block_text = "\n".join(
                            "".join(span["text"] for span in line["spans"])
                            for line in block["lines"]
                        ).strip()

                        if not block_text:
                            continue

                        blocks.append({
                            "text": block_text,
                            "bbox": block["bbox"],
                        })

                        extracted_text.append(block_text)

                    pages.append(
                        ParsedPage(
                            page_number=page_index + 1,
                            text="\n\n".join(extracted_text),
                            metadata={
                                "blocks": blocks,
                                "width": page.rect.width,
                                "height": page.rect.height,
                            },
                        )
                    )

            # Repair words split across line breaks.
            vocabulary = build_vocabulary([page.text for page in pages])

            for page in pages:
                page.text = repair_hyphenation(page.text, vocabulary)

        except Exception as exc:
            raise RuntimeError(
                f"Failed to parse PDF {file_path}: {exc}"
            ) from exc

        document_hash = hashlib.sha256(
            file_path.read_bytes()
        ).hexdigest()

        return Document(
            document_id=document_hash,
            source=file_path.resolve(),
            pages=pages,
            metadata={
                "filename": file_path.name,
                "file_type": "pdf",
                "page_count": len(pages),
                "file_size_bytes": file_path.stat().st_size,
            },
        )
