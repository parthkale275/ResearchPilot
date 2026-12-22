
from pathlib import Path

import pymupdf
import pytest

from researchpilot.ingestion.pdf import PDFParser


@pytest.fixture
def sample_pdf(tmp_path: Path) -> Path:
    pdf_path = tmp_path / "sample.pdf"

    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text((72, 72), "ResearchPilot PDF test")

        page = pdf.new_page()
        page.insert_text((72, 72), "Second page content")

        pdf.save(pdf_path)

    return pdf_path


def test_parse_pdf_returns_document(sample_pdf: Path):
    parser = PDFParser()

    document = parser.parse(sample_pdf)

    assert document.source == sample_pdf.resolve()
    assert document.metadata["filename"] == "sample.pdf"
    assert document.metadata["file_type"] == "pdf"
    assert document.metadata["page_count"] == 2


def test_parse_pdf_extracts_page_text(sample_pdf: Path):
    parser = PDFParser()

    document = parser.parse(sample_pdf)

    assert "ResearchPilot PDF test" in document.pages[0].text
    assert "Second page content" in document.pages[1].text


def test_parse_pdf_preserves_page_numbers(sample_pdf: Path):
    parser = PDFParser()

    document = parser.parse(sample_pdf)

    assert [page.page_number for page in document.pages] == [1, 2]


def test_parse_pdf_preserves_block_metadata(sample_pdf: Path):
    parser = PDFParser()

    document = parser.parse(sample_pdf)

    blocks = document.pages[0].metadata["blocks"]

    assert len(blocks) > 0
    assert "text" in blocks[0]
    assert "bbox" in blocks[0]


def test_parse_missing_file():
    parser = PDFParser()

    with pytest.raises(FileNotFoundError):
        parser.parse(Path("nonexistent.pdf"))


def test_parse_unsupported_file(tmp_path: Path):
    text_file = tmp_path / "sample.txt"
    text_file.write_text("Some text")

    parser = PDFParser()

    with pytest.raises(ValueError):
        parser.parse(text_file)


def test_parse_empty_page(tmp_path: Path):
    pdf_path = tmp_path / "empty_page.pdf"

    with pymupdf.open() as pdf:
        pdf.new_page()
        pdf.save(pdf_path)

    parser = PDFParser()
    document = parser.parse(pdf_path)

    assert len(document.pages) == 1
    assert document.pages[0].text == ""
    assert document.pages[0].metadata["blocks"] == []


def create_pdf_with_text(path, lines):
    doc = pymupdf.open()
    page = doc.new_page()

    page.insert_text(
        (72, 72),
        "\n".join(lines),
        fontsize=12,
    )

    doc.save(path)
    doc.close()


def test_parser_repairs_split_word(tmp_path):
    pdf_path = tmp_path / "split_word.pdf"
    create_pdf_with_text(
        pdf_path,
        ["transduc-", "tion"],
    )

    document = PDFParser().parse(pdf_path)

    assert "transduction" in document.pages[0].text
    assert "transduc-\ntion" not in document.pages[0].text


def test_parser_preserves_real_hyphenated_word(tmp_path):
    pdf_path = tmp_path / "hyphenated_word.pdf"
    create_pdf_with_text(
        pdf_path,
        [
            "sequence-aligned",
            "The sequence-aligned architecture is useful.",
        ],
    )

    document = PDFParser().parse(pdf_path)

    assert "sequence-aligned" in document.pages[0].text
