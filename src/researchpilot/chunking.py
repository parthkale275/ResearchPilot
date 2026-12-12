
import hashlib

from researchpilot.models import Chunk, Document


def chunk_document(
    document: Document,
    chunk_size: int = 500,
    overlap: int = 50,
) -> list[Chunk]:

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    if overlap < 0:
        raise ValueError("overlap cannot be negative")

    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    # Combine all pages while retaining the page number of each word.
    words = []
    word_pages = []

    for page in document.pages:
        page_words = page.text.split()

        words.extend(page_words)
        word_pages.extend([page.page_number] * len(page_words))

    chunks = []

    start = 0
    chunk_index = 0

    while start < len(words):
        end = min(start + chunk_size, len(words))

        chunk_text = " ".join(words[start:end])

        # Identify all pages contributing words to this chunk.
        page_numbers = list(dict.fromkeys(word_pages[start:end]))

        chunk_id = hashlib.sha256(
            f"{document.document_id}:{chunk_index}:{chunk_text}".encode()
        ).hexdigest()

        chunks.append(
            Chunk(
                chunk_id=chunk_id,
                document_id=document.document_id,
                text=chunk_text,
                page_numbers=page_numbers,
                metadata={
                    "source": str(document.source),
                    "chunk_index": chunk_index,
                    "chunk_size": end - start,
                    "word_start": start,
                    "word_end": end,
                    "configured_chunk_size": chunk_size,
                    "overlap": overlap,
                    "start_page": page_numbers[0],
                    "end_page": page_numbers[-1],
                },
            )
        )

        chunk_index += 1

        if end == len(words):
            break

        start = end - overlap

    return chunks
