
import hashlib
from collections.abc import Callable

from researchpilot.models import Chunk, Document
from researchpilot.provenance import build_page_segments


def chunk_document(
    document: Document,
    chunk_size: int = 500,
    overlap: int = 50,
    count_tokens: Callable[[str], int] | None = None,
    max_tokens: int | None = None,
) -> list[Chunk]:

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    if overlap < 0:
        raise ValueError("overlap cannot be negative")

    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    if (count_tokens is None) != (max_tokens is None):
        raise ValueError("Pass both count_tokens and max_tokens, or neither")

    if max_tokens is not None and max_tokens <= 0:
        raise ValueError("max_tokens must be positive")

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

        if count_tokens is not None:
            end = _fit_to_tokens(
                words,
                start,
                end,
                count_tokens,
                max_tokens,
            )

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
                    "page_segments": build_page_segments(
                        words[start:end],
                        word_pages[start:end],
                    ),
                },
            )
        )

        chunk_index += 1

        if end == len(words):
            break

        start = max(end - overlap, start + 1)

    return chunks


def _fit_to_tokens(
    words: list[str],
    start: int,
    end: int,
    count_tokens: Callable[[str], int],
    max_tokens: int,
) -> int:
    """Find the largest end position that fits within the token budget."""

    first_word_tokens = count_tokens(words[start])

    if first_word_tokens > max_tokens:
        raise ValueError(
            f"A single word exceeds the token limit of {max_tokens}"
        )

    low = start + 1
    high = end

    while low < high:
        middle = (low + high + 1) // 2
        text = " ".join(words[start:middle])

        if count_tokens(text) <= max_tokens:
            low = middle
        else:
            high = middle - 1

    return low