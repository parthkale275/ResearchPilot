"""Map text back to the PDF pages it came from."""

import unicodedata
from itertools import groupby


def build_page_segments(words: list[str], word_pages: list[int]) -> list[dict]:
    """Group consecutive words from the same page."""
    pairs = zip(words, word_pages, strict=True)

    return [
        {"page": page, "text": " ".join(word for word, _ in group)}
        for page, group in groupby(pairs, key=lambda pair: pair[1])
    ]


def _normalize(text: str) -> str:
    # NFKC folds ligatures and superscripts; normalize middle dots in formulas.
    text = unicodedata.normalize("NFKC", text).replace("·", "*")
    return " ".join(text.casefold().split())


def locate_pages(quote: str, segments: list[dict]) -> list[int]:
    """Pages covered by every occurrence of quote. Empty if it is not found."""
    needle = _normalize(quote)

    if not needle:
        return []

    text = ""
    spans = []

    for segment in segments:
        part = _normalize(segment["text"])

        if text:
            text += " "

        spans.append((len(text), len(text) + len(part), segment["page"]))
        text += part

    pages = set()
    start = text.find(needle)

    while start != -1:
        end = start + len(needle)
        pages.update(page for low, high, page in spans if start < high and end > low)
        start = text.find(needle, start + 1)

    return sorted(pages)
