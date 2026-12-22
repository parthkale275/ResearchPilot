
import re

LINE_BREAK_HYPHEN = re.compile(r"\b(\w+)-\n+\s*(\w+)\b")
WORD = re.compile(r"\w+(?:-\w+)*")
STANDALONE_HYPHEN = re.compile(r"(?m)^\s*-\s*$")


def build_vocabulary(texts: list[str]) -> set[str]:
    vocabulary: set[str] = set()

    for text in texts:
        cleaned = LINE_BREAK_HYPHEN.sub(" ", text)
        vocabulary.update(
            word.lower() for word in WORD.findall(cleaned)
        )

    return vocabulary


def repair_hyphenation(text: str, vocabulary: set[str]) -> str:
    def join(match: re.Match[str]) -> str:
        left, right = match.groups()

        hyphenated = f"{left}-{right}"
        joined = f"{left}{right}"

        if hyphenated.lower() in vocabulary:
            return hyphenated

        if joined.lower() in vocabulary:
            return joined

        if left.lower() in vocabulary and right.lower() in vocabulary:
            return hyphenated

        return joined

    text = LINE_BREAK_HYPHEN.sub(join, text)

    # Remove isolated hyphen lines produced by PDF extraction.
    text = STANDALONE_HYPHEN.sub("", text)

    return text
