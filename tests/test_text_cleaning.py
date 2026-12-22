from researchpilot.ingestion.cleaning import (
    build_vocabulary,
    repair_hyphenation,
)


def test_repairs_word_split_across_line():
    vocabulary = {"transduction"}

    result = repair_hyphenation("transduc-\ntion", vocabulary)

    assert result == "transduction"


def test_preserves_real_hyphenated_word():
    vocabulary = {"sequence-aligned", "sequence", "aligned"}

    result = repair_hyphenation("sequence-\naligned", vocabulary)

    assert result == "sequence-aligned"


def test_uses_joined_word_when_available():
    vocabulary = {"attention", "mechanism", "attentionmechanism"}

    result = repair_hyphenation("attention-\nmechanism", vocabulary)

    assert result == "attentionmechanism"


def test_build_vocabulary():
    texts = [
        "The transduc-\ntion model uses attention.",
        "A sequence-aligned architecture.",
    ]

    vocabulary = build_vocabulary(texts)

    assert "attention" in vocabulary
    assert "sequence-aligned" in vocabulary
    assert "transduc" not in vocabulary
    assert "tion" not in vocabulary


def test_repairs_hyphenation_across_multiple_newlines():
    vocabulary = {"convolutional"}

    result = repair_hyphenation("Convolu-\n\n\n tional", vocabulary)

    assert result == "Convolutional"


def test_removes_standalone_hyphen_lines():
    vocabulary = {"this"}

    result = repair_hyphenation("First paragraph.\n\n-\n\nthis is text.", vocabulary)

    assert "-" not in result
    assert "this is text." in result


def test_preserves_hyphenated_reference_term():
    vocabulary = {"attention-based", "attention", "based"}

    result = repair_hyphenation("attention-\n\nbased", vocabulary)

    assert result == "attention-based"
