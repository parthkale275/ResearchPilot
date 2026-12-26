from researchpilot.chunking import chunk_document
from researchpilot.generation.citations import resolve_citations
from researchpilot.generation.context import ContextAssembler
from researchpilot.generation.generator import AnswerClaim, GeneratedAnswer
from researchpilot.models import Document, ParsedPage


def resolve(quotes):
    document = Document(
        "doc",
        "paper.pdf",
        [
            ParsedPage(2, "The encoder has six layers."),
            ParsedPage(3, "We used the Adam optimizer."),
        ],
    )
    chunk = chunk_document(document)[0]
    context = ContextAssembler().assemble([(chunk, 1.0)])
    claim = AnswerClaim("claim", [chunk.chunk_id], {chunk.chunk_id: quotes})
    answer = GeneratedAnswer([claim], False, "")

    return resolve_citations(answer, context)[0].citations[0]


def test_quote_resolves_to_its_own_page():
    citation = resolve(["we used the  Adam optimizer"])

    assert citation.page_numbers == [3]
    assert citation.page_exact


def test_quote_across_a_page_break_cites_both_pages():
    assert resolve(["six layers. We used"]).page_numbers == [2, 3]


def test_unknown_quote_is_marked_approximate():
    citation = resolve(["this text is not in the paper"])

    assert citation.page_numbers == [2, 3]
    assert not citation.page_exact


def test_one_bad_quote_is_not_reported_as_exact():
    assert not resolve(["Adam optimizer", "invented text"]).page_exact
