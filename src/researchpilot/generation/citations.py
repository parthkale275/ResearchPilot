
from dataclasses import dataclass

from researchpilot.generation.context import ContextItem
from researchpilot.generation.generator import GeneratedAnswer
from researchpilot.provenance import locate_pages


@dataclass
class ResolvedCitation:
    evidence_id: str
    document_id: str
    page_numbers: list[int]
    # False means no quote was located, so these are all the chunk's pages.
    page_exact: bool = False


@dataclass
class ResolvedClaim:
    text: str
    citations: list[ResolvedCitation]


def resolve_citations(
    answer: GeneratedAnswer,
    context: list[ContextItem],
) -> list[ResolvedClaim]:
    """Resolve model-generated evidence IDs to trusted source pages."""

    context_by_id = {}

    for item in context:
        if item.chunk_id in context_by_id:
            raise ValueError(f"Duplicate context ID: {item.chunk_id}")

        context_by_id[item.chunk_id] = item

    resolved_claims = []

    for claim in answer.claims:
        citations = []

        for evidence_id in claim.evidence_ids:
            item = context_by_id.get(evidence_id)

            if item is None:
                raise ValueError(
                    f"Unknown evidence ID: {evidence_id}"
                )

            segments = item.metadata.get("page_segments", [])
            found = [
                locate_pages(quote, segments)
                for quote in claim.quotes.get(evidence_id, [])
            ]
            exact = bool(found) and all(found)
            pages = set().union(*found) if exact else set(item.page_numbers)

            citations.append(
                ResolvedCitation(
                    evidence_id=item.chunk_id,
                    document_id=item.document_id,
                    page_numbers=sorted(pages),
                    page_exact=exact,
                )
            )

        resolved_claims.append(
            ResolvedClaim(
                text=claim.text,
                citations=citations,
            )
        )

    return resolved_claims