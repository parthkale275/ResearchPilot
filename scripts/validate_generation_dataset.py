import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from researchpilot.ingestion.pdf import PDFParser

ROOT = Path(__file__).resolve().parents[1]

DEFAULT_QUESTIONS = ROOT / "data/evaluation/generation/questions.json"
DEFAULT_CHUNKS = ROOT / "data/evaluation/custom/chunks_token_cleaned.jsonl"

EXPECTED_CATEGORIES = {
    "factual": 5,
    "conceptual": 5,
    "mechanism": 5,
    "comparison": 4,
    "numerical": 4,
    "multi_hop": 3,
    "unanswerable": 4,
}

EXPECTED_QUERY_IDS = {f"q{i:03d}" for i in range(1, 31)}

REQUIRED_FIELDS = {
    "query_id",
    "question",
    "category",
    "answerable",
    "expected_answer",
    "expected_facts",
    "evidence",
    "notes",
}

OPTIONAL_DERIVED_FIELDS = {
    "relevant_chunk_ids",
    "expected_pages",
}

REQUIRED_FACT_FIELDS = {"fact_id", "text", "evidence_ids"}
REQUIRED_EVIDENCE_FIELDS = {
    "evidence_id",
    "document_id",
    "page_number",
    "text",
    "chunk_ids",
}


def normalize_text(text: str) -> str:
    """Collapse whitespace so line-wrap differences do not cause false mismatches."""
    return re.sub(r"\s+", " ", text).strip()


def load_questions(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, dict):
        raise ValueError("Dataset root must be a JSON object.")

    if not isinstance(data.get("questions"), list):
        raise ValueError("'questions' must be a list.")

    return data


def load_chunks(path: Path) -> dict[str, dict[str, Any]]:
    chunks: dict[str, dict[str, Any]] = {}

    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                chunk = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in chunk catalogue at line {line_number}: {exc}"
                ) from exc

            chunk_id = chunk.get("chunk_id")
            pages = chunk.get("page_numbers")
            text = chunk.get("text", "")

            if not isinstance(chunk_id, str) or not chunk_id:
                raise ValueError(f"Invalid chunk_id at catalogue line {line_number}.")

            if chunk_id in chunks:
                raise ValueError(f"Duplicate chunk_id in catalogue: {chunk_id}")

            if (
                not isinstance(pages, list)
                or not pages
                or any(
                    not isinstance(page, int) or isinstance(page, bool) or page <= 0
                    for page in pages
                )
            ):
                raise ValueError(f"Invalid page_numbers for chunk {chunk_id}.")

            if not isinstance(text, str):
                raise ValueError(f"Invalid text for chunk {chunk_id}.")

            chunks[chunk_id] = {
                "page_numbers": pages,
                "text": text,
                "normalized_text": normalize_text(text),
            }

    return chunks


def load_pdf_pages(pdf_path: Path) -> dict[int, str]:
    """Parse PDF into 1-based page_number -> normalized text using project PDFParser."""
    doc = PDFParser().parse(pdf_path)
    return {page.page_number: normalize_text(page.text) for page in doc.pages}


def _is_nonempty_str(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _is_positive_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def validate_dataset(
    data: dict[str, Any],
    chunks: dict[str, dict[str, Any]],
    pdf_pages: dict[int, str] | None = None,
) -> list[str]:
    errors: list[str] = []
    questions = data["questions"]

    if len(questions) != 30:
        errors.append(f"Expected 30 questions, found {len(questions)}.")

    query_ids: list[str] = []
    all_fact_ids: list[str] = []
    all_evidence_ids: list[str] = []
    category_counts: Counter[str] = Counter()

    for index, item in enumerate(questions, start=1):
        prefix = f"Question #{index}"

        if not isinstance(item, dict):
            errors.append(f"{prefix}: must be a JSON object.")
            continue

        missing = REQUIRED_FIELDS - item.keys()
        if missing:
            errors.append(f"{prefix}: missing fields {sorted(missing)}.")
            continue

        query_id = item["query_id"]
        question = item["question"]
        category = item["category"]
        answerable = item["answerable"]
        expected_answer = item["expected_answer"]
        expected_facts = item["expected_facts"]
        evidence_list = item["evidence"]
        notes = item["notes"]

        if not isinstance(query_id, str) or not query_id:
            errors.append(f"{prefix}: invalid query_id.")
        else:
            query_ids.append(query_id)
            prefix = query_id

        if not _is_nonempty_str(question):
            errors.append(f"{prefix}: question must be non-empty.")

        if category not in EXPECTED_CATEGORIES:
            errors.append(f"{prefix}: unknown category '{category}'.")
        else:
            category_counts[category] += 1

        if not isinstance(answerable, bool):
            errors.append(f"{prefix}: answerable must be a boolean.")
            continue

        if not isinstance(notes, str):
            errors.append(f"{prefix}: notes must be a string.")

        if not isinstance(expected_facts, list):
            errors.append(f"{prefix}: expected_facts must be a list.")
            continue

        if not isinstance(evidence_list, list):
            errors.append(f"{prefix}: evidence must be a list.")
            continue

        # Validate optional derived compatibility fields if present
        has_derived_chunks = "relevant_chunk_ids" in item
        has_derived_pages = "expected_pages" in item
        derived_chunks = item.get("relevant_chunk_ids")
        derived_pages = item.get("expected_pages")

        if has_derived_chunks and (
            not isinstance(derived_chunks, list)
            or any(not isinstance(cid, str) or not cid for cid in derived_chunks)
        ):
            errors.append(
                f"{prefix}: relevant_chunk_ids must be a list of non-empty strings."
            )
            has_derived_chunks = False

        if has_derived_pages and (
            not isinstance(derived_pages, list)
            or any(not _is_positive_int(p) for p in derived_pages)
        ):
            errors.append(
                f"{prefix}: expected_pages must contain positive integers."
            )
            has_derived_pages = False

        # Unanswerable questions
        if not answerable:
            if category != "unanswerable":
                errors.append(
                    f"{prefix}: unanswerable question must use 'unanswerable' category."
                )
            if expected_answer is not None:
                errors.append(
                    f"{prefix}: unanswerable question must have expected_answer = null."
                )
            if expected_facts or evidence_list:
                errors.append(
                    f"{prefix}: unanswerable question must have "
                    "empty expected_facts and evidence."
                )
            if has_derived_chunks and derived_chunks:
                errors.append(
                    f"{prefix}: unanswerable question must have "
                    "empty relevant_chunk_ids."
                )
            if has_derived_pages and derived_pages:
                errors.append(
                    f"{prefix}: unanswerable question must have empty expected_pages."
                )
            if expected_facts or evidence_list:
                errors.append(
                    f"{prefix}: unanswerable question must have "
                    "empty expected_facts and evidence."
                )
            if has_derived_chunks and derived_chunks:
                errors.append(
                    f"{prefix}: unanswerable question must have "
                    "empty relevant_chunk_ids."
                )
            continue

        # Answerable questions
        if category == "unanswerable":
            errors.append(
                f"{prefix}: answerable question cannot use 'unanswerable' category."
            )

        if not _is_nonempty_str(expected_answer):
            errors.append(
                f"{prefix}: answerable question needs a non-empty expected_answer."
            )

        if not expected_facts:
            errors.append(
                f"{prefix}: answerable question needs at least one expected fact."
            )

        if not evidence_list:
            errors.append(
                f"{prefix}: answerable question needs at least one evidence record."
            )

        # Validate evidence records
        local_evidence_ids: set[str] = set()
        expected_chunk_union: set[str] = set()
        expected_page_union: set[int] = set()

        for e_idx, ev in enumerate(evidence_list, start=1):
            ep = f"{prefix}.evidence[{e_idx}]"
            if not isinstance(ev, dict):
                errors.append(f"{ep}: must be a JSON object.")
                continue

            ev_missing = REQUIRED_EVIDENCE_FIELDS - ev.keys()
            if ev_missing:
                errors.append(f"{ep}: missing fields {sorted(ev_missing)}.")
                continue

            eid = ev["evidence_id"]
            doc_id = ev["document_id"]
            page_num = ev["page_number"]
            ev_text = ev["text"]
            chunk_ids = ev["chunk_ids"]

            if not _is_nonempty_str(eid):
                errors.append(f"{ep}: invalid evidence_id.")
            else:
                all_evidence_ids.append(eid)
                if eid in local_evidence_ids:
                    errors.append(f"{prefix}: duplicate evidence_id '{eid}'.")
                local_evidence_ids.add(eid)
                ep = f"{prefix}:{eid}"

            if not _is_nonempty_str(doc_id):
                errors.append(f"{ep}: document_id must be a non-empty string.")

            if not _is_positive_int(page_num):
                errors.append(f"{ep}: page_number must be a positive integer.")
            else:
                expected_page_union.add(page_num)

            if not _is_nonempty_str(ev_text):
                errors.append(f"{ep}: text must be a non-empty passage.")
                norm_ev_text = ""
            else:
                norm_ev_text = normalize_text(ev_text)

            # Check evidence passage against declared PDF page
            if pdf_pages is not None and _is_positive_int(page_num):
                if page_num not in pdf_pages:
                    errors.append(
                        f"{ep}: page_number {page_num} does not exist in PDF."
                    )
                elif norm_ev_text and norm_ev_text not in pdf_pages[page_num]:
                    errors.append(
                        f"{ep}: evidence passage not found on PDF page {page_num}."
                    )

            # Validate associated chunk IDs
            if (
                not isinstance(chunk_ids, list)
                or not chunk_ids
                or any(not isinstance(cid, str) or not cid for cid in chunk_ids)
            ):
                errors.append(
                    f"{ep}: chunk_ids must be a non-empty list of strings."
                )
                continue

            if len(chunk_ids) != len(set(chunk_ids)):
                errors.append(f"{ep}: duplicate chunk_ids.")

            for cid in chunk_ids:
                if cid not in chunks:
                    errors.append(f"{ep}: unknown chunk ID '{cid}'.")
                    continue

                expected_chunk_union.add(cid)
                chunk_info = chunks[cid]

                # Chunk provenance must include the declared evidence page
                if (
                    _is_positive_int(page_num)
                    and page_num not in chunk_info["page_numbers"]
                ):
                    errors.append(
                        f"{ep}: declared page {page_num} is not in chunk '{cid}' "
                        f"provenance pages {chunk_info['page_numbers']}."
                    )

                # Evidence passage must be present in each associated chunk
                if (
                    norm_ev_text
                    and chunk_info["normalized_text"]
                    and norm_ev_text not in chunk_info["normalized_text"]
                ):
                    errors.append(
                        f"{ep}: evidence passage not found in chunk '{cid}'."
                    )

        # Validate expected_facts
        for f_idx, fact in enumerate(expected_facts, start=1):
            fp = f"{prefix}.expected_facts[{f_idx}]"
            if not isinstance(fact, dict):
                errors.append(f"{fp}: must be a JSON object.")
                continue

            f_missing = REQUIRED_FACT_FIELDS - fact.keys()
            if f_missing:
                errors.append(f"{fp}: missing fields {sorted(f_missing)}.")
                continue

            fid = fact["fact_id"]
            ftext = fact["text"]
            ev_refs = fact["evidence_ids"]

            if not _is_nonempty_str(fid):
                errors.append(f"{fp}: invalid fact_id.")
            else:
                all_fact_ids.append(fid)
                fp = f"{prefix}:{fid}"

            if not _is_nonempty_str(ftext):
                errors.append(f"{fp}: fact text must be non-empty.")

            if (
                not isinstance(ev_refs, list)
                or not ev_refs
                or any(not isinstance(r, str) or not r for r in ev_refs)
            ):
                errors.append(
                    f"{fp}: evidence_ids must be a non-empty list of strings."
                )
                continue

            if len(ev_refs) != len(set(ev_refs)):
                errors.append(f"{fp}: duplicate evidence_ids.")

            for ref in ev_refs:
                if ref not in local_evidence_ids:
                    errors.append(
                        f"{fp}: references unknown evidence_id '{ref}'."
                    )

        # Derived compatibility consistency (if retained)
        if has_derived_chunks and set(derived_chunks) != expected_chunk_union:
            errors.append(
                f"{prefix}: derived relevant_chunk_ids {sorted(set(derived_chunks))} "
                f"does not match evidence chunk_ids {sorted(expected_chunk_union)}."
            )

        if has_derived_pages and set(derived_pages) != expected_page_union:
            errors.append(
                f"{prefix}: derived expected_pages {sorted(set(derived_pages))} "
                f"does not match evidence page_numbers {sorted(expected_page_union)}."
            )

    # Global uniqueness & distribution checks
    for label, id_list in [
        ("query", query_ids),
        ("fact", all_fact_ids),
        ("evidence", all_evidence_ids),
    ]:
        dups = sorted(k for k, v in Counter(id_list).items() if v > 1)
        if dups:
            errors.append(f"Duplicate {label} IDs: {dups}.")

    actual_ids = set(query_ids)
    if actual_ids != EXPECTED_QUERY_IDS:
        missing_ids = sorted(EXPECTED_QUERY_IDS - actual_ids)
        extra_ids = sorted(actual_ids - EXPECTED_QUERY_IDS)
        if missing_ids:
            errors.append(f"Missing query IDs: {missing_ids}.")
        if extra_ids:
            errors.append(f"Unexpected query IDs: {extra_ids}.")

    if category_counts != EXPECTED_CATEGORIES:
        errors.append(
            "Category distribution mismatch. "
            f"Expected {dict(EXPECTED_CATEGORIES)}, "
            f"found {dict(category_counts)}."
        )

    return errors


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate the ResearchPilot evidence-level generation dataset."
    )
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS)
    parser.add_argument(
        "--pdf",
        type=Path,
        default=None,
        help="Optional path to source PDF for page-level passage verification.",
    )
    args = parser.parse_args()

    print("===== Loading generation dataset =====")
    print(f"Questions: {args.questions}")
    print(f"Chunks:    {args.chunks}")
    if args.pdf:
        print(f"PDF:       {args.pdf}")

    try:
        data = load_questions(args.questions)
        chunks = load_chunks(args.chunks)
        pdf_pages = load_pdf_pages(args.pdf) if args.pdf else None
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
        print(f"\nVALIDATION FAILED: {exc}")
        raise SystemExit(1) from exc

    print(f"\nLoaded {len(data['questions'])} questions")
    print(f"Loaded {len(chunks)} chunks")
    if pdf_pages is not None:
        print(f"Loaded {len(pdf_pages)} PDF pages")

    errors = validate_dataset(data, chunks, pdf_pages=pdf_pages)

    print("\n===== Validation Results =====")
    if errors:
        for error in errors:
            print(f"[ERROR] {error}")
        print(f"\nValidation failed with {len(errors)} error(s).")
        raise SystemExit(1)

    print("[PASS] Question count, IDs, and category distribution")
    print("[PASS] Required fields, types, and answerability constraints")
    print("[PASS] Fact ID and evidence ID uniqueness and cross-references")
    print("[PASS] Chunk provenance and chunk passage containment")
    if pdf_pages is not None:
        print("[PASS] PDF page-level passage verification")
    else:
        print("[SKIP] PDF page-level passage verification (pass --pdf to enable)")
    print("[PASS] Derived compatibility fields consistency")
    print("\nAll validation checks passed!")


if __name__ == "__main__":
    main()