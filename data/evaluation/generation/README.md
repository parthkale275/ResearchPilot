# Attention Is All You Need — Evidence-Level Generation Evaluation Dataset

Ground-truth evaluation dataset for the generation stage of **ResearchPilot** (`data/evaluation/generation/questions.json`).

## Schema
`evidence` is the single source of truth for supporting passages and PDF page locations.

- `query_id`: Unique identifier (`q001`–`q030`).
- `question`: Natural research question.
- `category`: One of `factual` (5), `conceptual` (5), `mechanism` (5), `comparison` (4), `numerical` (4), `multi_hop` (3), `unanswerable` (4).
- `answerable`: `true` if supported by the paper, `false` otherwise.
- `expected_answer`: Concise reference answer (`null` for unanswerable).
- `expected_facts`: List of atomic facts:
  - `fact_id`: Stable unique ID (e.g., `q001_f1`).
  - `text`: Independently checkable statement.
  - `evidence_ids`: One or more `evidence_id` values supporting this fact.
- `evidence`: List of supporting passages:
  - `evidence_id`: Stable unique ID (e.g., `q001_e1`).
  - `document_id`: Source document ID (`attention_is_all_you_need`).
  - `page_number`: Actual 1-based PDF page where the passage appears.
  - `text`: Concise verbatim supporting passage from that page.
  - `chunk_ids`: All overlapping chunk IDs containing the passage.
- `relevant_chunk_ids` / `expected_pages`: Derived compatibility fields equal to the sorted unique union from `evidence`.
- `notes`: Section/table reference, discrepancy notes (e.g., `q020`), or unanswerability reason.

## Chunk Provenance vs. Evidence Location
A chunk can span multiple PDF pages due to overlap. `page_numbers` in `chunks_token_cleaned.jsonl` records **chunk provenance** (every page touched by the chunk), whereas `evidence[].page_number` records the **actual evidence page**. They do not need to be identical.

## Running Validation & Tests
```bash
python scripts/validate_generation_dataset.py --pdf path/to/attention_is_all_you_need.pdf
pytest -q tests/test_validate_generation_dataset.py
ruff check .