"""Check page resolution against the annotated evidence. Evaluation only."""

import json
from pathlib import Path

from researchpilot.pipeline import load_chunks
from researchpilot.provenance import locate_pages

ROOT = Path(__file__).resolve().parents[1]

chunks = {
    chunk.chunk_id: chunk
    for chunk in load_chunks(ROOT / "data/evaluation/custom/chunks_token_cleaned.jsonl")
}
dataset = json.loads(
    (ROOT / "data/evaluation/generation/questions.json").read_text("utf-8")
)

checked = 0
failures = []

for question in dataset["questions"]:
    for evidence in question["evidence"]:
        for chunk_id in evidence["chunk_ids"]:
            segments = chunks[chunk_id].metadata.get("page_segments", [])
            pages = locate_pages(evidence["text"], segments)
            checked += 1

            if pages != [evidence["page_number"]]:
                failures.append(
                    (evidence["evidence_id"], evidence["page_number"], pages)
                )

print(f"Correct: {checked - len(failures)}/{checked}")

for evidence_id, expected, actual in failures:
    print(f"{evidence_id}: expected page {expected}, got {actual}")
