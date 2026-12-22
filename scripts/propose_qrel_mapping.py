
import json
import re
from collections import defaultdict
from difflib import SequenceMatcher
from pathlib import Path

BASE = Path("data/evaluation/custom")

OLD_CHUNKS_PATH = BASE / "chunks.jsonl"
NEW_CHUNKS_PATH = BASE / "chunks_token_cleaned.jsonl"
QRELS_PATH = BASE / "qrels.json"


def load_jsonl(path):
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def tokenize(text):
    return re.findall(r"\w+", text.lower())


def coverage_score(old_text, new_text):
    old_tokens = tokenize(old_text)
    new_tokens = tokenize(new_text)

    if not old_tokens or not new_tokens:
        return 0.0

    matcher = SequenceMatcher(
        None,
        old_tokens,
        new_tokens,
        autojunk=False,
    )

    matched = sum(block.size for block in matcher.get_matching_blocks())

    return matched / len(new_tokens)


def main():
    old_chunks = {
        chunk["chunk_id"]: chunk
        for chunk in load_jsonl(OLD_CHUNKS_PATH)
    }

    new_chunks = load_jsonl(NEW_CHUNKS_PATH)

    with QRELS_PATH.open(encoding="utf-8") as file:
        qrels = json.load(file)

    relevant_old_ids = sorted({
        chunk_id
        for relevant_ids in qrels.values()
        for chunk_id in relevant_ids
    })

    print(f"Queries: {len(qrels)}")
    print(f"Unique old relevant chunks: {len(relevant_old_ids)}")
    print(f"New chunks: {len(new_chunks)}")

    proposals = defaultdict(list)

    for old_id in relevant_old_ids:
        old_chunk = old_chunks[old_id]
        old_pages = set(old_chunk["page_numbers"])

        candidates = []

        for new_chunk in new_chunks:
            new_pages = set(new_chunk["page_numbers"])

            if not old_pages.intersection(new_pages):
                continue

            score = coverage_score(
                old_chunk["text"],
                new_chunk["text"],
            )

            if score >= 0.50:
                candidates.append((score, new_chunk))

        candidates.sort(key=lambda item: item[0], reverse=True)

        print(f"\n{'=' * 70}")
        print(f"OLD CHUNK: {old_id}")
        print(f"Pages: {sorted(old_pages)}")
        print(f"Text: {old_chunk['text'][:250]!r}")
        print("NEW CANDIDATES:")

        for score, candidate in candidates[:5]:
            print(
                f"  Score={score:.3f} | "
                f"ID={candidate['chunk_id']} | "
                f"Pages={candidate['page_numbers']}"
            )
            print(f"    {candidate['text'][:180]!r}")

            proposals[old_id].append({
                "new_chunk_id": candidate["chunk_id"],
                "score": round(score, 4),
            })

        if not candidates:
            print("  NO CANDIDATES FOUND")

    output_path = BASE / "qrel_mapping_proposals.json"

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(proposals, file, indent=2)

    print(f"\nSaved proposals: {output_path}")


if __name__ == "__main__":
    main()
