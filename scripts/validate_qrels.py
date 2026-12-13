
import json
from pathlib import Path


QUERIES_PATH = Path("data/evaluation/custom/queries.json")
QRELS_PATH = Path("data/evaluation/custom/qrels.json")
CHUNKS_PATH = Path("data/evaluation/custom/chunks.jsonl")


def main():
    with QUERIES_PATH.open(encoding="utf-8") as file:
        queries = json.load(file)

    with QRELS_PATH.open(encoding="utf-8") as file:
        qrels = json.load(file)

    with CHUNKS_PATH.open(encoding="utf-8") as file:
        chunks = [
            json.loads(line)
            for line in file
            if line.strip()
        ]

    query_ids = {query["query_id"] for query in queries}
    chunk_ids = {chunk["chunk_id"] for chunk in chunks}

    missing_qrels = query_ids - set(qrels)
    unknown_queries = set(qrels) - query_ids

    invalid_chunks = {
        chunk_id
        for relevant_ids in qrels.values()
        for chunk_id in relevant_ids
        if chunk_id not in chunk_ids
    }

    empty_labels = [
        query_id
        for query_id, relevant_ids in qrels.items()
        if not relevant_ids
    ]

    print(f"Queries: {len(query_ids)}")
    print(f"Chunks: {len(chunk_ids)}")
    print(f"Queries with labels: {len(qrels)}")

    print("\nMissing qrels:", missing_qrels)
    print("Unknown query IDs:", unknown_queries)
    print("Invalid chunk IDs:", invalid_chunks)
    print("Empty relevance labels:", empty_labels)


if __name__ == "__main__":
    main()
