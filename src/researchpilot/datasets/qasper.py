
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from researchpilot.models import Chunk


@dataclass
class QASPERDataset:
    chunks: list[Chunk]
    queries: list[dict[str, Any]]
    qrels: dict[str, list[str]]

    @property
    def chunks_by_paper(self) -> dict[str, list[Chunk]]:
        grouped = defaultdict(list)

        for chunk in self.chunks:
            paper_id = chunk.metadata.get("paper_id")

            if not paper_id:
                raise ValueError(
                    f"Chunk {chunk.chunk_id} has no paper_id in metadata"
                )

            grouped[paper_id].append(chunk)

        return dict(grouped)


def load_qasper_dataset(dataset_dir: Path) -> QASPERDataset:
    chunks_path = dataset_dir / "chunks.jsonl"
    queries_path = dataset_dir / "queries.json"
    qrels_path = dataset_dir / "qrels.json"

    for path in (chunks_path, queries_path, qrels_path):
        if not path.exists():
            raise FileNotFoundError(f"Dataset file not found: {path}")

    # Load chunks
    chunks = []

    with chunks_path.open("r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                record = json.loads(line)
                chunks.append(Chunk(**record))

    # Load queries and qrels
    with queries_path.open("r", encoding="utf-8") as file:
        queries = json.load(file)

    with qrels_path.open("r", encoding="utf-8") as file:
        qrels = json.load(file)

    # Validate chunk IDs
    chunk_ids = {chunk.chunk_id for chunk in chunks}

    if len(chunk_ids) != len(chunks):
        raise ValueError("Duplicate chunk IDs found")

    # Validate query IDs
    query_ids = {query["query_id"] for query in queries}

    if len(query_ids) != len(queries):
        raise ValueError("Duplicate query IDs found")

    if query_ids != set(qrels):
        raise ValueError("Query IDs and qrels IDs do not match")

    # Validate qrels
    for query_id, relevant_ids in qrels.items():
        if not relevant_ids:
            raise ValueError(f"Query {query_id} has no relevant chunks")

        if len(relevant_ids) != len(set(relevant_ids)):
            raise ValueError(
                f"Duplicate relevant chunk IDs for query {query_id}"
            )

        for chunk_id in relevant_ids:
            if chunk_id not in chunk_ids:
                raise ValueError(
                    f"Unknown relevant chunk ID: {chunk_id}"
                )

    # Validate paper-level grouping and qrels
    chunks_by_id = {chunk.chunk_id: chunk for chunk in chunks}

    for query in queries:
        query_id = query["query_id"]
        paper_id = query["paper_id"]

        for chunk_id in qrels[query_id]:
            chunk_paper_id = chunks_by_id[chunk_id].metadata.get("paper_id")

            if chunk_paper_id != paper_id:
                raise ValueError(
                    f"Query {query_id} and relevant chunk {chunk_id} "
                    "belong to different papers"
                )

    return QASPERDataset(
        chunks=chunks,
        queries=queries,
        qrels=qrels,
    )
