
from pathlib import Path

from researchpilot.datasets.qasper import load_qasper_dataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = PROJECT_ROOT / "data/evaluation/qasper/train_100"

dataset = load_qasper_dataset(DATASET_DIR)

print(f"Total chunks: {len(dataset.chunks)}")
print(f"Total queries: {len(dataset.queries)}")
print(f"Total qrels: {len(dataset.qrels)}")
print(f"Total papers: {len(dataset.chunks_by_paper)}")

# Inspect one query
query = dataset.queries[0]
paper_id = query["paper_id"]

print("\nSample query:")
print(query["question"])

print("\nChunks available for this paper:")
print(len(dataset.chunks_by_paper[paper_id]))

print("\nRelevant chunks:")
print(dataset.qrels[query["query_id"]])
