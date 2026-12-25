import json
import random
from pathlib import Path

from researchpilot.datasets.qasper import load_qasper_dataset

DATASET = Path("data/evaluation/qasper/tune_100")
VARIANT = "title_section"

chunks = {c.chunk_id: c for c in load_qasper_dataset(DATASET).chunks}
rows = json.loads((DATASET / "rerank_experiment.json").read_text())["rankings"]
misses = [r for r in rows if set(r["relevant"]) - set(r[VARIANT][:10])]

random.seed(0)
for row in random.sample(misses, min(30, len(misses))):
    print("\nQUESTION:", row["question"])
    print("RANKED FIRST:", chunks[row[VARIANT][0]].text[:300])
    for cid in set(row["relevant"]) - set(row[VARIANT][:10]):
        found = cid in row[VARIANT]
        rank = row[VARIANT].index(cid) + 1 if found else "not in top 20"
        print(f"MISSED (rank {rank}):", chunks[cid].text[:300])