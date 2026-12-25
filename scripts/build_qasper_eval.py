
import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data/raw/qasper"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data/evaluation/qasper"

MAX_UNMATCHED_EXAMPLES = 20


def normalize_text(text: str) -> str:
    """Normalize whitespace for evidence matching."""
    return re.sub(r"\s+", " ", text).strip()


def load_split(split: str) -> dict:
    """Load the selected QASPER split."""
    path = DATA_DIR / f"qasper-{split}-v0.1.json"

    if not path.exists():
        raise FileNotFoundError(f"QASPER file not found: {path}")

    with path.open(encoding="utf-8") as file:
        return json.load(file)


def select_papers(
    papers: dict,
    max_papers: int | None,
    seed: int,
) -> list[str]:
    """Select papers deterministically."""
    paper_ids = sorted(papers)

    if max_papers is None or max_papers >= len(paper_ids):
        return paper_ids

    rng = random.Random(seed)
    selected = rng.sample(paper_ids, max_papers)

    return sorted(selected)


def build_paper_paragraphs(
    paper_id: str,
    paper: dict,
) -> tuple[list[dict], dict[str, list[str]]]:
    """Convert a paper's paragraphs into chunks."""
    paragraphs = []
    evidence_index = defaultdict(list)

    for section_index, section in enumerate(
        paper.get("full_text", [])
    ):
        section_name = section.get("section_name", "")

        for paragraph_index, text in enumerate(
            section.get("paragraphs", [])
        ):
            if not isinstance(text, str):
                continue

            text = text.strip()

            if not text:
                continue

            chunk_id = (
                f"qasper:{paper_id}:"
                f"{section_index}:{paragraph_index}"
            )

            chunk = {
                "chunk_id": chunk_id,
                "document_id": paper_id,
                "text": text,
                "metadata": {
                    "paper_id": paper_id,
                    "paper_title": paper.get("title", ""),
                    "section_index": section_index,
                    "section_name": section_name,
                    "paragraph_index": paragraph_index,
                },
            }

            paragraphs.append(chunk)

            evidence_index[normalize_text(text)].append(chunk_id)

    return paragraphs, evidence_index


def collect_question_evidence(
    qa: dict,
    evidence_index: dict[str, list[str]],
) -> tuple[set[str], dict]:
    """Match annotated evidence to corpus paragraph IDs."""
    relevant_ids = set()

    stats = {
        "answerable_annotations": 0,
        "unanswerable_annotations": 0,
        "annotations_with_evidence": 0,
        "matched_evidence_items": 0,
        "unmatched_evidence_items": 0,
        "float_evidence_items": 0,
    }

    for annotation in qa.get("answers", []):
        answer = annotation.get("answer", {})

        if answer.get("unanswerable") is True:
            stats["unanswerable_annotations"] += 1
            continue

        if answer.get("unanswerable") is not False:
            continue

        stats["answerable_annotations"] += 1

        evidence_items = answer.get("evidence") or []

        if evidence_items:
            stats["annotations_with_evidence"] += 1

        for evidence in evidence_items:
            if not isinstance(evidence, str) or not evidence.strip():
                continue

            if "FLOAT SELECTED" in evidence:
                stats["float_evidence_items"] += 1
                continue

            normalized = normalize_text(evidence)
            matches = evidence_index.get(normalized, [])

            if matches:
                relevant_ids.update(matches)
                stats["matched_evidence_items"] += 1
            else:
                stats["unmatched_evidence_items"] += 1

    return relevant_ids, stats


def build_dataset(
    papers: dict,
    selected_paper_ids: list[str],
) -> tuple[list[dict], list[dict], dict, dict]:

    corpus = []
    queries = []
    qrels = {}

    report = {
        "selected_papers": len(selected_paper_ids),
        "total_questions": 0,
        "included_questions": 0,
        "excluded_questions": 0,
        "corpus_paragraphs": 0,
        "answerable_annotations": 0,
        "unanswerable_annotations": 0,
        "annotations_with_evidence": 0,
        "matched_evidence_items": 0,
        "unmatched_evidence_items": 0,
        "float_evidence_items": 0,
        "excluded_reasons": Counter(),
        "unmatched_examples": [],
    }

    for paper_id in selected_paper_ids:
        paper = papers[paper_id]

        paper_paragraphs, evidence_index = build_paper_paragraphs(
            paper_id,
            paper,
        )

        corpus.extend(paper_paragraphs)

        for qa in paper.get("qas", []):
            report["total_questions"] += 1

            relevant_ids, question_stats = collect_question_evidence(
                qa,
                evidence_index,
            )

            # Aggregate annotation statistics.
            for key in [
                "answerable_annotations",
                "unanswerable_annotations",
                "annotations_with_evidence",
                "matched_evidence_items",
                "unmatched_evidence_items",
                "float_evidence_items",
            ]:
                report[key] += question_stats[key]

            query_id = f"qasper:{paper_id}:{qa['question_id']}"

            # Record unmatched evidence even when the question
            # has other successfully matched evidence.
            if (
                question_stats["unmatched_evidence_items"] > 0
                and len(report["unmatched_examples"])
                < MAX_UNMATCHED_EXAMPLES
            ):
                report["unmatched_examples"].append({
                    "query_id": query_id,
                    "question": qa.get("question", ""),
                    **question_stats,
                })

            if not relevant_ids:
                report["excluded_questions"] += 1

                if question_stats["answerable_annotations"] == 0:
                    reason = "no_answerable_annotation"
                elif question_stats["matched_evidence_items"] == 0:
                    reason = "no_matched_text_evidence"
                else:
                    reason = "no_relevant_paragraphs"

                report["excluded_reasons"][reason] += 1
                continue

            queries.append({
                "query_id": query_id,
                "paper_id": paper_id,
                "question": qa["question"],
            })

            qrels[query_id] = sorted(relevant_ids)
            report["included_questions"] += 1

    report["corpus_paragraphs"] = len(corpus)
    report["excluded_reasons"] = dict(report["excluded_reasons"])

    return corpus, queries, qrels, report


def save_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, ensure_ascii=False)


def save_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--split",
        choices=["train", "dev"],
        default="train",
    )

    parser.add_argument(
        "--max-papers",
        type=int,
        default=100,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
    )

    parser.add_argument(
        "--exclude-dataset",
        type=Path,
        default=None,
        help="Exclude papers already present in another evaluation dataset",
    )

    args = parser.parse_args()

    if args.max_papers is not None and args.max_papers <= 0:
        parser.error("--max-papers must be positive")

    papers = load_split(args.split)

    if args.exclude_dataset:
        if args.output_dir is None:
            parser.error("--exclude-dataset requires --output-dir")

        chunks_path = args.exclude_dataset / "chunks.jsonl"
        if not chunks_path.exists():
            parser.error(f"Chunks file not found: {chunks_path}")

        used_paper_ids = set()

        with chunks_path.open(encoding="utf-8") as file:
            for line in file:
                if line.strip():
                    used_paper_ids.add(json.loads(line)["document_id"])

        original_count = len(papers)
        papers = {
            paper_id: paper
            for paper_id, paper in papers.items()
            if paper_id not in used_paper_ids
        }

        print(f"Excluded papers: {original_count - len(papers)}")
        print(f"Remaining papers: {len(papers)}")

    selected_paper_ids = select_papers(
        papers,
        args.max_papers,
        args.seed,
    )

    corpus, queries, qrels, report = build_dataset(
        papers,
        selected_paper_ids,
    )

    output_dir = args.output_dir or (
        DEFAULT_OUTPUT_DIR / f"{args.split}_{len(selected_paper_ids)}"
    )

    save_jsonl(output_dir / "chunks.jsonl", corpus)
    save_json(output_dir / "queries.json", queries)
    save_json(output_dir / "qrels.json", qrels)
    save_json(output_dir / "build_report.json", report)

    print("\n===== QASPER Dataset Build =====")
    print(f"Split: {args.split}")
    print(f"Papers selected: {report['selected_papers']}")
    print(f"Corpus paragraphs: {report['corpus_paragraphs']}")
    print(f"Total questions: {report['total_questions']}")
    print(f"Included questions: {report['included_questions']}")
    print(f"Excluded questions: {report['excluded_questions']}")

    print("\n===== Evidence Statistics =====")
    print(f"Answerable annotations: {report['answerable_annotations']}")
    print(f"Unanswerable annotations: {report['unanswerable_annotations']}")
    print(f"Annotations with evidence: {report['annotations_with_evidence']}")
    print(f"Matched evidence items: {report['matched_evidence_items']}")
    print(f"Unmatched evidence items: {report['unmatched_evidence_items']}")
    print(f"Figure/table evidence items: {report['float_evidence_items']}")

    print("\n===== Exclusion Reasons =====")
    for reason, count in report["excluded_reasons"].items():
        print(f"{reason}: {count}")

    print(
        f"\nUnmatched examples recorded: "
        f"{len(report['unmatched_examples'])}"
    )

    print(f"\nSaved dataset to: {output_dir}")


if __name__ == "__main__":
    main()
