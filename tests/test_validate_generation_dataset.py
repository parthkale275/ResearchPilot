import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import validate_generation_dataset as v  # noqa: E402


def _make_chunks():
    return {
        "c1": {
            "page_numbers": [2, 3],
            "text": "Overlap from page 2. The encoder has N = 6 identical layers.",
            "normalized_text": (
                "Overlap from page 2. The encoder has N = 6 identical layers."
            ),
        },
        "c2": {
            "page_numbers": [3, 4],
            "text": "The decoder has N = 6 identical layers. Figure 2 on page 4.",
            "normalized_text": (
                "The decoder has N = 6 identical layers. Figure 2 on page 4."
            ),
        },
    }


def _make_pdf_pages():
    return {
        2: "Overlap from page 2.",
        3: (
            "The encoder has N = 6 identical layers. "
            "The decoder has N = 6 identical layers."
        ),
        4: "Figure 2 on page 4.",
    }


def _make_valid_dataset():
    questions = []
    specs = (
        [("factual", 5), ("conceptual", 5), ("mechanism", 5),
         ("comparison", 4), ("numerical", 4), ("multi_hop", 3)]
    )
    idx = 1
    for cat, count in specs:
        for _ in range(count):
            qid = f"q{idx:03d}"
            questions.append({
                "query_id": qid,
                "question": f"Question {qid}?",
                "category": cat,
                "answerable": True,
                "expected_answer": "Encoder and decoder each have 6 layers.",
                "expected_facts": [
                    {
                        "fact_id": f"{qid}_f1",
                        "text": "Encoder has 6 layers.",
                        "evidence_ids": [f"{qid}_e1"],
                    },
                ],
                "evidence": [
                    {
                        "evidence_id": f"{qid}_e1",
                        "document_id": "attention_is_all_you_need",
                        "page_number": 3,
                        "text": "The encoder has N = 6 identical layers.",
                        "chunk_ids": ["c1"],
                    },
                ],
                "relevant_chunk_ids": ["c1"],
                "expected_pages": [3],
                "notes": "",
            })
            idx += 1

    for _ in range(4):
        qid = f"q{idx:03d}"
        questions.append({
            "query_id": qid,
            "question": f"Unanswerable {qid}?",
            "category": "unanswerable",
            "answerable": False,
            "expected_answer": None,
            "expected_facts": [],
            "evidence": [],
            "relevant_chunk_ids": [],
            "expected_pages": [],
            "notes": "Not in paper.",
        })
        idx += 1

    return {
        "dataset_name": "test",
        "paper_id": "attention_is_all_you_need",
        "questions": questions,
    }

def test_valid_multipage_chunk_overlap():
    data = _make_valid_dataset()
    # Chunk c1 spans pages [2, 3], evidence is strictly on page 3.
    errors = v.validate_dataset(data, _make_chunks(), _make_pdf_pages())
    assert errors == []


def test_multiple_evidence_for_one_fact():
    data = _make_valid_dataset()
    q = data["questions"][0]
    q["evidence"].append({
        "evidence_id": "q001_e2",
        "document_id": "attention_is_all_you_need",
        "page_number": 3,
        "text": "The decoder has N = 6 identical layers.",
        "chunk_ids": ["c2"],
    })
    q["expected_facts"][0]["evidence_ids"] = ["q001_e1", "q001_e2"]
    q["relevant_chunk_ids"] = ["c1", "c2"]
    errors = v.validate_dataset(data, _make_chunks(), _make_pdf_pages())
    assert errors == []


def test_multiple_facts_from_one_evidence():
    data = _make_valid_dataset()
    q = data["questions"][0]
    q["expected_facts"].append({
        "fact_id": "q001_f2",
        "text": "The encoder layers are identical.",
        "evidence_ids": ["q001_e1"],
    })
    errors = v.validate_dataset(data, _make_chunks(), _make_pdf_pages())
    assert errors == []


def test_invalid_evidence_page():
    data = _make_valid_dataset()
    q = data["questions"][0]
    q["evidence"][0]["page_number"] = 99
    q["expected_pages"] = [99]
    errors = v.validate_dataset(data, _make_chunks(), _make_pdf_pages())
    assert any("does not exist in PDF" in e for e in errors)


def test_unknown_chunk_id():
    data = _make_valid_dataset()
    q = data["questions"][0]
    q["evidence"][0]["chunk_ids"] = ["missing_chunk"]
    q["relevant_chunk_ids"] = ["missing_chunk"]
    errors = v.validate_dataset(data, _make_chunks(), _make_pdf_pages())
    assert any("unknown chunk ID" in e for e in errors)


def test_evidence_missing_from_declared_page():
    data = _make_valid_dataset()
    q = data["questions"][0]
    q["evidence"][0]["page_number"] = 2
    q["expected_pages"] = [2]
    errors = v.validate_dataset(data, _make_chunks(), _make_pdf_pages())
    assert any("not found on PDF page 2" in e for e in errors)


def test_evidence_missing_from_associated_chunk():
    data = _make_valid_dataset()
    chunks = copy.deepcopy(_make_chunks())
    chunks["c1"]["text"] = "Completely unrelated text."
    chunks["c1"]["normalized_text"] = "Completely unrelated text."
    errors = v.validate_dataset(data, chunks, _make_pdf_pages())
    assert any("not found in chunk 'c1'" in e for e in errors)


def test_invalid_fact_evidence_reference():
    data = _make_valid_dataset()
    data["questions"][0]["expected_facts"][0]["evidence_ids"] = ["q001_e999"]
    errors = v.validate_dataset(data, _make_chunks(), _make_pdf_pages())
    assert any("unknown evidence_id 'q001_e999'" in e for e in errors)


def test_unanswerable_constraints():
    data = _make_valid_dataset()
    u = data["questions"][-1]
    u["evidence"] = [{
        "evidence_id": "q030_e1",
        "document_id": "attention_is_all_you_need",
        "page_number": 3,
        "text": "The encoder has N = 6 identical layers.",
        "chunk_ids": ["c1"],
    }]
    errors = v.validate_dataset(data, _make_chunks(), _make_pdf_pages())
    assert any("empty expected_facts and evidence" in e for e in errors)