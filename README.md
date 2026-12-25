# ResearchPilot

An evaluation-driven research assistant built around Retrieval-Augmented Generation (RAG). The project explores document ingestion, chunking, dense and sparse retrieval, hybrid retrieval, reranking, and retrieval evaluation.

## Current capabilities

- **PDF ingestion:** Extracts text and metadata from research papers using PyMuPDF.
- **Chunking:** Splits documents into overlapping chunks with token-aware limits.
- **Embeddings:** Generates text embeddings using Sentence Transformers.
- **Dense retrieval:** Retrieves chunks using vector similarity.
- **Sparse retrieval:** Implements BM25 keyword retrieval.
- **Hybrid retrieval:** Combines dense and sparse rankings using Reciprocal Rank Fusion (RRF).
- **Reranking:** Uses a Cross-Encoder to rerank candidates using paper title, section name, and chunk text.
- **Evaluation:** Measures retrieval quality using Recall@K, Precision@K, MRR@K, and nDCG@K.
- **QASPER evaluation:** Evaluates paper-scoped retrieval on research-paper questions and evidence annotations.

## Retrieval architecture

The current retrieval pipeline follows:

1. **Dense retrieval:** Retrieves semantically relevant chunks using sentence embeddings.
2. **Sparse retrieval:** Retrieves keyword-relevant chunks using BM25.
3. **Hybrid retrieval:** Combines both rankings using Reciprocal Rank Fusion.
4. **Candidate selection:** Retrieves up to 100 hybrid candidates and selects the initial top 20.
5. **Cross-Encoder reranking:** Reranks candidates using the question and a formatted passage containing the paper title, section name, and chunk text.

Models:
- Embedding model: `sentence-transformers/all-MiniLM-L6-v2`
- Reranker: `cross-encoder/ms-marco-MiniLM-L-6-v2`

The selected reranking configuration uses the Cross-Encoder's ranking directly, without an additional fusion stage.

## Project structure

```text
ResearchPilot/
├── data/
│   ├── documents/          # Local PDF documents (not tracked)
│   ├── raw/                # Raw datasets (not tracked)
│   └── evaluation/         # Evaluation datasets and results
├── scripts/                # Dataset building, evaluation and analysis
├── src/researchpilot/
│   ├── datasets/           # Dataset loading
│   ├── evaluation/         # Metrics, aggregation and ranking
│   ├── ingestion/          # PDF parsing and text cleaning
│   ├── retrieval/          # Dense, sparse, hybrid and reranking
│   ├── chunking.py
│   ├── embeddings.py
│   ├── models.py
│   └── pipeline.py
├── tests/                  # Automated tests
├── pyproject.toml
└── uv.lock
```

## Setup

Requirements: Python 3.10 or later and [uv](https://docs.astral.sh/uv/).

Clone the repository:

```bash
git clone https://github.com/parthkale275/ResearchPilot.git
cd ResearchPilot
```

Install the project and development dependencies:

```bash
uv sync --extra dev
```

Activate the virtual environment:

```bash
source .venv/bin/activate
```

The project configures uv to use CPU-only PyTorch wheels.

## Evaluation datasets

The project uses a small custom research-paper dataset for development and QASPER for broader retrieval evaluation.

Raw documents and datasets are stored locally and are not included in the repository. Evaluation catalogues and experiment results are maintained under `data/evaluation/`.

To build a QASPER evaluation dataset from the training split:

```bash
python scripts/build_qasper_eval.py --split train --max-papers 100
```

The generated dataset is saved under `data/evaluation/qasper/`.

### QASPER retrieval results

Evaluation uses paper-scoped retrieval: the paper associated with each question is provided to the retriever. The train, tuning, and development paper sets are disjoint.

The selected configuration was chosen using the tuning set and subsequently evaluated on the train and development sets.

**Hybrid baseline vs. Hybrid + Cross-Encoder reranking**

| Metric | Train baseline | Train reranked | Dev baseline | Dev reranked |
|---|---:|---:|---:|---:|
| Recall@10 | 0.6727 | **0.7554** | 0.6788 | **0.7590** |
| MRR@10 | 0.3921 | **0.4887** | 0.4274 | **0.5446** |
| nDCG@10 | 0.4308 | **0.5246** | 0.4473 | **0.5547** |

**Development-set reranking latency:** approximately 1,141 ms/query on the evaluation environment.

These results show consistent improvements over the hybrid retrieval baseline across both train and development evaluations.

## Running evaluations

Evaluation scripts are available under `scripts/`:

- `evaluate_dense.py`
- `evaluate_sparse.py`
- `evaluate_hybrid.py`
- `evaluate_qasper_dense.py`
- `evaluate_qasper_sparse.py`
- `evaluate_qasper_hybrid.py`
- `experiment_rerank.py`

These scripts load local datasets and may download or initialize embedding and reranking models. Model-based evaluations can require significant memory and processing time.

## Tests and code quality

Run the automated test suite:

```bash
pytest
```

Run Ruff:

```bash
ruff check .
```

## Limitations

- QASPER primarily contains NLP and machine-learning research papers; results may not generalize to other research domains.
- Evaluation is paper-scoped: the relevant paper is known before retrieval. These metrics do not measure global paper discovery.
- Retrieval metrics measure evidence retrieval, not answer correctness or citation faithfulness.
- Some questions require multiple evidence passages, and some evidence annotations may be incomplete or ambiguous.
- Current reranking latency is measured on CPU and may differ on other hardware.

## Project status

ResearchPilot is under active development.

**Completed:** PDF ingestion, token-aware chunking, dense and sparse retrieval, hybrid retrieval, Cross-Encoder reranking, and evaluation-driven retrieval optimization.

**Next:** Grounded answer generation, page-level citations, citation verification, and abstention when retrieved evidence is insufficient.