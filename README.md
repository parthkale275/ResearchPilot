# ResearchPilot

An evaluation-driven research assistant built around Retrieval-Augmented Generation (RAG). The project explores document ingestion, chunking, dense and sparse retrieval, hybrid retrieval, reranking, and retrieval evaluation.

## Current capabilities

- **PDF ingestion:** Extracts text and metadata from research papers using PyMuPDF.
- **Chunking:** Splits documents into overlapping chunks with token-aware limits.
- **Embeddings:** Generates text embeddings using Sentence Transformers.
- **Dense retrieval:** Retrieves chunks using vector similarity.
- **Sparse retrieval:** Implements BM25 keyword retrieval.
- **Hybrid retrieval:** Combines dense and sparse rankings using Reciprocal Rank Fusion (RRF).
- **Reranking:** Supports reranking retrieved candidates.
- **Evaluation:** Measures retrieval quality using Recall@K, Precision@K, MRR@K, and nDCG@K.
- **QASPER evaluation:** Builds and evaluates a research-paper retrieval dataset using QASPER.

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

## Running evaluations

Evaluation scripts are available under `scripts/`:

- `evaluate_dense.py`
- `evaluate_sparse.py`
- `evaluate_hybrid.py`
- `evaluate_qasper_dense.py`
- `evaluate_qasper_sparse.py`
- `evaluate_qasper_hybrid.py`

These scripts load local datasets and may download or initialize embedding models. Model-based evaluations can require significant memory and processing time.

## Tests and code quality

Run the automated test suite:

```bash
pytest
```

Run Ruff:

```bash
ruff check .
```

## Project status

ResearchPilot is an active development and experimentation project. Current work focuses on improving retrieval quality, evaluating chunking strategies, analyzing retrieval failures, and comparing reranking approaches.