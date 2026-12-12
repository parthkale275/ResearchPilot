
from pathlib import Path

from researchpilot.chunking import chunk_document
from researchpilot.embeddings import SentenceTransformerEmbedder
from researchpilot.ingestion.pdf import PDFParser
from researchpilot.retrieval.dense import DenseRetriever


PDF_PATH = Path("data/documents/Attention Is All You Need.pdf")


def main():
    parser = PDFParser()
    document = parser.parse(PDF_PATH)

    chunks = chunk_document(document)

    embedder = SentenceTransformerEmbedder()
    embeddings = embedder.embed_chunks(chunks)

    retriever = DenseRetriever(chunks, embeddings)

    queries = [
        "What is the attention mechanism?",
        "Why does the Transformer use positional encoding?",
        "How does multi-head attention work?",
    ]

    for query in queries:
        print(f"\n{'=' * 80}")
        print(f"Query: {query}")
        print("=" * 80)

        query_embedding = embedder.embed_query(query)

        results = retriever.search(query_embedding, top_k=3)

        for rank, (chunk, score) in enumerate(results, start=1):
            print(f"\nRank: {rank}")
            print(f"Similarity: {score:.4f}")
            print(f"Pages: {chunk.page_numbers}")
            print(f"Text: {chunk.text[:500]}...")


if __name__ == "__main__":
    main()
