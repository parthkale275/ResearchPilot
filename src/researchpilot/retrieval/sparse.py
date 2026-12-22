
import math
import re
from collections import Counter, defaultdict

from researchpilot.models import Chunk


class BM25Retriever:

    def __init__(
        self,
        chunks: list[Chunk],
        k1: float = 1.5,
        b: float = 0.75,
    ):
        if k1 <= 0:
            raise ValueError("k1 must be positive")

        if not 0 <= b <= 1:
            raise ValueError("b must be between 0 and 1")

        self.chunks = chunks
        self.k1 = k1
        self.b = b

        self.tokenized_documents = [
            self._tokenize(chunk.text)
            for chunk in chunks
        ]

        self.document_lengths = [
            len(tokens)
            for tokens in self.tokenized_documents
        ]

        self.total_documents = len(chunks)

        self.average_document_length = (
            sum(self.document_lengths) / self.total_documents
            if self.total_documents > 0
            else 0.0
        )

        self.inverted_index = defaultdict(dict)

        self.document_frequency = Counter()

        self._build_index()

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return re.findall(r"\b\w+\b", text.lower())

    def _build_index(self):
        for document_id, tokens in enumerate(
            self.tokenized_documents
        ):
            term_frequencies = Counter(tokens)

            for term, frequency in term_frequencies.items():
                self.inverted_index[term][document_id] = frequency

                self.document_frequency[term] += 1

    def _idf(self, term: str) -> float:
        df = self.document_frequency.get(term, 0)

        return math.log(
            1 + (
                self.total_documents - df + 0.5
            ) / (df + 0.5)
        )

    def _score_document(
        self,
        query_terms: list[str],
        document_id: int,
    ) -> float:

        score = 0.0

        document_length = self.document_lengths[document_id]

        for term in query_terms:
            term_frequency = self.inverted_index.get(
                term, {}
            ).get(document_id, 0)

            if term_frequency == 0:
                continue

            idf = self._idf(term)

            denominator = term_frequency + self.k1 * (
                1 - self.b
                + self.b * (
                    document_length
                    / self.average_document_length
                )
            )

            term_score = idf * (
                term_frequency * (self.k1 + 1)
            ) / denominator

            score += term_score

        return score

    def search(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[tuple[Chunk, float]]:

        if top_k <= 0:
            raise ValueError("top_k must be positive")

        if not query.strip():
            raise ValueError("Query cannot be empty")

        if self.total_documents == 0:
            return []

        query_terms = self._tokenize(query)

        if not query_terms:
            return []

        scores = []

        for document_id in range(self.total_documents):
            score = self._score_document(
                query_terms,
                document_id,
            )

            scores.append((document_id, score))

        ranked_documents = sorted(
            scores,
            key=lambda item: (
                -item[1],
                self.chunks[item[0]].chunk_id,
            ),
        )

        return [
            (self.chunks[document_id], score)
            for document_id, score in ranked_documents[:top_k]
            if score > 0
        ]
