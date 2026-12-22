


from researchpilot.embeddings import SentenceTransformerEmbedder


def test_count_tokens_includes_special_tokens():
    embedder = SentenceTransformerEmbedder()

    text = "Attention is all you need."
    token_count = embedder.count_tokens(text)

    assert token_count > 0
    assert token_count == len(
        embedder.model.tokenizer(
            text,
            truncation=False,
            verbose=False,
        )["input_ids"]
    )


def test_max_tokens_matches_model():
    embedder = SentenceTransformerEmbedder()

    assert embedder.max_tokens == embedder.model.max_seq_length