"""
Unit Tests for Embeddings Generation Engine.
"""

import pytest
import numpy as np
from src.embeddings import embedding_engine, EmbeddingEngine


def test_embedding_engine_singleton():
    """Verify EmbeddingEngine acts as a consistent singleton."""
    engine1 = EmbeddingEngine()
    engine2 = EmbeddingEngine()
    assert engine1 is engine2
    assert engine1.dimension > 0


def test_embed_texts():
    """Verify batch embedding generation and vector dimensions."""
    texts = [
        "What is Retrieval-Augmented Generation?",
        "Cloud computing provides scalable computing resources."
    ]
    vectors = embedding_engine.embed_texts(texts)
    assert len(vectors) == 2
    assert len(vectors[0]) == embedding_engine.dimension
    assert len(vectors[1]) == embedding_engine.dimension

    # Check that vectors are normalized
    v0 = np.array(vectors[0])
    norm = np.linalg.norm(v0)
    assert abs(norm - 1.0) < 0.05


def test_embed_query():
    """Verify single query vector conversion."""
    query = "How to configure continuous integration?"
    vec = embedding_engine.embed_query(query)
    assert isinstance(vec, list)
    assert len(vec) == embedding_engine.dimension
