"""
Unit Tests for Vector Store and Semantic Retrieval.
"""

import pytest
import tempfile
from pathlib import Path
from src.text_chunker import TextChunk, ChunkMetadata
from src.vector_store import VectorStore, SearchResult


@pytest.fixture
def temp_vector_store():
    """Create an isolated temporary vector store instance."""
    with tempfile.TemporaryDirectory() as tmpdir:
        store = VectorStore(persist_dir=Path(tmpdir))
        yield store


def test_add_and_search_chunks(temp_vector_store):
    """Test indexing chunks and executing semantic similarity search."""
    chunks = [
        TextChunk(
            text="Machine learning models are trained on datasets to predict outcomes.",
            metadata=ChunkMetadata(
                chunk_id="ml_doc_p1_c0",
                document_name="ml_doc.pdf",
                file_type=".pdf",
                page_number=1,
                chunk_index=0,
                char_count=67,
                word_count=10
            )
        ),
        TextChunk(
            text="Cloud computing delivers servers, storage, and databases over the Internet.",
            metadata=ChunkMetadata(
                chunk_id="cloud_doc_p1_c0",
                document_name="cloud_doc.pdf",
                file_type=".pdf",
                page_number=1,
                chunk_index=0,
                char_count=75,
                word_count=10
            )
        )
    ]

    total = temp_vector_store.add_chunks(chunks)
    assert total == 2
    assert temp_vector_store.total_chunks == 2

    # Query matching machine learning
    results = temp_vector_store.similarity_search("How are ML models trained?", top_k=1)
    assert len(results) == 1
    assert results[0].document_name == "ml_doc.pdf"
    assert results[0].score > 0.0

    # Query matching cloud
    results_cloud = temp_vector_store.similarity_search("What are cloud databases and servers?", top_k=1)
    assert len(results_cloud) == 1
    assert results_cloud[0].document_name == "cloud_doc.pdf"


def test_persistence_save_load(temp_vector_store):
    """Test disk serialization and deserialization of vectors and metadata."""
    chunks = [
        TextChunk(
            text="Continuous Integration automatically runs test suites on every commit.",
            metadata=ChunkMetadata(
                chunk_id="ci_p1_c0",
                document_name="devops.txt",
                file_type=".txt",
                page_number=1,
                chunk_index=0,
                char_count=69,
                word_count=9
            )
        )
    ]
    temp_vector_store.add_chunks(chunks)
    saved = temp_vector_store.save()
    assert saved is True

    # Create new store pointing to same directory
    new_store = VectorStore(persist_dir=temp_vector_store.persist_dir)
    loaded = new_store.load()
    assert loaded is True
    assert new_store.total_chunks == 1
    assert new_store.chunks[0].document_name == "devops.txt"


def test_clear_vector_store(temp_vector_store):
    """Test clearing all in-memory and on-disk chunks."""
    chunks = [
        TextChunk(
            text="Sample chunk for clearance.",
            metadata=ChunkMetadata("c1", "test.txt", ".txt", 1, 0, 27, 4)
        )
    ]
    temp_vector_store.add_chunks(chunks)
    temp_vector_store.save()
    assert temp_vector_store.is_empty is False

    temp_vector_store.clear()
    assert temp_vector_store.is_empty is True
    assert temp_vector_store.total_chunks == 0
