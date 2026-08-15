"""
Unit Tests for Text Preprocessing and Chunking.
"""

import pytest
from src.document_processor import ProcessedDocument, DocumentPage
from src.text_chunker import TextPreprocessor, TextChunker, TextChunk


def test_text_preprocessor_clean():
    """Test text cleaning and whitespace normalization."""
    raw = "  Hello \t world! \x00\r\n\r\nThis is a   new   paragraph.\n\n\n\nAnother line.  "
    cleaned = TextPreprocessor.clean(raw)
    assert "\x00" not in cleaned
    assert "\r" not in cleaned
    assert "Hello world!" in cleaned
    assert "\n\n\n" not in cleaned
    assert "This is a new paragraph." in cleaned


def test_chunker_basic_split():
    """Test recursive character chunking."""
    chunker = TextChunker(chunk_size=100, chunk_overlap=20)
    sample_text = (
        "Artificial intelligence is transforming industries. "
        "Machine learning models learn patterns from extensive data. "
        "Deep neural networks enable complex speech, vision, and language applications. "
        "Retrieval-augmented generation grounds answers in authoritative sources."
    )

    chunks = chunker.chunk_text(sample_text, document_name="ai.txt", file_type=".txt", page_number=1)
    assert len(chunks) > 1
    for c in chunks:
        assert isinstance(c, TextChunk)
        assert c.document_name == "ai.txt"
        assert c.page_number == 1
        assert len(c.text) <= 120  # With word boundary margin
        assert c.metadata.chunk_id.startswith("ai_txt_p1_c")


def test_chunk_processed_document():
    """Test chunking a full ProcessedDocument with multi-page provenance."""
    doc = ProcessedDocument(
        filename="notes.pdf",
        file_type=".pdf",
        total_pages=2,
        pages=[
            DocumentPage(page_number=1, text="Page 1 content about cloud computing architecture."),
            DocumentPage(page_number=2, text="Page 2 content about serverless functions and IAM.")
        ],
        raw_text="Page 1 content...\n\nPage 2 content...",
        is_valid=True
    )

    chunker = TextChunker(chunk_size=200, chunk_overlap=30)
    chunks = chunker.chunk_document(doc)
    assert len(chunks) == 2
    assert chunks[0].page_number == 1
    assert chunks[1].page_number == 2
    assert "cloud computing" in chunks[0].text
    assert "serverless" in chunks[1].text
