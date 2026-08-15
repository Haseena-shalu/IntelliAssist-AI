"""
Unit Tests for Hierarchical Document Summarizer.
"""

import pytest
from src.document_processor import ProcessedDocument, DocumentPage
from src.llm import MockLLMProvider
from src.summarizer import DocumentSummarizer, DocumentSummary


def test_summarizer_execution():
    """Test summarization flow on a processed document."""
    doc = ProcessedDocument(
        filename="cloud_notes.txt",
        file_type=".txt",
        total_pages=1,
        pages=[
            DocumentPage(
                page_number=1,
                text="Cloud computing delivers servers, storage, databases, and software over the internet. "
                     "Deployment models include Public, Private, Hybrid, and Multi-Cloud. "
                     "High availability and auto-scaling ensure reliability and cost efficiency."
            )
        ],
        raw_text="Cloud computing delivers servers, storage, databases, and software over the internet. "
                 "Deployment models include Public, Private, Hybrid, and Multi-Cloud. "
                 "High availability and auto-scaling ensure reliability and cost efficiency.",
        is_valid=True
    )

    summarizer = DocumentSummarizer(llm=MockLLMProvider())
    summary: DocumentSummary = summarizer.summarize(doc, summary_style="comprehensive")

    assert summary.document_name == "cloud_notes.txt"
    assert summary.total_words_original > 0
    assert summary.executive_summary != ""
    assert isinstance(summary.key_points, list)
