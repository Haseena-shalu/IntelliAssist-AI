"""
Unit Tests for Source Citations and Conversation Session Memory.
"""

import json
import pytest
from src.text_chunker import TextChunk, ChunkMetadata
from src.vector_store import SearchResult
from src.citations import CitationManager, CitationItem
from src.conversation import ConversationManager, ChatMessage


def test_citations_extraction():
    """Test extraction and markdown formatting of citations."""
    chunk = TextChunk(
        text="Deep learning uses multi-layered neural networks inspired by the human brain.",
        metadata=ChunkMetadata(
            chunk_id="ai_p2_c1",
            document_name="ai_intro.pdf",
            file_type=".pdf",
            page_number=2,
            chunk_index=1,
            char_count=78,
            word_count=10
        )
    )
    results = [SearchResult(chunk=chunk, score=0.88, rank=1)]

    citations = CitationManager.extract_citations(results)
    assert len(citations) == 1
    assert citations[0].document_name == "ai_intro.pdf"
    assert citations[0].page_number == 2
    assert citations[0].relevance_pct == 88

    md = CitationManager.format_as_markdown(results)
    assert "ai_intro.pdf" in md
    assert "Page 2" in md


def test_conversation_memory_and_export():
    """Test conversation history tracking, message addition, and export."""
    cm = ConversationManager()
    cm.add_user_message("What is AI?", intent="Information Seeking")
    cm.add_assistant_message("AI is artificial intelligence.", sources=[])

    history = cm.get_history()
    assert len(history) == 2
    assert history[0].role == "user"
    assert history[1].role == "assistant"

    # Export JSON
    json_data = cm.export_as_json()
    parsed = json.loads(json_data)
    assert len(parsed) == 2
    assert parsed[0]["content"] == "What is AI?"

    # Export Markdown
    md_data = cm.export_as_markdown()
    assert "# IntelliAssist AI" in md_data
    assert "What is AI?" in md_data

    # Clear
    cm.clear()
    assert len(cm.get_history()) == 0
