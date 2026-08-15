"""
Unit Tests for RAG Pipeline, Grounding, and Hallucination Guardrails.
"""

import pytest
import tempfile
from pathlib import Path
from src.text_chunker import TextChunk, ChunkMetadata
from src.vector_store import VectorStore
from src.llm import MockLLMProvider
from src.rag_pipeline import RAGPipeline, RAGResponse


@pytest.fixture
def mock_rag_pipeline():
    """Create an isolated RAG pipeline with mock LLM and test chunks."""
    with tempfile.TemporaryDirectory() as tmpdir:
        store = VectorStore(persist_dir=Path(tmpdir))
        chunks = [
            TextChunk(
                text="The annual learning reimbursement budget at Apex Technologies is $2,500 USD per employee.",
                metadata=ChunkMetadata("apex_p1_c0", "policy.pdf", ".pdf", 1, 0, 89, 13)
            ),
            TextChunk(
                text="Core collaborative working hours are from 10:00 AM to 4:00 PM Eastern Time.",
                metadata=ChunkMetadata("apex_p1_c1", "policy.pdf", ".pdf", 1, 1, 76, 12)
            )
        ]
        store.add_chunks(chunks)
        pipeline = RAGPipeline(store=store, llm=MockLLMProvider())
        yield pipeline


def test_rag_grounded_answer(mock_rag_pipeline):
    """Verify that RAG generates grounded answer and includes source citations."""
    response: RAGResponse = mock_rag_pipeline.query("What is the annual learning budget?")
    assert response.is_grounded is True
    assert len(response.sources) > 0
    assert response.sources[0].document_name == "policy.pdf"
    assert "$2,500" in response.answer or "learning" in response.answer.lower()


def test_rag_out_of_context_guardrail(mock_rag_pipeline):
    """Verify strict guardrail when query topic is not present in documents."""
    response: RAGResponse = mock_rag_pipeline.query("What is quantum entanglement in black holes?")
    assert len(response.sources) == 0 or not response.is_grounded or "could not find" in response.answer.lower()
