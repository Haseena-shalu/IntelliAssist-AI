"""
End-to-End System Verification Suite for IntelliAssist AI.
Tests every major pipeline feature: PDF/TXT/DOCX ingestion, chunking, embeddings,
vector store, RAG, citations, summarization, sentiment, intent, conversation, and multi-doc QA.
"""

import os
import json
import pytest
from pathlib import Path

from config.settings import settings, SAMPLES_DIR
from src.document_processor import DocumentProcessor, ProcessedDocument
from src.text_chunker import TextChunker, TextChunk
from src.embeddings import embedding_engine
from src.vector_store import VectorStore, SearchResult
from src.llm import MockLLMProvider
from src.rag_pipeline import RAGPipeline, RAGResponse
from src.citations import CitationManager
from src.summarizer import DocumentSummarizer, DocumentSummary
from src.sentiment import sentiment_analyzer, SentimentResult
from src.intent import intent_classifier, IntentResult
from src.conversation import ConversationManager


def test_complete_end_to_end_workflow(tmp_path):
    """
    Validates complete lifecycle from multi-document ingestion to RAG answer synthesis,
    citations, summarization, sentiment, intent, and export.
    """
    # 1. Ingest Multi-Format Documents (TXT and DOCX)
    txt_path = SAMPLES_DIR / "ai_introduction.txt"
    docx_path = SAMPLES_DIR / "cloud_computing_notes.docx"
    docx2_path = SAMPLES_DIR / "devops_fundamentals.docx"

    assert txt_path.exists(), f"Missing {txt_path}"
    assert docx_path.exists(), f"Missing {docx_path}"
    assert docx2_path.exists(), f"Missing {docx2_path}"

    doc_txt = DocumentProcessor.extract_from_path(txt_path)
    assert doc_txt.is_valid is True
    assert doc_txt.file_type == ".txt"
    assert "Retrieval-Augmented Generation" in doc_txt.raw_text

    doc_docx = DocumentProcessor.extract_from_path(docx_path)
    assert doc_docx.is_valid is True
    assert doc_docx.file_type == ".docx"
    assert "Infrastructure as a Service" in doc_docx.raw_text
    assert "High Availability (HA)" in doc_docx.raw_text

    doc_devops = DocumentProcessor.extract_from_path(docx2_path)
    assert doc_devops.is_valid is True
    assert doc_devops.file_type == ".docx"
    assert "Continuous Integration" in doc_devops.raw_text

    # 2. Semantic Text Chunking with Provenance Metadata
    chunker = TextChunker(chunk_size=500, chunk_overlap=100)
    chunks_ai = chunker.chunk_document(doc_txt)
    chunks_cloud = chunker.chunk_document(doc_docx)
    chunks_devops = chunker.chunk_document(doc_devops)

    assert len(chunks_ai) >= 3
    assert len(chunks_cloud) >= 1
    assert len(chunks_devops) >= 1

    for c in chunks_ai + chunks_cloud + chunks_devops:
        assert c.chunk_id != ""
        assert c.document_name != ""
        assert c.page_number >= 1
        assert len(c.text) > 0

    # 3. Vector Database Indexing and Similarity Search
    store = VectorStore(persist_dir=tmp_path / "vector_db")
    store.add_chunks(chunks_ai + chunks_cloud + chunks_devops)
    assert store.total_chunks == len(chunks_ai) + len(chunks_cloud) + len(chunks_devops)

    # Search AI concepts
    results_ai = store.similarity_search("How does Retrieval-Augmented Generation work?", top_k=2)
    assert len(results_ai) > 0
    assert results_ai[0].document_name == "ai_introduction.txt"
    assert results_ai[0].score > 0.0

    # Search Cloud concepts
    results_cloud = store.similarity_search("What is Infrastructure as a Service IaaS?", top_k=2)
    assert len(results_cloud) > 0
    assert results_cloud[0].document_name == "cloud_computing_notes.docx"

    # Multi-document filter search
    filtered_results = store.similarity_search(
        "Continuous Deployment and Cloud Infrastructure",
        top_k=4,
        filter_doc_names=["devops_fundamentals.docx"]
    )
    assert len(filtered_results) > 0
    for r in filtered_results:
        assert r.document_name == "devops_fundamentals.docx"

    # 4. RAG Pipeline Execution & Strict Grounding Guardrail
    rag = RAGPipeline(store=store, llm=MockLLMProvider())

    # Grounded Query
    resp_ai: RAGResponse = rag.query("What are the key steps in a RAG pipeline?")
    assert resp_ai.is_grounded is True
    assert len(resp_ai.sources) > 0
    assert resp_ai.sources[0].document_name == "ai_introduction.txt"

    # Out-of-Domain Query (Testing Non-Hallucination Guardrail)
    resp_unknown: RAGResponse = rag.query("What is the recipe for chocolate chip cookies?")
    assert resp_unknown.is_grounded is False or "could not find" in resp_unknown.answer.lower()

    # 5. Exact Source Citations Verification
    citations = CitationManager.extract_citations(resp_ai.sources)
    assert len(citations) > 0
    assert citations[0].document_name == "ai_introduction.txt"
    assert citations[0].page_number >= 1
    assert 0 <= citations[0].relevance_pct <= 100

    citations_md = CitationManager.format_as_markdown(resp_ai.sources)
    assert "ai_introduction.txt" in citations_md
    assert "Sources & Citations" in citations_md

    # 6. Document Summarization Verification
    summarizer = DocumentSummarizer(llm=MockLLMProvider())
    summary_ai: DocumentSummary = summarizer.summarize(doc_txt, summary_style="comprehensive")
    assert summary_ai.document_name == "ai_introduction.txt"
    assert summary_ai.total_words_original > 0
    assert summary_ai.executive_summary != ""
    assert isinstance(summary_ai.key_points, list)

    # 7. NLP Sentiment Analysis Verification
    pos_sent: SentimentResult = sentiment_analyzer.analyze(
        "The RAG assistant delivers superb accuracy and seamless reliable responses."
    )
    assert pos_sent.label == "Positive"
    assert pos_sent.compound_score > 0.0

    neg_sent: SentimentResult = sentiment_analyzer.analyze(
        "Critical failure in database connection with corrupted data and severe timeout."
    )
    assert neg_sent.label == "Negative"
    assert neg_sent.compound_score < 0.0

    # 8. Query Intent Classification Verification
    intent_sum: IntentResult = intent_classifier.classify("Summarize the entire document for me.")
    assert intent_sum.intent == "Summarization"

    intent_comp: IntentResult = intent_classifier.classify("Compare the difference between IaaS and PaaS.")
    assert intent_comp.intent == "Comparison"

    intent_def: IntentResult = intent_classifier.classify("Define what is Continuous Integration.")
    assert intent_def.intent == "Definition"

    intent_fix: IntentResult = intent_classifier.classify("How to fix an outage and restore service?")
    assert intent_fix.intent == "Troubleshooting"

    # 9. Conversational History & Session Memory
    conv = ConversationManager()
    conv.add_user_message("What is cloud computing?", intent=intent_comp.intent)
    conv.add_assistant_message("Cloud computing delivers on-demand compute.", sources=results_cloud)

    assert len(conv.get_history()) == 2
    assert conv.get_history()[0].role == "user"
    assert conv.get_history()[1].role == "assistant"
    assert len(conv.get_history()[1].sources) > 0

    json_export = conv.export_as_json()
    assert "cloud computing" in json_export
    parsed_json = json.loads(json_export)
    assert len(parsed_json) == 2

    md_export = conv.export_as_markdown()
    assert "IntelliAssist AI - Conversation Transcript" in md_export
    assert "Cloud computing delivers" in md_export

    # 10. Persistence Save & Load
    assert store.save() is True
    new_store = VectorStore(persist_dir=tmp_path / "vector_db")
    assert new_store.load() is True
    assert new_store.total_chunks == store.total_chunks
