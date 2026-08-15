"""
IntelliAssist AI: Smart Document AI Assistant
Main Streamlit Application Entrypoint.
Academic Major Project with RAG, NLP Analytics, Vector Search, and Multi-Document Support.
"""

import os
import sys
import io
import json
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

import streamlit as st

# Configure page layout and metadata
st.set_page_config(
    page_title="IntelliAssist AI | Smart Document Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Add current directory to path
current_dir = Path(__file__).resolve().parent
if str(current_dir) not in sys.path:
    sys.path.insert(0, str(current_dir))

from config.settings import settings, SAMPLES_DIR, UPLOADS_DIR
from src.document_processor import DocumentProcessor, ProcessedDocument
from src.text_chunker import TextChunker, TextChunk
from src.embeddings import embedding_engine
from src.vector_store import vector_store, SearchResult
from src.llm import get_llm_provider, BaseLLMProvider
from src.rag_pipeline import rag_pipeline, RAGResponse
from src.citations import CitationManager
from src.summarizer import DocumentSummarizer
from src.sentiment import sentiment_analyzer
from src.intent import intent_classifier
from src.conversation import ConversationManager

# Setup Logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("IntelliAssistUI")

# Custom Modern CSS Styling
CUSTOM_CSS = """
<style>
    /* Global Styles */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    
    /* Header Gradient & Card Containers */
    .main-header {
        background: linear-gradient(135deg, #1E293B 0%, #0F172A 100%);
        padding: 1.8rem 2rem;
        border-radius: 12px;
        color: #FFFFFF;
        margin-bottom: 1.5rem;
        border: 1px solid rgba(255, 255, 255, 0.1);
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.15);
    }
    .header-title {
        font-size: 2.1rem;
        font-weight: 700;
        margin: 0;
        letter-spacing: -0.5px;
        display: flex;
        align-items: center;
        gap: 12px;
    }
    .header-subtitle {
        color: #94A3B8;
        font-size: 1.05rem;
        margin-top: 6px;
        font-weight: 400;
    }
    .badge-pill {
        display: inline-block;
        padding: 3px 10px;
        font-size: 0.78rem;
        font-weight: 600;
        border-radius: 9999px;
        background: rgba(59, 130, 246, 0.15);
        color: #60A5FA;
        border: 1px solid rgba(59, 130, 246, 0.3);
        margin-right: 6px;
        margin-top: 8px;
    }
    .badge-pill-green {
        background: rgba(16, 185, 129, 0.15);
        color: #34D399;
        border: 1px solid rgba(16, 185, 129, 0.3);
    }
    .badge-pill-purple {
        background: rgba(168, 85, 247, 0.15);
        color: #C084FC;
        border: 1px solid rgba(168, 85, 247, 0.3);
    }

    /* Metric Cards */
    .metric-card {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 1.2rem;
        text-align: center;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .metric-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(0,0,0,0.08);
    }
    .metric-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #0F172A;
    }
    .metric-label {
        font-size: 0.85rem;
        color: #64748B;
        font-weight: 500;
        margin-top: 4px;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }

    /* Chat Elements */
    .source-box {
        background: #F1F5F9;
        border-left: 4px solid #3B82F6;
        padding: 12px 16px;
        border-radius: 0 8px 8px 0;
        margin-top: 8px;
        margin-bottom: 8px;
        font-size: 0.92rem;
    }
    .citation-tag {
        font-weight: 600;
        color: #1D4ED8;
    }
    .intent-tag {
        font-size: 0.8rem;
        padding: 2px 8px;
        border-radius: 4px;
        background: #EFF6FF;
        color: #1E40AF;
        display: inline-block;
        margin-bottom: 6px;
    }
    .sentiment-tag {
        font-size: 0.8rem;
        padding: 2px 8px;
        border-radius: 4px;
        display: inline-block;
        margin-left: 6px;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# Initialize Session State
def init_session_state():
    """Initialize persistent Streamlit session state variables."""
    if "conversation" not in st.session_state:
        st.session_state.conversation = ConversationManager()
    if "processed_docs" not in st.session_state:
        st.session_state.processed_docs: Dict[str, ProcessedDocument] = {}
    if "selected_doc_for_summary" not in st.session_state:
        st.session_state.selected_doc_for_summary = None
    if "llm_provider_choice" not in st.session_state:
        st.session_state.llm_provider_choice = settings.LLM_PROVIDER
    if "api_key_input" not in st.session_state:
        st.session_state.api_key_input = settings.get_api_key() or ""
    if "active_tab" not in st.session_state:
        st.session_state.active_tab = 0

init_session_state()


# Helper: Load and Index Document
def process_and_index_file(file_name: str, file_bytes: bytes) -> Tuple[bool, str]:
    """Process uploaded file bytes, chunk, and index into vector store."""
    try:
        doc = DocumentProcessor.extract_from_bytes(file_name, file_bytes)
        if not doc.is_valid:
            return False, doc.error_message or "Failed to extract text."

        st.session_state.processed_docs[file_name] = doc

        # Chunk the document
        chunker = TextChunker()
        chunks = chunker.chunk_document(doc)
        
        if not chunks:
            return False, "No valid chunks generated from document."

        # Add chunks to vector store
        vector_store.add_chunks(chunks)
        vector_store.save()

        logger.info(f"Successfully processed and indexed '{file_name}': {len(chunks)} chunks.")
        return True, f"Indexed '{file_name}' ({len(chunks)} chunks, {doc.total_pages} pages)."
    except Exception as e:
        logger.error(f"Error indexing file {file_name}: {e}", exc_info=True)
        return False, str(e)


# Helper: Load Sample Benchmark Document
def load_sample_document(sample_filename: str):
    """Load pre-packaged academic sample document for immediate testing."""
    sample_path = SAMPLES_DIR / sample_filename
    if not sample_path.exists():
        st.sidebar.error(f"Sample file {sample_filename} not found.")
        return

    with open(sample_path, "rb") as f:
        bytes_data = f.read()

    success, msg = process_and_index_file(sample_filename, bytes_data)
    if success:
        st.sidebar.success(msg)
    else:
        st.sidebar.error(msg)


# Render Top Header
def render_header():
    """Render top application banner with badges."""
    st.markdown(
        f"""
        <div class="main-header">
            <div class="header-title">
                <span>🤖</span> {settings.APP_TITLE}
            </div>
            <div class="header-subtitle">{settings.APP_TAGLINE} — Academic Major Project</div>
            <div>
                <span class="badge-pill">⚡ Semantic RAG</span>
                <span class="badge-pill badge-pill-green">📚 Multi-Document QA</span>
                <span class="badge-pill badge-pill-purple">🧠 NLP Sentiment & Intent</span>
                <span class="badge-pill">🔍 Exact Citations</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )


# Sidebar Configuration & Controls
def render_sidebar():
    """Render interactive sidebar with document upload, status, and API settings."""
    with st.sidebar:
        st.markdown("### 📁 Document Ingestion")
        
        # File Uploader
        uploaded_files = st.file_uploader(
            "Upload Documents (PDF, DOCX, TXT)",
            type=["pdf", "docx", "txt"],
            accept_multiple_files=True,
            help="Upload one or more documents to index into the RAG vector database."
        )

        if uploaded_files:
            new_uploads = False
            for uploaded_file in uploaded_files:
                if uploaded_file.name not in st.session_state.processed_docs:
                    with st.spinner(f"Extracting & Indexing '{uploaded_file.name}'..."):
                        success, message = process_and_index_file(
                            uploaded_file.name,
                            uploaded_file.getvalue()
                        )
                        if success:
                            st.success(message)
                            new_uploads = True
                        else:
                            st.error(f"{uploaded_file.name}: {message}")
            if new_uploads:
                st.rerun()

        # Sample Documents for Instant Demo
        with st.expander("⚡ Load Benchmark Demo Documents", expanded=False):
            st.caption("Click to load synthetic academic sample documents:")
            col1, col2 = st.columns(2)
            with col1:
                if st.button("📄 AI Overview", use_container_width=True):
                    load_sample_document("ai_introduction.txt")
                    st.rerun()
                if st.button("☁️ Cloud Notes", use_container_width=True):
                    load_sample_document("cloud_computing_notes.txt")
                    st.rerun()
            with col2:
                if st.button("🏢 Company Policy", use_container_width=True):
                    load_sample_document("company_policy_sample.txt")
                    st.rerun()
                if st.button("🚀 DevOps Notes", use_container_width=True):
                    load_sample_document("devops_fundamentals.txt")
                    st.rerun()

        # Uploaded Documents Status
        st.markdown("---")
        st.markdown("### 📊 Vector Index Status")
        
        indexed_docs = vector_store.get_indexed_documents()
        total_chunks = vector_store.total_chunks
        
        st.metric("Total Indexed Chunks", total_chunks)
        st.metric("Documents Loaded", len(indexed_docs))

        if indexed_docs:
            st.caption("Active Ingested Files:")
            for d in indexed_docs:
                st.markdown(f"- 📄 **{d['filename']}** ({d['chunk_count']} chunks, {d['total_pages']}p)")

        # Clear Index Button
        if st.button("🗑️ Clear Vector Index & Docs", use_container_width=True):
            vector_store.clear()
            st.session_state.processed_docs.clear()
            st.session_state.conversation.clear()
            st.success("Vector store & documents cleared.")
            st.rerun()

        # AI & LLM Provider Configuration
        st.markdown("---")
        st.markdown("### ⚙️ AI Engine Settings")

        provider_options = ["gemini", "openai", "mock"]
        current_prov_idx = provider_options.index(st.session_state.llm_provider_choice) if st.session_state.llm_provider_choice in provider_options else 0
        
        chosen_provider = st.selectbox(
            "LLM Provider",
            options=provider_options,
            index=current_prov_idx,
            format_func=lambda x: "Google Gemini (Recommended)" if x == "gemini" else ("OpenAI GPT" if x == "openai" else "Offline Mock Demo")
        )
        st.session_state.llm_provider_choice = chosen_provider

        if chosen_provider == "gemini":
            api_key = st.text_input(
                "Gemini API Key",
                value=st.session_state.api_key_input if st.session_state.llm_provider_choice == "gemini" else (settings.GEMINI_API_KEY or ""),
                type="password",
                help="Enter your Google Gemini API key or configure in .env."
            )
            st.session_state.api_key_input = api_key
            model_name = st.selectbox("Model", ["gemini-1.5-flash", "gemini-1.5-pro", "gemini-2.0-flash"])
            active_llm = get_llm_provider("gemini", api_key=api_key, model_name=model_name)

        elif chosen_provider == "openai":
            api_key = st.text_input(
                "OpenAI API Key",
                value=st.session_state.api_key_input if st.session_state.llm_provider_choice == "openai" else (settings.OPENAI_API_KEY or ""),
                type="password",
                help="Enter your OpenAI API key or configure in .env."
            )
            st.session_state.api_key_input = api_key
            model_name = st.selectbox("Model", ["gpt-4o-mini", "gpt-4o", "gpt-3.5-turbo"])
            active_llm = get_llm_provider("openai", api_key=api_key, model_name=model_name)
        else:
            st.info("Using Offline Demo Mode (Synthesizes answers from retrieved context without external API key).")
            active_llm = get_llm_provider("mock")

        rag_pipeline.set_llm(active_llm)

        st.caption(f"Embedding Engine: `{embedding_engine.model_name}`")


# Tab 1: Chatbot Interface
def render_chat_tab():
    """Render the primary RAG conversational Q&A interface."""
    st.markdown("### 💬 Grounded AI Document Assistant")

    if vector_store.is_empty:
        st.info("💡 **Getting Started:** Upload PDF/DOCX/TXT files in the sidebar, or click **Load Benchmark Demo Documents** to begin asking questions!")

    # Conversation Action Row
    col_a, col_b, col_c = st.columns([6, 2, 2])
    with col_b:
        if st.button("➕ New Chat", use_container_width=True):
            st.session_state.conversation.clear()
            st.rerun()
    with col_c:
        if st.session_state.conversation.get_history():
            transcript_json = st.session_state.conversation.export_as_json()
            st.download_button(
                "📥 Export Chat",
                data=transcript_json,
                file_name="intelliassist_chat_transcript.json",
                mime="application/json",
                use_container_width=True
            )

    # Display Chat History
    for msg in st.session_state.conversation.get_history():
        if msg.role == "user":
            with st.chat_message("user", avatar="🧑"):
                # Intent & Sentiment pill if analyzed
                badge_html = ""
                if msg.intent:
                    badge_html += f"<span class='intent-tag'>🎯 Intent: {msg.intent}</span> "
                if msg.sentiment:
                    s_label = msg.sentiment.get("label", "")
                    s_emoji = msg.sentiment.get("emoji", "")
                    badge_html += f"<span class='sentiment-tag'>{s_emoji} Sentiment: {s_label}</span>"
                if badge_html:
                    st.markdown(badge_html, unsafe_allow_html=True)
                st.write(msg.content)
        else:
            with st.chat_message("assistant", avatar="🤖"):
                st.write(msg.content)
                # Expandable Sources & Citations
                if msg.sources:
                    with st.expander(f"📚 View Citations & Sources ({len(msg.sources)} retrieved)", expanded=False):
                        for idx, s in enumerate(msg.sources, start=1):
                            st.markdown(
                                f"""
                                <div class="source-box">
                                    <div class="citation-tag">📄 Source {idx}: {s.get('document_name')} (Page {s.get('page_number')}) — Relevance: {s.get('relevance_pct')}%</div>
                                    <div style="margin-top: 4px; color: #334155;"><em>"{s.get('snippet')}"</em></div>
                                </div>
                                """,
                                unsafe_allow_html=True
                            )

    # Suggested Follow-Up Prompts
    if not vector_store.is_empty and not st.session_state.conversation.get_history():
        st.caption("Suggested Questions to try:")
        chip_col1, chip_col2, chip_col3 = st.columns(3)
        with chip_col1:
            if st.button("📌 Summarize the main topics", use_container_width=True):
                submit_query("Summarize the main topics in the uploaded documents.")
        with chip_col2:
            if st.button("🔍 Explain key definitions", use_container_width=True):
                submit_query("What are the key definitions and concepts discussed in the documents?")
        with chip_col3:
            if st.button("⚖️ Compare policies or architectures", use_container_width=True):
                submit_query("Compare the core components or policies mentioned across the documents.")

    # User Query Input Box
    user_query = st.chat_input("Ask a question grounded in your uploaded documents...")
    if user_query:
        submit_query(user_query)


def submit_query(query_text: str):
    """Handle query submission, run NLP intent/sentiment, invoke RAG pipeline, and update state."""
    # Analyze Intent & Sentiment
    intent_res = intent_classifier.classify(query_text)
    sentiment_res = sentiment_analyzer.analyze(query_text)

    # Record User Message
    st.session_state.conversation.add_user_message(
        content=query_text,
        intent=f"{intent_res.category_emoji} {intent_res.intent} ({intent_res.confidence_pct}%)",
        sentiment={"label": sentiment_res.label, "emoji": sentiment_res.emoji}
    )

    with st.spinner("Retrieving document context and synthesizing grounded answer..."):
        # Execute RAG Pipeline with context history
        history_context = st.session_state.conversation.get_context_turns(max_turns=3)
        rag_res: RAGResponse = rag_pipeline.query(
            user_question=query_text,
            conversation_history=history_context
        )

        # Record Assistant Message
        st.session_state.conversation.add_assistant_message(
            content=rag_res.answer,
            sources=rag_res.sources,
            provider=rag_res.provider_name,
            model=rag_res.model_name
        )

    st.rerun()


# Tab 2: Document Inspector
def render_documents_tab():
    """Render Document Explorer with page previews, chunks, and metadata."""
    st.markdown("### 📄 Document Explorer & Metadata Inspector")

    if not st.session_state.processed_docs:
        st.info("No documents uploaded yet. Upload files or load sample documents in the sidebar.")
        return

    doc_names = list(st.session_state.processed_docs.keys())
    selected_name = st.selectbox("Select Document to Inspect", doc_names)
    doc: ProcessedDocument = st.session_state.processed_docs[selected_name]

    # Document Metrics Grid
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            f"""<div class="metric-card">
                <div class="metric-value">{doc.total_pages}</div>
                <div class="metric-label">Pages</div>
            </div>""",
            unsafe_allow_html=True
        )
    with c2:
        st.markdown(
            f"""<div class="metric-card">
                <div class="metric-value">{doc.total_words:,}</div>
                <div class="metric-label">Total Words</div>
            </div>""",
            unsafe_allow_html=True
        )
    with c3:
        st.markdown(
            f"""<div class="metric-card">
                <div class="metric-value">{doc.total_chars:,}</div>
                <div class="metric-label">Characters</div>
            </div>""",
            unsafe_allow_html=True
        )
    with c4:
        # Count chunks for this doc
        doc_chunks = [c for c in vector_store.chunks if c.document_name == doc.filename]
        st.markdown(
            f"""<div class="metric-card">
                <div class="metric-value">{len(doc_chunks)}</div>
                <div class="metric-label">Vector Chunks</div>
            </div>""",
            unsafe_allow_html=True
        )

    st.markdown("---")

    # Document Pages & Text Viewer
    subtab1, subtab2, subtab3 = st.tabs(["📖 Page Viewer", "🧩 Chunk Inspector", "📋 Metadata Details"])

    with subtab1:
        if doc.pages:
            page_nums = [p.page_number for p in doc.pages]
            chosen_page = st.selectbox("Jump to Page", page_nums)
            page_obj = next((p for p in doc.pages if p.page_number == chosen_page), doc.pages[0])
            st.markdown(f"**Page {page_obj.page_number}** ({page_obj.word_count} words, {page_obj.char_count} chars):")
            st.text_area("Page Text", page_obj.text, height=350, disabled=True)
        else:
            st.text_area("Full Document Text", doc.raw_text, height=350, disabled=True)

    with subtab2:
        doc_chunks = [c for c in vector_store.chunks if c.document_name == doc.filename]
        st.markdown(f"**Indexed Chunks for '{doc.filename}' ({len(doc_chunks)} total):**")
        for i, c in enumerate(doc_chunks):
            with st.expander(f"Chunk #{i+1} — Page {c.page_number} ({c.metadata.word_count} words | ID: {c.chunk_id})"):
                st.code(c.text, language=None)

    with subtab3:
        st.json({
            "filename": doc.filename,
            "file_type": doc.file_type,
            "total_pages": doc.total_pages,
            "total_chars": doc.total_chars,
            "total_words": doc.total_words,
            "is_valid": doc.is_valid,
            "metadata": doc.metadata
        })


# Tab 3: Summarization
def render_summarize_tab():
    """Render Document Summarization with Map-Reduce and Key Concept Extraction."""
    st.markdown("### 📝 Hierarchical Document Summarization")

    if not st.session_state.processed_docs:
        st.info("Upload documents or load samples to generate automated summaries.")
        return

    doc_names = list(st.session_state.processed_docs.keys())
    selected_name = st.selectbox("Choose Document to Summarize", doc_names, key="summary_doc_select")
    doc: ProcessedDocument = st.session_state.processed_docs[selected_name]

    col1, col2 = st.columns([3, 2])
    with col1:
        summary_style = st.radio(
            "Summary Scope",
            options=["Comprehensive Academic Summary", "Executive Overview", "Key Takeaways Only"],
            horizontal=True
        )

    if st.button("🚀 Generate Document Summary", type="primary", use_container_width=True):
        with st.spinner(f"Synthesizing hierarchical summary for '{doc.filename}'..."):
            summarizer = DocumentSummarizer(llm=rag_pipeline.llm)
            summary_res = summarizer.summarize(doc, summary_style=summary_style)

        # Summary Metrics
        m1, m2, m3 = st.columns(3)
        with m1:
            st.metric("Original Words", f"{summary_res.total_words_original:,}")
        with m2:
            st.metric("Summary Words", f"{summary_res.total_words_summary:,}")
        with m3:
            st.metric("Compression Ratio", f"{summary_res.compression_ratio}%")

        st.markdown("---")

        # Executive Summary Section
        st.markdown("#### 📋 Executive Summary")
        st.markdown(summary_res.executive_summary)

        # Key Takeaways Section
        if summary_res.key_points:
            st.markdown("#### 💡 Key Takeaways")
            for pt in summary_res.key_points:
                st.markdown(f"- {pt}")

        # Core Concepts Section
        if summary_res.key_concepts:
            st.markdown("#### 🔑 Core Concepts & Terminology")
            for concept in summary_res.key_concepts:
                st.markdown(f"- {concept}")


# Tab 4: NLP Analysis (Intent & Sentiment)
def render_analysis_tab():
    """Render NLP Intent Classification and Sentiment Analysis tools."""
    st.markdown("### 🧠 NLP Intelligence & Query Analysis")

    nlp_subtab1, nlp_subtab2 = st.tabs(["🎯 Query Intent Classification", "📊 Text & Document Sentiment Analysis"])

    with nlp_subtab1:
        st.markdown("#### Test Natural Language Query Intent")
        st.caption("Evaluates user questions and classifies them into academic/operational intent categories.")

        test_query = st.text_input(
            "Enter a test query",
            value="Can you compare the deployment models and summarize their security trade-offs?"
        )

        if test_query:
            intent_res = intent_classifier.classify(test_query)
            
            c1, c2 = st.columns([1, 2])
            with c1:
                st.markdown(
                    f"""<div class="metric-card">
                        <div style="font-size: 2.2rem;">{intent_res.category_emoji}</div>
                        <div class="metric-value" style="font-size: 1.3rem;">{intent_res.intent}</div>
                        <div class="metric-label">Confidence: {intent_res.confidence_pct}%</div>
                    </div>""",
                    unsafe_allow_html=True
                )
            with c2:
                st.markdown(f"**Intent Description:** {intent_res.description}")
                st.markdown(f"**Suggested System Action:** `{intent_res.suggested_action}`")

    with nlp_subtab2:
        st.markdown("#### Fine-Grained Sentiment Analyzer")
        
        sentiment_input_choice = st.radio("Analyze:", ["Custom Text String", "Selected Ingested Document"], horizontal=True)
        
        target_text = ""
        if sentiment_input_choice == "Custom Text String":
            target_text = st.text_area(
                "Enter text to analyze sentiment:",
                value="The RAG pipeline provides exceptional accuracy, ensuring reliable answers without hallucinations. However, initial vector indexing was somewhat slow."
            )
        else:
            if st.session_state.processed_docs:
                doc_name = st.selectbox("Select Ingested Document", list(st.session_state.processed_docs.keys()), key="sent_doc_sel")
                target_text = st.session_state.processed_docs[doc_name].raw_text
            else:
                st.warning("No documents ingested yet.")

        if target_text and st.button("🔍 Run Sentiment Analysis", key="run_sent_btn"):
            sent_res = sentiment_analyzer.analyze(target_text)

            s1, s2, s3, s4 = st.columns(4)
            with s1:
                st.markdown(
                    f"""<div class="metric-card">
                        <div style="font-size: 2rem;">{sent_res.emoji}</div>
                        <div class="metric-value" style="font-size: 1.3rem;">{sent_res.label}</div>
                        <div class="metric-label">Overall Polarity</div>
                    </div>""",
                    unsafe_allow_html=True
                )
            with s2:
                st.metric("Compound Score", f"{sent_res.compound_score:+.3f}")
            with s3:
                st.metric("Positive Valence", f"{sent_res.pos_score * 100:.1f}%")
            with s4:
                st.metric("Negative Valence", f"{sent_res.neg_score * 100:.1f}%")

            if sent_res.positive_sentences:
                st.markdown("**🟢 Highlighted Positive Sentences:**")
                for s in sent_res.positive_sentences:
                    st.markdown(f"- *\"{s.text}\"* (Score: {s.compound:+.2f})")

            if sent_res.negative_sentences:
                st.markdown("**🔴 Highlighted Negative/Risk Sentences:**")
                for s in sent_res.negative_sentences:
                    st.markdown(f"- *\"{s.text}\"* (Score: {s.compound:+.2f})")


# Tab 5: Project Insights & Architecture
def render_insights_tab():
    """Render Project Architecture, RAG Pipeline flow, and Academic Metrics."""
    st.markdown("### 📊 Project Architecture & Academic Insights")

    col_arch1, col_arch2 = st.columns([3, 2])
    
    with col_arch1:
        st.markdown("#### 🏗️ RAG Pipeline Technical Architecture")
        st.markdown(
            """
            1. **Multi-Format Document Ingestion**: Robust parsers for `.pdf` (`pypdf`), `.docx` (`python-docx`), and `.txt` with UTF auto-detection.
            2. **Semantic Text Normalization & Chunking**: Recursive character chunker preserving page numbers, boundaries, and overlap.
            3. **Vector Embeddings**: Continuous latent representations generated via `sentence-transformers/all-MiniLM-L6-v2` (384-dimensional dense vectors).
            4. **Vector Database**: `FAISS` / Vectorized NumPy Cosine Similarity Index with disk persistence.
            5. **Context Augmentation & Strict Grounding**: Top-K retrieval injected with strict non-hallucination prompts.
            6. **LLM Generation**: Multi-provider execution (`Google Gemini`, `OpenAI`, `Mock Provider`).
            7. **Citation Attribution Engine**: Page and chunk level provenance for every factual claim.
            """
        )

    with col_arch2:
        st.markdown("#### 🔬 Technology Stack")
        st.markdown(
            """
            - **Frontend**: Streamlit
            - **Embeddings**: SentenceTransformers (`all-MiniLM-L6-v2`)
            - **Vector Store**: FAISS / NumPy Vector Engine
            - **LLM APIs**: Google Gemini API & OpenAI API
            - **NLP / Sentiment**: VADER NLP & Pattern Intent Classifier
            - **Document Parsers**: PyPDF, python-docx
            - **Testing**: PyTest Suite
            """
        )


# Main App Layout
def main():
    render_header()
    render_sidebar()

    tab_chat, tab_docs, tab_summary, tab_analysis, tab_insights = st.tabs([
        "💬 Chat & Q&A",
        "📄 Documents",
        "📝 Summarize",
        "🧠 NLP Analysis",
        "📊 Insights & Arch"
    ])

    with tab_chat:
        render_chat_tab()

    with tab_docs:
        render_documents_tab()

    with tab_summary:
        render_summarize_tab()

    with tab_analysis:
        render_analysis_tab()

    with tab_insights:
        render_insights_tab()


if __name__ == "__main__":
    main()
