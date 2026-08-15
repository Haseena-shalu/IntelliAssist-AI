# 🤖 IntelliAssist AI: Smart Document AI Assistant

> **An Academic Major Project in Generative AI, Natural Language Processing, and Retrieval-Augmented Generation (RAG).**

[![Python Version](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![Framework](https://img.shields.io/badge/Framework-Streamlit-FF4B4B.svg)](https://streamlit.io/)
[![Embeddings](https://img.shields.io/badge/Embeddings-SentenceTransformers-yellow.svg)](https://huggingface.co/sentence-transformers)
[![Vector DB](https://img.shields.io/badge/Vector%20Store-FAISS%20%2F%20NumPy-green.svg)](https://github.com/facebookresearch/faiss)
[![LLM Support](https://img.shields.io/badge/LLM-Google%20Gemini%20%7C%20OpenAI-purple.svg)](https://aistudio.google.com/)
[![License](https://img.shields.io/badge/License-MIT-informational.svg)](LICENSE)

---

## 📌 1. Problem Statement

In academic, collegiate, and enterprise environments, students, researchers, and professionals deal with hundreds of pages of textbooks, lecture notes, research papers, compliance guidelines, and technical documentation. 

Traditional keyword search methods (e.g., `Ctrl+F`):
- Fail to comprehend **semantic meaning**, synonyms, and context.
- Cannot synthesize cross-document answers or extract high-level summaries.
- Suffer from information overload and extreme time inefficiency.
- Generic LLM chatbots (e.g. standard ChatGPT) hallucinate facts and lack access to private, localized documents.

---

## 💡 2. The Solution: IntelliAssist AI

**IntelliAssist AI** is a complete, production-grade AI Document Assistant built on **Retrieval-Augmented Generation (RAG)**, local **Sentence Transformer embeddings**, vector similarity search, and multi-provider generative AI (`Google Gemini` & `OpenAI`).

### Key Value Propositions:
1. **Zero Hallucination Guardrails**: Strict context-grounded prompting ensures answers are derived exclusively from user-uploaded documents.
2. **Exact Source Attribution**: Every factual claim cites the exact source file, page number, and chunk relevance score.
3. **Multi-Format Ingestion**: Ingests `.pdf`, `.docx`, and `.txt` files with intelligent page-tracking and UTF encoding auto-detection.
4. **Hierarchical Map-Reduce Summarization**: Synthesizes multi-page documents without exceeding LLM context limits.
5. **NLP Intelligence**: Includes VADER NLP sentiment analysis and natural-language query intent classification.

---

## 🏗️ 3. System Architecture & RAG Pipeline Flow

```
+-----------------------------------------------------------------------------------+
|                              DOCUMENT INGESTION                                   |
|  [PDF / DOCX / TXT] ---> DocumentProcessor ---> TextPreprocessor (Clean & Norm)   |
+-----------------------------------------------------------------------------------+
                                        |
                                        v
+-----------------------------------------------------------------------------------+
|                               TEXT CHUNKING                                       |
|  Recursive Semantic Chunker ---> [TextChunk + Page Metadata + Provenance IDs]    |
+-----------------------------------------------------------------------------------+
                                        |
                                        v
+-----------------------------------------------------------------------------------+
|                            EMBEDDINGS & VECTOR STORE                              |
|  SentenceTransformers (all-MiniLM-L6-v2) ---> FAISS / VectorIndex (Persistent)   |
+-----------------------------------------------------------------------------------+
                                        |
         +------------------------------+------------------------------+
         | (User Query)                                                |
         v                                                             v
+------------------------------------+             +-------------------------------+
|         RETRIEVAL & CITATIONS      |             |         NLP ANALYTICS         |
|  Query Embedding                   |             |  • VADER Sentiment Analysis   |
|  Top-K Cosine Similarity Search    |             |  • Query Intent Classifier    |
|  Document & Page Citation Mapping  |             |  • Hierarchical Summarizer    |
+------------------------------------+             +-------------------------------+
         |
         v
+-----------------------------------------------------------------------------------+
|                              STRICT GROUNDED RAG PROMPT                           |
|  Retrieved Chunks Context + Conversation History + Strict Non-Hallucination Rules  |
+-----------------------------------------------------------------------------------+
                                        |
                                        v
+-----------------------------------------------------------------------------------+
|                                 LLM GENERATION                                    |
|         Google Gemini (1.5 Flash / 2.0) | OpenAI (GPT-4o-mini) | Offline Mock    |
+-----------------------------------------------------------------------------------+
                                        |
                                        v
+-----------------------------------------------------------------------------------+
|                        MODERN STREAMLIT INTERFACE                                 |
|  Interactive Chat | Document Explorer | Summarizer | NLP Insights | Metrics Cards |
+-----------------------------------------------------------------------------------+
```

---

## 🚀 4. Implemented Features

| Feature | Description |
| :--- | :--- |
| **Multi-Format Upload** | Drag & drop PDF, DOCX, and TXT files with auto-encoding fallbacks. |
| **Semantic Chunking** | Configurable chunk size and overlap, preserving page boundaries and chunk IDs. |
| **Local Neural Embeddings** | Hugging Face `all-MiniLM-L6-v2` generating 384-dimensional dense vectors locally. |
| **Vector Database** | Fast FAISS / NumPy vector index with disk persistence and metadata filtering. |
| **Grounded RAG Pipeline** | Strict non-hallucination prompting; answers only from retrieved document context. |
| **Source Citations** | Clickable expanders detailing Document Name, Page Number, Relevance %, and text snippets. |
| **Multi-Turn Chat History** | Maintains conversation turns, supports session reset and JSON/Markdown export. |
| **Map-Reduce Summarizer** | Hierarchical map-reduce summarization with executive overview, takeaways, and key concepts. |
| **Query Intent Classifier** | Automatically classifies questions (Information Seeking, Summarization, Comparison, Definition, Troubleshooting). |
| **Sentiment Analysis** | Fine-grained VADER NLP polarity scoring with sentence-level positive/negative breakdown. |
| **Preloaded Sample Loader** | 1-Click loading of benchmark documents (AI Intro, Cloud Computing, DevOps, Company Policy). |

---

## 🛠️ 5. Technology Stack

- **Frontend / UI**: [Streamlit](https://streamlit.io/) (Custom CSS Design System, Responsive Multi-Tab Architecture)
- **Programming Language**: Python 3.11+
- **Embedding Model**: `sentence-transformers/all-MiniLM-L6-v2` (Hugging Face)
- **Vector Database**: FAISS (`IndexFlatIP`) / Vectorized NumPy Cosine Engine
- **Generative AI Providers**:
  - [Google Gemini API](https://aistudio.google.com/) (`gemini-1.5-flash`, `gemini-1.5-pro`, `gemini-2.0-flash`)
  - [OpenAI API](https://platform.openai.com/) (`gpt-4o-mini`, `gpt-4o`)
  - Offline Academic Mock Provider (Zero API key requirement for offline testing)
- **Document Extractors**: `pypdf`, `python-docx`
- **NLP & Sentiment**: `vaderSentiment`, `scikit-learn`, `nltk`
- **Testing**: `pytest`, `pytest-mock`

---

## 📂 6. Project Directory Structure

```
intelliassist-ai/
│
├── app.py                      # Main Streamlit web application entrypoint
├── requirements.txt            # Project dependencies
├── README.md                   # Comprehensive project documentation
├── .env.example                # Environment variables template
├── .gitignore                  # Git ignore rules for secrets and vector files
│
├── config/
│   ├── __init__.py
│   └── settings.py             # Central application configuration and constants
│
├── data/
│   ├── uploads/                # Directory for uploaded document files
│   ├── vector_store/           # Persistent vector index and metadata storage
│   └── samples/                # Benchmark documents for quick 3-minute project demo
│       ├── ai_introduction.txt
│       ├── cloud_computing_notes.txt
│       ├── devops_fundamentals.txt
│       └── company_policy_sample.txt
│
├── src/
│   ├── __init__.py
│   ├── document_processor.py   # PDF, DOCX, TXT parsers with error handling
│   ├── text_chunker.py         # Semantic recursive chunking & metadata preservation
│   ├── embeddings.py           # Cached SentenceTransformer embedding engine
│   ├── vector_store.py         # Vector similarity search and FAISS index manager
│   ├── llm.py                  # Multi-provider LLM interface (Gemini, OpenAI, Mock)
│   ├── rag_pipeline.py         # RAG pipeline with strict anti-hallucination prompts
│   ├── citations.py            # Source citation formatting and chunk attribution
│   ├── summarizer.py           # Map-reduce & hierarchical document summarizer
│   ├── sentiment.py            # VADER NLP sentiment analysis engine
│   ├── intent.py               # Extensible query intent classifier
│   └── conversation.py         # Session memory & transcript exporter
│
├── tests/
│   ├── __init__.py
│   ├── test_document_processing.py
│   ├── test_text_chunker.py
│   ├── test_embeddings.py
│   ├── test_vector_store.py
│   ├── test_rag.py
│   ├── test_summarizer.py
│   ├── test_sentiment_intent.py
│   └── test_citations_conversation.py
│
└── docs/
    └── architecture.md         # In-depth academic architecture documentation
```

---

## ⚡ 7. Installation & Local Setup

### Step 1: Clone or Navigate to Project
```bash
cd intelliassist-ai
```

### Step 2: Create and Activate Virtual Environment (Optional but Recommended)
```bash
python -m venv venv

# On Windows:
venv\Scripts\activate

# On macOS/Linux:
source venv/bin/activate
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Configure Environment Variables
Copy `.env.example` to `.env`:
```bash
cp .env.example .env
```
Open `.env` and configure your API key:
```env
LLM_PROVIDER=gemini
GEMINI_API_KEY=your_google_gemini_api_key_here
GEMINI_MODEL=gemini-1.5-flash
```
*(Note: You can also configure or change API keys live inside the Streamlit sidebar at runtime).*

---

## 🖥️ 8. Running the Application

Launch the Streamlit web application:
```bash
streamlit run app.py
```
Open your browser at: `http://localhost:8501`

---

## 🧪 9. Running Automated Tests

Run the complete test suite with `pytest`:
```bash
pytest -v tests/
```

---

## ☁️ 10. Deployment (Streamlit Cloud & Render)

### Deploying to Streamlit Community Cloud:
1. Push your repository to GitHub.
2. Visit [share.streamlit.io](https://share.streamlit.io/).
3. Connect your repository, set the branch to `main`, and the main file path to `app.py`.
4. In **Advanced Settings**, add your environment variables under **Secrets**:
   ```toml
   GEMINI_API_KEY = "your_gemini_api_key"
   LLM_PROVIDER = "gemini"
   ```
5. Click **Deploy!**

---

## 🔮 11. Future Enhancements

- [ ] **OCR Ingestion**: Tesseract OCR for scanned PDF images.
- [ ] **Multi-Modal QA**: Visual understanding of diagrams and figures in documents.
- [ ] **Agentic Re-ranking**: Cohere or Cross-Encoder re-ranker for fine retrieval precision.
- [ ] **Voice Interface**: Whisper-based speech-to-text input and audio summary readback.

---

## 📜 12. Academic Project Information

- **Project Title**: IntelliAssist AI: Smart Document AI Assistant
- **Domain**: Artificial Intelligence, Natural Language Processing, Information Retrieval
- **Core Methodology**: Retrieval-Augmented Generation (RAG) + Dense Embeddings
