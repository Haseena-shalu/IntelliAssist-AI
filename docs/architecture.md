# IntelliAssist AI: Technical Architecture & System Design Document

## 1. Introduction
IntelliAssist AI is an end-to-end intelligent document processing system designed to resolve knowledge extraction and question-answering bottlenecks in dense textual corpora. The system leverages dense vector embeddings and Retrieval-Augmented Generation (RAG) to ensure zero-hallucination factual grounding.

---

## 2. Detailed Component Architecture

### 2.1 Document Ingestion & Normalization Layer (`src/document_processor.py`)
- **PyPDF Parser**: Iterates through PDF object tree, decodes character streams, extracts page-level text blocks, captures PDF core properties.
- **Python-Docx Parser**: Iterates through document paragraphs and table XML rows, reconstructing formatted tabular data with delimited cell representations.
- **Encoding Auto-Detector**: Multi-pass decoder trying `utf-8`, `utf-8-sig`, `latin-1`, and `cp1252` to prevent encoding crashes on legacy files.

### 2.2 Intelligent Chunking Engine (`src/text_chunker.py`)
- **Semantic Boundary Strategy**: Hierarchical splitting along `\n\n` (paragraphs) -> `\n` (lines) -> sentence delimiters (`. `, `? `, `! `) -> word tokens.
- **Configurable Hyperparameters**:
  - Default chunk size: 700 characters
  - Default overlap: 150 characters
- **Provenance & Metadata**: Each chunk stores unique `chunk_id`, parent `document_name`, `file_type`, `page_number`, and token metrics.

### 2.3 Dense Vector Embeddings (`src/embeddings.py`)
- **Model**: `sentence-transformers/all-MiniLM-L6-v2`
- **Embedding Space**: 384-dimensional dense continuous vectors normalized with $L_2$ norm.
- **Similarity Metric**: Cosine Similarity calculated via Inner Product on normalized vectors:
  $$\text{Cosine Similarity}(u, v) = \frac{u \cdot v}{\|u\|_2 \|v\|_2} = u \cdot v \quad (\text{for } \|u\|=\|v\|=1)$$

### 2.4 Vector Database & Indexing (`src/vector_store.py`)
- **FAISS / NumPy Engine**: Implements flat inner product index (`IndexFlatIP`) for exact nearest neighbor lookup.
- **Time Complexity**: $O(N \cdot D)$ for $N$ chunks and $D=384$ dimensions, providing sub-millisecond retrieval on thousands of pages.
- **Disk Persistence**: Stores vectors in binary format (`embeddings.npy`) and structured metadata in JSON (`chunks_metadata.json`).

### 2.5 Strict Grounding & RAG Pipeline (`src/rag_pipeline.py`)
- **Prompt Engineering**: Strict anti-hallucination system prompt forcing the model to explicitly state when answers cannot be found.
- **Context Injection**: Pre-formats chunks with `[Source: <filename> | Page: <page> | Relevance: <score>]` headers.

### 2.6 Analytics & Intelligence Engines
- **VADER Sentiment Analyzer (`src/sentiment.py`)**: Computes valence scores (`pos`, `neg`, `neu`, `compound`) and sentence-level polarity distributions.
- **Intent Classifier (`src/intent.py`)**: Rule-augmented semantic classifier mapping queries to 8 operational intent categories.
- **Map-Reduce Summarizer (`src/summarizer.py`)**: Multi-phase hierarchical map-reduce summarization preventing LLM token overflow on extensive documents.
