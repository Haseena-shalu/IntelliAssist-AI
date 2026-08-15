"""
Vector Database Module for IntelliAssist AI.
Implements in-memory and persistent vector index with FAISS / NumPy cosine similarity search.
"""

import json
import logging
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import numpy as np

from config.settings import settings, VECTOR_STORE_DIR
from src.text_chunker import TextChunk, ChunkMetadata
from src.embeddings import embedding_engine

logger = logging.getLogger(__name__)

# Attempt to import faiss
try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False


@dataclass
class SearchResult:
    """Represents a single retrieved chunk with relevance score and rank."""
    chunk: TextChunk
    score: float
    rank: int

    @property
    def text(self) -> str:
        return self.chunk.text

    @property
    def document_name(self) -> str:
        return self.chunk.document_name

    @property
    def page_number(self) -> int:
        return self.chunk.page_number

    @property
    def chunk_id(self) -> str:
        return self.chunk.chunk_id


class VectorStore:
    """
    Vector Store managing document chunk indexing, vector persistence, and semantic retrieval.
    """

    def __init__(self, persist_dir: Optional[Path] = None):
        """
        Initialize the vector store.
        
        Args:
            persist_dir: Directory where vector index and metadata are saved.
        """
        self.persist_dir = Path(persist_dir or VECTOR_STORE_DIR)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        
        self.chunks: List[TextChunk] = []
        self.embeddings: Optional[np.ndarray] = None
        self.faiss_index = None
        self.use_faiss = FAISS_AVAILABLE

    def add_chunks(self, chunks: List[TextChunk], batch_size: int = 32) -> int:
        """
        Compute embeddings for chunks and index them into the vector database.
        
        Args:
            chunks: List of TextChunk objects.
            batch_size: Batch size for embedding generation.
            
        Returns:
            Total number of chunks now in the index.
        """
        if not chunks:
            return len(self.chunks)

        logger.info(f"Adding {len(chunks)} chunks to vector store...")
        texts = [c.text for c in chunks]
        new_embeddings_list = embedding_engine.embed_texts(texts, batch_size=batch_size)
        new_embeddings = np.array(new_embeddings_list, dtype=np.float32)

        # Normalize to unit length for cosine similarity
        norms = np.linalg.norm(new_embeddings, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        new_embeddings = new_embeddings / norms

        if self.embeddings is None or len(self.chunks) == 0:
            self.embeddings = new_embeddings
            self.chunks = list(chunks)
        else:
            self.embeddings = np.vstack([self.embeddings, new_embeddings])
            self.chunks.extend(chunks)

        # If FAISS is available, build/update FAISS IndexFlatIP (Inner Product = Cosine on normalized vectors)
        if self.use_faiss and FAISS_AVAILABLE:
            dim = self.embeddings.shape[1]
            self.faiss_index = faiss.IndexFlatIP(dim)
            self.faiss_index.add(self.embeddings)

        logger.info(f"Vector store now contains {len(self.chunks)} total chunks.")
        return len(self.chunks)

    def similarity_search(
        self,
        query: str,
        top_k: Optional[int] = None,
        score_threshold: Optional[float] = None,
        filter_doc_names: Optional[List[str]] = None
    ) -> List[SearchResult]:
        """
        Perform semantic similarity search for a query string.
        
        Args:
            query: Natural language query.
            top_k: Number of most similar results to return.
            score_threshold: Minimum cosine similarity score (0.0 to 1.0).
            filter_doc_names: Optional list of document filenames to restrict search.
            
        Returns:
            List of SearchResult objects sorted by descending relevance.
        """
        if not self.chunks or self.embeddings is None or len(self.chunks) == 0:
            return []

        top_k = top_k or settings.TOP_K_RESULTS
        score_threshold = score_threshold if score_threshold is not None else settings.SIMILARITY_THRESHOLD

        # Embed query vector and normalize
        query_vec = np.array(embedding_engine.embed_query(query), dtype=np.float32)
        norm = np.linalg.norm(query_vec)
        if norm > 0:
            query_vec = query_vec / norm

        # If FAISS is active and no document filter is requested
        if self.use_faiss and self.faiss_index is not None and not filter_doc_names:
            k = min(top_k * 2, len(self.chunks))
            q_mat = query_vec.reshape(1, -1)
            scores, indices = self.faiss_index.search(q_mat, k)
            
            results: List[SearchResult] = []
            rank = 1
            for score, idx in zip(scores[0], indices[0]):
                if idx < 0 or idx >= len(self.chunks):
                    continue
                if float(score) < score_threshold:
                    continue
                
                results.append(SearchResult(
                    chunk=self.chunks[idx],
                    score=float(score),
                    rank=rank
                ))
                rank += 1
                if len(results) >= top_k:
                    break
            return results

        # Vectorized NumPy Cosine Similarity Search (with flexible metadata filtering)
        similarities = np.dot(self.embeddings, query_vec)

        # Sort indices in descending order of similarity
        sorted_indices = np.argsort(similarities)[::-1]

        results: List[SearchResult] = []
        rank = 1
        for idx in sorted_indices:
            score = float(similarities[idx])
            chunk = self.chunks[idx]

            # Apply document name filter if provided
            if filter_doc_names and chunk.document_name not in filter_doc_names:
                continue

            # Apply relevance threshold
            if score < score_threshold:
                continue

            results.append(SearchResult(
                chunk=chunk,
                score=score,
                rank=rank
            ))
            rank += 1

            if len(results) >= top_k:
                break

        return results

    def get_indexed_documents(self) -> List[Dict[str, Any]]:
        """Return summary statistics of all indexed documents in store."""
        docs_summary: Dict[str, Dict[str, Any]] = {}
        for c in self.chunks:
            name = c.document_name
            if name not in docs_summary:
                docs_summary[name] = {
                    "filename": name,
                    "file_type": c.metadata.file_type,
                    "chunk_count": 0,
                    "total_chars": 0,
                    "total_words": 0,
                    "pages": set(),
                }
            docs_summary[name]["chunk_count"] += 1
            docs_summary[name]["total_chars"] += c.metadata.char_count
            docs_summary[name]["total_words"] += c.metadata.word_count
            docs_summary[name]["pages"].add(c.page_number)

        formatted_list = []
        for name, data in docs_summary.items():
            formatted_list.append({
                "filename": data["filename"],
                "file_type": data["file_type"],
                "chunk_count": data["chunk_count"],
                "total_chars": data["total_chars"],
                "total_words": data["total_words"],
                "total_pages": len(data["pages"]),
                "pages_list": sorted(list(data["pages"]))
            })
        return formatted_list

    def save(self) -> bool:
        """Persist chunk metadata and embedding matrix to disk."""
        try:
            if not self.chunks or self.embeddings is None:
                return False

            metadata_path = self.persist_dir / "chunks_metadata.json"
            embeddings_path = self.persist_dir / "embeddings.npy"

            chunks_data = [
                {
                    "text": c.text,
                    "metadata": c.metadata.to_dict()
                }
                for c in self.chunks
            ]

            with open(metadata_path, "w", encoding="utf-8") as f:
                json.dump(chunks_data, f, indent=2, ensure_ascii=False)

            np.save(embeddings_path, self.embeddings)
            logger.info(f"Vector store saved successfully to {self.persist_dir}")
            return True
        except Exception as e:
            logger.error(f"Failed to persist vector store: {e}")
            return False

    def load(self) -> bool:
        """Load chunk metadata and embedding matrix from disk."""
        try:
            metadata_path = self.persist_dir / "chunks_metadata.json"
            embeddings_path = self.persist_dir / "embeddings.npy"

            if not metadata_path.exists() or not embeddings_path.exists():
                return False

            with open(metadata_path, "r", encoding="utf-8") as f:
                chunks_data = json.load(f)

            loaded_chunks: List[TextChunk] = []
            for item in chunks_data:
                m = item["metadata"]
                meta = ChunkMetadata(
                    chunk_id=m["chunk_id"],
                    document_name=m["document_name"],
                    file_type=m["file_type"],
                    page_number=m["page_number"],
                    chunk_index=m["chunk_index"],
                    char_count=m["char_count"],
                    word_count=m["word_count"]
                )
                loaded_chunks.append(TextChunk(text=item["text"], metadata=meta))

            self.chunks = loaded_chunks
            self.embeddings = np.load(embeddings_path)

            if self.use_faiss and FAISS_AVAILABLE:
                dim = self.embeddings.shape[1]
                self.faiss_index = faiss.IndexFlatIP(dim)
                self.faiss_index.add(self.embeddings)

            logger.info(f"Loaded {len(self.chunks)} chunks from {self.persist_dir}")
            return True
        except Exception as e:
            logger.error(f"Failed to load vector store from disk: {e}")
            return False

    def clear(self):
        """Clear all in-memory chunks and erase persisted index files."""
        self.chunks = []
        self.embeddings = None
        self.faiss_index = None

        try:
            for fname in ["chunks_metadata.json", "embeddings.npy"]:
                fpath = self.persist_dir / fname
                if fpath.exists():
                    fpath.unlink()
            logger.info("Vector store reset and cleared.")
        except Exception as e:
            logger.warning(f"Could not delete persistence files: {e}")

    @property
    def total_chunks(self) -> int:
        return len(self.chunks)

    @property
    def is_empty(self) -> bool:
        return len(self.chunks) == 0


# Default shared vector store instance
vector_store = VectorStore()
