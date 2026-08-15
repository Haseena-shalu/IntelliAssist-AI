"""
Embeddings Generation Module for IntelliAssist AI.
Manages local Hugging Face Sentence Transformers and lightweight fallback embedding engines.
"""

import logging
from typing import List, Union, Optional
import numpy as np

from config.settings import settings

logger = logging.getLogger(__name__)


class EmbeddingEngine:
    """
    Manages embedding model lifecycle with singleton caching and batch processing.
    Primary engine: sentence-transformers/all-MiniLM-L6-v2 (384 dimensions).
    """

    _instance: Optional["EmbeddingEngine"] = None
    _model = None
    _model_type: str = "sentence-transformers"

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(EmbeddingEngine, cls).__new__(cls)
            cls._instance._init_engine()
        return cls._instance

    def _init_engine(self):
        """Initialize the sentence transformer model with fallback protection."""
        model_name = settings.EMBEDDING_MODEL_NAME
        try:
            from sentence_transformers import SentenceTransformer
            logger.info(f"Loading SentenceTransformer model: {model_name}...")
            self._model = SentenceTransformer(model_name)
            self._model_type = "sentence-transformers"
            if hasattr(self._model, "get_embedding_dimension"):
                self.dimension = self._model.get_embedding_dimension()
            else:
                self.dimension = self._model.get_sentence_embedding_dimension()
            logger.info(f"SentenceTransformer loaded successfully. Dimension: {self.dimension}")
        except Exception as e:
            logger.warning(
                f"SentenceTransformer load failed ({e}). Falling back to Lightweight TF-IDF Semantic Embedder."
            )
            self._init_fallback_engine()

    def _init_fallback_engine(self):
        """Initialize fallback TF-IDF vectorizer if neural model cannot be loaded."""
        from sklearn.feature_extraction.text import TfidfVectorizer
        self._model_type = "tfidf-fallback"
        self._tfidf = TfidfVectorizer(max_features=384, stop_words="english", ngram_range=(1, 2))
        self.dimension = 384
        self._is_fitted = False
        self._corpus: List[str] = []

    def embed_texts(self, texts: List[str], batch_size: int = 32) -> List[List[float]]:
        """
        Convert a list of text strings into embedding vectors.
        
        Args:
            texts: List of text strings to embed.
            batch_size: Batch size for model inference.
            
        Returns:
            List of float vectors (list of lists).
        """
        if not texts:
            return []

        # Replace any empty strings to avoid zero division/NaN
        safe_texts = [t if t.strip() else "empty text" for t in texts]

        if self._model_type == "sentence-transformers" and self._model is not None:
            try:
                embeddings = self._model.encode(
                    safe_texts,
                    batch_size=batch_size,
                    show_progress_bar=False,
                    normalize_embeddings=True
                )
                if isinstance(embeddings, np.ndarray):
                    return embeddings.tolist()
                return [list(e) for e in embeddings]
            except Exception as e:
                logger.error(f"Error during SentenceTransformer inference: {e}. Using fallback.")

        # TF-IDF Fallback Generation
        return self._embed_texts_fallback(safe_texts)

    def embed_query(self, query: str) -> List[float]:
        """
        Convert a single user query into an embedding vector in the same latent space.
        
        Args:
            query: User's question or search query.
            
        Returns:
            Vector of floats.
        """
        vectors = self.embed_texts([query])
        if vectors:
            return vectors[0]
        return [0.0] * self.dimension

    def _embed_texts_fallback(self, texts: List[str]) -> List[List[float]]:
        """Compute normalized TF-IDF representation with fixed dimension padding."""
        if not hasattr(self, "_tfidf"):
            self._init_fallback_engine()

        self._corpus.extend(texts)
        try:
            self._tfidf.fit(self._corpus)
            matrix = self._tfidf.transform(texts).toarray()
            # Pad or truncate to fixed 384 dimensions
            if matrix.shape[1] < self.dimension:
                pad_width = ((0, 0), (0, self.dimension - matrix.shape[1]))
                matrix = np.pad(matrix, pad_width, mode="constant")
            elif matrix.shape[1] > self.dimension:
                matrix = matrix[:, :self.dimension]
            
            # Normalize L2
            norms = np.linalg.norm(matrix, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            matrix = matrix / norms
            return matrix.tolist()
        except Exception:
            # Deterministic hash pseudo-embedding if all else fails
            return [self._hash_embed(t) for t in texts]

    def _hash_embed(self, text: str) -> List[float]:
        """Generates deterministic unit vector for testing/extreme fallback."""
        vec = np.zeros(self.dimension)
        for i, word in enumerate(text.lower().split()):
            idx = abs(hash(word)) % self.dimension
            vec[idx] += 1.0 / (i + 1)
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        return vec.tolist()

    @property
    def model_name(self) -> str:
        """Returns the active embedding model descriptor."""
        return settings.EMBEDDING_MODEL_NAME if self._model_type == "sentence-transformers" else "TF-IDF Hybrid (384d)"


# Global singleton instance
embedding_engine = EmbeddingEngine()
