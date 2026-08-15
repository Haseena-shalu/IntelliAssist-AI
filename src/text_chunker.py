"""
Text Preprocessing and Intelligent Chunking Module for IntelliAssist AI.
Improves retrieval quality by normalizing text and splitting documents into semantic chunks with full metadata.
"""

import re
import uuid
import logging
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Any, Optional

from config.settings import settings
from src.document_processor import ProcessedDocument, DocumentPage

logger = logging.getLogger(__name__)


@dataclass
class ChunkMetadata:
    """Stores citation and traceability metadata for a single text chunk."""
    chunk_id: str
    document_name: str
    file_type: str
    page_number: int
    chunk_index: int
    char_count: int
    word_count: int
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert metadata to flat dictionary for vector stores."""
        res = asdict(self)
        # Flatten extra metadata if any
        if "extra" in res:
            extra_data = res.pop("extra")
            for k, v in extra_data.items():
                if k not in res:
                    res[k] = v
        return res


@dataclass
class TextChunk:
    """Represents an atomic chunk of text indexed in the vector store."""
    text: str
    metadata: ChunkMetadata

    @property
    def chunk_id(self) -> str:
        return self.metadata.chunk_id

    @property
    def document_name(self) -> str:
        return self.metadata.document_name

    @property
    def page_number(self) -> int:
        return self.metadata.page_number


class TextPreprocessor:
    """Cleans and normalizes text while preserving essential punctuation and semantic boundaries."""

    @staticmethod
    def clean(text: str) -> str:
        """
        Normalize whitespace, eliminate non-printable characters, and format paragraphs.
        
        Args:
            text: Raw extracted text string.
            
        Returns:
            Normalized clean string.
        """
        if not text:
            return ""

        # Remove null bytes and non-printable control characters (keep standard \n, \t, \r)
        text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)

        # Standardize carriage returns to standard newlines
        text = text.replace("\r\n", "\n").replace("\r", "\n")

        # Replace excessive horizontal spaces/tabs with single space
        text = re.sub(r"[ \t]+", " ", text)

        # Replace 3 or more consecutive newlines with 2 newlines (paragraph boundary)
        text = re.sub(r"\n{3,}", "\n\n", text)

        # Remove spaces at beginning and end of each line
        lines = [line.strip() for line in text.split("\n")]
        text = "\n".join(lines)

        return text.strip()


class TextChunker:
    """
    Intelligent recursive character and paragraph chunker.
    Maintains document provenance, page numbers, and semantic boundaries.
    """

    def __init__(
        self,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
        separators: Optional[List[str]] = None,
    ):
        """
        Initialize chunker with size and overlap parameters.
        
        Args:
            chunk_size: Target maximum characters per chunk (default from settings).
            chunk_overlap: Number of overlapping characters between adjacent chunks.
            separators: Hierarchy of split delimiters.
        """
        self.chunk_size = chunk_size or settings.DEFAULT_CHUNK_SIZE
        self.chunk_overlap = chunk_overlap or settings.DEFAULT_CHUNK_OVERLAP
        
        # Enforce valid overlap
        if self.chunk_overlap >= self.chunk_size:
            self.chunk_overlap = max(0, self.chunk_size // 4)

        self.separators = separators or ["\n\n", "\n", ". ", "! ", "? ", "; ", " ", ""]

    def chunk_document(self, doc: ProcessedDocument) -> List[TextChunk]:
        """
        Chunk an entire ProcessedDocument page-by-page to retain accurate page citations.
        
        Args:
            doc: The ProcessedDocument to chunk.
            
        Returns:
            List of TextChunk objects with rich metadata.
        """
        if not doc or not doc.is_valid or not doc.pages:
            if doc and doc.raw_text:
                # Fallback if pages not populated
                return self.chunk_text(
                    text=doc.raw_text,
                    document_name=doc.filename,
                    file_type=doc.file_type,
                    page_number=1
                )
            return []

        chunks: List[TextChunk] = []
        global_chunk_idx = 0

        for page in doc.pages:
            cleaned_page_text = TextPreprocessor.clean(page.text)
            if not cleaned_page_text:
                continue

            page_chunks_text = self._recursive_split(cleaned_page_text, self.separators)
            
            for p_chunk in page_chunks_text:
                p_chunk = p_chunk.strip()
                if len(p_chunk) < 20:  # Skip tiny fragments
                    continue

                safe_doc_slug = re.sub(r"[^a-zA-Z0-9_-]", "_", doc.filename)
                chunk_id = f"{safe_doc_slug}_p{page.page_number}_c{global_chunk_idx}"
                
                meta = ChunkMetadata(
                    chunk_id=chunk_id,
                    document_name=doc.filename,
                    file_type=doc.file_type,
                    page_number=page.page_number,
                    chunk_index=global_chunk_idx,
                    char_count=len(p_chunk),
                    word_count=len(p_chunk.split()),
                    extra=doc.metadata
                )
                
                chunks.append(TextChunk(text=p_chunk, metadata=meta))
                global_chunk_idx += 1

        logger.info(f"Chunked '{doc.filename}' into {len(chunks)} chunks.")
        return chunks

    def chunk_text(
        self,
        text: str,
        document_name: str = "document.txt",
        file_type: str = ".txt",
        page_number: int = 1
    ) -> List[TextChunk]:
        """
        Chunk a raw string with default metadata.
        
        Args:
            text: Raw input text.
            document_name: Name of the originating document.
            file_type: Extension or type of document.
            page_number: Page number.
            
        Returns:
            List of TextChunk objects.
        """
        cleaned = TextPreprocessor.clean(text)
        if not cleaned:
            return []

        split_texts = self._recursive_split(cleaned, self.separators)
        chunks: List[TextChunk] = []

        safe_doc_slug = re.sub(r"[^a-zA-Z0-9_-]", "_", document_name)

        for idx, chunk_str in enumerate(split_texts):
            chunk_str = chunk_str.strip()
            if len(chunk_str) < 15:
                continue

            chunk_id = f"{safe_doc_slug}_p{page_number}_c{idx}"
            meta = ChunkMetadata(
                chunk_id=chunk_id,
                document_name=document_name,
                file_type=file_type,
                page_number=page_number,
                chunk_index=idx,
                char_count=len(chunk_str),
                word_count=len(chunk_str.split())
            )
            chunks.append(TextChunk(text=chunk_str, metadata=meta))

        return chunks

    def _recursive_split(self, text: str, separators: List[str]) -> List[str]:
        """Recursive splitting implementation with chunk size and overlap."""
        final_chunks: List[str] = []
        
        if not text:
            return []

        # If text is already within chunk size limit, return it
        if len(text) <= self.chunk_size:
            return [text]

        # Choose the first separator present in the text
        chosen_separator = ""
        new_separators = []

        for i, sep in enumerate(separators):
            if sep == "":
                chosen_separator = ""
                new_separators = []
                break
            if sep in text:
                chosen_separator = sep
                new_separators = separators[i + 1:]
                break

        # Split using the chosen separator
        if chosen_separator:
            splits = text.split(chosen_separator)
        else:
            # Character by character if no separator matches
            splits = list(text)

        # Merge splits up to chunk_size, applying chunk_overlap
        good_splits: List[str] = []
        for s in splits:
            if s:
                if len(s) > self.chunk_size and new_separators:
                    # Recursively split large sub-chunks
                    sub_splits = self._recursive_split(s, new_separators)
                    good_splits.extend(sub_splits)
                else:
                    good_splits.append(s)

        # Group pieces with overlap
        merged_chunks = self._merge_splits(good_splits, chosen_separator)
        final_chunks.extend(merged_chunks)

        return final_chunks

    def _merge_splits(self, splits: List[str], separator: str) -> List[str]:
        """Merge atomic splits with respect to chunk size and overlap."""
        docs: List[str] = []
        current_doc: List[str] = []
        total_len = 0

        sep_len = len(separator)

        for s in splits:
            s_len = len(s)
            
            if total_len + s_len + (sep_len if current_doc else 0) > self.chunk_size:
                if current_doc:
                    doc_text = separator.join(current_doc).strip()
                    if doc_text:
                        docs.append(doc_text)

                    # Keep overlap from the end of current_doc
                    while current_doc and total_len > self.chunk_overlap:
                        removed = current_doc.pop(0)
                        total_len -= len(removed) + sep_len

            current_doc.append(s)
            total_len += s_len + (sep_len if len(current_doc) > 1 else 0)

        if current_doc:
            doc_text = separator.join(current_doc).strip()
            if doc_text:
                docs.append(doc_text)

        return docs
