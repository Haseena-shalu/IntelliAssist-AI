"""
Document Processing Module for IntelliAssist AI.
Extracts clean text and metadata from PDF, DOCX, and TXT files with robust error handling.
"""

import os
import io
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

import pypdf
import docx

from config.settings import settings

logger = logging.getLogger(__name__)


@dataclass
class DocumentPage:
    """Represents a single page or section within a document."""
    page_number: int
    text: str
    char_count: int = 0
    word_count: int = 0
    
    def __post_init__(self):
        self.char_count = len(self.text)
        self.word_count = len(self.text.split())


@dataclass
class ProcessedDocument:
    """Represents a fully extracted and parsed document."""
    filename: str
    file_type: str
    total_pages: int
    pages: List[DocumentPage] = field(default_factory=list)
    raw_text: str = ""
    total_chars: int = 0
    total_words: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)
    is_valid: bool = True
    error_message: Optional[str] = None


class DocumentProcessingError(Exception):
    """Custom exception raised when document extraction fails."""
    pass


class DocumentProcessor:
    """
    Unified document extractor for PDF, DOCX, and TXT files.
    Extracts text page-by-page or section-by-section and captures metadata.
    """

    SUPPORTED_EXTENSIONS = settings.SUPPORTED_EXTENSIONS

    @classmethod
    def validate_file(cls, file_name: str, file_bytes: bytes) -> Tuple[bool, Optional[str]]:
        """
        Validate file extension, size, and non-emptiness.
        
        Args:
            file_name: Name of the uploaded file.
            file_bytes: Raw bytes of the file content.
            
        Returns:
            Tuple of (is_valid, error_message).
        """
        ext = Path(file_name).suffix.lower()
        if ext not in cls.SUPPORTED_EXTENSIONS:
            return False, f"Unsupported file type '{ext}'. Supported formats: {', '.join(cls.SUPPORTED_EXTENSIONS)}"
        
        if not file_bytes or len(file_bytes) == 0:
            return False, "The uploaded file is empty (0 bytes)."
        
        max_bytes = settings.MAX_FILE_SIZE_MB * 1024 * 1024
        if len(file_bytes) > max_bytes:
            return False, f"File size exceeds limit of {settings.MAX_FILE_SIZE_MB}MB."
            
        return True, None

    @classmethod
    def extract_from_bytes(cls, file_name: str, file_bytes: bytes) -> ProcessedDocument:
        """
        Extract text and pages from in-memory file bytes (Streamlit file upload).
        
        Args:
            file_name: Name of the uploaded file.
            file_bytes: Raw file byte stream.
            
        Returns:
            ProcessedDocument containing pages, raw text, and metadata.
        """
        is_valid, err = cls.validate_file(file_name, file_bytes)
        ext = Path(file_name).suffix.lower()
        
        if not is_valid:
            return ProcessedDocument(
                filename=file_name,
                file_type=ext,
                total_pages=0,
                is_valid=False,
                error_message=err or "Invalid file"
            )

        try:
            if ext == ".pdf":
                return cls._extract_pdf(file_name, io.BytesIO(file_bytes))
            elif ext == ".docx":
                return cls._extract_docx(file_name, io.BytesIO(file_bytes))
            elif ext == ".txt":
                return cls._extract_txt(file_name, file_bytes)
            else:
                return ProcessedDocument(
                    filename=file_name,
                    file_type=ext,
                    total_pages=0,
                    is_valid=False,
                    error_message=f"Unsupported format: {ext}"
                )
        except Exception as e:
            logger.error(f"Error processing file {file_name}: {str(e)}", exc_info=True)
            return ProcessedDocument(
                filename=file_name,
                file_type=ext,
                total_pages=0,
                is_valid=False,
                error_message=f"Failed to extract document contents: {str(e)}"
            )

    @classmethod
    def extract_from_path(cls, file_path: Path) -> ProcessedDocument:
        """
        Extract text and pages from a local filesystem path.
        
        Args:
            file_path: Path to the target document.
            
        Returns:
            ProcessedDocument object.
        """
        file_path = Path(file_path)
        if not file_path.exists():
            return ProcessedDocument(
                filename=file_path.name,
                file_type=file_path.suffix.lower(),
                total_pages=0,
                is_valid=False,
                error_message=f"File not found: {file_path}"
            )
            
        with open(file_path, "rb") as f:
            bytes_data = f.read()
            
        return cls.extract_from_bytes(file_path.name, bytes_data)

    @classmethod
    def _extract_pdf(cls, file_name: str, stream: io.BytesIO) -> ProcessedDocument:
        """Extract page-by-page text from PDF using pypdf."""
        reader = pypdf.PdfReader(stream)
        
        if reader.is_encrypted:
            try:
                # Try decrypting with empty password
                reader.decrypt("")
            except Exception:
                return ProcessedDocument(
                    filename=file_name,
                    file_type=".pdf",
                    total_pages=0,
                    is_valid=False,
                    error_message="PDF is password-protected and cannot be read."
                )

        total_pages = len(reader.pages)
        if total_pages == 0:
            return ProcessedDocument(
                filename=file_name,
                file_type=".pdf",
                total_pages=0,
                is_valid=False,
                error_message="PDF contains no pages."
            )

        pages: List[DocumentPage] = []
        all_text_parts = []
        
        for idx, page in enumerate(reader.pages, start=1):
            try:
                extracted = page.extract_text() or ""
                # Clean basic null bytes and erratic carriage returns
                cleaned = extracted.replace("\x00", "").strip()
                if cleaned:
                    pages.append(DocumentPage(page_number=idx, text=cleaned))
                    all_text_parts.append(cleaned)
                else:
                    # Keep empty page reference for indexing consistency
                    pages.append(DocumentPage(page_number=idx, text=""))
            except Exception as e:
                logger.warning(f"Error extracting page {idx} from {file_name}: {e}")
                pages.append(DocumentPage(page_number=idx, text=""))

        full_text = "\n\n".join(p for p in all_text_parts if p)
        if not full_text.strip():
            return ProcessedDocument(
                filename=file_name,
                file_type=".pdf",
                total_pages=total_pages,
                pages=pages,
                raw_text="",
                is_valid=False,
                error_message="No readable text found in PDF (it may contain only scanned images or non-text elements)."
            )

        pdf_meta = {}
        if reader.metadata:
            for k, v in reader.metadata.items():
                if v:
                    pdf_meta[str(k).replace("/", "")] = str(v)

        return ProcessedDocument(
            filename=file_name,
            file_type=".pdf",
            total_pages=total_pages,
            pages=pages,
            raw_text=full_text,
            total_chars=len(full_text),
            total_words=len(full_text.split()),
            metadata=pdf_meta,
            is_valid=True
        )

    @classmethod
    def _extract_docx(cls, file_name: str, stream: io.BytesIO) -> ProcessedDocument:
        """Extract text from Word .docx file including paragraphs and tables."""
        doc = docx.Document(stream)
        paragraphs_text = []
        
        # Extract normal paragraphs
        for p in doc.paragraphs:
            txt = p.text.strip()
            if txt:
                paragraphs_text.append(txt)
                
        # Extract tables
        for table in doc.tables:
            for row in table.rows:
                row_cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                if row_cells:
                    paragraphs_text.append(" | ".join(row_cells))

        full_text = "\n\n".join(paragraphs_text)
        if not full_text.strip():
            return ProcessedDocument(
                filename=file_name,
                file_type=".docx",
                total_pages=1,
                pages=[],
                raw_text="",
                is_valid=False,
                error_message="The DOCX document is empty or contains no readable text."
            )

        # Approximate logical pages for DOCX (approx 3000 chars per page)
        chunk_page_size = 3000
        pages: List[DocumentPage] = []
        
        if len(full_text) <= chunk_page_size:
            pages.append(DocumentPage(page_number=1, text=full_text))
        else:
            current_page_text = []
            curr_len = 0
            page_num = 1
            
            for para in paragraphs_text:
                current_page_text.append(para)
                curr_len += len(para) + 2
                if curr_len >= chunk_page_size:
                    pages.append(DocumentPage(page_number=page_num, text="\n\n".join(current_page_text)))
                    current_page_text = []
                    curr_len = 0
                    page_num += 1
            if current_page_text:
                pages.append(DocumentPage(page_number=page_num, text="\n\n".join(current_page_text)))

        core_props = {}
        try:
            if doc.core_properties:
                if doc.core_properties.title:
                    core_props["title"] = doc.core_properties.title
                if doc.core_properties.author:
                    core_props["author"] = doc.core_properties.author
        except Exception:
            pass

        return ProcessedDocument(
            filename=file_name,
            file_type=".docx",
            total_pages=len(pages),
            pages=pages,
            raw_text=full_text,
            total_chars=len(full_text),
            total_words=len(full_text.split()),
            metadata=core_props,
            is_valid=True
        )

    @classmethod
    def _extract_txt(cls, file_name: str, raw_bytes: bytes) -> ProcessedDocument:
        """Extract text from plain text file with auto-encoding fallbacks."""
        encodings_to_try = ["utf-8", "utf-8-sig", "latin-1", "cp1252", "iso-8859-1"]
        decoded_text = ""
        success_encoding = None

        for enc in encodings_to_try:
            try:
                decoded_text = raw_bytes.decode(enc)
                success_encoding = enc
                break
            except (UnicodeDecodeError, LookupError):
                continue

        if success_encoding is None:
            decoded_text = raw_bytes.decode("utf-8", errors="replace")
            success_encoding = "utf-8 (lossy)"

        cleaned_text = decoded_text.strip()
        if not cleaned_text:
            return ProcessedDocument(
                filename=file_name,
                file_type=".txt",
                total_pages=1,
                pages=[],
                raw_text="",
                is_valid=False,
                error_message="The TXT file is empty."
            )

        # Approximate logical pages for TXT (3000 chars per page)
        chunk_page_size = 3000
        pages: List[DocumentPage] = []
        if len(cleaned_text) <= chunk_page_size:
            pages.append(DocumentPage(page_number=1, text=cleaned_text))
        else:
            paragraphs = cleaned_text.split("\n\n")
            current_page_text = []
            curr_len = 0
            page_num = 1
            
            for para in paragraphs:
                current_page_text.append(para)
                curr_len += len(para) + 2
                if curr_len >= chunk_page_size:
                    pages.append(DocumentPage(page_number=page_num, text="\n\n".join(current_page_text)))
                    current_page_text = []
                    curr_len = 0
                    page_num += 1
            if current_page_text:
                pages.append(DocumentPage(page_number=page_num, text="\n\n".join(current_page_text)))

        return ProcessedDocument(
            filename=file_name,
            file_type=".txt",
            total_pages=len(pages),
            pages=pages,
            raw_text=cleaned_text,
            total_chars=len(cleaned_text),
            total_words=len(cleaned_text.split()),
            metadata={"encoding": success_encoding},
            is_valid=True
        )
