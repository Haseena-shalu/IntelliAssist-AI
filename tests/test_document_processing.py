"""
Unit and Integration Tests for Document Processing Module.
"""

import io
import pytest
from pathlib import Path
import pypdf
import docx

from src.document_processor import DocumentProcessor, ProcessedDocument, DocumentPage


def test_validate_file():
    """Test validation of file extension and size."""
    is_valid, err = DocumentProcessor.validate_file("test.pdf", b"sample content")
    assert is_valid is True
    assert err is None

    is_valid, err = DocumentProcessor.validate_file("test.exe", b"sample content")
    assert is_valid is False
    assert "Unsupported file type" in err

    is_valid, err = DocumentProcessor.validate_file("empty.txt", b"")
    assert is_valid is False
    assert "empty" in err.lower()


def test_extract_txt():
    """Test extraction of plain text files with various encodings."""
    sample_text = "IntelliAssist AI is an intelligent document assistant.\n\nIt uses RAG architecture."
    utf8_bytes = sample_text.encode("utf-8")
    
    doc = DocumentProcessor.extract_from_bytes("sample.txt", utf8_bytes)
    assert doc.is_valid is True
    assert doc.filename == "sample.txt"
    assert doc.file_type == ".txt"
    assert "IntelliAssist AI" in doc.raw_text
    assert doc.total_pages >= 1
    assert len(doc.pages) >= 1


def test_extract_docx():
    """Test extraction of Word DOCX files."""
    doc_io = io.BytesIO()
    doc_obj = docx.Document()
    doc_obj.add_heading("Project Overview", level=1)
    doc_obj.add_paragraph("This is a test paragraph for docx extraction.")
    
    table = doc_obj.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Header 1"
    table.cell(0, 1).text = "Header 2"
    table.cell(1, 0).text = "Value 1"
    table.cell(1, 1).text = "Value 2"
    
    doc_obj.save(doc_io)
    docx_bytes = doc_io.getvalue()

    doc = DocumentProcessor.extract_from_bytes("test_doc.docx", docx_bytes)
    assert doc.is_valid is True
    assert "Project Overview" in doc.raw_text
    assert "Value 1 | Value 2" in doc.raw_text
    assert doc.total_chars > 0


def test_extract_pdf():
    """Test extraction of PDF documents."""
    writer = pypdf.PdfWriter()
    page = writer.add_blank_page(width=300, height=300)
    
    pdf_io = io.BytesIO()
    writer.write(pdf_io)
    pdf_bytes = pdf_io.getvalue()

    doc = DocumentProcessor.extract_from_bytes("blank.pdf", pdf_bytes)
    # A blank page with no text should be handled gracefully without crashing
    assert doc.filename == "blank.pdf"
    assert doc.file_type == ".pdf"


def test_corrupted_file_handling():
    """Test handling of invalid/corrupted bytes."""
    corrupted_bytes = b"This is not a valid PDF file stream %PDF-invalid"
    doc = DocumentProcessor.extract_from_bytes("corrupted.pdf", corrupted_bytes)
    assert doc.is_valid is False
    assert doc.error_message is not None
