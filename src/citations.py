"""
Source Citation and Attribution Module for IntelliAssist AI.
Extracts, groups, and formats accurate source citations for grounded document answers.
"""

from dataclasses import dataclass
from typing import List, Dict, Any, Optional
from src.vector_store import SearchResult


@dataclass
class CitationItem:
    """Represents a formatted citation for a specific retrieved chunk."""
    document_name: str
    page_number: int
    chunk_id: str
    relevance_score: float
    relevance_pct: int
    snippet: str
    file_type: str
    rank: int


class CitationManager:
    """Formats and organizes source citations for UI display and reporting."""

    @staticmethod
    def extract_citations(results: List[SearchResult], max_snippet_chars: int = 300) -> List[CitationItem]:
        """
        Convert SearchResult objects into clean CitationItem structures.
        
        Args:
            results: List of SearchResult objects from RAG query.
            max_snippet_chars: Maximum characters to include in preview snippet.
            
        Returns:
            List of CitationItem objects.
        """
        citations: List[CitationItem] = []
        
        for res in results:
            clean_text = res.text.replace("\n", " ").strip()
            if len(clean_text) > max_snippet_chars:
                snippet = clean_text[:max_snippet_chars] + "..."
            else:
                snippet = clean_text

            score_pct = int(min(1.0, max(0.0, res.score)) * 100)

            citations.append(CitationItem(
                document_name=res.document_name,
                page_number=res.page_number,
                chunk_id=res.chunk_id,
                relevance_score=res.score,
                relevance_pct=score_pct,
                snippet=snippet,
                file_type=res.chunk.metadata.file_type,
                rank=res.rank
            ))
            
        return citations

    @staticmethod
    def group_by_document(results: List[SearchResult]) -> Dict[str, List[CitationItem]]:
        """Group citations by originating document name."""
        citations = CitationManager.extract_citations(results)
        grouped: Dict[str, List[CitationItem]] = {}
        for c in citations:
            if c.document_name not in grouped:
                grouped[c.document_name] = []
            grouped[c.document_name].append(c)
        return grouped

    @staticmethod
    def format_as_markdown(results: List[SearchResult]) -> str:
        """
        Format citations into clean GitHub markdown format.
        
        Args:
            results: List of SearchResult objects.
            
        Returns:
            Formatted markdown string.
        """
        if not results:
            return "_No source documents cited._"

        citations = CitationManager.extract_citations(results)
        md_lines = ["### 📚 Sources & Citations", ""]
        
        for idx, c in enumerate(citations, start=1):
            icon = "📄"
            if c.file_type == ".pdf":
                icon = "📕"
            elif c.file_type == ".docx":
                icon = "📘"
            elif c.file_type == ".txt":
                icon = "📝"

            page_info = f"Page {c.page_number}" if c.page_number > 0 else "Full Text"
            header = f"{idx}. {icon} **{c.document_name}** ({page_info}) — *Relevance: {c.relevance_pct}%*"
            md_lines.append(header)
            md_lines.append(f"   > \"{c.snippet}\"")
            md_lines.append("")

        return "\n".join(md_lines)
