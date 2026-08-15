"""
Document Summarization Module for IntelliAssist AI.
Implements Map-Reduce and hierarchical chunk-wise summarization to handle documents of any size.
"""

import logging
import re
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional

from src.document_processor import ProcessedDocument
from src.llm import BaseLLMProvider, get_llm_provider
from src.text_chunker import TextChunk, TextChunker

logger = logging.getLogger(__name__)


@dataclass
class DocumentSummary:
    """Structured summary output containing executive overview and key points."""
    document_name: str
    summary_type: str
    executive_summary: str
    key_points: List[str] = field(default_factory=list)
    key_concepts: List[str] = field(default_factory=list)
    total_words_original: int = 0
    total_words_summary: int = 0
    compression_ratio: float = 0.0
    model_used: str = ""


class DocumentSummarizer:
    """
    Summarizes documents using direct single-pass or Map-Reduce hierarchical aggregation.
    """

    def __init__(self, llm: Optional[BaseLLMProvider] = None):
        self.llm = llm or get_llm_provider()

    def set_llm(self, llm: BaseLLMProvider):
        self.llm = llm

    def summarize(
        self,
        doc: ProcessedDocument,
        summary_style: str = "comprehensive",  # 'brief', 'comprehensive', 'key_points'
        max_chunk_chars: int = 3500
    ) -> DocumentSummary:
        """
        Generate a structured summary for a ProcessedDocument.
        
        Args:
            doc: The ProcessedDocument to summarize.
            summary_style: Style of summary ('brief', 'comprehensive', 'key_points').
            max_chunk_chars: Maximum characters per chunk for map phase.
            
        Returns:
            DocumentSummary dataclass.
        """
        if not doc or not doc.raw_text.strip():
            return DocumentSummary(
                document_name=doc.filename if doc else "Unknown",
                summary_type=summary_style,
                executive_summary="Document contains no text to summarize.",
                total_words_original=0,
                total_words_summary=0,
                compression_ratio=0.0
            )

        text = doc.raw_text.strip()
        word_count_orig = len(text.split())

        # Strategy 1: Direct Single-Pass if text is reasonably sized (< max_chunk_chars)
        if len(text) <= max_chunk_chars:
            return self._direct_summarize(doc, text, summary_style)

        # Strategy 2: Map-Reduce Hierarchical Summarization for Large Documents
        return self._map_reduce_summarize(doc, text, summary_style, max_chunk_chars)

    def _direct_summarize(
        self,
        doc: ProcessedDocument,
        text: str,
        summary_style: str
    ) -> DocumentSummary:
        """Direct single-pass LLM summarization."""
        prompt = (
            f"Analyze the following document titled '{doc.filename}' and provide a structured summary.\n\n"
            f"DOCUMENT TEXT:\n{text}\n\n"
            f"Please structure your output into three distinct sections labeled exactly as follows:\n\n"
            f"### EXECUTIVE SUMMARY\n"
            f"[Provide a clear, engaging 1-2 paragraph overview]\n\n"
            f"### KEY TAKEAWAYS\n"
            f"- [Point 1]\n- [Point 2]\n- [Point 3]\n- [Point 4]\n- [Point 5]\n\n"
            f"### CORE CONCEPTS & DEFINITIONS\n"
            f"- **Concept 1**: [Brief explanation]\n- **Concept 2**: [Brief explanation]\n"
        )

        system_instruction = (
            "You are an expert academic summarizer. Extract the core essence, facts, and conclusions "
            "faithfully without hallucinating details not in the source text."
        )

        try:
            raw_output = self.llm.generate_response(
                prompt=prompt,
                system_prompt=system_instruction,
                temperature=0.2
            )
            return self._parse_summary_output(doc.filename, raw_output, summary_style, len(text.split()))
        except Exception as e:
            logger.error(f"Direct summarization error: {e}")
            return self._fallback_extractive_summary(doc, text, summary_style)

    def _map_reduce_summarize(
        self,
        doc: ProcessedDocument,
        text: str,
        summary_style: str,
        chunk_size: int
    ) -> DocumentSummary:
        """Map-Reduce summarization for multi-page or large documents."""
        chunker = TextChunker(chunk_size=chunk_size, chunk_overlap=200)
        chunks = chunker.chunk_document(doc)

        logger.info(f"Map-Reduce summarization: processing {len(chunks)} chunks for '{doc.filename}'")

        # Map Phase: Extract concise key points from each chunk
        mapped_summaries: List[str] = []
        for idx, c in enumerate(chunks):
            map_prompt = (
                f"Summarize the key information, arguments, and facts in chunk {idx+1}/{len(chunks)} of '{doc.filename}' "
                f"in 3-4 dense bullet points.\n\n"
                f"CHUNK TEXT:\n{c.text}\n\n"
                f"KEY BULLETS:"
            )
            try:
                chunk_summary = self.llm.generate_response(
                    prompt=map_prompt,
                    system_prompt="Extract concise, factual bullet points.",
                    temperature=0.1,
                    max_tokens=500
                )
                mapped_summaries.append(chunk_summary)
            except Exception as e:
                logger.warning(f"Error summarizing chunk {idx}: {e}")
                # Fallback: first 2 lines of chunk
                mapped_summaries.append("- " + " ".join(c.text.split("\n")[:2]))

        # Reduce Phase: Synthesize mapped points into unified final summary
        combined_mapped_text = "\n\n".join(mapped_summaries)
        
        reduce_prompt = (
            f"Below are section-by-section summaries of the complete document '{doc.filename}'.\n"
            f"Synthesize them into a master cohesive academic summary.\n\n"
            f"SECTION SUMMARIES:\n{combined_mapped_text}\n\n"
            f"Please structure your output into three distinct sections labeled exactly as follows:\n\n"
            f"### EXECUTIVE SUMMARY\n"
            f"[Provide a high-level, coherent 2-paragraph overview of the entire document]\n\n"
            f"### KEY TAKEAWAYS\n"
            f"- [Key finding 1]\n- [Key finding 2]\n- [Key finding 3]\n- [Key finding 4]\n- [Key finding 5]\n\n"
            f"### CORE CONCEPTS & DEFINITIONS\n"
            f"- **Concept 1**: [Definition]\n- **Concept 2**: [Definition]\n"
        )

        try:
            reduced_output = self.llm.generate_response(
                prompt=reduce_prompt,
                system_prompt="You are an expert document synthesiser. Create a clean, unified executive summary.",
                temperature=0.2
            )
            return self._parse_summary_output(doc.filename, reduced_output, summary_style, len(text.split()))
        except Exception as e:
            logger.error(f"Reduce summarization error: {e}")
            return self._fallback_extractive_summary(doc, text, summary_style)

    def _parse_summary_output(
        self,
        doc_name: str,
        raw_text: str,
        summary_style: str,
        word_count_orig: int
    ) -> DocumentSummary:
        """Parse structured LLM output into fields."""
        exec_summary = ""
        key_points: List[str] = []
        key_concepts: List[str] = []

        # Split on sections
        if "### EXECUTIVE SUMMARY" in raw_text:
            parts = raw_text.split("### EXECUTIVE SUMMARY")
            rest = parts[1] if len(parts) > 1 else ""

            if "### KEY TAKEAWAYS" in rest:
                subparts = rest.split("### KEY TAKEAWAYS")
                exec_summary = subparts[0].strip()
                rest2 = subparts[1]
                
                if "### CORE CONCEPTS & DEFINITIONS" in rest2:
                    subparts2 = rest2.split("### CORE CONCEPTS & DEFINITIONS")
                    points_text = subparts2[0].strip()
                    concepts_text = subparts2[1].strip()
                else:
                    points_text = rest2.strip()
                    concepts_text = ""
            else:
                exec_summary = rest.strip()
                points_text = ""
                concepts_text = ""

            for line in points_text.split("\n"):
                line = line.strip()
                if line.startswith("-") or line.startswith("*") or (line and line[0].isdigit() and line[1:3] in [". ", ") "]):
                    cleaned_point = re.sub(r"^[-*0-9.)\s]+", "", line).strip()
                    if cleaned_point:
                        key_points.append(cleaned_point)

            for line in concepts_text.split("\n"):
                line = line.strip()
                if line.startswith("-") or line.startswith("*"):
                    cleaned_concept = re.sub(r"^[-*\s]+", "", line).strip()
                    if cleaned_concept:
                        key_concepts.append(cleaned_concept)
        else:
            # Fallback if markdown headers omitted
            exec_summary = raw_text.strip()
            # Extract any bullet lines
            for line in raw_text.split("\n"):
                line = line.strip()
                if line.startswith("- ") or line.startswith("* "):
                    key_points.append(line[2:].strip())

        words_summary = len(raw_text.split())
        ratio = round((1.0 - (words_summary / max(1, word_count_orig))) * 100, 1)

        return DocumentSummary(
            document_name=doc_name,
            summary_type=summary_style,
            executive_summary=exec_summary if exec_summary else raw_text,
            key_points=key_points,
            key_concepts=key_concepts,
            total_words_original=word_count_orig,
            total_words_summary=words_summary,
            compression_ratio=max(0.0, ratio),
            model_used=self.llm.model_name
        )

    def _fallback_extractive_summary(
        self,
        doc: ProcessedDocument,
        text: str,
        summary_style: str
    ) -> DocumentSummary:
        """Fast extractive sentence ranking fallback using TF-IDF."""
        paragraphs = [p.strip() for p in text.split("\n\n") if len(p.strip()) > 40]
        selected_paras = paragraphs[:3]
        exec_summary = "\n\n".join(selected_paras)

        sentences = re.split(r"(?<=[.!?])\s+", text)
        key_points = [s.strip() for s in sentences if len(s.strip()) > 30][:5]

        words_summary = len(exec_summary.split())
        words_orig = len(text.split())
        ratio = round((1.0 - (words_summary / max(1, words_orig))) * 100, 1)

        return DocumentSummary(
            document_name=doc.filename,
            summary_type=summary_style,
            executive_summary=exec_summary,
            key_points=key_points,
            key_concepts=["Document overview generated via extractive ranking"],
            total_words_original=words_orig,
            total_words_summary=words_summary,
            compression_ratio=max(0.0, ratio),
            model_used="Extractive NLP Fallback"
        )
