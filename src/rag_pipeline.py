"""
RAG (Retrieval-Augmented Generation) Pipeline Module for IntelliAssist AI.
Orchestrates semantic retrieval, context formation, strict grounding prompts, and answer synthesis.
"""

import logging
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional

from config.settings import settings
from src.vector_store import VectorStore, SearchResult, vector_store
from src.llm import BaseLLMProvider, get_llm_provider

logger = logging.getLogger(__name__)

STRICT_RAG_SYSTEM_PROMPT = """You are IntelliAssist AI, an intelligent, academic-grade document assistant.
Your task is to answer the user's question accurately and objectively using ONLY the provided document context below.

STRICT GROUNDING RULES:
1. Base your answer SOLELY on the provided DOCUMENT CONTEXT. Do NOT assume, extrapolate, or invent information not supported by the text.
2. If the answer cannot be found in the provided context, or if the context is insufficient, reply EXACTLY with:
   "I could not find relevant information in the uploaded documents to answer this question."
3. When answering, be clear, structured, and concise. Use bullet points or numbered lists where appropriate.
4. Cite specific details or numbers mentioned in the text accurately.
5. If the user asks a comparative question across multiple documents, organize the comparison by document name."""


@dataclass
class RAGResponse:
    """Structured response from the RAG pipeline."""
    query: str
    answer: str
    sources: List[SearchResult] = field(default_factory=list)
    is_grounded: bool = True
    context_used: str = ""
    provider_name: str = ""
    model_name: str = ""
    error_message: Optional[str] = None


class RAGPipeline:
    """
    Coordinates semantic vector retrieval and context-grounded LLM response generation.
    """

    def __init__(
        self,
        store: Optional[VectorStore] = None,
        llm: Optional[BaseLLMProvider] = None,
        top_k: Optional[int] = None,
        similarity_threshold: Optional[float] = None
    ):
        """
        Initialize the RAG pipeline.
        
        Args:
            store: VectorStore instance (default global vector_store).
            llm: LLM provider instance.
            top_k: Number of chunks to retrieve per query.
            similarity_threshold: Minimum similarity score to include a chunk.
        """
        self.vector_store = store or vector_store
        self.llm = llm or get_llm_provider()
        self.top_k = top_k or settings.TOP_K_RESULTS
        self.similarity_threshold = (
            similarity_threshold if similarity_threshold is not None else settings.SIMILARITY_THRESHOLD
        )

    def set_llm(self, llm: BaseLLMProvider):
        """Update the active LLM provider."""
        self.llm = llm

    def query(
        self,
        user_question: str,
        conversation_history: Optional[List[Dict[str, str]]] = None,
        filter_doc_names: Optional[List[str]] = None,
        top_k: Optional[int] = None,
        similarity_threshold: Optional[float] = None
    ) -> RAGResponse:
        """
        Execute full RAG query flow.
        
        Args:
            user_question: Natural language question from the user.
            conversation_history: Optional list of previous {'role': 'user'|'assistant', 'content': '...'} messages.
            filter_doc_names: Optional list of document names to restrict retrieval to.
            top_k: Override top-k retrieval count.
            similarity_threshold: Override similarity threshold.
            
        Returns:
            RAGResponse object.
        """
        if not user_question or not user_question.strip():
            return RAGResponse(
                query=user_question,
                answer="Please enter a valid question.",
                is_grounded=False
            )

        if self.vector_store.is_empty:
            return RAGResponse(
                query=user_question,
                answer="No documents have been uploaded or indexed yet. Please upload documents in the sidebar to ask questions.",
                is_grounded=False,
                provider_name=self.llm.provider_name,
                model_name=self.llm.model_name
            )

        k = top_k or self.top_k
        thresh = similarity_threshold if similarity_threshold is not None else self.similarity_threshold

        # Step 1: Semantic Retrieval
        retrieved_results = self.vector_store.similarity_search(
            query=user_question,
            top_k=k,
            score_threshold=thresh,
            filter_doc_names=filter_doc_names
        )

        # Step 2: Handle No Relevant Chunks (Guardrail against hallucination)
        if not retrieved_results:
            return RAGResponse(
                query=user_question,
                answer="I could not find relevant information in the uploaded documents to answer this question.",
                sources=[],
                is_grounded=False,
                context_used="",
                provider_name=self.llm.provider_name,
                model_name=self.llm.model_name
            )

        # Step 3: Format Context Blocks with Document Citations
        context_blocks = []
        for res in retrieved_results:
            header = f"[Source: {res.document_name} | Page: {res.page_number} | Relevance: {res.score:.2f}]"
            context_blocks.append(f"{header}\n{res.text}")

        formatted_context = "\n\n---\n\n".join(context_blocks)

        # Step 4: Format Multi-turn Conversation History Context
        history_context = ""
        if conversation_history:
            # Take up to last 4 exchanges to avoid bloat
            recent = conversation_history[-4:]
            formatted_turns = []
            for turn in recent:
                role = "User" if turn.get("role") == "user" else "Assistant"
                formatted_turns.append(f"{role}: {turn.get('content', '')}")
            history_context = "PREVIOUS CONVERSATION CONTEXT:\n" + "\n".join(formatted_turns) + "\n\n"

        # Step 5: Construct Final Prompt
        prompt = (
            f"DOCUMENT CONTEXT:\n{formatted_context}\n\n"
            f"{history_context}"
            f"USER QUESTION: {user_question}\n\n"
            f"ANSWER:"
        )

        # Step 6: Generate Grounded Answer via LLM
        try:
            raw_answer = self.llm.generate_response(
                prompt=prompt,
                system_prompt=STRICT_RAG_SYSTEM_PROMPT,
                temperature=0.15
            )

            return RAGResponse(
                query=user_question,
                answer=raw_answer,
                sources=retrieved_results,
                is_grounded=True,
                context_used=formatted_context,
                provider_name=self.llm.provider_name,
                model_name=self.llm.model_name
            )
        except Exception as e:
            logger.error(f"RAG LLM synthesis error: {e}", exc_info=True)
            return RAGResponse(
                query=user_question,
                answer=f"Error generating answer from LLM: {str(e)}",
                sources=retrieved_results,
                is_grounded=False,
                error_message=str(e),
                provider_name=self.llm.provider_name,
                model_name=self.llm.model_name
            )


# Shared global RAG pipeline instance
rag_pipeline = RAGPipeline()
