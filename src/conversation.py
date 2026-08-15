"""
Conversation History and Session State Management for IntelliAssist AI.
Maintains multi-turn chat memory, source attribution history, and serialization.
"""

import json
from datetime import datetime
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Any, Optional

from src.vector_store import SearchResult
from src.citations import CitationManager, CitationItem


@dataclass
class ChatMessage:
    """Represents a single message in the conversational history."""
    role: str  # 'user' or 'assistant'
    content: str
    timestamp: str = field(default_factory=lambda: datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    sources: List[Dict[str, Any]] = field(default_factory=list)
    intent: Optional[str] = None
    sentiment: Optional[Dict[str, Any]] = None
    provider: Optional[str] = None
    model: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ConversationManager:
    """Manages chat messages, history trimming, and export formats."""

    def __init__(self):
        self.messages: List[ChatMessage] = []

    def add_user_message(
        self,
        content: str,
        intent: Optional[str] = None,
        sentiment: Optional[Dict[str, Any]] = None
    ) -> ChatMessage:
        """Record a user query with optional intent and sentiment analysis."""
        msg = ChatMessage(
            role="user",
            content=content,
            intent=intent,
            sentiment=sentiment
        )
        self.messages.append(msg)
        return msg

    def add_assistant_message(
        self,
        content: str,
        sources: Optional[List[SearchResult]] = None,
        provider: Optional[str] = None,
        model: Optional[str] = None
    ) -> ChatMessage:
        """Record an assistant response with retrieved citations."""
        citations_data = []
        if sources:
            citation_items = CitationManager.extract_citations(sources)
            citations_data = [asdict(c) for c in citation_items]

        msg = ChatMessage(
            role="assistant",
            content=content,
            sources=citations_data,
            provider=provider,
            model=model
        )
        self.messages.append(msg)
        return msg

    def get_history(self) -> List[ChatMessage]:
        """Return all chat messages in the current session."""
        return list(self.messages)

    def get_context_turns(self, max_turns: int = 4) -> List[Dict[str, str]]:
        """Return recent messages formatted for prompt injection."""
        recent = self.messages[-max_turns * 2:] if len(self.messages) > max_turns * 2 else self.messages
        return [{"role": m.role, "content": m.content} for m in recent]

    def clear(self):
        """Erase all conversation history."""
        self.messages = []

    def export_as_json(self) -> str:
        """Export session history as formatted JSON string."""
        data = [m.to_dict() for m in self.messages]
        return json.dumps(data, indent=2, ensure_ascii=False)

    def export_as_markdown(self) -> str:
        """Export session history as formatted Markdown string."""
        md = ["# IntelliAssist AI - Conversation Transcript", f"Exported: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", "---", ""]
        for m in self.messages:
            role_header = "🧑 User" if m.role == "user" else "🤖 IntelliAssist AI"
            md.append(f"### {role_header} ({m.timestamp})")
            md.append(m.content)
            md.append("")
            if m.sources:
                md.append("**Sources Consulted:**")
                for s in m.sources:
                    md.append(f"- 📄 {s.get('document_name')} (Page {s.get('page_number')}) — Relevance: {s.get('relevance_pct')}%")
                md.append("")
            md.append("---")
            md.append("")
        return "\n".join(md)
