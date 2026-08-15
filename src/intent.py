"""
Intent Analysis Module for IntelliAssist AI.
Classifies user queries into semantic intent categories with confidence scores and action recommendations.
"""

import re
import logging
from dataclasses import dataclass
from typing import List, Dict, Any, Tuple

logger = logging.getLogger(__name__)


@dataclass
class IntentResult:
    """Represents the classified intent of a user query."""
    intent: str
    confidence: float
    confidence_pct: int
    category_emoji: str
    description: str
    suggested_action: str


class IntentClassifier:
    """
    Classifies user natural-language queries into academic and operational intent categories.
    Designed to be easily extensible.
    """

    INTENT_PATTERNS = {
        "Summarization": {
            "emoji": "📝",
            "keywords": ["summarize", "summary", "overview", "tldr", "brief", "key points", "main ideas", "gist", "takeaway", "recap", "short version", "condense"],
            "patterns": [
                r"\b(summarize|summary of|give me a summary|briefly explain|main takeaways)\b",
                r"\b(what is the gist|key points of|overview of)\b",
                r"\b(tldr|tl;dr)\b"
            ],
            "description": "User is requesting a condensed overview or key takeaways of documents.",
            "suggested_action": "Synthesize context or route to the Summarize tab for deep map-reduce analysis."
        },
        "Comparison": {
            "emoji": "⚖️",
            "keywords": ["compare", "difference", "differ", "versus", "vs", "similarities", "distinction", "pros and cons", "contrast", "tradeoff", "better"],
            "patterns": [
                r"\b(compare|contrast|difference between|how does .+ differ from|versus|vs\.?)\b",
                r"\b(pros and cons|which is better|tradeoffs between)\b"
            ],
            "description": "User wants to compare concepts, documents, or approaches.",
            "suggested_action": "Retrieve multi-document context and construct a structured comparative table or side-by-side analysis."
        },
        "Definition": {
            "emoji": "📖",
            "keywords": ["define", "definition", "meaning of", "what is", "what are", "stands for", "acronym", "term"],
            "patterns": [
                r"^\s*what is\b",
                r"^\s*what are\b",
                r"\b(define|definition of|meaning of|what does .+ mean|what is the definition)\b",
                r"\b(what does .+ stand for)\b"
            ],
            "description": "User is asking for an exact definition, glossary lookup, or terminology explanation.",
            "suggested_action": "Locate explicit definition chunk in documents and provide concise explanation."
        },
        "Explanation": {
            "emoji": "💡",
            "keywords": ["explain", "how does", "why does", "describe", "elaborate", "mechanism", "workflow", "process", "architecture", "details"],
            "patterns": [
                r"\b(explain|how does|why does|describe how|can you explain|walk me through)\b",
                r"\b(how is .+ implemented|how works)\b"
            ],
            "description": "User seeks a deeper conceptual explanation or process breakdown.",
            "suggested_action": "Retrieve detailed methodological chunks and synthesize step-by-step explanation."
        },
        "Extraction / Lookup": {
            "emoji": "🔍",
            "keywords": ["list", "extract", "find", "metrics", "percentage", "number", "date", "table", "all", "enumerate", "who is", "when did"],
            "patterns": [
                r"\b(list all|extract|find all|what are the numbers|show me the stats)\b",
                r"\b(who is|when was|where did|how many|what percentage)\b"
            ],
            "description": "User is looking for specific data points, numbers, entities, or lists.",
            "suggested_action": "Perform high-precision search and output tabular or itemized facts."
        },
        "Troubleshooting": {
            "emoji": "🔧",
            "keywords": ["fix", "error", "issue", "bug", "troubleshoot", "problem", "solve", "failure", "resolve", "exception"],
            "patterns": [
                r"\b(how to fix|how do i resolve|error in|why failed|troubleshoot)\b",
                r"\b(solve the problem|what causes the issue)\b"
            ],
            "description": "User is dealing with an error, bug, or problematic scenario.",
            "suggested_action": "Retrieve error handling, prerequisites, and solution steps."
        },
        "Information Seeking": {
            "emoji": "ℹ️",
            "keywords": ["tell me", "what", "which", "how", "information", "details", "mention", "say about"],
            "patterns": [
                r"\b(what does the document say about|tell me about|does the document mention)\b"
            ],
            "description": "General factual query directly referencing document content.",
            "suggested_action": "Standard RAG semantic retrieval and grounded synthesis."
        },
        "Conversational": {
            "emoji": "💬",
            "keywords": ["hello", "hi", "hey", "thanks", "thank you", "who are you", "what can you do", "help", "bye"],
            "patterns": [
                r"^\s*(hello|hi|hey|greetings|good morning|good afternoon|good evening)\b",
                r"^\s*(thanks|thank you|who are you|what can you do)\b"
            ],
            "description": "Conversational greeting, courtesy, or capability inquiry.",
            "suggested_action": "Provide a helpful, polite assistant response introducing document query capabilities."
        }
    }

    def classify(self, query: str) -> IntentResult:
        """
        Classify a user query string into the best-matching intent.
        
        Args:
            query: Natural language query.
            
        Returns:
            IntentResult object.
        """
        if not query or not query.strip():
            return IntentResult(
                intent="Information Seeking",
                confidence=0.5,
                confidence_pct=50,
                category_emoji="ℹ️",
                description="General information query.",
                suggested_action="Perform semantic search on indexed documents."
            )

        q_clean = query.strip().lower()
        scored_intents: List[Tuple[str, float]] = []

        for category, info in self.INTENT_PATTERNS.items():
            score = 0.0
            
            # Check regex patterns (higher weight)
            for pattern in info["patterns"]:
                if re.search(pattern, q_clean, re.IGNORECASE):
                    score += 0.6
                    break

            # Check keyword matches
            words = set(re.findall(r"\w+", q_clean))
            matched_keywords = sum(1 for kw in info["keywords"] if kw in q_clean or kw in words)
            if matched_keywords > 0:
                score += min(0.4, matched_keywords * 0.15)

            if score > 0.0:
                scored_intents.append((category, score))

        if scored_intents:
            scored_intents.sort(key=lambda x: x[1], reverse=True)
            best_intent, raw_score = scored_intents[0]
            confidence = min(0.98, max(0.45, raw_score))
        else:
            best_intent = "Information Seeking"
            confidence = 0.60

        info = self.INTENT_PATTERNS[best_intent]
        return IntentResult(
            intent=best_intent,
            confidence=round(confidence, 2),
            confidence_pct=int(confidence * 100),
            category_emoji=info["emoji"],
            description=info["description"],
            suggested_action=info["suggested_action"]
        )


# Global singleton instance
intent_classifier = IntentClassifier()
