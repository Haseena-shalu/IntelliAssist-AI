"""
Sentiment Analysis Module for IntelliAssist AI.
Performs fine-grained NLP sentiment classification with polarity scores and confidence metrics.
"""

import logging
import re
from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional

logger = logging.getLogger(__name__)

# Attempt to load VADER Sentiment
try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    VADER_AVAILABLE = True
except ImportError:
    VADER_AVAILABLE = False


@dataclass
class SentenceSentiment:
    """Sentiment score for an individual sentence."""
    text: str
    label: str
    compound: float
    emoji: str


@dataclass
class SentimentResult:
    """Complete sentiment analysis output."""
    label: str  # 'Positive', 'Negative', 'Neutral'
    emoji: str  # 🟢, 🔴, ⚪
    compound_score: float  # -1.0 to 1.0
    confidence_pct: int  # 0 to 100
    pos_score: float
    neg_score: float
    neu_score: float
    total_sentences: int
    positive_sentences: List[SentenceSentiment] = field(default_factory=list)
    negative_sentences: List[SentenceSentiment] = field(default_factory=list)
    neutral_sentences: List[SentenceSentiment] = field(default_factory=list)
    engine_used: str = "VADER NLP"


class SentimentAnalyzer:
    """Analyzes text sentiment at document and sentence levels."""

    def __init__(self):
        self._vader = None
        if VADER_AVAILABLE:
            try:
                self._vader = SentimentIntensityAnalyzer()
            except Exception as e:
                logger.warning(f"Failed to initialize VADER: {e}")

    def analyze(self, text: str) -> SentimentResult:
        """
        Analyze sentiment of a given text string.
        
        Args:
            text: Input text.
            
        Returns:
            SentimentResult dataclass.
        """
        if not text or not text.strip():
            return SentimentResult(
                label="Neutral",
                emoji="⚪",
                compound_score=0.0,
                confidence_pct=0,
                pos_score=0.0,
                neg_score=0.0,
                neu_score=1.0,
                total_sentences=0,
                engine_used="VADER NLP"
            )

        # Sentence-level split
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if len(s.strip()) > 5]
        if not sentences:
            sentences = [text.strip()]

        pos_sentences: List[SentenceSentiment] = []
        neg_sentences: List[SentenceSentiment] = []
        neu_sentences: List[SentenceSentiment] = []

        scores_list = []

        for s in sentences:
            s_res = self._score_text(s)
            scores_list.append(s_res)
            
            comp = s_res["compound"]
            if comp >= 0.05:
                pos_sentences.append(SentenceSentiment(text=s, label="Positive", compound=comp, emoji="🟢"))
            elif comp <= -0.05:
                neg_sentences.append(SentenceSentiment(text=s, label="Negative", compound=comp, emoji="🔴"))
            else:
                neu_sentences.append(SentenceSentiment(text=s, label="Neutral", compound=comp, emoji="⚪"))

        # Overall text score
        overall_scores = self._score_text(text)
        compound = overall_scores["compound"]
        pos = overall_scores["pos"]
        neg = overall_scores["neg"]
        neu = overall_scores["neu"]

        if compound >= 0.05:
            label = "Positive"
            emoji = "🟢"
            confidence = int(min(100, max(20, (pos + abs(compound)) * 50)))
        elif compound <= -0.05:
            label = "Negative"
            emoji = "🔴"
            confidence = int(min(100, max(20, (neg + abs(compound)) * 50)))
        else:
            label = "Neutral"
            emoji = "⚪"
            confidence = int(min(100, max(20, neu * 100)))

        return SentimentResult(
            label=label,
            emoji=emoji,
            compound_score=round(compound, 3),
            confidence_pct=confidence,
            pos_score=round(pos, 3),
            neg_score=round(neg, 3),
            neu_score=round(neu, 3),
            total_sentences=len(sentences),
            positive_sentences=pos_sentences[:5],
            negative_sentences=neg_sentences[:5],
            neutral_sentences=neu_sentences[:5],
            engine_used="VADER NLP" if self._vader is not None else "Lexicon NLP Fallback"
        )

    def _score_text(self, text: str) -> Dict[str, float]:
        """Score text using VADER or lightweight rule-based lexicon fallback."""
        if self._vader is not None:
            try:
                return self._vader.polarity_scores(text)
            except Exception:
                pass

        # Fallback lexicon
        pos_words = {"good", "great", "excellent", "positive", "success", "innovative", "effective", "benefit", "efficient", "optimal", "clean", "reliable", "scalable", "secure", "best", "advancement"}
        neg_words = {"bad", "poor", "error", "failure", "issue", "problem", "defect", "risk", "vulnerable", "crash", "negative", "slow", "severe", "threat", "breach", "harm"}

        tokens = re.findall(r"\w+", text.lower())
        if not tokens:
            return {"compound": 0.0, "pos": 0.0, "neg": 0.0, "neu": 1.0}

        pos_count = sum(1 for w in tokens if w in pos_words)
        neg_count = sum(1 for w in tokens if w in neg_words)
        total = len(tokens)

        pos_ratio = pos_count / total
        neg_ratio = neg_count / total
        neu_ratio = max(0.0, 1.0 - (pos_ratio + neg_ratio))

        diff = pos_count - neg_count
        compound = max(-1.0, min(1.0, diff / max(1, (pos_count + neg_count + 1))))

        return {
            "compound": compound,
            "pos": pos_ratio,
            "neg": neg_ratio,
            "neu": neu_ratio
        }


# Global singleton instance
sentiment_analyzer = SentimentAnalyzer()
