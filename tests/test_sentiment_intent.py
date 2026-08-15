"""
Unit Tests for NLP Sentiment Analysis and Intent Classification.
"""

import pytest
from src.sentiment import sentiment_analyzer, SentimentResult
from src.intent import intent_classifier, IntentResult


def test_sentiment_positive():
    """Test positive sentiment classification and confidence."""
    text = "The new RAG architecture achieved outstanding performance, incredible accuracy, and seamless user experience."
    res: SentimentResult = sentiment_analyzer.analyze(text)
    assert res.label == "Positive"
    assert res.compound_score > 0.0
    assert res.emoji == "🟢"


def test_sentiment_negative():
    """Test negative sentiment classification and confidence."""
    text = "The system encountered severe errors, terrible latency, corrupted data, and complete pipeline failure."
    res: SentimentResult = sentiment_analyzer.analyze(text)
    assert res.label == "Negative"
    assert res.compound_score < 0.0
    assert res.emoji == "🔴"


def test_intent_classification():
    """Test classification of distinct query intent types."""
    # Summarization
    res_sum = intent_classifier.classify("Can you give me a summary of the main points in chapter 3?")
    assert res_sum.intent == "Summarization"

    # Comparison
    res_comp = intent_classifier.classify("Compare the difference between public and private cloud models.")
    assert res_comp.intent == "Comparison"

    # Definition
    res_def = intent_classifier.classify("Define what Retrieval-Augmented Generation means.")
    assert res_def.intent == "Definition"

    # Troubleshooting
    res_fix = intent_classifier.classify("How to fix the database connection timeout error?")
    assert res_fix.intent == "Troubleshooting"
