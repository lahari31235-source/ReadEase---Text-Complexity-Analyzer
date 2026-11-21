"""
Unit tests for ReadEase Readability and Preprocessing Modules
"""

import pytest
from modules.readability import (
    calculate_readability,
    classify_flesch_reading_ease,
    count_syllables_word
)
from modules.preprocessing import process_text, clean_text


def test_syllable_counter():
    assert count_syllables_word("book") == 1
    assert count_syllables_word("simple") == 2
    assert count_syllables_word("utilize") == 3
    assert count_syllables_word("optimization") >= 5


def test_clean_text():
    raw = "  Hello   world! \r\n\r\n\r\n This is   ReadEase.  "
    cleaned = clean_text(raw)
    assert "   " not in cleaned
    assert cleaned.startswith("Hello")
    assert cleaned.endswith("ReadEase.")


def test_simple_vs_complex_readability():
    simple_text = (
        "The dog ran in the park. The boy played with a ball. "
        "It was a sunny day. They were very happy."
    )
    academic_text = (
        "The implementation of artificial intelligence technologies facilitates "
        "the optimization of complex computational processes. Empirical investigations "
        "corroborate that deep neural network architectures demonstrate unprecedented proficiency."
    )

    metrics_simple = calculate_readability(simple_text)
    metrics_complex = calculate_readability(academic_text)

    # Simple text should have a higher Flesch score than academic text
    assert metrics_simple["flesch_reading_ease"] > metrics_complex["flesch_reading_ease"]
    # Simple text should have a lower grade level than academic text
    assert metrics_simple["flesch_kincaid_grade"] < metrics_complex["flesch_kincaid_grade"]


def test_empty_input():
    metrics = calculate_readability("")
    assert metrics["total_words"] == 0
    assert metrics["total_sentences"] == 0


def test_preprocessing_counts():
    text = "ReadEase is an NLP tool. It simplifies reading!"
    processed = process_text(text)
    assert processed["word_count"] > 0
    assert processed["sentence_count"] == 2
