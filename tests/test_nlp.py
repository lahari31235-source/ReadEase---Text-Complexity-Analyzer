"""
Unit tests for Vocabulary, Sentence Analysis, POS, and Simplifier
"""

import pytest
from modules.vocabulary import detect_complex_words, compute_vocabulary_stats
from modules.sentence_analysis import analyze_sentences
from modules.pos_analysis import analyze_pos
from modules.simplifier import simplify_text, compare_simplification


def test_complex_word_detection():
    words = ["the", "dog", "ubiquitous", "computational", "facilitate", "optimization"]
    detected = detect_complex_words(words)
    detected_words = [d["word_lower"] for d in detected]
    
    assert "ubiquitous" in detected_words
    assert "computational" in detected_words
    assert "facilitate" in detected_words
    assert "the" not in detected_words
    assert "dog" not in detected_words


def test_sentence_analysis_length():
    sentences = [
        "This is a short sentence.",
        "This is a very long and overly verbose run-on sentence that keeps going on and on with multiple descriptive clauses because it attempts to convey too many distinct thoughts within a single unpunctuated grammatical period."
    ]
    analysis = analyze_sentences(sentences)
    assert analysis["total_sentences"] == 2
    assert analysis["distribution"]["Short"] == 1
    assert analysis["distribution"]["Long"] + analysis["distribution"]["Very Long"] == 1
    assert analysis["needs_simplification_count"] >= 1


def test_pos_tagging():
    text = "Artificial intelligence improves computational speed."
    pos_res = analyze_pos(text)
    assert pos_res["total_tokens"] > 0
    assert "Noun" in pos_res["pos_counts"]


def test_simplification_replacement():
    text = "We will utilize this method to facilitate learning and commence work."
    simplified, replacements = simplify_text(text)
    
    assert "use" in simplified.lower()
    assert "help" in simplified.lower()
    assert "begin" in simplified.lower()
    assert len(replacements) >= 3


def test_simplification_comparison():
    text = "The implementation of numerous computational processes facilitates optimization."
    comp = compare_simplification(text)
    assert comp["replacement_count"] > 0
    assert "simplified_text" in comp
