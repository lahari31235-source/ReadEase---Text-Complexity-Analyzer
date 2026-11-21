"""
ReadEase - Sentence Analysis Module
Analyzes sentence length distribution, complexity categorizations,
detects verbose/run-on sentences, and flags sentences needing simplification.
"""

import statistics
import re
from typing import List, Dict, Any


def classify_sentence(word_count: int) -> dict:
    """Classifies sentence complexity based on word count."""
    if word_count <= 14:
        return {
            "category": "Short",
            "clarity": "Easy to digest",
            "color": "#10B981",  # Green
            "action": "Well structured; concise."
        }
    elif word_count <= 25:
        return {
            "category": "Medium",
            "clarity": "Standard length",
            "color": "#3B82F6",  # Blue
            "action": "Acceptable for general readership."
        }
    elif word_count <= 35:
        return {
            "category": "Long",
            "clarity": "Complex",
            "color": "#F59E0B",  # Amber
            "action": "Consider splitting into two shorter sentences."
        }
    else:
        return {
            "category": "Very Long",
            "clarity": "Hard to read / Run-on",
            "color": "#EF4444",  # Red
            "action": "High cognitive load; strongly recommend breaking down."
        }


def analyze_sentences(sentences: List[str]) -> Dict[str, Any]:
    """
    Performs sentence-level linguistic analysis.
    
    Returns:
        dict: {
            "sentences_data": list[dict],
            "total_sentences": int,
            "avg_length": float,
            "max_length": int,
            "min_length": int,
            "std_dev": float,
            "longest_sentence": str,
            "shortest_sentence": str,
            "distribution": dict,
            "needs_simplification_count": int
        }
    """
    if not sentences:
        return {
            "sentences_data": [],
            "total_sentences": 0,
            "avg_length": 0.0,
            "max_length": 0,
            "min_length": 0,
            "std_dev": 0.0,
            "longest_sentence": "",
            "shortest_sentence": "",
            "distribution": {"Short": 0, "Medium": 0, "Long": 0, "Very Long": 0},
            "needs_simplification_count": 0
        }

    sentences_data = []
    word_counts = []
    distribution = {"Short": 0, "Medium": 0, "Long": 0, "Very Long": 0}
    needs_simplification_count = 0

    for idx, sent in enumerate(sentences, 1):
        clean_sent = sent.strip()
        words = [w for w in re.findall(r"\b\w+\b", clean_sent)]
        w_count = len(words)
        word_counts.append(w_count)

        classification = classify_sentence(w_count)
        category = classification["category"]
        distribution[category] += 1

        if category in ("Long", "Very Long"):
            needs_simplification_count += 1

        sentences_data.append({
            "Sentence #": idx,
            "Text": clean_sent,
            "Word Count": w_count,
            "Category": category,
            "Clarity": classification["clarity"],
            "Recommendation": classification["action"],
            "Color": classification["color"]
        })

    avg_len = round(statistics.mean(word_counts), 2) if word_counts else 0.0
    std_dev = round(statistics.stdev(word_counts), 2) if len(word_counts) > 1 else 0.0
    
    # Sort to find longest and shortest
    sorted_by_len = sorted(sentences_data, key=lambda x: x["Word Count"], reverse=True)
    longest_sentence = sorted_by_len[0]["Text"] if sorted_by_len else ""
    shortest_sentence = sorted_by_len[-1]["Text"] if sorted_by_len else ""
    max_len = sorted_by_len[0]["Word Count"] if sorted_by_len else 0
    min_len = sorted_by_len[-1]["Word Count"] if sorted_by_len else 0

    return {
        "sentences_data": sentences_data,
        "total_sentences": len(sentences),
        "avg_length": avg_len,
        "max_length": max_len,
        "min_length": min_len,
        "std_dev": std_dev,
        "longest_sentence": longest_sentence,
        "shortest_sentence": shortest_sentence,
        "distribution": distribution,
        "needs_simplification_count": needs_simplification_count
    }
