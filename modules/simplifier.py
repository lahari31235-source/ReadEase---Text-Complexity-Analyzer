"""
ReadEase - Text Simplifier Module
Replaces difficult vocabulary with curated simpler alternatives,
preserves capitalization, and computes before-and-after readability comparisons.
"""

import json
import os
import re
from typing import Dict, Any, Tuple
from modules.readability import calculate_readability

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")

def load_simple_words():
    path = os.path.join(DATA_DIR, "simple_words.json")
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}

SIMPLE_WORDS = load_simple_words()


def simplify_text(text: str) -> Tuple[str, list]:
    """
    Substitutes complex words with simpler alternatives, preserving capitalization.
    Returns: (simplified_text, replacements_made_list)
    """
    if not text:
        return "", []

    replacements = []

    def replace_word(match):
        orig_word = match.group(0)
        low_word = orig_word.lower()

        replacement = SIMPLE_WORDS.get(low_word)
        if replacement is None:
            return orig_word

        # Preserve capitalization
        if orig_word.isupper():
            rep = replacement.upper()
        elif orig_word[0].isupper():
            rep = replacement.capitalize()
        else:
            rep = replacement

        replacements.append({
            "original": orig_word,
            "simplified": rep
        })
        return rep

    # Word boundary regex substitution
    simplified = re.sub(r"\b[A-Za-z]+\b", replace_word, text)
    return simplified, replacements


def compare_simplification(original_text: str) -> Dict[str, Any]:
    """
    Runs full before-and-after readability metrics on the simplified text.
    Computes readability improvement deltas.
    """
    simplified_text, replacements = simplify_text(original_text)

    metrics_orig = calculate_readability(original_text)
    metrics_simp = calculate_readability(simplified_text)

    flesch_orig = metrics_orig["flesch_reading_ease"]
    flesch_simp = metrics_simp["flesch_reading_ease"]
    flesch_diff = round(flesch_simp - flesch_orig, 2)

    grade_orig = metrics_orig["flesch_kincaid_grade"]
    grade_simp = metrics_simp["flesch_kincaid_grade"]
    grade_diff = round(grade_orig - grade_simp, 2)  # Positive means grade lowered (easier!)

    return {
        "original_text": original_text,
        "simplified_text": simplified_text,
        "replacements": replacements,
        "replacement_count": len(replacements),
        "metrics_original": metrics_orig,
        "metrics_simplified": metrics_simp,
        "flesch_before": flesch_orig,
        "flesch_after": flesch_simp,
        "flesch_diff": flesch_diff,
        "grade_before": grade_orig,
        "grade_after": grade_simp,
        "grade_diff": grade_diff,
        "is_easier": flesch_diff > 0 or grade_diff > 0
    }
