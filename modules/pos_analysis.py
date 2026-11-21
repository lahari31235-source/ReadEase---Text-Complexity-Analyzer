"""
ReadEase - Part-of-Speech (POS) Analysis Module
Performs grammatical tagging using spaCy, calculates grammatical distributions,
nominal density, and descriptive ratios.
"""

from collections import Counter
from typing import Dict, Any
from modules.preprocessing import get_spacy_model

# Human-readable mappings for Universal POS tags
POS_LABELS = {
    "NOUN": "Noun",
    "VERB": "Verb",
    "ADJ": "Adjective",
    "ADV": "Adverb",
    "PRON": "Pronoun",
    "DET": "Determiner",
    "ADP": "Preposition",
    "CCONJ": "Coordinating Conjunction",
    "SCONJ": "Subordinating Conjunction",
    "NUM": "Numeral",
    "AUX": "Auxiliary Verb",
    "PART": "Particle",
    "INTJ": "Interjection",
    "PROPN": "Proper Noun"
}


def analyze_pos(text: str, doc=None) -> Dict[str, Any]:
    """
    Analyzes parts of speech across the text using spaCy.
    Returns counts, percentages, and grammatical complexity indicators.
    """
    if doc is None:
        if not text:
            return {
                "pos_counts": {},
                "pos_percentages": {},
                "summary": {},
                "nominal_ratio": 0.0,
                "token_pos_list": []
            }
        nlp = get_spacy_model()
        doc = nlp(text)

    # Filter out punctuations, spaces, and symbols
    meaningful_tokens = [
        token for token in doc 
        if not token.is_punct and not token.is_space and not token.is_bracket
    ]

    total_tokens = len(meaningful_tokens)
    if total_tokens == 0:
        return {
            "pos_counts": {},
            "pos_percentages": {},
            "summary": {},
            "nominal_ratio": 0.0,
            "token_pos_list": []
        }

    raw_counts = Counter(token.pos_ for token in meaningful_tokens)
    
    pos_data = []
    pos_counts = {}
    pos_percentages = {}

    for pos_tag, count in raw_counts.most_common():
        label = POS_LABELS.get(pos_tag, pos_tag)
        pct = round((count / total_tokens) * 100, 1)
        pos_counts[label] = count
        pos_percentages[label] = pct
        pos_data.append({
            "Part of Speech": label,
            "Tag": pos_tag,
            "Count": count,
            "Percentage (%)": pct
        })

    # Grammatical indicators:
    # 1. Nominal Density: (Nouns + Proper Nouns) / Verbs.
    # Academic/complex texts often have nominal ratios > 2.5 (nominalizations).
    noun_count = raw_counts.get("NOUN", 0) + raw_counts.get("PROPN", 0)
    verb_count = max(1, raw_counts.get("VERB", 0) + raw_counts.get("AUX", 0))
    nominal_ratio = round(noun_count / verb_count, 2)

    # 2. Descriptive Index: (Adjectives + Adverbs) / Total Words
    mod_count = raw_counts.get("ADJ", 0) + raw_counts.get("ADV", 0)
    descriptive_ratio = round((mod_count / total_tokens) * 100, 1)

    # Detailed token breakdown
    token_pos_list = [
        {"Word": t.text, "Lemma": t.lemma_, "POS": POS_LABELS.get(t.pos_, t.pos_)}
        for t in meaningful_tokens[:100]  # First 100 tokens preview
    ]

    return {
        "pos_table": pos_data,
        "pos_counts": pos_counts,
        "pos_percentages": pos_percentages,
        "nominal_ratio": nominal_ratio,
        "descriptive_ratio": descriptive_ratio,
        "total_tokens": total_tokens,
        "token_pos_list": token_pos_list
    }
