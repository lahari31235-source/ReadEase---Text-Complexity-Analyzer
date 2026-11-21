"""
ReadEase - Complex Vocabulary Detection Module
Combines syllable metrics, word frequency (Zipf scale via wordfreq),
lexical diversity analysis, and dictionary lookup with suggested alternatives.
"""

import json
import os
import re
from typing import List, Dict, Any

try:
    from wordfreq import zipf_frequency
except ImportError:
    zipf_frequency = None

try:
    import textstat
except ImportError:
    textstat = None

from modules.readability import count_syllables_word

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")

def load_json_data(filename: str) -> dict:
    """Loads a JSON file from the data folder."""
    path = os.path.join(DATA_DIR, filename)
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}

SIMPLE_WORDS_DICT = load_json_data("simple_words.json")
DIFFICULT_WORDS_DICT = load_json_data("difficult_words.json")


def get_word_syllables(word: str) -> int:
    """Gets syllable count for a single word."""
    return count_syllables_word(word)


def get_word_frequency(word: str) -> float:
    """
    Returns Zipf frequency score of the word in English (logarithmic 0-8 scale).
    Higher = very frequent (e.g., 'the' ~ 7.5)
    Lower = rare/academic (e.g., 'ubiquitous' ~ 2.4)
    """
    if zipf_frequency is not None:
        try:
            return round(zipf_frequency(word.lower(), "en"), 2)
        except Exception:
            pass
    # Algorithmic fallback if wordfreq unavailable
    # Rough estimate based on length and common patterns
    w_len = len(word)
    if w_len <= 3:
        return 6.0
    elif w_len <= 6:
        return 4.5
    elif w_len <= 9:
        return 3.5
    else:
        return 2.5


def detect_complex_words(words: List[str]) -> List[Dict[str, Any]]:
    """
    Identifies complex and uncommon words from a list of tokens.
    Returns sorted list of unique difficult words with metadata.
    """
    seen = set()
    complex_words = []

    for word in words:
        w_lower = word.lower()
        if not w_lower.isalpha() or len(w_lower) <= 2 or w_lower in seen:
            continue
        seen.add(w_lower)

        syllables = get_word_syllables(w_lower)
        freq = get_word_frequency(w_lower)

        # Check if explicitly recorded in difficult words or simple words replacement
        dict_entry = DIFFICULT_WORDS_DICT.get(w_lower)
        simple_alt = SIMPLE_WORDS_DICT.get(w_lower)

        is_in_dict = dict_entry is not None or simple_alt is not None
        
        # Rule for complexity:
        # 1. Word is in our curated difficult/replacement dictionary, OR
        # 2. Syllables >= 3 and Frequency < 3.8 (rare multi-syllabic word), OR
        # 3. Frequency < 2.5 and length >= 6 (very rare word), OR
        # 4. Syllables >= 4 (polysyllabic)
        is_complex = (
            is_in_dict or
            (syllables >= 3 and freq < 3.8) or
            (freq < 2.5 and len(w_lower) >= 6) or
            (syllables >= 4 and freq < 4.5)
        )

        if is_complex:
            # Determine severity level
            if (freq < 2.8 and syllables >= 3) or syllables >= 5:
                severity = "High"
                badge_color = "#EF4444"  # Red
            elif freq < 3.5 or syllables >= 3:
                severity = "Moderate"
                badge_color = "#F59E0B"  # Amber
            else:
                severity = "Low"
                badge_color = "#3B82F6"  # Blue

            # Suggested replacement
            alternative = None
            if simple_alt:
                alternative = simple_alt
            elif dict_entry and "alternative" in dict_entry:
                alternative = dict_entry["alternative"]

            # Meaning
            meaning = None
            if dict_entry and "meaning" in dict_entry:
                meaning = dict_entry["meaning"]

            complex_words.append({
                "word": word,
                "word_lower": w_lower,
                "syllables": syllables,
                "frequency": freq,
                "severity": severity,
                "badge_color": badge_color,
                "alternative": alternative if alternative else "—",
                "meaning": meaning if meaning else "Academic / Technical term",
                "length": len(w_lower)
            })

    # Sort primarily by severity (High first), then by frequency (rarest first)
    severity_order = {"High": 0, "Moderate": 1, "Low": 2}
    complex_words.sort(key=lambda x: (severity_order.get(x["severity"], 3), x["frequency"]))
    return complex_words


def compute_vocabulary_stats(words: List[str]) -> Dict[str, Any]:
    """
    Computes lexical diversity, unique count, average word length,
    and syllable distribution across all words.
    """
    if not words:
        return {
            "total_words": 0,
            "unique_words": 0,
            "lexical_diversity_ttr": 0.0,
            "avg_word_length": 0.0,
            "syllable_distribution": {"1 Syllable": 0, "2 Syllables": 0, "3+ Syllables": 0}
        }

    clean_words = [w.lower() for w in words if w.isalpha()]
    total = len(clean_words)
    if total == 0:
        return {
            "total_words": 0,
            "unique_words": 0,
            "lexical_diversity_ttr": 0.0,
            "avg_word_length": 0.0,
            "syllable_distribution": {"1 Syllable": 0, "2 Syllables": 0, "3+ Syllables": 0}
        }

    unique = len(set(clean_words))
    ttr = round((unique / total) * 100, 2)
    avg_len = round(sum(len(w) for w in clean_words) / total, 2)

    syllable_dist = {"1 Syllable": 0, "2 Syllables": 0, "3+ Syllables": 0}
    for w in clean_words:
        syl = get_word_syllables(w)
        if syl == 1:
            syllable_dist["1 Syllable"] += 1
        elif syl == 2:
            syllable_dist["2 Syllables"] += 1
        else:
            syllable_dist["3+ Syllables"] += 1

    return {
        "total_words": total,
        "unique_words": unique,
        "lexical_diversity_ttr": ttr,
        "avg_word_length": avg_len,
        "syllable_distribution": syllable_dist
    }


def highlight_complex_words_html(text: str, complex_words: List[Dict[str, Any]]) -> str:
    """
    Generates sanitized HTML of the original text with complex words highlighted
    using color badges and tooltips.
    """
    if not text or not complex_words:
        return f"<div style='line-height:1.8; font-size:15px; color:#E2E8F0;'>{text}</div>"

    # Map words to metadata
    word_map = {item["word_lower"]: item for item in complex_words}

    def replacer(match):
        orig_word = match.group(0)
        low_word = orig_word.lower()
        if low_word in word_map:
            item = word_map[low_word]
            color = item["badge_color"]
            alt = item["alternative"]
            tooltip = f"Syllables: {item['syllables']} | Freq: {item['frequency']} | Suggestion: {alt}"
            return (
                f'<span style="background-color: rgba{tuple(list(bytes.fromhex(color[1:])) + [0.25])}; '
                f'border-bottom: 2px solid {color}; border-radius: 4px; padding: 1px 4px; '
                f'font-weight: 600; color: #FFFFFF;" title="{tooltip}">'
                f'{orig_word}'
                f'</span>'
            )
        return orig_word

    # Replace whole words only
    highlighted = re.sub(r"\b[A-Za-z]+\b", replacer, text)
    # Convert newlines to HTML paragraphs
    formatted = highlighted.replace("\n\n", "</p><p style='margin-bottom:12px;'>").replace("\n", "<br>")
    return f"<div style='line-height:1.8; font-size:15px; color:#E2E8F0; background:#1E293B; padding:16px; border-radius:8px; border:1px solid #334155;'><p style='margin-bottom:12px;'>{formatted}</p></div>"
