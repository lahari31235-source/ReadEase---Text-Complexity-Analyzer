"""
ReadEase - Readability Metrics Module
Calculates standard readability scores including Flesch Reading Ease,
Flesch-Kincaid Grade Level, Gunning Fog, Coleman-Liau, and ARI.
Also provides custom mathematical formulations with fallback and explanations.
"""

import math
import re
try:
    import pyphen
    _pyphen_dic = pyphen.Pyphen(lang="en")
except ImportError:
    _pyphen_dic = None

try:
    import textstat
except ImportError:
    textstat = None


def count_syllables_word(word: str) -> int:
    """
    Counts syllables in an English word using phonetic vowel grouping
    and morphological rules (silent e, syllabic -le, diphthongs).
    100% offline, deterministic, and fast.
    """
    word = word.lower().strip()
    clean_w = re.sub(r"[^a-z]", "", word)
    if not clean_w:
        return 0
    if len(clean_w) <= 3:
        return 1

    # Check for syllabic 'le' (e.g. simple, table, apple, candle)
    has_syllabic_le = bool(re.search(r"[^aeiou]le$", clean_w))

    # Strip silent endings like silent -e, -ed, -es
    word_stripped = re.sub(r"(?:ed|es|e)$", "", clean_w)
    word_stripped = re.sub(r"^y", "", word_stripped)

    # Count vowel groups (diphthongs/vowel clusters counted as 1 syllable)
    matches = re.findall(r"[aeiouy]{1,2}", word_stripped)
    count = len(matches)
    if has_syllabic_le:
        count += 1
    return max(1, count)


def count_total_syllables(words: list[str]) -> int:
    """
    Counts total syllables in a list of words using fast offline syllable counting.
    """
    return sum(count_syllables_word(w) for w in words)


def classify_flesch_reading_ease(score: float) -> dict:
    """
    Classifies Flesch Reading Ease score into standard difficulty brackets,
    target educational level, and descriptive notes.
    """
    if score >= 90:
        return {
            "level": "Very Easy",
            "grade": "5th Grade",
            "color": "#10B981",  # Emerald Green
            "audience": "10-11 year old students. Comics, pulp fiction.",
            "progress_val": 95
        }
    elif score >= 80:
        return {
            "level": "Easy",
            "grade": "6th Grade",
            "color": "#34D399",
            "audience": "11-12 year olds. Simple novels, casual blog posts.",
            "progress_val": 85
        }
    elif score >= 70:
        return {
            "level": "Fairly Easy",
            "grade": "7th Grade",
            "color": "#60A5FA",  # Light Blue
            "audience": "12-13 year olds. Standard popular fiction.",
            "progress_val": 75
        }
    elif score >= 60:
        return {
            "level": "Standard",
            "grade": "8th & 9th Grade",
            "color": "#3B82F6",  # Royal Blue
            "audience": "13-15 year olds. News articles, mass media.",
            "progress_val": 65
        }
    elif score >= 50:
        return {
            "level": "Fairly Difficult",
            "grade": "10th - 12th Grade",
            "color": "#F59E0B",  # Amber
            "audience": "High school students. Quality press, business reports.",
            "progress_val": 55
        }
    elif score >= 30:
        return {
            "level": "Difficult",
            "grade": "College Undergrad",
            "color": "#F97316",  # Orange
            "audience": "College students. Academic journals, white papers.",
            "progress_val": 35
        }
    else:
        return {
            "level": "Very Difficult",
            "grade": "College Graduate / Specialist",
            "color": "#EF4444",  # Red
            "audience": "Postgraduate researchers, legal and medical docs.",
            "progress_val": 15
        }


def classify_grade_level(grade: float) -> str:
    """
    Translates a numerical grade level into an educational tier.
    """
    if grade <= 5:
        return "Elementary School (Grades 1-5)"
    elif grade <= 8:
        return "Middle School (Grades 6-8)"
    elif grade <= 12:
        return "High School (Grades 9-12)"
    elif grade <= 16:
        return "College Undergraduate (Years 1-4)"
    else:
        return "Postgraduate / Professional Level"


def calculate_readability(text: str, words: list[str] = None, sentences: list[str] = None) -> dict:
    """
    Calculates comprehensive readability metrics.
    Works seamlessly whether passing raw text or pre-tokenized words/sentences.
    """
    if not text or not text.strip():
        return {
            "flesch_reading_ease": 0.0,
            "flesch_kincaid_grade": 0.0,
            "gunning_fog": 0.0,
            "coleman_liau": 0.0,
            "ari": 0.0,
            "classification": classify_flesch_reading_ease(0.0),
            "total_words": 0,
            "total_sentences": 0,
            "total_syllables": 0,
            "avg_sentence_length": 0.0,
            "avg_syllables_per_word": 0.0,
            "reading_time_minutes": 0.0,
            "speaking_time_minutes": 0.0
        }

    # If words and sentences are not precomputed, do clean split
    if words is None:
        words = [w for w in re.findall(r"\b[A-Za-z0-9'-]+\b", text) if w.isalpha()]
    if sentences is None:
        sentences = [s.strip() for s in re.split(r"[.!?]+", text) if s.strip()]

    word_count = max(1, len(words))
    sentence_count = max(1, len(sentences))

    # Syllables computed cleanly via algorithmic phonetic counter
    total_syllables = max(1, count_total_syllables(words))

    # 1. Flesch Reading Ease Formula:
    # 206.835 - 1.015 * (Words / Sentences) - 84.6 * (Syllables / Words)
    asl = word_count / sentence_count
    asw = total_syllables / word_count
    flesch_score = 206.835 - (1.015 * asl) - (84.6 * asw)
    flesch_score = max(0.0, min(100.0, round(flesch_score, 2)))

    # 2. Flesch-Kincaid Grade Level Formula:
    # 0.39 * (Words / Sentences) + 11.8 * (Syllables / Words) - 15.59
    fk_grade = (0.39 * asl) + (11.8 * asw) - 15.59
    fk_grade = max(0.0, round(fk_grade, 2))

    # 3. Gunning Fog Index:
    # 0.4 * [ (words / sentences) + 100 * (complex_words / words) ]
    complex_words_count = sum(1 for w in words if count_syllables_word(w) >= 3)
    fog = 0.4 * (asl + 100.0 * (complex_words_count / word_count))
    fog = max(0.0, round(fog, 2))

    # 4. Coleman-Liau Index:
    # 0.0588 * L - 0.296 * S - 15.8
    # L = average number of letters per 100 words
    # S = average number of sentences per 100 words
    char_count = sum(len(re.sub(r"[^A-Za-z0-9]", "", w)) for w in words)
    l_val = (char_count / word_count) * 100.0
    s_val = (sentence_count / word_count) * 100.0
    coleman = 0.0588 * l_val - 0.296 * s_val - 15.8
    coleman = max(0.0, round(coleman, 2))

    # 5. Automated Readability Index (ARI):
    # 4.71 * (characters / words) + 0.5 * (words / sentences) - 21.43
    ari = 4.71 * (char_count / word_count) + 0.5 * asl - 21.43
    ari = max(0.0, round(ari, 2))

    # Estimate reading and speaking times
    # Adult silent reading ~ 220 words per minute; speaking ~ 130 wpm
    reading_time = round(word_count / 220, 2)
    speaking_time = round(word_count / 130, 2)

    return {
        "flesch_reading_ease": flesch_score,
        "flesch_kincaid_grade": fk_grade,
        "gunning_fog": max(0.0, fog),
        "coleman_liau": max(0.0, coleman),
        "ari": max(0.0, ari),
        "classification": classify_flesch_reading_ease(flesch_score),
        "grade_category": classify_grade_level(fk_grade),
        "total_words": word_count,
        "total_sentences": sentence_count,
        "total_syllables": total_syllables,
        "avg_sentence_length": round(asl, 2),
        "avg_syllables_per_word": round(asw, 2),
        "reading_time_minutes": reading_time,
        "speaking_time_minutes": speaking_time
    }
