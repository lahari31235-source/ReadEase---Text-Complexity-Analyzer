"""
ReadEase - Text Preprocessing Module
Responsible for text cleaning, spaCy tokenization, sentence segmentation,
POS tagging, and extracting linguistic features.
"""

import re
import spacy

# Global cache for spaCy English pipeline
_nlp_model = None

def get_spacy_model():
    """
    Lazy load spaCy en_core_web_sm pipeline for fast startup and memory reuse.
    """
    global _nlp_model
    if _nlp_model is None:
        try:
            _nlp_model = spacy.load("en_core_web_sm")
        except Exception:
            _nlp_model = spacy.blank("en")
            if "sentencizer" not in _nlp_model.pipe_names:
                _nlp_model.add_pipe("sentencizer")
    return _nlp_model


def clean_text(text: str) -> str:
    """
    Cleans excessive whitespaces, tabs, and standardizes newlines.
    """
    if not text:
        return ""
    # Normalize multiple whitespace characters
    cleaned = re.sub(r"[ \t]+", " ", text)
    cleaned = re.sub(r"\r\n|\r", "\n", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def process_text(text: str) -> dict:
    """
    Processes raw text using spaCy and extracts tokens, words, sentences,
    lemmas, and counts.
    
    Returns:
        dict: {
            "doc": spacy.Doc,
            "raw_text": str,
            "words": list[str],
            "lemmas": list[str],
            "sentences": list[str],
            "paragraphs": list[str],
            "word_count": int,
            "char_count": int,
            "char_count_no_spaces": int,
            "sentence_count": int,
            "paragraph_count": int,
            "tokens": list[spacy.Token]
        }
    """
    cleaned = clean_text(text)
    if not cleaned:
        return {
            "doc": None,
            "raw_text": "",
            "words": [],
            "lemmas": [],
            "sentences": [],
            "paragraphs": [],
            "word_count": 0,
            "char_count": 0,
            "char_count_no_spaces": 0,
            "sentence_count": 0,
            "paragraph_count": 0,
            "tokens": []
        }

    nlp = get_spacy_model()
    doc = nlp(cleaned)

    # Filter tokens that are words (alphabetic or alphanumeric, excluding pure punctuation)
    words = [token.text for token in doc if token.is_alpha]
    lemmas = [token.lemma_.lower() for token in doc if token.is_alpha]
    
    # Extract non-empty sentences
    sentences = [sent.text.strip() for sent in doc.sents if sent.text.strip()]
    if not sentences and cleaned:
        sentences = [cleaned]

    # Split paragraphs by blank lines
    paragraphs = [p.strip() for p in cleaned.split("\n\n") if p.strip()]
    if not paragraphs and cleaned:
        paragraphs = [cleaned]

    return {
        "doc": doc,
        "raw_text": cleaned,
        "words": words,
        "lemmas": lemmas,
        "sentences": sentences,
        "paragraphs": paragraphs,
        "word_count": len(words),
        "char_count": len(cleaned),
        "char_count_no_spaces": len(re.sub(r"\s+", "", cleaned)),
        "sentence_count": len(sentences),
        "paragraph_count": len(paragraphs),
        "tokens": [t for t in doc if not t.is_space]
    }
