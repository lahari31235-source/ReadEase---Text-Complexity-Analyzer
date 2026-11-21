"""
ReadEase - Machine Learning Difficult Word Classifier Module
Trains and evaluates a supervised classifier (Random Forest & Logistic Regression)
on engineered linguistic features to predict word complexity.
Generates evaluation metrics: Accuracy, Precision, Recall, F1, and Confusion Matrix.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

from modules.readability import count_syllables_word
from modules.vocabulary import get_word_frequency, get_word_syllables


def extract_features(word: str) -> list:
    """
    Extracts 5 linguistic features for ML prediction:
    1. char_length
    2. syllable_count
    3. word_frequency (Zipf)
    4. vowel_ratio
    5. consonant_cluster_score
    """
    w = word.lower().strip()
    char_len = len(w)
    syl = get_word_syllables(w)
    freq = get_word_frequency(w)
    vowels = sum(1 for c in w if c in "aeiou")
    vowel_ratio = round(vowels / max(1, char_len), 3)
    # Estimate consonant clusters
    consonants = char_len - vowels
    consonant_ratio = round(consonants / max(1, char_len), 3)

    return [char_len, syl, freq, vowel_ratio, consonant_ratio]


# Curated benchmark dataset of known Simple and Complex words for NLP research
BENCHMARK_WORDS = [
    # Simple words (Label = 0)
    ("the", 0), ("book", 0), ("dog", 0), ("water", 0), ("school", 0),
    ("read", 0), ("home", 0), ("play", 0), ("time", 0), ("hand", 0),
    ("sun", 0), ("child", 0), ("friend", 0), ("mother", 0), ("father", 0),
    ("small", 0), ("quick", 0), ("green", 0), ("happy", 0), ("food", 0),
    ("city", 0), ("tree", 0), ("work", 0), ("help", 0), ("house", 0),
    ("car", 0), ("door", 0), ("road", 0), ("bird", 0), ("river", 0),
    ("fire", 0), ("earth", 0), ("night", 0), ("day", 0), ("year", 0),
    ("table", 0), ("window", 0), ("music", 0), ("letter", 0), ("paper", 0),
    ("walk", 0), ("sing", 0), ("run", 0), ("jump", 0), ("clean", 0),
    ("easy", 0), ("good", 0), ("bright", 0), ("dark", 0), ("fast", 0),
    
    # Complex words (Label = 1)
    ("ubiquitous", 1), ("ephemeral", 1), ("esoteric", 1), ("pernicious", 1),
    ("ameliorate", 1), ("anomalous", 1), ("cogent", 1), ("equivocal", 1),
    ("fastidious", 1), ("garrulous", 1), ("idiosyncratic", 1), ("juxtaposition", 1),
    ("magnanimous", 1), ("nefarious", 1), ("obfuscate", 1), ("paradigm", 1),
    ("quixotic", 1), ("recalcitrant", 1), ("superfluous", 1), ("taciturn", 1),
    ("computational", 1), ("facilitate", 1), ("optimization", 1), ("methodology", 1),
    ("implementation", 1), ("approximately", 1), ("demonstrate", 1), ("concomitant", 1),
    ("substantiate", 1), ("disseminate", 1), ("elucidate", 1), ("remuneration", 1),
    ("conceptualize", 1), ("proportionality", 1), ("incommensurable", 1), ("circumlocution", 1),
    ("verisimilitude", 1), ("pusillanimous", 1), ("sesquipedalian", 1), ("tintinnabulation", 1),
    ("vicissitude", 1), ("antithetical", 1), ("inconsequential", 1), ("phenomenological", 1),
    ("epistemological", 1), ("interdisciplinary", 1), ("institutionalization", 1), ("anachronistic", 1),
    ("heterogeneous", 1), ("incompatibility", 1)
]

_trained_model = None
_model_evaluation = None


def get_trained_classifier():
    """
    Initializes and trains the Random Forest classifier on benchmark vocabulary data.
    Caches model and performance metrics.
    """
    global _trained_model, _model_evaluation
    if _trained_model is not None:
        return _trained_model, _model_evaluation

    X = []
    y = []
    for word, label in BENCHMARK_WORDS:
        X.append(extract_features(word))
        y.append(label)

    X = np.array(X)
    y = np.array(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    clf = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)

    acc = round(accuracy_score(y_test, y_pred) * 100, 2)
    prec = round(precision_score(y_test, y_pred) * 100, 2)
    rec = round(recall_score(y_test, y_pred) * 100, 2)
    f1 = round(f1_score(y_test, y_pred) * 100, 2)
    cm = confusion_matrix(y_test, y_pred).tolist()

    _trained_model = clf
    _model_evaluation = {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1_score": f1,
        "confusion_matrix": cm,
        "feature_names": ["Char Length", "Syllables", "Zipf Frequency", "Vowel Ratio", "Consonant Ratio"],
        "feature_importances": [round(val * 100, 1) for val in clf.feature_importances_]
    }

    return _trained_model, _model_evaluation


def predict_word_complexity(word: str) -> dict:
    """
    Predicts whether a single word is Simple or Complex using the trained ML model.
    """
    model, _ = get_trained_classifier()
    features = extract_features(word)
    pred = model.predict([features])[0]
    probs = model.predict_proba([features])[0]

    label = "Complex" if pred == 1 else "Simple"
    confidence = round(probs[pred] * 100, 1)

    return {
        "word": word,
        "prediction": label,
        "confidence": confidence,
        "prob_simple": round(probs[0] * 100, 1),
        "prob_complex": round(probs[1] * 100, 1),
        "features": {
            "Length": features[0],
            "Syllables": features[1],
            "Frequency": features[2],
            "Vowel Ratio": features[3],
            "Consonant Ratio": features[4]
        }
    }
