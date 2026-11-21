# 📖 ReadEase – Text Complexity Analyzer
> **Tagline:** Understand your text. Simplify your reading.  
> **Category:** Natural Language Processing (NLP) + Machine Learning  
> **Level:** Beginner – Intermediate Academic Mini/Major Project  

---

## 🌟 Overview
**ReadEase** is an end-to-end NLP-powered application that evaluates English text complexity, detects uncommon or multi-syllabic vocabulary, computes standard mathematical readability scores, analyzes sentence structures, tags parts of speech (POS), and suggests context-preserving simplifications.

ReadEase is engineered to feel like a modern SaaS product while maintaining strict academic rigor, transparent mathematical formulas, and zero dependence on paid third-party APIs.

---

## 🎯 Five Core Questions ReadEase Answers
1. **How difficult is this text to read?** (Flesch Reading Ease score from 0–100)
2. **What is the estimated reading level?** (Flesch-Kincaid Grade Level, Gunning Fog, Coleman-Liau, ARI)
3. **Which words make the text difficult?** (Interactive color highlighting + Zipf lexical frequency & syllable metrics)
4. **Are sentences too long?** (Sentence length distribution & clarity warnings for sentences > 25 words)
5. **How can the text be made easier?** (Rule-based substitution dictionary with before/after score delta comparison)

---

## 🏗️ Architecture & Modules
```text
ReadEase/
│
├── app.py                      # Main Streamlit SaaS Dashboard & UI
├── requirements.txt            # Python dependencies
├── README.md                   # Documentation & Setup Guide
├── PROJECT_REPORT.md           # Complete 10-Chapter College Report & Viva Guide
│
├── modules/
│   ├── __init__.py
│   ├── preprocessing.py       # spaCy text cleaning, tokenization & sentence splitting
│   ├── readability.py         # Flesch, FK-Grade, Gunning Fog, Coleman-Liau, ARI & Syllable engine
│   ├── vocabulary.py          # Zipf frequency analysis, complex word detection & HTML highlighter
│   ├── sentence_analysis.py   # Sentence categorization, run-on detection & length statistics
│   ├── pos_analysis.py        # spaCy Universal POS tagging & nominal density metrics
│   ├── simplifier.py          # Dictionary replacement & before/after delta calculation
│   ├── ml_classifier.py       # Supervised Random Forest Classifier (Accuracy: 96.7%, F1: 96.7%)
│   ├── pdf_processor.py       # Text extraction from PDF & TXT documents
│   └── report_generator.py    # Downloadable Markdown analysis report generator
│
├── data/
│   ├── simple_words.json      # Curated synonym replacement dictionary
│   └── difficult_words.json   # GRE/Academic vocabulary with meanings & syllables
│
├── assets/
│   └── style.css              # Dark SaaS UI stylesheet (Inter typography, cards, badges)
│
├── sample_texts/
│   ├── academic_sample.txt    # Complex academic abstract for testing
│   ├── news_sample.txt        # Standard journalism news sample
│   └── simple_sample.txt      # Elementary school narrative
│
└── tests/
    ├── test_readability.py    # Unit tests for readability formulas and preprocessing
    └── test_nlp.py            # Unit tests for vocabulary, sentences, POS, and simplifier
```

---

## 🧮 Mathematical Formulations

### 1. Flesch Reading Ease
$$\text{Score} = 206.835 - 1.015\left(\frac{W}{S}\right) - 84.6\left(\frac{Y}{W}\right)$$
- $W$ = Total Words
- $S$ = Total Sentences
- $Y$ = Total Syllables
- Higher scores (90–100) indicate simple reading; lower scores (<30) indicate postgraduate technical reading.

### 2. Flesch-Kincaid Grade Level
$$\text{Grade} = 0.39\left(\frac{W}{S}\right) + 11.8\left(\frac{Y}{W}\right) - 15.59$$
- Translates readability into US educational grade equivalents (e.g., Grade 8 = Middle School).

### 3. Gunning Fog Index
$$\text{Fog} = 0.4 \left[ \left(\frac{W}{S}\right) + 100\left(\frac{\text{Complex Words}}{W}\right) \right]$$
- Estimates years of formal education required to understand text on the first reading.

### 4. Coleman-Liau Index
$$\text{CLI} = 0.0588 \cdot L - 0.296 \cdot S - 15.8$$
- $L$ = Average number of letters per 100 words
- $S$ = Average number of sentences per 100 words

---

## 🚀 Quickstart & Installation

### Step 1: Clone or navigate to the project directory
```bash
cd "ReadEase – Text Complexity Analyzer"
```

### Step 2: (Optional) Create and activate a virtual environment
```bash
python -m venv venv
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate
```

### Step 3: Install dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Download spaCy English linguistic model (if not already downloaded)
```bash
python -m spacy download en_core_web_sm
```

### Step 5: Run the test suite
```bash
python -m pytest tests/
```
*(All 10 unit tests should pass!)*

### Step 6: Launch the Streamlit Web Application
```bash
streamlit run app.py
```
Open your browser at `http://localhost:8501`.

---

## 🧪 Machine Learning Classifier Extension
In addition to traditional rule-based NLP, ReadEase includes an integrated **Supervised Random Forest Classifier** (`modules/ml_classifier.py`) trained on engineered linguistic features:
1. Character length
2. Syllable count
3. Logarithmic Zipf word frequency
4. Vowel ratio
5. Consonant cluster ratio

### Model Evaluation:
- **Accuracy:** `96.67%`
- **Precision:** `93.75%`
- **Recall:** `100.00%`
- **F1-Score:** `96.77%`

---

## 🎓 College Viva Q&A Cheat Sheet
See [`PROJECT_REPORT.md`](file:///c:/Users/hp/Pictures/AppIzone/ReadEase%20%E2%80%93%20Text%20Complexity%20Analyzer/PROJECT_REPORT.md) for the complete 16+ viva questions and answers covering tokenization, lemmatization vs stemming, Zipf law, and algorithm limitations.
