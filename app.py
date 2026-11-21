"""
ReadEase – Text Complexity Analyzer
Tagline: Understand your text. Simplify your reading.
A comprehensive NLP and Machine Learning application for analyzing text readability,
detecting complex vocabulary, analyzing sentence structures, and suggesting simplifications.
"""

import os
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# ReadEase NLP Modules
from modules.preprocessing import process_text, clean_text
from modules.readability import calculate_readability, classify_flesch_reading_ease
from modules.vocabulary import detect_complex_words, compute_vocabulary_stats, highlight_complex_words_html
from modules.sentence_analysis import analyze_sentences
from modules.pos_analysis import analyze_pos
from modules.simplifier import simplify_text, compare_simplification
from modules.ml_classifier import get_trained_classifier, predict_word_complexity
from modules.pdf_processor import extract_text_from_file
from modules.report_generator import generate_markdown_report

# Page configuration
st.set_page_config(
    page_title="ReadEase – Text Complexity Analyzer",
    page_icon="📖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load custom CSS
css_path = os.path.join(os.path.dirname(__file__), "assets", "style.css")
if os.path.exists(css_path):
    with open(css_path, "r", encoding="utf-8") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# Helper to load sample texts
SAMPLE_DIR = os.path.join(os.path.dirname(__file__), "sample_texts")

def load_sample(filename: str) -> str:
    path = os.path.join(SAMPLE_DIR, filename)
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return f.read().strip()
    return ""

# Initialize session state
if "input_text" not in st.session_state:
    st.session_state["input_text"] = load_sample("academic_sample.txt")

# Sidebar
with st.sidebar:
    st.markdown("## 📖 **ReadEase**")
    st.caption("NLP Text Complexity & Simplification Suite")
    st.divider()

    st.markdown("### ⚡ Quick Presets")
    col_p1, col_p2 = st.columns(2)
    with col_p1:
        if st.button("🔬 Academic", use_container_width=True):
            st.session_state["input_text"] = load_sample("academic_sample.txt")
            st.rerun()
    with col_p2:
        if st.button("📰 News Article", use_container_width=True):
            st.session_state["input_text"] = load_sample("news_sample.txt")
            st.rerun()

    col_p3, col_p4 = st.columns(2)
    with col_p3:
        if st.button("🌱 Elementary", use_container_width=True):
            st.session_state["input_text"] = load_sample("simple_sample.txt")
            st.rerun()
    with col_p4:
        if st.button("🧹 Clear", use_container_width=True):
            st.session_state["input_text"] = ""
            st.rerun()

    st.divider()

    st.markdown("### 📂 Upload Document")
    uploaded_file = st.file_uploader(
        "Upload a TXT or PDF file",
        type=["txt", "pdf"],
        help="Upload research paper, article, or assignment"
    )
    if uploaded_file is not None:
        extracted = extract_text_from_file(uploaded_file)
        if extracted and not extracted.startswith("Error"):
            st.session_state["input_text"] = extracted
            st.success(f"Loaded: {uploaded_file.name}")
        elif extracted:
            st.error(extracted)

    st.divider()
    st.markdown("### 🎓 NLP Viva Quick Reference")
    with st.expander("Formula: Flesch Reading Ease"):
        st.latex(r"206.835 - 1.015\left(\frac{W}{S}\right) - 84.6\left(\frac{Y}{W}\right)")
        st.caption("W = Words, S = Sentences, Y = Syllables. Higher score = easier reading.")
    with st.expander("Formula: Flesch-Kincaid Grade"):
        st.latex(r"0.39\left(\frac{W}{S}\right) + 11.8\left(\frac{Y}{W}\right) - 15.59")
        st.caption("Estimates the US school grade required for reading comprehension.")
    with st.expander("Formula: Gunning Fog Index"):
        st.latex(r"0.4 \left[ \left(\frac{W}{S}\right) + 100\left(\frac{\text{Complex } W}{W}\right) \right]")
        st.caption("Estimates the years of formal education required.")

# Header banner
st.markdown("""
<div class="readease-header">
    <div class="readease-title">📖 ReadEase – Text Complexity Analyzer</div>
    <div class="readease-tagline">Understand your text. Simplify your reading. Powered by Natural Language Processing.</div>
</div>
""", unsafe_allow_html=True)

# Input Section
input_text = st.text_area(
    "Enter or paste text to analyze:",
    value=st.session_state["input_text"],
    height=160,
    placeholder="Paste paragraph, essay, or research abstract here...",
    help="Enter at least 10 words for accurate statistical and linguistic analysis."
)

st.session_state["input_text"] = input_text

analyze_btn = st.button("🚀 Analyze Text Complexity", type="primary", use_container_width=False)

if not input_text or not input_text.strip():
    st.info("👆 Please paste or enter text above and click **Analyze Text Complexity** to view metrics.")
    st.stop()

# NLP Processing Pipeline
cleaned = clean_text(input_text)
processed = process_text(cleaned)
words = processed["words"]
sentences = processed["sentences"]

if len(words) < 5 or not sentences:
    st.warning("⚠️ Text is too short for reliable analysis. Please enter at least one complete sentence.")
    st.stop()

# 1. Readability
readability_res = calculate_readability(cleaned, words, sentences)
flesch_score = readability_res["flesch_reading_ease"]
fk_grade = readability_res["flesch_kincaid_grade"]
classification = readability_res["classification"]

# 2. Vocabulary & Complexity
complex_words = detect_complex_words(words)
vocab_stats = compute_vocabulary_stats(words)

# 3. Sentence Analysis
sentence_res = analyze_sentences(sentences)

# 4. POS Tagging
pos_res = analyze_pos(cleaned, doc=processed["doc"])

# 5. Simplification Comparison
simplification_res = compare_simplification(cleaned)

# --- KEY METRICS SUMMARY ROW ---
st.markdown("### 📊 Executive Overview")

col_m1, col_m2, col_m3, col_m4, col_m5 = st.columns(5)

with col_m1:
    st.markdown(f"""
    <div class="readease-card">
        <div class="metric-label">Flesch Reading Ease</div>
        <div class="metric-value" style="color: {classification['color']};">{flesch_score}</div>
        <div class="metric-sub" style="color: {classification['color']}; font-weight: 700;">{classification['level']}</div>
    </div>
    """, unsafe_allow_html=True)

with col_m2:
    st.markdown(f"""
    <div class="readease-card">
        <div class="metric-label">Flesch-Kincaid Grade</div>
        <div class="metric-value">{fk_grade}</div>
        <div class="metric-sub">{readability_res['grade_category'].split('(')[0]}</div>
    </div>
    """, unsafe_allow_html=True)

with col_m3:
    st.markdown(f"""
    <div class="readease-card">
        <div class="metric-label">Complex Words</div>
        <div class="metric-value" style="color: #F59E0B;">{len(complex_words)}</div>
        <div class="metric-sub">{round((len(complex_words)/max(1, len(words)))*100, 1)}% of vocabulary</div>
    </div>
    """, unsafe_allow_html=True)

with col_m4:
    st.markdown(f"""
    <div class="readease-card">
        <div class="metric-label">Total Word Count</div>
        <div class="metric-value">{processed['word_count']}</div>
        <div class="metric-sub">{processed['sentence_count']} sentences ({readability_res['avg_sentence_length']} avg)</div>
    </div>
    """, unsafe_allow_html=True)

with col_m5:
    st.markdown(f"""
    <div class="readease-card">
        <div class="metric-label">Estimated Reading Time</div>
        <div class="metric-value">{readability_res['reading_time_minutes']} <span style="font-size:1.1rem;">min</span></div>
        <div class="metric-sub">~{readability_res['speaking_time_minutes']} min speaking</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# TABS FOR ORGANIZED EXPLORATION
tab_scores, tab_vocab, tab_sentences, tab_pos, tab_simplify, tab_ml, tab_export = st.tabs([
    "📈 Readability Scores",
    "🔍 Complex Vocabulary",
    "📝 Sentence Structure",
    "🏷️ Parts of Speech",
    "✨ Text Simplifier",
    "🤖 ML Classifier (Viva Demo)",
    "📥 Export Report"
])

# ----------------- TAB 1: READABILITY SCORES -----------------
with tab_scores:
    st.markdown("#### Multi-Metric Readability Suite")
    st.caption("Evaluates text difficulty across 5 recognized mathematical readability standards.")

    col_r1, col_r2 = st.columns([1, 1])

    with col_r1:
        # Gauge chart for Flesch Reading Ease
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=max(0, flesch_score),
            domain={'x': [0, 1], 'y': [0, 1]},
            title={'text': "Flesch Reading Ease (0-100)", 'font': {'size': 18, 'color': '#FFFFFF'}},
            number={'font': {'size': 44, 'color': classification['color']}},
            gauge={
                'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "#94A3B8"},
                'bar': {'color': classification['color'], 'thickness': 0.25},
                'bgcolor': "#1E293B",
                'borderwidth': 2,
                'bordercolor': "#334155",
                'steps': [
                    {'range': [0, 30], 'color': 'rgba(239, 68, 68, 0.25)'},      # Very Difficult
                    {'range': [30, 50], 'color': 'rgba(249, 115, 22, 0.25)'},    # Difficult
                    {'range': [50, 60], 'color': 'rgba(245, 158, 11, 0.25)'},    # Fairly Difficult
                    {'range': [60, 70], 'color': 'rgba(59, 130, 246, 0.25)'},    # Standard
                    {'range': [70, 90], 'color': 'rgba(52, 211, 153, 0.25)'},    # Easy
                    {'range': [90, 100], 'color': 'rgba(16, 185, 129, 0.3)'}     # Very Easy
                ]
            }
        ))
        fig_gauge.update_layout(
            paper_bgcolor="#1E293B",
            plot_bgcolor="#1E293B",
            height=300,
            margin=dict(l=20, r=20, t=40, b=20)
        )
        st.plotly_chart(fig_gauge, use_container_width=True)

        st.markdown(f"""
        <div class="edu-callout">
            <strong>Target Audience:</strong> {classification['audience']}<br>
            <strong>Recommended Level:</strong> {classification['grade']}
        </div>
        """, unsafe_allow_html=True)

    with col_r2:
        # Comparison bar chart of other grade-level formulas
        metrics_df = pd.DataFrame([
            {"Formula": "Flesch-Kincaid", "Grade Level": readability_res["flesch_kincaid_grade"]},
            {"Formula": "Gunning Fog", "Grade Level": readability_res["gunning_fog"]},
            {"Formula": "Coleman-Liau", "Grade Level": readability_res["coleman_liau"]},
            {"Formula": "Automated Readability (ARI)", "Grade Level": readability_res["ari"]}
        ])

        fig_grades = px.bar(
            metrics_df,
            x="Formula",
            y="Grade Level",
            color="Grade Level",
            color_continuous_scale="Viridis",
            title="Grade Level Metrics Comparison",
            text="Grade Level"
        )
        fig_grades.update_traces(textposition='outside')
        fig_grades.update_layout(
            paper_bgcolor="#1E293B",
            plot_bgcolor="#1E293B",
            font_color="#FFFFFF",
            height=300,
            margin=dict(l=20, r=20, t=40, b=20),
            coloraxis_showscale=False
        )
        st.plotly_chart(fig_grades, use_container_width=True)

        st.markdown("""
        <div class="edu-callout">
            <strong>Formula Reference:</strong> Grade levels 1–8 represent Primary/Middle school, 
            9–12 represent High School, and 13+ represent College/Professional writing.
        </div>
        """, unsafe_allow_html=True)

# ----------------- TAB 2: COMPLEX VOCABULARY -----------------
with tab_vocab:
    st.markdown("#### Complex Vocabulary Detection & Highlighting")
    st.caption("Identifies multi-syllabic, uncommon words using Zipf lexical frequency & syllable counts.")

    st.markdown("##### 🎨 Interactive Word Highlight")
    st.markdown(
        "<span style='color:#EF4444; font-weight:700;'>■ Red:</span> High Difficulty &nbsp;&nbsp;|&nbsp;&nbsp; "
        "<span style='color:#F59E0B; font-weight:700;'>■ Amber:</span> Moderate Difficulty &nbsp;&nbsp;|&nbsp;&nbsp; "
        "<span style='color:#3B82F6; font-weight:700;'>■ Blue:</span> Lower Difficulty (Hover over words to see syllables & suggested alternatives)",
        unsafe_allow_html=True
    )
    
    highlighted_html = highlight_complex_words_html(cleaned, complex_words)
    st.markdown(highlighted_html, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(f"##### 📋 Detected Difficult Words ({len(complex_words)} identified)")

    if complex_words:
        display_vocab = []
        for w in complex_words:
            display_vocab.append({
                "Word": w["word"],
                "Severity": w["severity"],
                "Syllables": w["syllables"],
                "Zipf Frequency": w["frequency"],
                "Suggested Simpler Alternative": w["alternative"],
                "Meaning / Context": w["meaning"]
            })
        df_vocab = pd.DataFrame(display_vocab)
        st.dataframe(df_vocab, use_container_width=True, hide_index=True)
    else:
        st.success("🎉 No complex or rare vocabulary matched the difficulty threshold! The vocabulary is simple and accessible.")

    # Vocabulary Stats
    st.divider()
    col_vs1, col_vs2, col_vs3 = st.columns(3)
    with col_vs1:
        st.metric("Unique Words", vocab_stats["unique_words"])
    with col_vs2:
        st.metric("Lexical Diversity (TTR)", f"{vocab_stats['lexical_diversity_ttr']}%", help="Type-Token Ratio")
    with col_vs3:
        st.metric("Average Word Length", f"{vocab_stats['avg_word_length']} chars")

# ----------------- TAB 3: SENTENCE ANALYSIS -----------------
with tab_sentences:
    st.markdown("#### Sentence Length & Clarity Structure")
    st.caption("Examines sentence verbosity, run-on structures, and flags sentences needing simplification.")

    col_s1, col_s2, col_s3, col_s4 = st.columns(4)
    with col_s1:
        st.metric("Total Sentences", sentence_res["total_sentences"])
    with col_s2:
        st.metric("Avg Sentence Length", f"{sentence_res['avg_length']} words")
    with col_s3:
        st.metric("Longest Sentence", f"{sentence_res['max_length']} words")
    with col_s4:
        st.metric(
            "Needs Simplification", 
            sentence_res["needs_simplification_count"],
            help="Sentences exceeding 25 words that increase cognitive reading load."
        )

    # Distribution Chart
    dist_data = [
        {"Category": cat, "Count": count}
        for cat, count in sentence_res["distribution"].items()
    ]
    dist_df = pd.DataFrame(dist_data)
    fig_dist = px.bar(
        dist_df,
        x="Category",
        y="Count",
        color="Category",
        color_discrete_map={
            "Short": "#10B981",
            "Medium": "#3B82F6",
            "Long": "#F59E0B",
            "Very Long": "#EF4444"
        },
        title="Sentence Length Distribution"
    )
    fig_dist.update_layout(
        paper_bgcolor="#1E293B",
        plot_bgcolor="#1E293B",
        font_color="#FFFFFF",
        height=280,
        margin=dict(l=20, r=20, t=40, b=20)
    )
    st.plotly_chart(fig_dist, use_container_width=True)

    st.markdown("##### 📑 Sentence by Sentence Breakdown")
    sent_table = pd.DataFrame([
        {
            "Sentence #": s["Sentence #"],
            "Sentence": s["Text"],
            "Words": s["Word Count"],
            "Clarity Category": s["Category"],
            "Recommendation": s["Recommendation"]
        }
        for s in sentence_res["sentences_data"]
    ])
    st.dataframe(sent_table, use_container_width=True, hide_index=True)

# ----------------- TAB 4: POS ANALYSIS -----------------
with tab_pos:
    st.markdown("#### Part-of-Speech (POS) Grammatical Analysis")
    st.caption("Analyzes grammatical composition, nominal density (noun-to-verb ratio), and descriptive intensity.")

    col_pos1, col_pos2 = st.columns([1, 1])

    with col_pos1:
        # Donut chart of POS distribution
        pos_df = pd.DataFrame(pos_res["pos_table"])
        fig_pos = px.pie(
            pos_df,
            names="Part of Speech",
            values="Count",
            hole=0.45,
            title="Grammatical Category Breakdown"
        )
        fig_pos.update_layout(
            paper_bgcolor="#1E293B",
            plot_bgcolor="#1E293B",
            font_color="#FFFFFF",
            height=320,
            margin=dict(l=20, r=20, t=40, b=20)
        )
        st.plotly_chart(fig_pos, use_container_width=True)

    with col_pos2:
        st.markdown("##### Grammatical Indicators")
        st.markdown(f"""
        <div class="readease-card" style="margin-bottom:12px;">
            <div class="metric-label">Nominal Density (Nouns / Verbs)</div>
            <div class="metric-value">{pos_res['nominal_ratio']}</div>
            <div class="metric-sub">
                {'⚠️ High nominal density indicates heavy academic nominalization.' if pos_res['nominal_ratio'] > 2.0 else '✅ Balanced noun-to-verb structure.'}
            </div>
        </div>
        <div class="readease-card">
            <div class="metric-label">Descriptive Modifier Ratio (Adj + Adv)</div>
            <div class="metric-value">{pos_res['descriptive_ratio']}%</div>
            <div class="metric-sub">Percentage of descriptive content modifiers.</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("##### 🏷️ POS Frequency Table")
    st.dataframe(pos_df, use_container_width=True, hide_index=True)

# ----------------- TAB 5: TEXT SIMPLIFIER -----------------
with tab_simplify:
    st.markdown("#### Context-Preserving Text Simplification")
    st.caption("Replaces dense academic vocabulary with simpler alternatives and tracks readability score improvements.")

    col_sim1, col_sim2, col_sim3 = st.columns(3)
    with col_sim1:
        st.metric(
            "Flesch Score Gain",
            f"{simplification_res['flesch_after']} (+{simplification_res['flesch_diff']})",
            delta=f"{simplification_res['flesch_diff']} pts" if simplification_res['flesch_diff'] != 0 else None
        )
    with col_sim2:
        st.metric(
            "Grade Level Reduction",
            f"Grade {simplification_res['grade_after']}",
            delta=f"-{simplification_res['grade_diff']} grades" if simplification_res['grade_diff'] != 0 else None,
            delta_color="inverse"
        )
    with col_sim3:
        st.metric("Words Replaced", simplification_res["replacement_count"])

    col_comp1, col_comp2 = st.columns(2)
    with col_comp1:
        st.markdown("**Original Text:**")
        st.markdown(f"""
        <div class="text-box" style="border-left: 4px solid #EF4444;">
            {cleaned}
        </div>
        """, unsafe_allow_html=True)

    with col_comp2:
        st.markdown("**Simplified Text:**")
        st.markdown(f"""
        <div class="text-box" style="border-left: 4px solid #10B981;">
            {simplification_res['simplified_text']}
        </div>
        """, unsafe_allow_html=True)

    if simplification_res["replacements"]:
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("##### 🔄 Applied Word Substitutions")
        rep_df = pd.DataFrame(simplification_res["replacements"])
        st.dataframe(rep_df, use_container_width=True, hide_index=True)
    else:
        st.info("No words required replacement from the simplification dictionary.")

# ----------------- TAB 6: ML CLASSIFIER (VIVA DEMO) -----------------
with tab_ml:
    st.markdown("#### Machine Learning Difficult Word Classifier")
    st.caption("Supervised Random Forest Classifier trained on engineered linguistic features (Length, Syllables, Frequency, Vowel Ratio).")

    clf, eval_metrics = get_trained_classifier()

    # Evaluation metrics
    col_ml1, col_ml2, col_ml3, col_ml4 = st.columns(4)
    with col_ml1:
        st.metric("Model Accuracy", f"{eval_metrics['accuracy']}%")
    with col_ml2:
        st.metric("Precision", f"{eval_metrics['precision']}%")
    with col_ml3:
        st.metric("Recall", f"{eval_metrics['recall']}%")
    with col_ml4:
        st.metric("F1-Score", f"{eval_metrics['f1_score']}%")

    st.markdown("<br>", unsafe_allow_html=True)

    col_demo, col_feat = st.columns([1, 1])

    with col_demo:
        st.markdown("##### 🧪 Real-Time ML Prediction Test")
        test_word = st.text_input("Enter any word to classify:", value="ubiquitous")
        if test_word:
            pred_res = predict_word_complexity(test_word)
            badge_c = "#EF4444" if pred_res["prediction"] == "Complex" else "#10B981"
            st.markdown(f"""
            <div class="readease-card" style="border-left: 4px solid {badge_c};">
                <h4>Word: <code>{pred_res['word']}</code></h4>
                <p>Prediction: <strong style="color: {badge_c}; font-size:1.3rem;">{pred_res['prediction']}</strong></p>
                <p>Confidence: <strong>{pred_res['confidence']}%</strong></p>
                <p>Probabilities: Simple: {pred_res['prob_simple']}% | Complex: {pred_res['prob_complex']}%</p>
            </div>
            """, unsafe_allow_html=True)
            st.json(pred_res["features"])

    with col_feat:
        st.markdown("##### 📊 Feature Importance Ranking")
        feat_df = pd.DataFrame({
            "Feature": eval_metrics["feature_names"],
            "Importance (%)": eval_metrics["feature_importances"]
        }).sort_values("Importance (%)", ascending=True)

        fig_feat = px.bar(
            feat_df,
            x="Importance (%)",
            y="Feature",
            orientation="h",
            color="Importance (%)",
            color_continuous_scale="Purples"
        )
        fig_feat.update_layout(
            paper_bgcolor="#1E293B",
            plot_bgcolor="#1E293B",
            font_color="#FFFFFF",
            height=280,
            margin=dict(l=20, r=20, t=20, b=20),
            coloraxis_showscale=False
        )
        st.plotly_chart(fig_feat, use_container_width=True)

# ----------------- TAB 7: EXPORT REPORT -----------------
with tab_export:
    st.markdown("#### Downloadable Project & Analysis Report")
    st.caption("Export a clean academic markdown summary of this text analysis for presentation or documentation.")

    full_analysis = {
        "readability": readability_res,
        "vocabulary": {"complex_words": complex_words},
        "sentence_analysis": sentence_res,
        "pos": pos_res,
        "simplification": simplification_res
    }

    report_content = generate_markdown_report(full_analysis)

    st.download_button(
        label="📥 Download Analysis Report (.md)",
        data=report_content,
        file_name="ReadEase_Analysis_Report.md",
        mime="text/markdown",
        type="primary"
    )

    with st.expander("👁️ Preview Report Markdown"):
        st.markdown(report_content)
