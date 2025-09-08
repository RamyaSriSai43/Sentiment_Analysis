# app.py

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

from utils import (
    load_tf_model, load_tfidf_xgb,
    predict_tfidf, predict_transformer,
    batch_predict_transformer, batch_predict_tfidf
)

# ------------------------------
# PAGE CONFIG
# ------------------------------
st.set_page_config(
    page_title="Sentiment Analysis App",
    page_icon="💬",
    layout="wide"
)

# ------------------------------
# LOAD MODELS
# ------------------------------
@st.cache_resource
def load_models():
    tf_model = load_tf_model()
    tfidf_vectorizer, xgb_model = load_tfidf_xgb()
    return tf_model, tfidf_vectorizer, xgb_model

tf_model, tfidf_vectorizer, xgb_model = load_models()

# Check if TF-IDF/XGBoost is available
tfidf_available = tfidf_vectorizer is not None and xgb_model is not None

# ------------------------------
# HEADER
# ------------------------------
st.markdown(
    """
    <div style="
        text-align: center; 
        padding: 20px; 
        border-radius: 15px; 
        background: linear-gradient(135deg, #0f2027, #203a43, #2c5364);
        color: white; 
        font-size: 36px; 
        font-weight: bold; 
        box-shadow: 0 4px 15px rgba(0,0,0,0.3);
    ">
        💬 Advanced Sentiment Analysis Dashboard
    </div>
    """,
    unsafe_allow_html=True
)
st.write("")

# ------------------------------
# SIDEBAR
# ------------------------------
st.sidebar.markdown(
    """
    <div style="
        padding: 10px; 
        border-radius: 10px; 
        background-color: #f0f2f6; 
        border: 1px solid #ddd;
    ">
        <h4>⚙️ Settings</h4>
    </div>
    """, 
    unsafe_allow_html=True
)

mode = st.sidebar.radio("Choose Mode", ["Single Text", "Batch Upload"])
model_options = ["Transformer"]
if tfidf_available:
    model_options.append("TF-IDF + XGBoost")
model_choice = st.sidebar.selectbox("Select Model", model_options)

# ------------------------------
# DASHBOARD STYLE PLOTS
# ------------------------------
def plot_probabilities_dashboard(probas):
    fig, ax = plt.subplots(figsize=(7,4))
    sentiments = list(probas.keys())
    values = list(probas.values())

    # Color mapping
    colors = {"Negative":"#FF6B6B", "Neutral":"#FFA94D", "Positive":"#51CF66"}
    bar_colors = [colors[s] for s in sentiments]

    bars = ax.bar(sentiments, values, color=bar_colors, edgecolor="black", linewidth=1.5, zorder=3)

    # Rounded-top effect
    for bar in bars:
        height = bar.get_height()
        ax.plot([bar.get_x(), bar.get_x() + bar.get_width()], [height, height],
                color=bar.get_facecolor(), linewidth=8, solid_capstyle='round', zorder=4)

    # Styling
    ax.set_title("Sentiment Probability Distribution", fontsize=16, fontweight="bold")
    ax.set_xlabel("Sentiment", fontsize=12)
    ax.set_ylabel("Probability", fontsize=12)
    ax.set_ylim(0, 1.1)
    ax.grid(axis='y', linestyle='--', alpha=0.5, zorder=0)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # Annotate values
    for i, v in enumerate(values):
        ax.text(i, v + 0.03, f"{v:.2f}", ha="center", fontsize=12, fontweight="bold", zorder=5)

    return fig

def plot_distribution_dashboard(labels, title="Sentiment Distribution"):
    counts = pd.Series(labels).value_counts()
    fig, ax = plt.subplots(figsize=(7,4))
    sentiments = counts.index
    values = counts.values

    colors = {"Negative":"#FF6B6B", "Neutral":"#FFA94D", "Positive":"#51CF66"}
    bar_colors = [colors[s] for s in sentiments]

    bars = ax.bar(sentiments, values, color=bar_colors, edgecolor="black", linewidth=1.5, zorder=3)

    # Rounded-top effect
    for bar in bars:
        height = bar.get_height()
        ax.plot([bar.get_x(), bar.get_x() + bar.get_width()], [height, height],
                color=bar.get_facecolor(), linewidth=8, solid_capstyle='round', zorder=4)

    # Styling
    ax.set_title(title, fontsize=16, fontweight="bold")
    ax.set_xlabel("Sentiment", fontsize=12)
    ax.set_ylabel("Count", fontsize=12)
    ax.grid(axis='y', linestyle='--', alpha=0.5, zorder=0)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # Annotate values
    for i, v in enumerate(values):
        ax.text(i, v + 0.2, str(v), ha="center", fontsize=12, fontweight="bold", zorder=5)

    return fig

# ------------------------------
# SINGLE TEXT PREDICTION
# ------------------------------
if mode == "Single Text":
    st.subheader("🔍 Enter your text")
    user_input = st.text_area("Type a review, feedback, or message here:")

    if st.button("Analyze Sentiment"):
        if user_input.strip():
            if model_choice == "Transformer":
                prediction, probas = predict_transformer(user_input, tf_model)
            else:
                prediction, probas = predict_tfidf(user_input, tfidf_vectorizer, xgb_model)

            st.success(f"**Predicted Sentiment:** {prediction}")
            fig = plot_probabilities_dashboard(probas)
            st.pyplot(fig)

# ------------------------------
# BATCH PREDICTION
# ------------------------------
elif mode == "Batch Upload":
    st.subheader("📂 Upload CSV file")
    uploaded_file = st.file_uploader("Upload a CSV file with a 'text' column", type=["csv"])

    if uploaded_file:
        df = pd.read_csv(uploaded_file)

        if "text" not in df.columns:
            st.error("CSV must have a 'text' column.")
        else:
            st.write("Preview of uploaded data:", df.head())

            if model_choice == "Transformer":
                results = batch_predict_transformer(df["text"], tf_model)
            else:
                results = batch_predict_tfidf(df["text"], tfidf_vectorizer, xgb_model)

            df["Predicted Sentiment"] = results
            st.write("### 📊 Predictions")
            st.dataframe(df)

            # Sentiment distribution
            st.write("### 🔎 Sentiment Distribution")
            fig = plot_distribution_dashboard(df["Predicted Sentiment"])
            st.pyplot(fig)

            # Download option
            csv = df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="📥 Download Predictions",
                data=csv,
                file_name="sentiment_predictions.csv",
                mime="text/csv",
                use_container_width=True
            )

# ------------------------------
# FOOTER
# ------------------------------
st.markdown(
    """
    <hr>
    <div style="text-align: center; font-size: 14px; color: gray;">
        🚀 Built with ❤️ using Streamlit | Impress your recruiters with AI-powered insights
    </div>
    """,
    unsafe_allow_html=True
)
