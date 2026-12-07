"""Streamlit app for sentiment analysis prediction."""

from __future__ import annotations

import json
import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.pkl"
VECTORIZER_PATH = BASE_DIR / "vectorizer.pkl"
METRICS_PATH = BASE_DIR / "assets" / "training_metrics.json"
CONFUSION_MATRIX_PATH = BASE_DIR / "assets" / "confusion_matrix.csv"
CLASSIFICATION_REPORT_PATH = BASE_DIR / "assets" / "classification_report.csv"


def clean_text(text: str, mode: str = "basic") -> str:
    """Apply the same text cleaning used during model training."""
    text = str(text).lower()

    contractions = {
        "can't": "can not",
        "won't": "will not",
        "n't": " not",
        "'re": " are",
        "'s": " is",
        "'d": " would",
        "'ll": " will",
        "'t": " not",
        "'ve": " have",
        "'m": " am",
    }
    for old, new in contractions.items():
        text = text.replace(old, new)

    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    if mode == "compact":
        tokens = [
            word
            for word in text.split()
            if len(word) > 2 or word in {"no", "not"}
        ]
        text = " ".join(tokens)

    return text if text else "empty review"


@st.cache_resource
def load_artifacts():
    """Load model, vectorizer, and metrics only once."""
    if not MODEL_PATH.exists() or not VECTORIZER_PATH.exists():
        raise FileNotFoundError(
            "Model files are missing. Run `python train_model.py` first."
        )

    with MODEL_PATH.open("rb") as model_file:
        model = pickle.load(model_file)

    with VECTORIZER_PATH.open("rb") as vectorizer_file:
        vectorizer = pickle.load(vectorizer_file)

    metrics = {}
    if METRICS_PATH.exists():
        with METRICS_PATH.open("r", encoding="utf-8") as metrics_file:
            metrics = json.load(metrics_file)

    return model, vectorizer, metrics


def predict_sentiment(text: str, model, vectorizer, preprocessing_mode: str) -> dict:
    """Predict sentiment label and confidence score."""
    cleaned_text = clean_text(text, preprocessing_mode)
    features = vectorizer.transform([cleaned_text])
    probabilities = model.predict_proba(features)[0]
    best_index = int(np.argmax(probabilities))
    predicted_label = int(model.classes_[best_index])
    confidence = float(probabilities[best_index])

    return {
        "label": "Positive" if predicted_label == 1 else "Negative",
        "confidence": confidence,
        "cleaned_text": cleaned_text,
    }


def load_evaluation_tables() -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    """Load saved evaluation tables for the app dashboard."""
    confusion_df = None
    report_df = None

    if CONFUSION_MATRIX_PATH.exists():
        confusion_df = pd.read_csv(CONFUSION_MATRIX_PATH, index_col=0)

    if CLASSIFICATION_REPORT_PATH.exists():
        report_df = pd.read_csv(CLASSIFICATION_REPORT_PATH, index_col=0)

    return confusion_df, report_df


def add_custom_css() -> None:
    """Add light styling for a clean internship-ready UI."""
    st.markdown(
        """
        <style>
            .stApp {
                background: #f7f9fc;
                color: #172033;
            }
            .block-container {
                max-width: 980px;
                padding-top: 2rem;
                padding-bottom: 3rem;
            }
            .main-title {
                font-size: 2.4rem;
                font-weight: 750;
                margin-bottom: 0.3rem;
                color: #172033;
            }
            .subtitle {
                font-size: 1rem;
                line-height: 1.6;
                color: #4b5875;
                margin-bottom: 1.4rem;
            }
            .result-card {
                border-radius: 8px;
                background: #ffffff;
                border: 1px solid #e3e8f2;
                padding: 1.1rem 1.25rem;
                margin-top: 1.1rem;
                box-shadow: 0 10px 30px rgba(20, 31, 55, 0.08);
            }
            .result-card.positive {
                border-left: 6px solid #1b9c65;
            }
            .result-card.negative {
                border-left: 6px solid #d64545;
            }
            .result-label {
                font-size: 1.45rem;
                font-weight: 750;
                margin-bottom: 0.25rem;
            }
            .result-caption {
                color: #55627a;
                font-size: 0.95rem;
            }
            div[data-testid="stMetricValue"] {
                font-size: 1.55rem;
            }
            section[data-testid="stSidebar"] {
                background: #ffffff;
                border-right: 1px solid #e3e8f2;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    """Render the Streamlit app."""
    st.set_page_config(
        page_title="Sentiment Analysis Project",
        layout="centered",
    )
    add_custom_css()

    try:
        model, vectorizer, metrics = load_artifacts()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()

    preprocessing_mode = metrics.get("preprocessing_mode", "basic")
    dataset_rows = metrics.get("dataset_rows", "3,000")
    accuracy_percent = metrics.get("accuracy_percent")

    with st.sidebar:
        st.header("Project Details")
        st.subheader("Technologies Used")
        st.write("Python 3")
        st.write("Streamlit")
        st.write("Pandas, NumPy")
        st.write("Scikit-learn")
        st.write("Pickle")

        st.subheader("ML Model")
        st.write("Logistic Regression")
        st.write("TF-IDF Vectorizer")

        st.subheader("Dataset Information")
        st.write("UCI Sentiment Labelled Sentences")
        st.write(f"Rows used: {dataset_rows}")
        st.write("Labels: Positive and Negative")

    st.markdown(
        '<div class="main-title">Sentiment Analysis Project</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        <div class="subtitle">
        A simple machine learning app that predicts whether a review is positive
        or negative using text preprocessing, TF-IDF features, and Logistic
        Regression.
        </div>
        """,
        unsafe_allow_html=True,
    )

    user_text = st.text_area(
        "Enter a review or sentence",
        height=150,
        placeholder="Example: The movie was excellent and the acting was amazing.",
    )

    predict_button = st.button(
        "Predict Sentiment",
        type="primary",
        use_container_width=True,
    )

    if predict_button:
        if not user_text.strip():
            st.warning("Please enter some text before clicking Predict.")
        else:
            result = predict_sentiment(user_text, model, vectorizer, preprocessing_mode)
            label = result["label"]
            confidence_percent = result["confidence"] * 100
            card_class = "positive" if label == "Positive" else "negative"

            st.markdown(
                f"""
                <div class="result-card {card_class}">
                    <div class="result-label">{label}</div>
                    <div class="result-caption">
                        Confidence: {confidence_percent:.2f}%
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.progress(min(max(result["confidence"], 0.0), 1.0))

    st.divider()
    st.subheader("Model Performance")

    metric_columns = st.columns(3)
    with metric_columns[0]:
        if accuracy_percent is not None:
            st.metric("Accuracy", f"{accuracy_percent:.2f}%")
        else:
            st.metric("Accuracy", "Available after training")
    with metric_columns[1]:
        st.metric("Model", "Logistic Regression")
    with metric_columns[2]:
        st.metric("Features", "TF-IDF")

    confusion_df, report_df = load_evaluation_tables()
    with st.expander("View Confusion Matrix and Classification Report"):
        if confusion_df is not None:
            st.write("Confusion Matrix")
            st.dataframe(confusion_df, use_container_width=True)
        if report_df is not None:
            st.write("Classification Report")
            st.dataframe(report_df.round(3), use_container_width=True)


if __name__ == "__main__":
    main()
