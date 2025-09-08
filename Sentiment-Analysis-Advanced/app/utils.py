# utils.py

import pandas as pd
import numpy as np
from transformers import pipeline

# ------------------------------
# LOAD MODELS
# ------------------------------

def load_tf_model():
    """
    Load Hugging Face sentiment-analysis pipeline (DistilBERT)
    """
    try:
        sentiment_model = pipeline("sentiment-analysis")
        return sentiment_model
    except Exception as e:
        raise RuntimeError(f"Failed to load Hugging Face Transformer model: {e}")


def load_tfidf_xgb(tfidf_path="models/tfidf_vectorizer.pkl", xgb_path="models/xgb_model.pkl"):
    """
    Load TF-IDF vectorizer and XGBoost model
    """
    try:
        import joblib
        tfidf_vectorizer = joblib.load(tfidf_path)
        xgb_model = joblib.load(xgb_path)
        return tfidf_vectorizer, xgb_model
    except Exception:
        return None, None


# ------------------------------
# PREDICTION FUNCTIONS
# ------------------------------

def predict_transformer(text, model):
    """
    Predict sentiment using Hugging Face Transformer
    Returns predicted label and probability dictionary
    """
    result = model(text)[0]  # result is dict: {'label': 'POSITIVE', 'score': 0.99}
    label_map = {"NEGATIVE": "Negative", "POSITIVE": "Positive"}
    prediction = label_map.get(result['label'], "Neutral")

    prob_dict = {
        "Negative": result['score'] if result['label'] == "NEGATIVE" else 1 - result['score'],
        "Neutral": 0.0,
        "Positive": result['score'] if result['label'] == "POSITIVE" else 1 - result['score']
    }
    return prediction, prob_dict


def batch_predict_transformer(text_series, model):
    """
    Predict sentiments for pandas Series of texts using Hugging Face Transformer
    """
    predictions = []
    for text in text_series:
        pred, _ = predict_transformer(text, model)
        predictions.append(pred)
    return predictions


def predict_tfidf(text, vectorizer, xgb_model):
    """
    Predict sentiment using TF-IDF + XGBoost
    """
    if vectorizer is None or xgb_model is None:
        return predict_transformer(text, load_tf_model())

    X = vectorizer.transform([text])
    probas = xgb_model.predict_proba(X)[0]
    sentiment_labels = ["Negative", "Neutral", "Positive"]
    prob_dict = {sentiment_labels[i]: float(probas[i]) for i in range(len(sentiment_labels))}
    prediction = sentiment_labels[np.argmax(probas)]
    return prediction, prob_dict


def batch_predict_tfidf(text_series, vectorizer, xgb_model):
    if vectorizer is None or xgb_model is None:
        return batch_predict_transformer(text_series, load_tf_model())

    X = vectorizer.transform(text_series)
    preds = xgb_model.predict(X)
    sentiment_labels = ["Negative", "Neutral", "Positive"]
    predictions = [sentiment_labels[p] if isinstance(p, int) else p for p in preds]
    return predictions
