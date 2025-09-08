
# Sentiment-Analysis-Advanced

An upgraded, deployment-ready Sentiment Analysis project with:
- Transformer-based sentiment pipeline (robust on unseen data)
- Classic TF-IDF + XGBoost model (fast, lightweight)
- Streamlit app with single and batch predictions, confidence scores, and visualizations

## Quick start (local)

1. Clone repo and place any existing `tfidf_vectorizer.pkl` and `model_xgb.pkl` inside `models/`.
2. Create a virtual environment and install dependencies:
```bash
python -m venv venv
source venv/bin/activate    # on Windows: venv\\Scripts\\activate
pip install -r requirements.txt
```
3. Run the Streamlit app:
```bash
cd app
streamlit run app.py
```

## Notes on robustness
- The **Transformer** model uses a pretrained HuggingFace pipeline and generalizes well to unseen text (slang, short texts, tweets).
- If you supply your own fine-tuned transformer model in `models/transformer_model/` you can update `utils._load_transformer_pipeline` to load it locally.
