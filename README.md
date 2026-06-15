# Twitter Sentiment Analyzer (Streamlit)

A Streamlit app that detects **positive/negative sentiment** in tweets using a pre-trained **TF-IDF + Random Forest** model.

## Features
- Clean text (remove mentions, links, and special characters)
- Predict sentiment
- Show confidence score and a simple probability bar chart

## Tech stack
- Streamlit
- scikit-learn (model/vectorizer)
- pandas + plotly

## Project layout
- `app.py` — Streamlit UI + inference
- `sentiment_model.pkl` — trained model (ignored in GitHub)
- `vectorizer.pkl` — trained TF-IDF vectorizer (ignored in GitHub)
- `code.ipynb` — training notebook (generates the `.pkl` files locally)

## Important: artifacts are not committed
This repo intentionally ignores:
- `sentiment_model.pkl`
- `vectorizer.pkl`
- large CSV datasets used for training

These files are generated locally from `code.ipynb` and should be placed in the **repo root** (same directory as `app.py`).

## Local setup

### 1) Create & activate a virtual environment
```bash
python -m venv .venv
```

Windows (PowerShell):
```bash
.venv\Scripts\Activate.ps1
```

### 2) Install dependencies
```bash
pip install -r requirements.txt
```

### 3) Generate model artifacts (run notebook)
Run `code.ipynb` in your environment. It saves:
- `sentiment_model.pkl`
- `vectorizer.pkl`

into the **repo root** (same folder as `app.py`).

> Note: The notebook expects `training.1600000.processed.noemoticon.csv` to be available locally.

### 4) Run the Streamlit app
```bash
streamlit run app.py
```

## Model inputs
- Enter any English text/tweet in the UI.
- Output:
  - Detected sentiment: `POSITIVE 😊` or `NEGATIVE 😞`
  - Confidence score (%)

## Troubleshooting
- If the app fails with missing `sentiment_model.pkl` / `vectorizer.pkl`:
  - regenerate them using `code.ipynb`
  - confirm both files are in the **same directory as `app.py`**
