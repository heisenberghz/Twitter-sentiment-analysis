import streamlit as st
import joblib
import re
import pandas as pd
import plotly.express as px

# 1. Load the Model and Vectorizer
@st.cache_resource
def load_models():
    model = joblib.load('sentiment_model.pkl')
    vec = joblib.load('vectorizer.pkl')
    return model, vec

model, vectorizer = load_models()

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'@[A-Za-z0-9_]+', '', text) 
    text = re.sub(r'https?://[A-Za-z0-9./]+', '', text)
    text = re.sub(r'[^a-zA-z\s]', '', text)
    return text

# --- UI SETUP ---
st.set_page_config(page_title="AI Sentiment Analyzer", layout="centered")
st.title("🧠 Super Brain Sentiment AI")
st.write("Trained on **500,000 tweets** using a **Random Forest** algorithm.")

# --- MAIN ANALYSIS AREA ---
st.divider()
user_input = st.text_area("✍️ Enter your text here:", placeholder="Type something like 'I love this project!' or 'This is quite disappointing...'")

if user_input:
    # Process
    cleaned = clean_text(user_input)
    vec_input = vectorizer.transform([cleaned])
    
    # Get Prediction and Probabilities
    prediction = model.predict(vec_input)[0]
    probs = model.predict_proba(vec_input)[0] # [Negative%, Positive%]
    
    label = "POSITIVE 😊" if prediction == 1 else "NEGATIVE 😞"
    confidence = max(probs) * 100
    
    # --- DISPLAY METRICS ---
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Detected Sentiment", label)
    with col2:
        st.metric("Confidence Score", f"{confidence:.1f}%")

    # --- VISUAL CONFIDENCE METER ---
    # We create a bar chart to show the internal "battle" between pos/neg
    chart_data = pd.DataFrame({
        'Sentiment': ['Negative', 'Positive'],
        'Confidence': probs
    })
    
    fig = px.bar(
        chart_data, 
        x='Confidence', 
        y='Sentiment', 
        orientation='h',
        color='Sentiment',
        color_discrete_map={'Positive':'#2ecc71', 'Negative':'#e74c3c'},
        range_x=[0, 1]
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Interpretation text
    if confidence < 60:
        st.warning("⚠️ **Low Certainty:** The model is struggling because the text contains conflicting emotions.")
    else:
        st.success(f"✅ **High Certainty:** The model is very confident this text is {label.lower()}.")

st.divider()
st.sidebar.markdown("### 📊 Model Stats")
st.sidebar.write("- **Accuracy:** 75.54%")
st.sidebar.write("- **Algorithm:** Random Forest")
st.sidebar.write("- **Trees:** 100")