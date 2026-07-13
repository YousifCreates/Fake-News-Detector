import streamlit as st
from helper import load_model, predict_news, get_word_count

st.set_page_config(page_title="Fake News Detector", page_icon="📰", layout="centered")

# --- Navy Blue Theme ---
st.markdown("""
    <style>
    .stApp {
        background-color: #0a1a35;
        color: #e6ecf5;
    }
    h1, h2, h3 {
        color: #4fc3f7;
    }
    .stTextInput input, .stTextArea textarea {
        background-color: #12264d;
        color: #e6ecf5;
        border: 1px solid #1e3a63;
        border-radius: 8px;
    }
    .stButton button {
        background-color: #1565c0;
        color: white;
        border-radius: 8px;
        border: none;
        padding: 0.5rem 1.5rem;
        font-weight: 600;
    }
    .stButton button:hover {
        background-color: #0d47a1;
        color: white;
    }
    .result-card {
        padding: 1.2rem;
        border-radius: 10px;
        margin-top: 1rem;
        text-align: center;
        font-size: 1.1rem;
        font-weight: 600;
    }
    .real-card {
        background-color: #0d3b2e;
        border: 1px solid #2e7d32;
        color: #a5d6a7;
    }
    .fake-card {
        background-color: #3b0d0d;
        border: 1px solid #c62828;
        color: #ef9a9a;
    }
    </style>
""", unsafe_allow_html=True)

st.title("📰 Fake News Detector")
st.markdown("Paste a news article's title and content to check if it's likely **Real** or **Fake**.")

model, vectorizer = load_model()

# --- Interactive input ---
title_input = st.text_input("News Title (optional)")
content_input = st.text_area("News Content", height=250, placeholder="Paste the article text here...")

if content_input:
    st.caption(f"📝 Word count: {get_word_count(content_input)}")

col1, col2 = st.columns([1, 1])
with col1:
    check_clicked = st.button("🔍 Check Article", type="primary", use_container_width=True)
with col2:
    clear_clicked = st.button("🗑️ Clear", use_container_width=True)

if clear_clicked:
    st.rerun()

if check_clicked:
    if not content_input.strip():
        st.warning("Please paste some article content first.")
    else:
        with st.spinner("Analyzing article..."):
            result = predict_news(title_input, content_input, model, vectorizer)

        st.divider()

        if result["label"] == "Real":
            st.markdown(
                f'<div class="result-card real-card">✅ This looks like REAL news<br>'
                f'Confidence: {result["confidence"]:.1f}%</div>',
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                f'<div class="result-card fake-card">⚠️ This looks like FAKE news<br>'
                f'Confidence: {result["confidence"]:.1f}%</div>',
                unsafe_allow_html=True
            )

        # Interactive probability breakdown
        with st.expander("📊 See prediction breakdown"):
            st.progress(int(result["real_prob"]), text=f"Real: {result['real_prob']:.2f}%")
            st.progress(int(result["fake_prob"]), text=f"Fake: {result['fake_prob']:.2f}%")

st.divider()
st.caption("⚠️ Model trained on Reuters (real) vs. flagged unreliable-source articles (fake). "
           "Predictions reflect learned linguistic/formatting patterns, not fact-checking — "
           "use as a supporting signal, not a verdict.")