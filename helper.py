import re
import joblib
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('omw-1.4', quiet=True)

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()


def preprocess_text(text: str) -> str:
    """Clean, tokenize, remove stopwords, and lemmatize input text."""
    text = text.lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'[^a-z\s]', '', text)
    tokens = text.split()
    tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words and len(word) > 2]
    return ' '.join(tokens)


def load_model(model_path='lr_model.pkl', vectorizer_path='tfidf_vectorizer.pkl'):
    """Load the trained model and TF-IDF vectorizer from disk."""
    model = joblib.load(model_path)
    vectorizer = joblib.load(vectorizer_path)
    return model, vectorizer


def predict_news(title: str, content: str, model, vectorizer):
    """
    Preprocess input and return prediction results.
    Returns: dict with label, confidence, fake_prob, real_prob
    """
    combined_text = f"{title} {content}"
    cleaned = preprocess_text(combined_text)
    vectorized = vectorizer.transform([cleaned])

    prediction = model.predict(vectorized)[0]
    probabilities = model.predict_proba(vectorized)[0]

    return {
        "label": "Real" if prediction == 1 else "Fake",
        "confidence": max(probabilities) * 100,
        "fake_prob": probabilities[0] * 100,
        "real_prob": probabilities[1] * 100,
    }


def get_word_count(text: str) -> int:
    """Return word count of the raw input text."""
    return len(text.split())