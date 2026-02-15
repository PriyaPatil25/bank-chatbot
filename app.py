import streamlit as st
import pickle
import json

from preprocess import preprocess_text


# -----------------------------
# Page config
# -----------------------------
st.set_page_config(
    page_title="Banking Intent Classifier",
    page_icon="🏦",
    layout="wide"
)


# -----------------------------
# Load components (cached)
# -----------------------------
@st.cache_resource
def load_components():
    with open("model/intent_model.pkl", "rb") as f:
        model = pickle.load(f)

    with open("model/tfidf_vectorizer.pkl", "rb") as f:
        vectorizer = pickle.load(f)

    with open("model/label_encoder.pkl", "rb") as f:
        label_encoder = pickle.load(f)

    with open("responses.json", "r", encoding="utf-8") as f:
        responses = json.load(f)

    return model, vectorizer, label_encoder, responses


model, vectorizer, label_encoder, responses = load_components()


# -----------------------------
# Configuration
# -----------------------------
CONFIDENCE_THRESHOLD = 0.3


# -----------------------------
# UI
# -----------------------------
st.title("🏦 Banking Intent Classification Demo")
st.markdown(
    "Enter a banking related query (balance, cards, loans, transfers, branch or ATM information)."
)
st.divider()


# -----------------------------
# Chat history
# -----------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []


for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])


# -----------------------------
# User input
# -----------------------------
if user_input := st.chat_input("Type your message here..."):

    st.session_state.messages.append(
        {"role": "user", "content": user_input}
    )

    with st.chat_message("user"):
        st.markdown(user_input)

    # -------- NLP pipeline (same as chatbot.py) --------
    cleaned = preprocess_text(user_input)

    X = vectorizer.transform([cleaned])

    probs = model.predict_proba(X)[0]
    confidence = probs.max()
    pred_idx = probs.argmax()

    intent = label_encoder.inverse_transform([pred_idx])[0]

    # Debug info (keep for demo)
    st.caption(f"Predicted intent: {intent} | Confidence: {confidence:.3f}")

    # -------- response selection --------
    if confidence < CONFIDENCE_THRESHOLD:
        bot_response = responses.get(
            "fallback",
            "I am unable to confidently identify your request. Please rephrase your message."
        )
    else:
        bot_response = responses.get(
            intent,
            responses.get("fallback")
        )

    st.session_state.messages.append(
        {"role": "assistant", "content": bot_response}
    )

    with st.chat_message("assistant"):
        st.markdown(bot_response)


# -----------------------------
# Sidebar
# -----------------------------
with st.sidebar:
    st.header("Project information")
    st.write("Model: Logistic Regression")
    st.write("Vectorizer: TF-IDF (unigrams + bigrams)")
    st.write("Confidence threshold:", CONFIDENCE_THRESHOLD)
    st.success("Pipeline aligned with train.py and chatbot.py")
