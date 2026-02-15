import pickle
import json

from preprocess import clean_text


# Load model components
with open("model/intent_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("model/tfidf_vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

with open("model/label_encoder.pkl", "rb") as f:
    label_encoder = pickle.load(f)


# Load responses
with open("responses.json", "r", encoding="utf-8") as f:
    responses = json.load(f)


CONFIDENCE_THRESHOLD = 0.3   # mandatory


print("Bank Chatbot is running. Type 'exit' to quit.\n")


while True:
    user_input = input("You: ").strip()

    if user_input.lower() == "exit":
        print("Bot: Thank you for chatting with us. Goodbye!")
        break

    cleaned = clean_text(user_input)

    X = vectorizer.transform([cleaned])

    probs = model.predict_proba(X)[0]
    confidence = probs.max()
    pred_idx = probs.argmax()

    intent = label_encoder.inverse_transform([pred_idx])[0]

    # debug (keep for now while developing)
    print(f"DEBUG -> intent: {intent}, confidence: {confidence:.3f}")

    if confidence < CONFIDENCE_THRESHOLD:
        print("Bot:", responses.get("fallback", "I'm not sure I understood that. Can you rephrase?"))
    else:
        print("Bot:", responses.get(intent, responses.get("fallback")))
