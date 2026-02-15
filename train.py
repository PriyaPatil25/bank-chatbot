import os
import pandas as pd
import pickle

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from preprocess import preprocess_text


# 1) Load dataset
data = pd.read_csv("dataset/train.csv")

# ---- class distribution (real labels)
print("\nIntent distribution:")
print(data["intent"].value_counts())

# ---- normalize once for checks
tmp = data.copy()
tmp["text"] = tmp["text"].astype(str).str.lower().str.strip()

# ---- conflicting labels check
conflicts = tmp.groupby("text")["intent"].nunique()
print("\nConflicting labels (should be empty):")
print(conflicts[conflicts > 1])

# ---- true duplicate rows check
print("\nExact duplicate rows count:")
print(tmp.duplicated(subset=["text", "intent"]).sum())


# 2) Clean text
data["text"] = data["text"].astype(str).apply(preprocess_text)

texts = data["text"]
labels = data["intent"]

# 3) Encode labels
label_encoder = LabelEncoder()
y = label_encoder.fit_transform(labels)

# ---- encoded class distribution sanity check
print("\nEncoded label distribution:")
print(pd.Series(y).value_counts())


# 4) TF-IDF
vectorizer = TfidfVectorizer(
    ngram_range=(1, 2)
)

X = vectorizer.fit_transform(texts)


# 5) Train / test split (STRATIFIED)
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# 6) Train model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)


# 7) Evaluate
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print(f"\nAccuracy: {accuracy:.4f}")

print("\nClassification report:")
print(
    classification_report(
        y_test,
        y_pred,
        target_names=label_encoder.classes_
    )
)

print("Confusion matrix:")
print(confusion_matrix(y_test, y_pred))


# 8) Save artifacts
os.makedirs("model", exist_ok=True)

with open("model/intent_model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("model/tfidf_vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)

with open("model/label_encoder.pkl", "wb") as f:
    pickle.dump(label_encoder, f)

print("\nSaved model, vectorizer and label encoder.")
