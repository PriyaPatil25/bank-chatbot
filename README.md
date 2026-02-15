# 🏦 Banking Intent Classification Chatbot
(NLP prototype using TF-IDF and Logistic Regression)

This project implements a **supervised intent classification system** for short banking-related user queries.

The system predicts a user’s intent (for example, *account balance*, *card blocking*, *loan inquiry*) using a classical NLP pipeline and returns a predefined response.

This is **not a conversational AI system**.
It is a deterministic text classification pipeline.

---

## Problem Statement

Build a lightweight and explainable NLP system that can:

* classify short user queries into predefined banking intents
* reject low-confidence predictions
* return professional, domain-appropriate responses

The goal is to demonstrate a clean and production-style NLP pipeline using traditional machine-learning methods.

---

## Dataset

**File:** `dataset/train.csv`

Format:

```
text,intent
```

Example:

```
check my balance,account_balance
```

### Dataset characteristics

* Total intents: **13**
* Domains covered:

  * greeting
  * account_balance
  * card_arrival
  * transfer_money
  * block_card
  * loan_inquiry
  * branch_info
  * atm_info
  * interest_rate
  * open_account
  * update_details
  * complaint
  * callback
* Samples per intent: approximately **15–20**
* Total samples: approximately **~190**

Before training, the pipeline performs:

* duplicate row checks
* conflicting label checks (same text mapped to multiple intents)
* class distribution inspection

---

## Model and Design Choice

### Text preprocessing

Implemented in `preprocess.py`:

* lowercasing
* punctuation removal
* stop-word removal

No lemmatization or heuristic rules are used.

---

### Feature extraction

**TF-IDF vectorization**

* unigrams and bigrams
* vocabulary learned only from training data

---

### Classifier

**Logistic Regression**

Chosen because:

* it is fast to train
* probabilistic output is available (`predict_proba`)
* coefficients are interpretable
* suitable for small and medium-sized text datasets

---

## Training Pipeline

Implemented in `train.py`.

Steps:

1. Load dataset
2. Clean text
3. Encode labels
4. Stratified train-test split
5. TF-IDF vectorization
6. Logistic Regression training
7. Evaluation
8. Save model artifacts

Saved artifacts:

```
model/
 ├── intent_model.pkl
 ├── tfidf_vectorizer.pkl
 └── label_encoder.pkl
```

---

## Evaluation

The following metrics are printed during training:

* Accuracy
* Precision / Recall / F1-score (classification report)
* Confusion matrix

After running:

```bash
python train.py
```

Record your results here:

```
Accuracy: <your value>

Classification report:
<output from train.py>

Confusion matrix:
<output from train.py>
```

The confusion matrix is used to identify overlapping intents (for example, loan-related and interest-rate-related queries).

---

## Confidence Threshold Design

The system uses probabilistic inference:

```python
model.predict_proba(...)
```

During inference:

* the maximum class probability is used as confidence
* if confidence is **below 0.4**, the system returns a fallback response

Threshold:

```
CONFIDENCE_THRESHOLD = 0.4
```

This prevents the system from producing confident but unreliable predictions, which is especially important in a banking domain.

The same threshold is applied consistently in:

* `chatbot.py`
* `app.py`

---

## System Components

### `train.py`

Model training and evaluation pipeline.

---

### `chatbot.py`

Terminal-based chatbot:

* loads trained model
* applies preprocessing
* predicts intent using `predict_proba`
* applies confidence threshold
* returns a response from `responses.json`

---

### `app.py`

Streamlit interface:

* identical inference pipeline as `chatbot.py`
* interactive UI for demonstration purposes

---

### `responses.json`

Maps each intent to a professional and domain-appropriate response.

---

## How to Run

### Install dependencies

```bash
pip install -r requirements.txt
```

---

### Train the model

```bash
python train.py
```

---

### Run terminal chatbot

```bash
python chatbot.py
```

---

### Run web interface

```bash
streamlit run app.py
```

---

## Limitations

* The system only supports a **fixed set of predefined intents**.
* It cannot handle multi-intent or contextual queries.
* Responses are static and rule-based.
* Intent boundaries such as *loan inquiry* vs *interest rate inquiry* are semantically close and may cause confusion.
* The dataset is relatively small and manually curated.

---

## Future Improvements

* Expand and diversify the dataset with real user queries
* Perform intent taxonomy refinement to reduce semantic overlap
* Add out-of-scope detection using a dedicated rejection class
* Add automated dataset validation and reporting
* Perform systematic threshold tuning based on validation data

---

## Summary

This project demonstrates a clean and reproducible NLP classification pipeline using:

* TF-IDF feature extraction
* Logistic Regression
* probabilistic inference with confidence gating

It focuses on correctness, evaluation transparency, and deployment-ready structure rather than model complexity.
