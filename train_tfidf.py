import pandas as pd
import joblib
import os

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report

print("🚀 Mulai training pipeline TF-IDF + Logistic Regression")

# ==============================
# Load data
# ==============================
train = pd.read_csv("data/train_preprocess_ori.tsv", sep="\t")
valid = pd.read_csv("data/valid_preprocess.tsv", sep="\t")

X_train = train["text"]
y_train = train["sentiment"]

X_valid = valid["text"]
y_valid = valid["sentiment"]

# ==============================
# Pipeline
# ==============================
pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2)
    )),
    ("clf", LogisticRegression(
        max_iter=1000
    ))
])

# ==============================
# Training
# ==============================
pipeline.fit(X_train, y_train)

# ==============================
# Evaluation
# ==============================
y_pred = pipeline.predict(X_valid)
print("=== HASIL EVALUASI ===")
print(classification_report(y_valid, y_pred))

# ==============================
# Save pipeline
# ==============================
os.makedirs("models", exist_ok=True)
joblib.dump(pipeline, "models/tfidf_lr_model.pkl")

print("✅ Pipeline berhasil disimpan ke models/tfidf_lr_model.pkl")
