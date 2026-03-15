# ============================================================
# train_and_save_models.py
# Trains BERT + ANN models for Document Type & Risk Level
# classification and saves all artifacts for the Streamlit app.
#
# Run once before launching the app:
#   python train_and_save_models.py
# ============================================================

import os
import re
import string
import numpy as np
import pandas as pd
import joblib

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, f1_score, classification_report

from sentence_transformers import SentenceTransformer

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping

# ============================================================
# 1. LOAD & MERGE DATA
# ============================================================

print("📂 Loading datasets...")
df_docs   = pd.read_csv("documents.csv")
df_labels = pd.read_csv("labels.csv")
df_meta   = pd.read_csv("metadata.csv")

df = (df_docs
      .merge(df_labels, on="document_id", how="inner")
      .merge(df_meta,   on="document_id", how="inner"))

print(f"   ✅ Merged dataset shape: {df.shape}")
print(f"   Document types : {df['document_type'].nunique()} — {sorted(df['document_type'].unique())}")
print(f"   Risk levels    : {sorted(df['risk_level'].unique())}")

# ============================================================
# 2. TEXT CLEANING
# ============================================================

def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r'\n', ' ', text)
    text = re.sub(r'\d+', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r'\s+', ' ', text).strip()
    return text

df["clean_text"] = df["document_text"].apply(clean_text)

# ============================================================
# 3. ENCODE LABELS
# ============================================================

type_encoder = LabelEncoder()
df["doc_type_encoded"] = type_encoder.fit_transform(df["document_type"])
num_classes_type = len(type_encoder.classes_)

risk_encoder = LabelEncoder()
df["risk_encoded"] = risk_encoder.fit_transform(df["risk_level"])
num_classes_risk = len(risk_encoder.classes_)

print(f"\n🏷️  Document type classes : {list(type_encoder.classes_)}")
print(f"🏷️  Risk level classes    : {list(risk_encoder.classes_)}")

joblib.dump(type_encoder, "type_encoder.pkl")
joblib.dump(risk_encoder, "risk_encoder.pkl")
print("\n✅ Encoders saved → type_encoder.pkl, risk_encoder.pkl")

# ============================================================
# 4. BERT EMBEDDINGS  (all-MiniLM-L6-v2, 384-dim)
# ============================================================

print("\n🤖 Generating BERT embeddings (this may take a minute)...")
bert_model = SentenceTransformer("all-MiniLM-L6-v2")
X_bert = bert_model.encode(
    df["clean_text"].values,
    show_progress_bar=True,
    batch_size=64
)
print(f"   ✅ Embedding matrix shape: {X_bert.shape}")

# ============================================================
# 5. TRAIN / TEST SPLIT
# ============================================================

X_train, X_test, \
y_train_type, y_test_type, \
y_train_risk, y_test_risk = train_test_split(
    X_bert,
    df["doc_type_encoded"].values,
    df["risk_encoded"].values,
    test_size=0.2,
    random_state=42,
    stratify=df["doc_type_encoded"].values   # stratify on doc type
)

print(f"\n📊 Train size: {len(X_train)} | Test size: {len(X_test)}")

# ============================================================
# 6. ANN BUILDER
# ============================================================

def build_ann(input_dim: int, num_classes: int,
              hidden: list = None, dropout: float = 0.3) -> Sequential:
    if hidden is None:
        hidden = [128, 64]
    model = Sequential([
        Dense(hidden[0], activation="relu", input_shape=(input_dim,)),
        BatchNormalization(),
        Dropout(dropout),
        Dense(hidden[1], activation="relu"),
        BatchNormalization(),
        Dropout(dropout / 2),
        Dense(num_classes, activation="softmax")
    ])
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True,
    verbose=0
)

input_dim = X_bert.shape[1]

# ============================================================
# 7a. TRAIN — DOCUMENT TYPE
# ============================================================

print("\n🔧 Training Document Type ANN...")
ann_type = build_ann(input_dim, num_classes_type, hidden=[128, 64], dropout=0.3)
ann_type.fit(
    X_train, y_train_type,
    epochs=50,
    batch_size=16,
    validation_split=0.1,
    callbacks=[early_stop],
    verbose=1
)

y_pred_type = np.argmax(ann_type.predict(X_test, verbose=0), axis=1)
acc_type = accuracy_score(y_test_type, y_pred_type)
prec_type = precision_score(y_test_type, y_pred_type, average="weighted", zero_division=0)
f1_type  = f1_score(y_test_type, y_pred_type, average="weighted", zero_division=0)

print(f"\n📈 Document Type — Test Accuracy: {acc_type:.4f} | Precision: {prec_type:.4f} | F1: {f1_type:.4f}")
print(classification_report(
    y_test_type, y_pred_type,
    target_names=type_encoder.classes_
))

ann_type.save("bert_ann_model.h5")
print("✅ Saved → bert_ann_model.h5")

# ============================================================
# 7b. TRAIN — RISK LEVEL
# ============================================================

print("\n🔧 Training Risk Level ANN...")
ann_risk = build_ann(input_dim, num_classes_risk, hidden=[128, 64], dropout=0.4)
ann_risk.fit(
    X_train, y_train_risk,
    epochs=60,
    batch_size=16,
    validation_split=0.1,
    callbacks=[early_stop],
    verbose=1
)

y_pred_risk = np.argmax(ann_risk.predict(X_test, verbose=0), axis=1)
acc_risk  = accuracy_score(y_test_risk, y_pred_risk)
prec_risk = precision_score(y_test_risk, y_pred_risk, average="weighted", zero_division=0)
f1_risk   = f1_score(y_test_risk, y_pred_risk, average="weighted", zero_division=0)

print(f"\n📈 Risk Level — Test Accuracy: {acc_risk:.4f} | Precision: {prec_risk:.4f} | F1: {f1_risk:.4f}")
print(classification_report(
    y_test_risk, y_pred_risk,
    target_names=risk_encoder.classes_
))

ann_risk.save("bert_ann_risk_model.h5")
print("✅ Saved → bert_ann_risk_model.h5")

# ============================================================
# 8. SUMMARY
# ============================================================

print("\n" + "="*55)
print("🎉  ALL MODELS TRAINED & SAVED SUCCESSFULLY!")
print("="*55)
print("Files created:")
for f in ["bert_ann_model.h5", "bert_ann_risk_model.h5",
          "type_encoder.pkl",  "risk_encoder.pkl"]:
    exists = "✅" if os.path.exists(f) else "❌ MISSING"
    print(f"  {exists}  {f}")
print("\nNow launch the app with:\n  streamlit run app.py\n")
