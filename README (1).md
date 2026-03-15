# 📄 Document Classification System — BERT + ANN

Classifies legal documents by **Document Type** and **Risk Level** using
sentence-BERT embeddings fed into a small ANN.

---

## 📁 Project structure

```
your_project/
├── documents.csv                 ← raw document texts
├── labels.csv                    ← document_type + risk_level
├── metadata.csv                  ← region + reviewed_by_legal_team
│
├── train_and_save_models.py      ← STEP 1 — train & save models
├── app.py                        ← STEP 2 — Streamlit web app
├── requirements.txt
│
│   (generated after training)
├── bert_ann_model.h5             ← trained doc-type ANN
├── bert_ann_risk_model.h5        ← trained risk-level ANN
├── type_encoder.pkl              ← LabelEncoder for doc types
└── risk_encoder.pkl              ← LabelEncoder for risk levels
```

---

## ⚙️ Setup

```bash
# 1. Create & activate a virtual environment (recommended)
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt
```

---

## 🚀 Usage

### Step 1 — Train & save models  *(run once)*

```bash
python train_and_save_models.py
```

This will:
- Merge the three CSV files
- Clean the text
- Generate BERT embeddings via `all-MiniLM-L6-v2`
- Train two ANNs (Document Type + Risk Level)
- Print test accuracy / precision / F1 + a full classification report
- Save `bert_ann_model.h5`, `bert_ann_risk_model.h5`, `type_encoder.pkl`, `risk_encoder.pkl`

### Step 2 — Launch the web app

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

---

## 🖥️ App Features

| Tab | Description |
|-----|-------------|
| ✍️ Enter Text | Paste any document text and classify instantly |
| 📁 Upload .txt | Upload a plain-text file for classification |
| 📊 Batch (.csv) | Upload a CSV, pick the text column, classify all rows, download results |

The sidebar shows supported document types and architecture details.

---

## 🧠 Model Details

| Component | Detail |
|-----------|--------|
| Embedding model | `all-MiniLM-L6-v2` (384-dim) |
| ANN hidden layers | Dense(128) → BN → Dropout → Dense(64) → BN |
| Output | Softmax over all classes |
| Loss | Sparse categorical cross-entropy |
| Optimizer | Adam |
| Early stopping | patience = 5 on val_loss |

---

## 📊 Supported Labels

**Document types:** Employment Contract, Lease Agreement, NDA, Service Agreement, Vendor Agreement

**Risk levels:** Low, Medium, High
