# ============================================================
# app.py  —  Document Classification System
# BERT + ANN  |  Document Type  &  Risk Level
#
# Launch:  streamlit run app.py
# ============================================================

import re
import string
import numpy as np
import streamlit as st
import joblib
from tensorflow.keras.models import load_model
from sentence_transformers import SentenceTransformer

# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="Document Classification System",
    page_icon="📄",
    layout="centered"
)

# ---- Custom CSS ----
st.markdown("""
<style>
    .result-box {
        padding: 12px 18px;
        border-radius: 8px;
        font-size: 1.1rem;
        font-weight: 600;
        margin-top: 10px;
    }
    .type-box  { background: #e8f4fd; border-left: 5px solid #1a73e8; color: #1a73e8; }
    .risk-high { background: #fdecea; border-left: 5px solid #d93025; color: #d93025; }
    .risk-med  { background: #fef3e2; border-left: 5px solid #f9ab00; color: #e37400; }
    .risk-low  { background: #e6f4ea; border-left: 5px solid #1e8e3e; color: #1e8e3e; }
    .confidence-bar { height: 8px; border-radius: 4px; background: #e0e0e0; margin-top: 4px; }
    .confidence-fill { height: 8px; border-radius: 4px; background: #1a73e8; }
</style>
""", unsafe_allow_html=True)

st.title("📄 Document Classification System")
st.caption("Powered by BERT (all-MiniLM-L6-v2) + ANN")

# ============================================================
# LOAD MODELS  (cached — only loads once per session)
# ============================================================

@st.cache_resource(show_spinner=False)
def load_all_models():
    type_model    = load_model("bert_ann_model.h5",      compile=False)
    risk_model    = load_model("bert_ann_risk_model.h5", compile=False)
    type_encoder  = joblib.load("type_encoder.pkl")
    risk_encoder  = joblib.load("risk_encoder.pkl")
    bert          = SentenceTransformer("all-MiniLM-L6-v2")
    return type_model, risk_model, type_encoder, risk_encoder, bert

with st.spinner("⏳  Loading models — please wait..."):
    try:
        type_model, risk_model, type_encoder, risk_encoder, bert = load_all_models()
        st.success("✅  Models loaded successfully!")
    except FileNotFoundError as e:
        st.error(
            f"❌  Model file not found: {e}\n\n"
            "Please run `python train_and_save_models.py` first to train and save the models."
        )
        st.stop()

# ============================================================
# HELPERS
# ============================================================

def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r'\n', ' ', text)
    text = re.sub(r'\d+', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def predict_both(raw_text: str):
    """Returns (doc_type, doc_type_conf, risk_label, risk_conf, type_probs, risk_probs)."""
    cleaned   = clean_text(raw_text)
    embedding = bert.encode([cleaned])          # shape (1, 384)

    # Document type
    type_probs  = type_model.predict(embedding, verbose=0)[0]
    type_idx    = int(np.argmax(type_probs))
    type_label  = type_encoder.inverse_transform([type_idx])[0]
    type_conf   = float(type_probs[type_idx])

    # Risk level
    risk_probs  = risk_model.predict(embedding, verbose=0)[0]
    risk_idx    = int(np.argmax(risk_probs))
    risk_label  = risk_encoder.inverse_transform([risk_idx])[0]
    risk_conf   = float(risk_probs[risk_idx])

    return type_label, type_conf, risk_label, risk_conf, type_probs, risk_probs


def risk_css_class(risk_label: str) -> str:
    rl = risk_label.lower()
    if "high" in rl:
        return "risk-high"
    elif "medium" in rl or "med" in rl:
        return "risk-med"
    return "risk-low"


def render_results(type_label, type_conf, risk_label, risk_conf, type_probs, risk_probs):
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**📌 Document Type**")
        st.markdown(
            f'<div class="result-box type-box">{type_label}<br>'
            f'<small style="font-weight:400">Confidence: {type_conf:.1%}</small></div>',
            unsafe_allow_html=True
        )
        st.markdown("*Class probabilities:*")
        for cls, prob in zip(type_encoder.classes_, type_probs):
            st.progress(float(prob), text=f"{cls}: {prob:.1%}")

    with col2:
        st.markdown("**⚠️ Risk Level**")
        rc = risk_css_class(risk_label)
        st.markdown(
            f'<div class="result-box {rc}">{risk_label}<br>'
            f'<small style="font-weight:400">Confidence: {risk_conf:.1%}</small></div>',
            unsafe_allow_html=True
        )
        st.markdown("*Class probabilities:*")
        for cls, prob in zip(risk_encoder.classes_, risk_probs):
            st.progress(float(prob), text=f"{cls}: {prob:.1%}")

# ============================================================
# TABS  —  Text Input  |  File Upload  |  Batch Upload
# ============================================================

tab1, tab2, tab3 = st.tabs(["✍️  Enter Text", "📁  Upload .txt File", "📊  Batch (.csv)"])

# ---- TAB 1: Text Input ----
with tab1:
    st.subheader("Paste or type document text")
    doc_text = st.text_area(
        "Document text",
        height=220,
        placeholder="E.g. This service contract defines scope of work, payment terms, and obligations..."
    )
    if st.button("🔍  Classify Document", key="btn_text"):
        if not doc_text.strip():
            st.warning("Please enter some document text.")
        else:
            with st.spinner("Classifying..."):
                results = predict_both(doc_text)
            render_results(*results)

# ---- TAB 2: .txt Upload ----
with tab2:
    st.subheader("Upload a plain-text document")
    uploaded_file = st.file_uploader("Choose a .txt file", type=["txt"])
    if uploaded_file:
        text = uploaded_file.read().decode("utf-8", errors="replace")
        st.text_area("File contents (preview)", value=text[:800] + ("…" if len(text) > 800 else ""), height=180)
        with st.spinner("Classifying..."):
            results = predict_both(text)
        render_results(*results)

# ---- TAB 3: Batch CSV ----
with tab3:
    st.subheader("Classify multiple documents from a CSV")
    st.markdown(
        "Upload a CSV with **at least one column** containing document text.  \n"
        "The app will let you select which column to use."
    )
    batch_file = st.file_uploader("Choose a .csv file", type=["csv"], key="batch")
    if batch_file:
        try:
            batch_df = pd.read_csv(batch_file)
        except Exception as ex:
            st.error(f"Could not read CSV: {ex}")
            st.stop()

        import pandas as pd

        st.dataframe(batch_df.head(5))
        text_col = st.selectbox("Select the text column", batch_df.columns.tolist())

        if st.button("🔍  Classify All Rows", key="btn_batch"):
            texts = batch_df[text_col].fillna("").astype(str).tolist()
            with st.spinner(f"Classifying {len(texts)} documents..."):
                type_labels, risk_labels = [], []
                for t in texts:
                    tl, _, rl, _, _, _ = predict_both(t)
                    type_labels.append(tl)
                    risk_labels.append(rl)

            batch_df["Predicted Document Type"] = type_labels
            batch_df["Predicted Risk Level"]    = risk_labels

            st.success(f"✅ Done! {len(texts)} documents classified.")
            st.dataframe(batch_df)

            # Download
            csv_out = batch_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "⬇️  Download Results as CSV",
                data=csv_out,
                file_name="classified_results.csv",
                mime="text/csv"
            )

# ============================================================
# SIDEBAR — Model Info
# ============================================================

with st.sidebar:
    st.header("ℹ️  About")
    st.markdown("""
**Architecture**
- Embeddings: `all-MiniLM-L6-v2` (384-dim)
- Classifier : ANN (Dense → BN → Dropout → Dense → BN → Softmax)

**Tasks**
1. Document Type Classification
2. Risk Level Classification (Low / Medium / High)

**Supported document types**
- Employment Contract
- Lease Agreement
- NDA
- Service Agreement
- Vendor Agreement

**How to retrain**
```bash
python train_and_save_models.py
streamlit run app.py
```
    """)
