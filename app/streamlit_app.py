"""
Résumé screening app: predicts the job category of a résumé.

Run:
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from preprocessing import clean_resume  # noqa: E402

MODEL_PATH = ROOT / "models" / "resume_classifier.joblib"
MIN_WORDS = 30
TEMPERATURE = 0.1

st.set_page_config(page_title="Résumé Screening", page_icon="📄", layout="centered")


@st.cache_resource
def load_model():
    bundle = joblib.load(MODEL_PATH)
    return bundle["pipeline"], bundle["model_name"]


def read_upload(file) -> str:
    if file.name.lower().endswith(".pdf"):
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(file.getvalue()))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    return file.getvalue().decode("utf-8", errors="ignore")


def top_categories(pipeline, text: str, k: int = 3) -> pd.DataFrame:
    scores = pipeline.decision_function([clean_resume(text)])[0]
    # Softmax with a low temperature turns the SVM margins into match scores that sum to 1.
    # They rank the categories for this résumé; they are not calibrated probabilities.
    rel = np.exp((scores - scores.max()) / TEMPERATURE)
    rel = rel / rel.sum()
    order = np.argsort(rel)[::-1][:k]
    return pd.DataFrame({"Category": pipeline.classes_[order], "Match score": rel[order]})


pipeline, model_name = load_model()

st.title("📄 Résumé Screening")
st.caption(f"Predicts the best-matching job category among 25 · TF-IDF + {model_name}")

tab_paste, tab_upload = st.tabs(["Paste text", "Upload file"])
with tab_paste:
    pasted = st.text_area("Résumé text", height=220,
                          placeholder="Paste the résumé here: skills, experience, education…")
with tab_upload:
    uploaded = st.file_uploader("PDF or TXT résumé", type=["pdf", "txt"])

text = read_upload(uploaded) if uploaded else pasted

if st.button("Screen résumé", type="primary", width="stretch"):
    if len(text.split()) < MIN_WORDS:
        st.warning(f"Please provide at least {MIN_WORDS} words for a reliable prediction.")
    else:
        result = top_categories(pipeline, text)
        best = result.iloc[0]
        st.success(f"Best match: **{best['Category']}**")
        st.dataframe(result.style.format({"Match score": "{:.0%}"}), hide_index=True,
                     width="stretch")
        st.caption("Match scores rank the categories for this résumé; they are not probabilities.")

st.divider()
st.caption("Model trained on a public résumé dataset (Kaggle). For decision support only: "
           "always review candidates manually.")
