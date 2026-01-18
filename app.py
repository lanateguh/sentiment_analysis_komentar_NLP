import streamlit as st
import joblib
from pathlib import Path

# ==============================
# Load model
# ==============================
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "tfidf_lr_model.pkl"
model = joblib.load(MODEL_PATH)

# ==============================
# UI
# ==============================
st.title("Sentiment Analysis App")
st.write("Masukkan teks komentar untuk dianalisis sentimennya")

user_input = st.text_area("Teks komentar:")

if st.button("Prediksi"):
    if user_input.strip() == "":
        st.warning("Teks tidak boleh kosong!")
    else:
        # Prediksi label
        prediction = model.predict([user_input])[0]

        # Probabilitas
        probs = model.predict_proba([user_input])[0]
        classes = model.classes_

        prob_dict = dict(zip(classes, probs))

        # Tampilkan hasil utama
        if prediction == "negative":
            st.error(f"🔴 Sentimen: NEGATIVE ({prob_dict['negative']*100:.2f}%)")
        elif prediction == "neutral":
            st.warning(f"🟡 Sentimen: NEUTRAL ({prob_dict['neutral']*100:.2f}%)")
        else:
            st.success(f"🟢 Sentimen: POSITIVE ({prob_dict['positive']*100:.2f}%)")

        # Garis pemisah
        st.markdown("---")

        # Detail probabilitas
        st.write("📊 **Probabilitas tiap sentimen:**")
        st.write(f"- Negative : {prob_dict['negative']*100:.2f}%")
        st.write(f"- Neutral  : {prob_dict['neutral']*100:.2f}%")
        st.write(f"- Positive : {prob_dict['positive']*100:.2f}%")
