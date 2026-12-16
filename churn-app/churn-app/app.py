"""Aplikasi Prediksi Churn Pelanggan Telekomunikasi (Tugas Besar ML Part 3).
Model: Gradient Boosting (pipeline preprocessing + classifier) dari Part 2, file model.pth.
Jalankan: streamlit run app.py
"""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).parent / "model.pth"
THRESHOLD = 0.5  # sama dengan model.predict() pada Part 2

YN = ["No", "Yes"]
NET = ["No", "Yes", "No internet service"]

st.set_page_config(page_title="Prediksi Churn Telco", page_icon="📡", layout="centered")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


st.title("📡 Prediksi Churn Pelanggan Telekomunikasi")
st.caption("Tugas Besar Machine Learning Part 3 — Ananda Reza Fahlevi (202343501563)")

if not MODEL_PATH.exists():
    st.error("File model.pth tidak ditemukan. Letakkan model.pth satu folder dengan app.py.")
    st.stop()
model = load_model()

with st.form("form_pelanggan"):
    st.subheader("Data pelanggan")
    c1, c2 = st.columns(2)
    gender = c1.selectbox("Gender", ["Female", "Male"])
    senior = c2.selectbox("Senior Citizen", ["Tidak", "Ya"])
    partner = c1.selectbox("Punya pasangan (Partner)", YN)
    dependents = c2.selectbox("Punya tanggungan (Dependents)", YN)
    tenure = c1.number_input("Lama berlangganan (bulan)", 0, 72, 12)
    monthly = c2.number_input("Tagihan bulanan (MonthlyCharges)", 18.0, 120.0, 70.0, step=0.5)
    total = st.number_input("Total tagihan (TotalCharges)", 0.0, 9000.0,
                            float(round(12 * 70.0, 2)), step=10.0)

    st.subheader("Layanan")
    c1, c2 = st.columns(2)
    phone = c1.selectbox("Layanan telepon (PhoneService)", YN, index=1)
    multi = c2.selectbox("MultipleLines", ["No", "Yes", "No phone service"])
    internet = c1.selectbox("Layanan internet (InternetService)", ["DSL", "Fiber optic", "No"], index=1)
    security = c2.selectbox("OnlineSecurity", NET)
    backup = c1.selectbox("OnlineBackup", NET)
    device = c2.selectbox("DeviceProtection", NET)
    tech = c1.selectbox("TechSupport", NET)
    tv = c2.selectbox("StreamingTV", NET)
    movies = c1.selectbox("StreamingMovies", NET)

    st.subheader("Kontrak & pembayaran")
    c1, c2 = st.columns(2)
    contract = c1.selectbox("Kontrak (Contract)", ["Month-to-month", "One year", "Two year"])
    paperless = c2.selectbox("PaperlessBilling", YN, index=1)
    payment = st.selectbox("Metode pembayaran (PaymentMethod)", [
        "Electronic check", "Mailed check",
        "Bank transfer (automatic)", "Credit card (automatic)"])
    kirim = st.form_submit_button("Prediksi", type="primary")

if kirim:
    row = {
        "gender": gender, "SeniorCitizen": 1 if senior == "Ya" else 0,
        "Partner": partner, "Dependents": dependents, "tenure": tenure,
        "PhoneService": phone, "MultipleLines": multi, "InternetService": internet,
        "OnlineSecurity": security, "OnlineBackup": backup, "DeviceProtection": device,
        "TechSupport": tech, "StreamingTV": tv, "StreamingMovies": movies,
        "Contract": contract, "PaperlessBilling": paperless, "PaymentMethod": payment,
        "MonthlyCharges": monthly, "TotalCharges": total,
    }
    proba = float(model.predict_proba(pd.DataFrame([row]))[0, 1])
    st.divider()
    st.metric("Probabilitas churn", f"{proba:.1%}")
    st.progress(min(proba, 1.0))
    if proba >= THRESHOLD:
        st.error("⚠️ Pelanggan diprediksi **CHURN** (berisiko berhenti berlangganan).")
    else:
        st.success("✅ Pelanggan diprediksi **TIDAK CHURN**.")
