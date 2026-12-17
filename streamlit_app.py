import os

import requests
import streamlit as st

# URL de la API (configurable por variable de entorno para pruebas locales)
API_URL = os.getenv("API_URL", "https://ds-churn-project.onrender.com/predict")

st.set_page_config(page_title="Churn Prediction", page_icon="🔮", layout="centered")

st.title("🔮 Churn Prediction")
st.caption("Pipeline scikit-learn · Telco Customer Churn · FastAPI en Render")

with st.form("churn_form"):
    col1, col2 = st.columns(2)

    with col1:
        tenure = st.number_input("Tenure (meses)", min_value=0, max_value=100, value=1)
        MonthlyCharges = st.number_input("Monthly Charges ($)", min_value=0.0, step=0.01, value=29.85)
        TotalCharges = st.number_input("Total Charges ($)", min_value=0.0, step=0.01, value=29.85)
        gender = st.selectbox("Gender", ["Male", "Female"])
        SeniorCitizen = st.selectbox("Senior Citizen", [0, 1], format_func=lambda x: "Sí" if x == 1 else "No")
        Partner = st.selectbox("Partner", ["Yes", "No"])
        Dependents = st.selectbox("Dependents", ["Yes", "No"])
        PhoneService = st.selectbox("Phone Service", ["Yes", "No"])
        MultipleLines = st.selectbox("Multiple Lines", ["No phone service", "No", "Yes"])
        InternetService = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
        OnlineSecurity = st.selectbox("Online Security", ["Yes", "No", "No internet service"])

    with col2:
        OnlineBackup = st.selectbox("Online Backup", ["Yes", "No", "No internet service"])
        DeviceProtection = st.selectbox("Device Protection", ["Yes", "No", "No internet service"])
        TechSupport = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])
        StreamingTV = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
        StreamingMovies = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])
        Contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        PaperlessBilling = st.selectbox("Paperless Billing", ["Yes", "No"])
        PaymentMethod = st.selectbox("Payment Method", [
            "Electronic check", "Mailed check",
            "Bank transfer (automatic)", "Credit card (automatic)"
        ])

    submitted = st.form_submit_button("Predecir Churn")

if submitted:
    payload = {
        "tenure": tenure,
        "MonthlyCharges": MonthlyCharges,
        "TotalCharges": TotalCharges,
        "gender": gender,
        "SeniorCitizen": SeniorCitizen,
        "Partner": Partner,
        "Dependents": Dependents,
        "PhoneService": PhoneService,
        "MultipleLines": MultipleLines,
        "InternetService": InternetService,
        "OnlineSecurity": OnlineSecurity,
        "OnlineBackup": OnlineBackup,
        "DeviceProtection": DeviceProtection,
        "TechSupport": TechSupport,
        "StreamingTV": StreamingTV,
        "StreamingMovies": StreamingMovies,
        "Contract": Contract,
        "PaperlessBilling": PaperlessBilling,
        "PaymentMethod": PaymentMethod
    }

    try:
        with st.spinner("Consultando modelo..."):
            resp = requests.post(API_URL, json=payload, timeout=30)
            resp.raise_for_status()
            data = resp.json()

        prob = data["churn_probability"]
        pred = data["churn_prediction"]

        st.subheader("Resultado")
        prob_pct = prob * 100

        if pred == 1:
            st.error(f"🚨 **CHURN** — Probabilidad de cancelación: **{prob_pct:.1f}%**")
        else:
            st.success(f"✅ **NO CHURN** — Probabilidad de cancelación: **{prob_pct:.1f}%**")

        st.metric("Probabilidad", f"{prob_pct:.1f}%")
        st.caption(f"Threshold: {data.get('threshold', 0.5)}")

    except requests.exceptions.RequestException as e:
        st.error(f"No se pudo conectar con la API: {e}")
