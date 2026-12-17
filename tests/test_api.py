"""Tests de integración para la API FastAPI."""

from fastapi.testclient import TestClient

from deployment.app import app

client = TestClient(app)

BASE_PAYLOAD = {
    "tenure": 1,
    "MonthlyCharges": 29.85,
    "TotalCharges": 29.85,
    "gender": "Male",
    "SeniorCitizen": 0,
    "Partner": "No",
    "Dependents": "No",
    "PhoneService": "No",
    "MultipleLines": "No phone service",
    "InternetService": "DSL",
    "OnlineSecurity": "No",
    "OnlineBackup": "Yes",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
}


def test_health_endpoint():
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["n_features"] > 0


def test_predict_valid_payload():
    resp = client.post("/predict", json=BASE_PAYLOAD)
    assert resp.status_code == 200
    body = resp.json()
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert body["churn_prediction"] in (0, 1)
    assert body["threshold"] == 0.5


def test_predict_responds_to_categorical_changes():
    resp_high_risk = client.post("/predict", json=BASE_PAYLOAD)
    low_risk_payload = {
        **BASE_PAYLOAD,
        "Contract": "Two year",
        "PaymentMethod": "Credit card (automatic)",
        "OnlineSecurity": "Yes",
        "TechSupport": "Yes",
    }
    resp_low_risk = client.post("/predict", json=low_risk_payload)

    assert resp_high_risk.status_code == 200
    assert resp_low_risk.status_code == 200
    assert (
        resp_high_risk.json()["churn_probability"]
        != resp_low_risk.json()["churn_probability"]
    )


def test_predict_rejects_invalid_input():
    invalid = {**BASE_PAYLOAD, "tenure": -5}
    resp = client.post("/predict", json=invalid)
    assert resp.status_code == 422
