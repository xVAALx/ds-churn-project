"""API para servir el modelo de churn entrenado."""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Literal
import joblib
import pandas as pd
from fastapi.responses import RedirectResponse

# import numpy as np
from pathlib import Path

app = FastAPI(title="Churn Prediction API")

MODEL_DIR = Path.cwd() / "models"
MODEL_PATH = MODEL_DIR / "model.joblib"
FEATURE_NAMES_PATH = MODEL_DIR / "feature_names.joblib"

MODEL = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None
FEATURE_NAMES = joblib.load(FEATURE_NAMES_PATH) if FEATURE_NAMES_PATH.exists() else None

CAT_COLS = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

SERVICIOS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]


class CustomerInput(BaseModel):
    tenure: int = Field(ge=0, le=100)
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float = Field(ge=0)
    gender: Literal["Male", "Female"]
    SeniorCitizen: Literal[0, 1]
    Partner: Literal["Yes", "No"]
    Dependents: Literal["Yes", "No"]
    PhoneService: Literal["Yes", "No"]
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: Literal["Yes", "No", "No internet service"]
    OnlineBackup: Literal["Yes", "No", "No internet service"]
    DeviceProtection: Literal["Yes", "No", "No internet service"]
    TechSupport: Literal["Yes", "No", "No internet service"]
    StreamingTV: Literal["Yes", "No", "No internet service"]
    StreamingMovies: Literal["Yes", "No", "No internet service"]
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: Literal["Yes", "No"]
    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ]


def preprocess_input(data: CustomerInput) -> pd.DataFrame:
    """Convierte el input JSON a DataFrame con las MISMAS features que el entrenamiento."""
    df = pd.DataFrame([data.model_dump()])

    # Features derivadas (igual que en build_features.py)
    for col in SERVICIOS:
        df[col] = df[col].map(
            {"Yes": 1, "No": 0, "No internet service": 0, "No phone service": 0}
        )
    df["num_servicios_adicionales"] = df[SERVICIOS].sum(axis=1)
    df["charges_per_tenure"] = df["MonthlyCharges"] / (df["tenure"] + 1)

    # One-hot encoding (igual que en build_features.py: drop_first=True)
    df = pd.get_dummies(df, columns=CAT_COLS, drop_first=True)

    # Alinear columnas EXACTAMENTE con las del entrenamiento
    if FEATURE_NAMES is not None:
        for col in FEATURE_NAMES:
            if col not in df.columns:
                df[col] = 0
        df = df[FEATURE_NAMES]

    return df


@app.get("/", include_in_schema=False)
async def root():
    return RedirectResponse(url="/docs")


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": MODEL is not None,
        "features_loaded": FEATURE_NAMES is not None,
        "n_features": len(FEATURE_NAMES) if FEATURE_NAMES else 0,
    }


@app.post("/predict")
def predict(customer: CustomerInput):
    if MODEL is None:
        raise HTTPException(status_code=503, detail="Modelo no cargado")
    if FEATURE_NAMES is None:
        raise HTTPException(status_code=503, detail="Feature names no cargados")

    X = preprocess_input(customer)
    prob = float(MODEL.predict_proba(X)[0, 1])
    pred = int(prob >= 0.5)

    return {
        "churn_probability": round(prob, 4),
        "churn_prediction": pred,
        "threshold": 0.5,
    }
