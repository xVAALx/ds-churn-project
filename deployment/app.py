"""API para servir el modelo de churn entrenado."""

import sys
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field

# Soporta ejecución desde la raíz del repo (deployment/app.py) o dentro de Docker (/app/app.py)
_HERE = Path(__file__).resolve()
BASE_DIR = next(
    (p for p in (_HERE.parent, _HERE.parents[1]) if (p / "src").exists()),
    Path.cwd(),
)
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.features.build_features import add_features  # noqa: E402

app = FastAPI(title="Churn Prediction API")

MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "model.joblib"
FEATURE_NAMES_PATH = MODEL_DIR / "feature_names.joblib"

MODEL = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None
FEATURE_NAMES = (
    joblib.load(FEATURE_NAMES_PATH) if FEATURE_NAMES_PATH.exists() else None
)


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
    """Convierte el input JSON a DataFrame con las features derivadas compartidas."""
    df = pd.DataFrame([data.model_dump()])
    return add_features(df)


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

    X = preprocess_input(customer)
    prob = float(MODEL.predict_proba(X)[0, 1])
    pred = int(prob >= 0.5)

    return {
        "churn_probability": round(prob, 4),
        "churn_prediction": pred,
        "threshold": 0.5,
    }
