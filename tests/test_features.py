"""Tests unitarios para feature engineering y preprocesador."""

import pandas as pd
import pytest

from src.features.build_features import add_features, build_preprocessor


def _sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "tenure": 0,
                "MonthlyCharges": 50.0,
                "TotalCharges": 50.0,
                "gender": "Male",
                "SeniorCitizen": 0,
                "Partner": "Yes",
                "Dependents": "No",
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "DSL",
                "OnlineSecurity": "Yes",
                "OnlineBackup": "Yes",
                "DeviceProtection": "No",
                "TechSupport": "No internet service",
                "StreamingTV": "No",
                "StreamingMovies": "Yes",
                "Contract": "Month-to-month",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
            },
            {
                "tenure": 24,
                "MonthlyCharges": 80.0,
                "TotalCharges": 1920.0,
                "gender": "Female",
                "SeniorCitizen": 1,
                "Partner": "No",
                "Dependents": "Yes",
                "PhoneService": "No",
                "MultipleLines": "No phone service",
                "InternetService": "Fiber optic",
                "OnlineSecurity": "No",
                "OnlineBackup": "No",
                "DeviceProtection": "Yes",
                "TechSupport": "Yes",
                "StreamingTV": "Yes",
                "StreamingMovies": "No",
                "Contract": "Two year",
                "PaperlessBilling": "No",
                "PaymentMethod": "Credit card (automatic)",
            },
        ]
    )


def test_add_features_counts_services_and_handles_zero_tenure():
    df = _sample_df()
    out = add_features(df)

    # Fila 0 tiene 3 servicios con 'Yes' (OnlineSecurity, OnlineBackup, StreamingMovies)
    assert out.loc[0, "num_servicios_adicionales"] == 3
    # Fila 0 tiene tenure=0 -> 50.0 / (0 + 1) = 50.0
    assert out.loc[0, "charges_per_tenure"] == pytest.approx(50.0)
    # Fila 1 tiene tenure=24 -> 80.0 / 25 = 3.2
    assert out.loc[1, "charges_per_tenure"] == pytest.approx(3.2)
    # No sobrescribe las columnas categóricas originales
    assert out.loc[0, "OnlineSecurity"] == "Yes"
    assert out.loc[0, "TechSupport"] == "No internet service"


def test_preprocessor_transforms_single_row_without_dropping_categories():
    df = add_features(_sample_df())
    preprocessor = build_preprocessor()
    preprocessor.fit(df)

    single_row = preprocessor.transform(df.iloc[[0]])
    multi_row = preprocessor.transform(df)

    assert single_row.shape[0] == 1
    assert single_row.shape[1] == multi_row.shape[1]
    assert single_row.shape[1] > 5
