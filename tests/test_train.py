"""Tests unitarios para construcción y evaluación de pipelines de entrenamiento."""

import pandas as pd

from src.features.build_features import add_features
from src.models.train import build_pipelines, evaluate_on_test


def test_build_pipelines_and_evaluate_on_synthetic_data():
    rows = []
    for i in range(12):
        churn = 1 if i % 2 == 0 else 0
        rows.append(
            {
                "tenure": 1 if churn else 36,
                "MonthlyCharges": 85.0 if churn else 35.0,
                "TotalCharges": 85.0 if churn else 1260.0,
                "gender": "Male" if i % 2 == 0 else "Female",
                "SeniorCitizen": i % 2,
                "Partner": "No" if churn else "Yes",
                "Dependents": "No",
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "Fiber optic" if churn else "DSL",
                "OnlineSecurity": "No" if churn else "Yes",
                "OnlineBackup": "No",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "Yes" if churn else "No",
                "StreamingMovies": "No",
                "Contract": "Month-to-month" if churn else "Two year",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check" if churn else "Credit card (automatic)",
                "Churn": churn,
            }
        )

    df = add_features(pd.DataFrame(rows))
    X = df.drop(columns=["Churn"])
    y = df["Churn"]

    pipelines = build_pipelines()
    assert set(pipelines.keys()) == {
        "logistic_regression",
        "random_forest",
        "hist_gradient_boosting",
    }

    lr = pipelines["logistic_regression"]
    lr.fit(X, y)
    metrics = evaluate_on_test(lr, X, y)
    assert set(metrics.keys()) == {
        "roc_auc",
        "pr_auc",
        "f1",
        "precision",
        "recall",
        "accuracy",
    }
    assert 0.0 <= metrics["roc_auc"] <= 1.0
