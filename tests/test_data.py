"""Tests unitarios para limpieza de dataset."""

import pandas as pd

from src.data.make_dataset import clean_df


def test_clean_df_handles_blank_total_charges_and_maps_target():
    raw = pd.DataFrame(
        {
            "customerID": ["0001", "0002", "0003"],
            "TotalCharges": ["29.85", " ", "108.15"],
            "Churn": ["No", "No", "Yes"],
            "tenure": [1, 0, 2],
        }
    )

    cleaned = clean_df(raw)

    # Fila con TotalCharges en blanco se elimina
    assert len(cleaned) == 2
    assert "customerID" not in cleaned.columns
    assert pd.api.types.is_numeric_dtype(cleaned["TotalCharges"])
    assert cleaned["Churn"].tolist() == [0, 1]
    # No muta el DataFrame original
    assert "customerID" in raw.columns
