"""Feature engineering: encoding y preparación para modelado."""

from pathlib import Path

import pandas as pd

from src.utils.config import PARAMS


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Servicios adicionales: contar cuántos 'Yes' tiene el cliente
    servicios = [
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
    ]
    for col in servicios:
        if col in df.columns:
            df[col] = df[col].map(
                {"Yes": 1, "No": 0, "No internet service": 0, "No phone service": 0}
            )

    df["num_servicios_adicionales"] = df[servicios].sum(axis=1)

    # Cargo mensual por mes de antigüedad (+1 para evitar división por cero)
    df["charges_per_tenure"] = df["MonthlyCharges"] / (df["tenure"] + 1)

    return df


def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    cat_cols = PARAMS["features"]["categorical"]
    df = pd.get_dummies(df, columns=cat_cols, drop_first=True)
    return df


def main():
    proc_path = Path(PARAMS["data"]["processed_path"])
    df = pd.read_parquet(proc_path)

    df = add_features(df)
    df = encode_categoricals(df)

    out_path = proc_path.parent / "churn_features.parquet"
    df.to_parquet(out_path, index=False)
    print(
        f"✅ Features guardadas en {out_path} ({df.shape[0]} filas, {df.shape[1]} columnas)"
    )


if __name__ == "__main__":
    main()
