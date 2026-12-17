"""Feature engineering: creación de variables derivadas y preprocesador."""

import sys
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config import PARAMS  # noqa: E402

SERVICE_COLS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

ENGINEERED_NUM_COLS = [
    "num_servicios_adicionales",
    "charges_per_tenure",
]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Agrega features derivadas sin mutar las columnas categóricas originales."""
    df = df.copy()

    # Contar cuántos servicios adicionales tiene contratados el cliente ('Yes')
    present_services = [col for col in SERVICE_COLS if col in df.columns]
    if present_services:
        df["num_servicios_adicionales"] = (df[present_services] == "Yes").sum(axis=1)
    else:
        df["num_servicios_adicionales"] = 0

    # Cargo mensual por mes de antigüedad (+1 para evitar división por cero)
    df["charges_per_tenure"] = df["MonthlyCharges"] / (df["tenure"] + 1)

    return df


def build_preprocessor(
    categorical_cols: list[str] | None = None,
    numerical_cols: list[str] | None = None,
) -> ColumnTransformer:
    """Construye el ColumnTransformer para escalado numérico y One-Hot Encoding."""
    cat_cols = (
        categorical_cols
        if categorical_cols is not None
        else PARAMS["features"]["categorical"]
    )
    num_cols = (
        numerical_cols
        if numerical_cols is not None
        else PARAMS["features"]["numerical"] + ENGINEERED_NUM_COLS
    )

    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            (
                "cat",
                OneHotEncoder(
                    drop="first",
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
                cat_cols,
            ),
        ],
        remainder="drop",
    )


def main():
    proc_path = Path(PARAMS["data"]["processed_path"])
    df = pd.read_parquet(proc_path)

    df = add_features(df)

    out_path = proc_path.parent / "churn_features.parquet"
    df.to_parquet(out_path, index=False)
    print(
        f"✅ Features guardadas en {out_path} ({df.shape[0]} filas, {df.shape[1]} columnas)"
    )


if __name__ == "__main__":
    main()
