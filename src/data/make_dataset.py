"""Limpieza básica y guardado en processed/."""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.utils.config import PARAMS


def clean_df(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # TotalCharges viene como string con espacios en blanco
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    # Drop filas con NaN en TotalCharges (pocos casos)
    df = df.dropna(subset=["TotalCharges"])
    # Target a 0/1
    df[PARAMS["data"]["target"]] = df[PARAMS["data"]["target"]].map({"Yes": 1, "No": 0})
    # Drop columnas innecesarias
    df = df.drop(columns=PARAMS["features"]["drop"], errors="ignore")
    return df


def main():
    raw_path = Path(PARAMS["data"]["raw_path"])
    proc_path = Path(PARAMS["data"]["processed_path"])
    proc_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(raw_path)
    df_clean = clean_df(df)
    df_clean.to_parquet(proc_path, index=False)
    print(f"✅ Datos limpios guardados en {proc_path} ({df_clean.shape[0]} filas)")


if __name__ == "__main__":
    main()
