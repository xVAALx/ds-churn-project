"""Entrenamiento de modelos baseline para churn."""

import sys
import joblib
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, accuracy_score, classification_report

ruta_actual = Path(__file__).resolve()
raiz_proyecto = next(p for p in ruta_actual.parents if p.name == "ds-churn-project")
if str(raiz_proyecto) not in sys.path:
    sys.path.insert(0, str(raiz_proyecto))

from src.utils.config import PARAMS  # noqa: E402


def main():
    features_path = (
        Path(PARAMS["data"]["processed_path"]).parent / "churn_features.parquet"
    )
    df = pd.read_parquet(features_path)

    target = PARAMS["data"]["target"]
    X = df.drop(columns=[target])
    y = df[target]

    # GUARDAR NOMBRES DE FEATURES EN EL ORDEN CORRECTO
    feature_names = X.columns.tolist()
    model_dir = Path("models")
    model_dir.mkdir(exist_ok=True)
    joblib.dump(feature_names, model_dir / "feature_names.joblib")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=PARAMS["data"]["test_size"],
        random_state=PARAMS["data"]["random_state"],
        stratify=y,
    )

    models = {
        "logistic_regression": LogisticRegression(max_iter=1000),
        "random_forest": RandomForestClassifier(
            n_estimators=PARAMS["model"]["n_estimators"],
            max_depth=PARAMS["model"]["max_depth"],
            min_samples_split=PARAMS["model"]["min_samples_split"],
            class_weight=PARAMS["model"]["class_weight"],
            random_state=PARAMS["model"]["random_state"],
            n_jobs=PARAMS["model"]["n_jobs"],
        ),
    }

    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        y_pred = model.predict(X_test)

        auc = roc_auc_score(y_test, y_pred_proba)
        acc = accuracy_score(y_test, y_pred)

        print(f"\n=== {name} ===")
        print(f"ROC-AUC: {auc:.4f}")
        print(f"Accuracy: {acc:.4f}")
        print(classification_report(y_test, y_pred))

    # Guardar el modelo random_forest
    joblib.dump(models["random_forest"], model_dir / "model.joblib")
    print("\n✅ Modelo guardado en models/model.joblib")
    print("✅ Feature names guardados en models/feature_names.joblib")


if __name__ == "__main__":
    main()
