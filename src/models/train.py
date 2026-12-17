"""Entrenamiento, validación cruzada y selección del mejor modelo para churn."""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features.build_features import build_preprocessor  # noqa: E402
from src.utils.config import PARAMS  # noqa: E402


def build_pipelines() -> dict[str, Pipeline]:
    """Crea pipelines completos (preprocesamiento + clasificador)."""
    seed = PARAMS["data"]["random_state"]
    return {
        "logistic_regression": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=seed,
                    ),
                ),
            ]
        ),
        "random_forest": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=PARAMS["model"]["n_estimators"],
                        max_depth=PARAMS["model"]["max_depth"],
                        min_samples_split=PARAMS["model"]["min_samples_split"],
                        class_weight=PARAMS["model"]["class_weight"],
                        random_state=PARAMS["model"]["random_state"],
                        n_jobs=PARAMS["model"]["n_jobs"],
                    ),
                ),
            ]
        ),
        "hist_gradient_boosting": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                (
                    "classifier",
                    HistGradientBoostingClassifier(
                        max_iter=200,
                        learning_rate=0.05,
                        max_depth=6,
                        class_weight="balanced",
                        random_state=seed,
                    ),
                ),
            ]
        ),
    }


def evaluate_on_test(
    pipeline: Pipeline, X_test: pd.DataFrame, y_test: pd.Series
) -> dict[str, float]:
    """Calcula métricas clave para clasificación desbalanceada."""
    y_pred_proba = pipeline.predict_proba(X_test)[:, 1]
    y_pred = pipeline.predict(X_test)
    return {
        "roc_auc": round(float(roc_auc_score(y_test, y_pred_proba)), 4),
        "pr_auc": round(float(average_precision_score(y_test, y_pred_proba)), 4),
        "f1": round(float(f1_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred)), 4),
        "recall": round(float(recall_score(y_test, y_pred)), 4),
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
    }


def compute_top_features(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    top_n: int = 10,
) -> list[dict[str, float | str]]:
    """Calcula importancia por permutación sobre las variables de entrada."""
    result = permutation_importance(
        pipeline,
        X_test,
        y_test,
        scoring=PARAMS["training"]["scoring"],
        n_repeats=5,
        random_state=PARAMS["data"]["random_state"],
        n_jobs=-1,
    )
    order = np.argsort(result.importances_mean)[::-1][:top_n]
    return [
        {
            "feature": str(X_test.columns[idx]),
            "importance_mean": round(float(result.importances_mean[idx]), 4),
            "importance_std": round(float(result.importances_std[idx]), 4),
        }
        for idx in order
    ]


def main():
    features_path = (
        Path(PARAMS["data"]["processed_path"]).parent / "churn_features.parquet"
    )
    df = pd.read_parquet(features_path)

    target = PARAMS["data"]["target"]
    X = df.drop(columns=[target])
    y = df[target]

    model_dir = Path("models")
    model_dir.mkdir(exist_ok=True)
    reports_dir = Path("reports")
    reports_dir.mkdir(exist_ok=True)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=PARAMS["data"]["test_size"],
        random_state=PARAMS["data"]["random_state"],
        stratify=y,
    )

    cv_folds = PARAMS["training"]["cv_folds"]
    scoring = PARAMS["training"]["scoring"]
    cv = StratifiedKFold(
        n_splits=cv_folds,
        shuffle=True,
        random_state=PARAMS["data"]["random_state"],
    )

    pipelines = build_pipelines()
    results: dict[str, dict] = {}
    best_name = ""
    best_cv_score = -1.0

    for name, pipeline in pipelines.items():
        cv_scores = cross_val_score(
            pipeline, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1
        )
        cv_mean = float(cv_scores.mean())
        cv_std = float(cv_scores.std())

        pipeline.fit(X_train, y_train)
        test_metrics = evaluate_on_test(pipeline, X_test, y_test)
        y_pred = pipeline.predict(X_test)

        results[name] = {
            "cv_mean": round(cv_mean, 4),
            "cv_std": round(cv_std, 4),
            "test": test_metrics,
        }

        print(f"\n=== {name} ===")
        print(f"CV {scoring} ({cv_folds}-fold): {cv_mean:.4f} ± {cv_std:.4f}")
        print(
            f"Test ROC-AUC: {test_metrics['roc_auc']:.4f} | "
            f"PR-AUC: {test_metrics['pr_auc']:.4f} | "
            f"F1: {test_metrics['f1']:.4f}"
        )
        print(classification_report(y_test, y_pred))

        if cv_mean > best_cv_score:
            best_cv_score = cv_mean
            best_name = name

    best_pipeline = pipelines[best_name]
    joblib.dump(best_pipeline, model_dir / "model.joblib")

    transformed_names = (
        best_pipeline.named_steps["preprocessor"].get_feature_names_out().tolist()
    )
    joblib.dump(transformed_names, model_dir / "feature_names.joblib")

    top_features = compute_top_features(best_pipeline, X_test, y_test)
    report = {
        "selected_model": best_name,
        "selection_metric": scoring,
        "cv_folds": cv_folds,
        "models": results,
        "top_features": top_features,
    }
    with open(reports_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"\n🏆 Mejor modelo seleccionado por CV ({scoring}): {best_name} ({best_cv_score:.4f})")
    print("✅ Pipeline guardado en models/model.joblib")
    print("✅ Feature names guardados en models/feature_names.joblib")
    print("✅ Métricas e importancia guardadas en reports/metrics.json")


if __name__ == "__main__":
    main()
