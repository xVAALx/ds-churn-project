# Telco Customer Churn — End-to-End ML & Deployment

Proyecto end-to-end de Machine Learning para predecir la cancelación de clientes (*churn*) en telecomunicaciones, con pipeline reproducible en `scikit-learn`, API REST con **FastAPI** dockerizada en **Render**, interfaz interactiva en **Streamlit** y CI automatizado con **GitHub Actions**.

* **Demo interactiva (Streamlit):** https://ds-churn-project-s52zw5yzewkfuffwmp2tpp.streamlit.app/
* **API en producción (Swagger UI):** https://ds-churn-project.onrender.com/docs
* **Dataset:** [IBM Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) (7,043 filas originales · 7,032 filas limpias · 21 columnas)

---

## Problema de negocio y enfoque

Adquirir un cliente nuevo es significativamente más costoso que retener uno existente. El objetivo del modelo es estimar la probabilidad de churn para priorizar campañas de retención sobre los segmentos de mayor riesgo:

* **Validación:** Split estratificado 80/20 + **Stratified 5-Fold Cross-Validation** usando `roc_auc` como métrica de selección.
* **Desbalanceo de clases:** Se emplea `class_weight="balanced"` y se reportan **ROC-AUC**, **PR-AUC** y **Recall** además de Accuracy.
* **Sin training-serving skew:** Todo el preprocesamiento (`StandardScaler` + `OneHotEncoder(handle_unknown="ignore")`) vive dentro de un `sklearn.pipeline.Pipeline` serializado en `models/model.joblib`, y las features derivadas se comparten desde `src/features/build_features.py`.

---

## Resultados del modelo

| Modelo | CV ROC-AUC (5-fold) | Test ROC-AUC | Test PR-AUC | Test F1 | Test Recall |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`logistic_regression` (seleccionado)** | **0.8503 ± 0.0043** | **0.8379** | **0.6564** | 0.6037 | 0.7781 |
| `random_forest` | 0.8464 ± 0.0049 | 0.8364 | 0.6394 | 0.6226 | 0.7299 |
| `hist_gradient_boosting` | 0.8427 ± 0.0045 | 0.8313 | 0.6404 | 0.6168 | 0.7834 |

### Variables más influyentes (*Permutation Importance* en test)
1. `tenure` (`0.0928`)
2. `Contract` (`0.0516`)
3. `InternetService` (`0.0477`)
4. `charges_per_tenure` (`0.0283`) — feature derivada (`MonthlyCharges / (tenure + 1)`)
5. `MonthlyCharges` (`0.0265`)

El detalle completo se guarda automáticamente en `reports/metrics.json`.

---

## Arquitectura del proyecto

```text
ds-churn-project/
├── .github/workflows/
│   └── ci.yml                  # Linter (ruff) + tests (pytest) en push/PR a main
├── data/                       # Datos raw y processed (gitignored)
├── deployment/
│   ├── app.py                  # API FastAPI (/health, /predict)
│   └── Dockerfile              # Imagen productiva (usuario no-root + HEALTHCHECK)
├── models/
│   ├── model.joblib            # Pipeline completo entrenado
│   └── feature_names.joblib    # Nombres de features transformadas
├── reports/
│   └── metrics.json            # Métricas CV/test y permutation importance
├── src/
│   ├── data/make_dataset.py    # Limpieza y conversión a Parquet
│   ├── features/build_features.py # Features derivadas + ColumnTransformer
│   ├── models/train.py         # CV, comparación, selección y exportación
│   └── utils/config.py         # Carga de configuración desde params.yaml
├── tests/                      # Tests unitarios y de integración (API)
├── params.yaml                 # Hiperparámetros y configuración del pipeline
├── requirements.txt            # Dependencias de producción (versiones fijadas)
├── requirements-dev.txt        # Dependencias de desarrollo y CI
├── streamlit_app.py            # Frontend interactivo conectado a la API
└── test_input.json             # Ejemplo de payload para /predict
```

---

## Cómo ejecutar en local

### 1. Entorno e instalación
```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux / Mac

pip install -r requirements-dev.txt
```

### 2. Pipeline de datos y entrenamiento
Descarga el CSV de Kaggle en `data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv` y ejecuta:
```bash
python src/data/make_dataset.py
python src/features/build_features.py
python src/models/train.py
```

### 3. Levantar API y Frontend en local
```bash
# Terminal 1: API FastAPI
uvicorn deployment.app:app --reload --port 8000

# Terminal 2: Streamlit apuntando a la API local
# Windows PowerShell:
$env:API_URL="http://localhost:8000/predict"; streamlit run streamlit_app.py
# Linux / Mac:
# API_URL=http://localhost:8000/predict streamlit run streamlit_app.py
```

### 4. Probar la API con `curl`
```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d @test_input.json
```

### 5. Docker
```bash
docker build -f deployment/Dockerfile -t churn-api .
docker run -p 8000:8000 churn-api
```

### 6. Linter y Tests
```bash
ruff check .
pytest -v --cov=src --cov=deployment
```

