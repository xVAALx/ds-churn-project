
# Telco Customer Churn - Data Science Portfolio Project

**Objetivo:** Predecir cancelación de clientes (churn) para priorizar acciones de retención.

**Dataset:** [IBM Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) (7.043 filas, 21 columnas).

**Estado:** 🚧 En construcción - Fase 1: EDA y Baseline.

## Estructura

ds-churn-project/  
├── data/ # Datos (gitignored)  
├── notebooks/ # Análisis exploratorio y experimentos  
├── src/ # Código de producción (pipelines, features, models)  
├── tests/ # Unit tests  
├── deployment/ # FastAPI + Streamlit + Docker  
├── .github/workflows/ # CI/CD  
└── dvc.yaml # Pipeline reproducible  


## Cómo correr

```bash
# 1. Crear entorno
python -m venv .venv
.venv\Scripts\activate   # Windows
# source .venv/bin/activate  # Linux/Mac

# 2. Instalar deps
pip install -r requirements.txt

# 3. Descargar datos (manual: bajar de Kaggle a data/raw/)
# 4. Ejecutar pipeline
# make data   # o: python src/data/make_dataset.py
# make train  # o: python src/models/train.py
```
