FROM --platform=linux/amd64 python:3.11-slim

WORKDIR /app

# Instalar dependencias del sistema (para compilar algunas librerías si hace falta)
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copiar código fuente
COPY src/ ./src/
COPY models/ ./models/
COPY params.yaml .
COPY deployment/app.py .

EXPOSE 8000

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
