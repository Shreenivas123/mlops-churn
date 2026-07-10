FROM python:3.11-slim AS base

WORKDIR /app

# Install only what serving needs (smaller image than the full training env)
COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt

COPY src/app.py src/app.py
# Model artifact baked into the image for this simple setup.
# For frequent retraining, swap this for a volume mount or an init
# container that pulls the latest version from the MLflow registry / S3.
COPY models/model.joblib models/model.joblib

ENV MODEL_PATH=/app/models/model.joblib
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["uvicorn", "src.app:app", "--host", "0.0.0.0", "--port", "8000"]
