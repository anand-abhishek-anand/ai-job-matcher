FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MODEL_CACHE_DIR=/models

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

# Download models in their own layer so code changes don't re-download them.
COPY scripts/download_models.py scripts/download_models.py
RUN python scripts/download_models.py

COPY . .

RUN useradd --create-home appuser && chown -R appuser /app /models
USER appuser

EXPOSE 8000
# Render injects $PORT; default to 8000 locally.
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
